package transfer

import (
	"cmp"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	smallSlots  = 64 // workers for small blobs, which are bound by round trips
	minStreams  = 4  // workers for the rest to start with; the ramp adds more
	maxStreams  = 64
	maxBlobSize = 4 << 40 // larger sizes in a manifest are taken as bogus
)

var (
	chunkSize    int64 = 64 << 20         // blobs download as ranges of this size
	smallSize    int64 = 1 << 20          // blobs below this are bound by round trips, not bandwidth
	stallTimeout       = 10 * time.Second // how long a request may go without data
	retryDelay         = time.Second
	retryWindow        = 5 * time.Minute // how long a range is retried without progress
)

// ErrDigestMismatch reports downloaded content that doesn't match its digest.
var ErrDigestMismatch = errors.New("digest mismatch")

var (
	errStalled     = errors.New("download stalled")
	errSlow        = errors.New("download far slower than the others")
	errNoRange     = errors.New("server does not support range requests")
	errUnavailable = errors.New("blob unavailable")
	errResponse    = errors.New("unexpected response")
)

// Download fetches blobs into opts.DestDir, verifying each against its digest.
//
// Blobs go into a queue as chunkSize ranges, which workers write at their
// offsets; whoever completes a blob's next unhashed range hashes forward, so a
// blob is verified moments after its last byte arrives. Small blobs, bound by
// round trips, have a queue of their own. Workers on the rest start at
// minStreams and double while that raises throughput.
func Download(ctx context.Context, opts DownloadOptions) error {
	if err := validateBlobs(opts.Blobs); err != nil {
		return err
	}
	d, err := newDownloader(opts)
	if err != nil {
		return err
	}
	defer d.client.CloseIdleConnections()
	d.ctx, d.cancel = context.WithCancelCause(ctx)
	defer d.cancel(nil)

	// Blobs may name a digest twice, as when the config is also a layer.
	entries := make([]*blob, len(opts.Blobs))
	var unique []*blob
	byDigest := make(map[string]*blob)
	for i, b := range opts.Blobs {
		if b.Size < 0 || b.Size > maxBlobSize {
			return fmt.Errorf("blob %s: invalid size %d", b.Digest, b.Size)
		}
		if byDigest[b.Digest] == nil {
			byDigest[b.Digest] = &blob{Blob: b, path: filepath.Join(opts.DestDir, digestToPath(b.Digest))}
			unique = append(unique, byDigest[b.Digest])
		}
		entries[i] = byDigest[b.Digest]
	}
	d.pending, d.done = len(unique), make(chan struct{})
	if d.pending == 0 {
		close(d.done)
	}
	for _, b := range unique {
		d.claim(b)
	}
	d.wg.Go(d.ramp)

	report := func() {
		if opts.Progress != nil {
			completed := make([]int64, len(entries))
			for i, b := range entries {
				completed[i] = b.received.Load()
			}
			opts.Progress(completed)
		}
	}
	start := time.Now()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
wait:
	for {
		select {
		case <-tick.C:
			report()
		case <-d.done:
			break wait
		case <-d.ctx.Done():
			err = context.Cause(d.ctx)
			break wait
		}
	}

	d.cancel(nil) // stops the ramp, workers and waiters
	d.wg.Wait()
	for _, b := range unique {
		b.close()
	}
	report()

	n, elapsed := d.received.Load(), time.Since(start)
	level := slog.LevelDebug // a manifest or a config
	if n >= smallSize || err != nil {
		level = slog.LevelInfo
	}
	slog.Log(ctx, level, "download finished", "repository", opts.Repository, "blobs", len(unique), "bytes", n,
		"duration", elapsed.Round(time.Millisecond), "mb_per_sec", math.Round(float64(n)/elapsed.Seconds()/1e5)/10,
		"streams", d.limit[large], "retries", d.retries.Load(), "restarts", d.restarts.Load(), "error", err)
	return err
}

// downloader holds the state of one Download.
type downloader struct {
	base       *url.URL
	repository string
	userAgent  string
	client     *http.Client
	max        int  // most workers the ramp may allow on large blobs
	capped     bool // max also bounds the workers on both queues together

	tokenMu  sync.Mutex
	token    string
	getToken func(context.Context, AuthChallenge) (string, error)

	ctx      context.Context
	cancel   context.CancelCauseFunc
	wg       sync.WaitGroup
	received atomic.Int64 // bytes received, for the ramp
	typical  atomic.Int64 // bytes per second a request gets, on average
	retries  atomic.Int64
	restarts atomic.Int64 // requests given up on for being slow

	mu      sync.Mutex
	queues  [2][]work // ranges not yet started, in order: small blobs, then the rest
	running [2]int    // workers on each queue
	limit   [2]int    // workers allowed on each queue; the ramp sets the second
	pending int       // blobs not yet in place
	done    chan struct{}
}

const (
	small = iota
	large
)

// work is one range of a blob: a range index, or -1 when every range is on
// disk already and only hashing is left.
type work struct {
	b *blob
	i int
}

func newDownloader(opts DownloadOptions) (*downloader, error) {
	base, err := url.Parse(opts.BaseURL)
	if err != nil {
		return nil, err
	}
	d := &downloader{
		base:       base,
		repository: opts.Repository,
		userAgent:  cmp.Or(opts.UserAgent, defaultUserAgent),
		client:     newClient(base, opts.AllowPrivateHosts),
		max:        max(1, cmp.Or(opts.MaxStreams, maxStreams)),
		capped:     opts.MaxStreams > 0,
		token:      opts.Token,
		getToken:   opts.GetToken,
	}
	d.limit = [2]int{smallSlots, min(minStreams, d.max)}
	return d, nil
}

// claims maps each blob a pull in this process is downloading to a channel
// that's closed when that pull lets go of it.
var claims sync.Map

// claim queues b once no other pull in this process is downloading it.
func (d *downloader) claim(b *blob) {
	mine := make(chan struct{})
	theirs, busy := claims.LoadOrStore(b.path, mine)
	if !busy {
		b.release = sync.OnceFunc(func() {
			claims.Delete(b.path)
			close(mine)
		})
		d.add(b)
		return
	}
	// Wait for the other pull to finish the blob, or to give up on it so
	// this one can resume it.
	d.wg.Go(func() {
		select {
		case <-theirs.(chan struct{}):
			d.claim(b)
		case <-d.ctx.Done():
		}
	})
}

// add queues the ranges b still needs. A blob already on disk needs none.
func (d *downloader) add(b *blob) {
	if fi, err := os.Stat(b.path); err == nil && fi.Size() == b.Size {
		b.received.Store(b.Size)
		d.finished(b)
		return
	}
	b.load()

	q := b.queue()
	d.mu.Lock()
	defer d.mu.Unlock()
	n := len(d.queues[q])
	for i := range b.written {
		if !b.full(i) {
			d.queues[q] = append(d.queues[q], work{b, i})
		}
	}
	if len(d.queues[q]) == n {
		d.queues[q] = append(d.queues[q], work{b, -1})
	}
	d.kick()
}

// kick starts workers while the limits allow and there's work for them. The
// caller holds d.mu.
func (d *downloader) kick() {
	if d.ctx.Err() != nil {
		return
	}
	for q := range d.queues {
		for d.running[q] < d.limit[q] && d.running[q] < len(d.queues[q]) &&
			(!d.capped || d.running[small]+d.running[large] < d.max) {
			d.running[q]++
			d.wg.Go(func() { d.work(q) })
		}
	}
}

// work takes ranges off the front of queue q until it's empty, the download
// stops, or the queue has more workers than its limit.
func (d *downloader) work(q int) {
	for {
		d.mu.Lock()
		if len(d.queues[q]) == 0 || d.running[q] > d.limit[q] || d.ctx.Err() != nil {
			d.running[q]--
			d.kick() // the other queue may use the room
			d.mu.Unlock()
			return
		}
		w := d.queues[q][0]
		d.queues[q] = d.queues[q][1:]
		d.mu.Unlock()

		if err := d.process(w); err != nil {
			d.cancel(fmt.Errorf("pulling %s: %w", w.b.Digest[7:19], err))
		}
	}
}

// queued returns the number of ranges waiting in b's queue.
func (d *downloader) queued(b *blob) int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.queues[b.queue()])
}

// process fetches one range of a blob, then hashes forward from it.
func (d *downloader) process(w work) error {
	b := w.b
	if err := b.open(); err != nil {
		return err
	}
	if w.i >= 0 {
		err := d.retry(b, w.i)
		b.save()
		if err != nil {
			return err
		}
	}

	done, err := b.advance()
	if errors.Is(err, ErrDigestMismatch) {
		b.remove()
	}
	if err != nil || !done {
		return err
	}
	if err := b.finish(); err != nil {
		return err
	}
	d.finished(b)
	return nil
}

// finished counts b as done and lets other pulls have it.
func (d *downloader) finished(b *blob) {
	b.release()
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.pending--; d.pending == 0 {
		close(d.done)
	}
}

func (d *downloader) setLimit(n int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	slog.Debug("download streams", "repository", d.repository, "from", d.limit[large], "to", n)
	d.limit[large] = n
	d.kick() // a lower limit takes effect as workers finish their ranges
}

// ramp doubles the workers on large blobs while each doubling raises total
// throughput by at least 10%. One that doesn't is undone and tried again
// later, waiting longer each time, in case the measurement was off or the
// network has changed.
func (d *downloader) ramp() {
	t := time.NewTicker(250 * time.Millisecond)
	defer t.Stop()
	// measure returns the bytes received over the next n ticks.
	measure := func(n int) int64 {
		start := d.received.Load()
		for range n {
			select {
			case <-d.ctx.Done():
				return 0
			case <-t.C:
			}
		}
		return d.received.Load() - start
	}

	base := measure(3)
	for backoff := 4; d.ctx.Err() == nil; { // in ticks: 1s, doubling up to a minute
		d.mu.Lock()
		limit := d.limit[large]
		d.mu.Unlock()
		if limit >= d.max {
			return
		}
		d.setLimit(min(2*limit, d.max))
		measure(1) // let the new workers get going
		n := measure(3)
		switch {
		case d.ctx.Err() != nil:
			return // the download is over, which says nothing about the doubling
		case float64(n) >= 1.1*float64(base):
			base, backoff = n, 4
		default:
			d.setLimit(limit)
			measure(backoff)
			backoff = min(2*backoff, 240)
			base = measure(3)
		}
	}
}

// retry fetches range i of b until it's done, fails permanently, or makes no
// progress for retryWindow.
func (d *downloader) retry(b *blob, i int) error {
	progress := time.Now()
	for fails := 0; ; {
		n, err := d.fetch(d.ctx, b, i)
		switch {
		case err == nil:
			return nil
		case d.ctx.Err() != nil:
			return d.ctx.Err()
		case permanent(err):
			return err
		case n > 0:
			progress, fails = time.Now(), 0
		}
		if time.Since(progress) > retryWindow {
			return fmt.Errorf("no progress for %s: %w", retryWindow, err)
		}

		wait := retryDelay << min(fails, 5)
		wait = wait/2 + rand.N(wait)
		fails++
		var ra *retryAfter
		switch {
		case errors.Is(err, errSlow):
			wait = 0 // a new connection is the fix
			d.restarts.Add(1)
		case errors.As(err, &ra):
			wait = max(wait, min(ra.wait, retryWindow))
			d.retries.Add(1)
		default:
			d.retries.Add(1)
		}
		slog.Debug("download retrying", "digest", b.Digest, "range", i, "wait", wait.Round(time.Millisecond), "error", err)
		select {
		case <-d.ctx.Done():
			return d.ctx.Err()
		case <-time.After(wait):
		}
	}
}

// fetch downloads what range i of b is missing and returns the number of
// bytes it wrote.
func (d *downloader) fetch(ctx context.Context, b *blob, i int) (int64, error) {
	start, end := b.bounds(i)
	off := start + b.written[i] // only the worker on a range changes its count

	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	stall := time.AfterFunc(stallTimeout, func() { cancel(errStalled) })
	defer stall.Stop()
	stalled := func(err error) error {
		if errors.Is(context.Cause(ctx), errStalled) {
			return errStalled
		}
		return err
	}

	resp, err := d.get(ctx, b, fmt.Sprintf("bytes=%d-%d", off, end-1))
	if err != nil {
		return 0, stalled(err)
	}
	defer resp.Body.Close()
	// Make sure this is what was asked for before writing it: wrong bytes from
	// a broken proxy or server would cost the whole blob at the digest check.
	switch rng := resp.Header.Get("Content-Range"); {
	case resp.StatusCode == http.StatusOK && resp.ContentLength >= 0 && resp.ContentLength != b.Size,
		resp.StatusCode == http.StatusPartialContent && (resp.ContentLength > end-off || !strings.HasPrefix(rng, fmt.Sprintf("bytes %d-", off))):
		return 0, fmt.Errorf("%w: %s answered bytes %d-%d with %s, %d bytes, Content-Range %q",
			errResponse, resp.Request.URL.Host, off, end-1, resp.Status, resp.ContentLength, rng)
	case resp.StatusCode == http.StatusOK && off > 0:
		return 0, errNoRange // the server ignored the range and sent the blob from its start
	}

	// Once nothing is left to start, a request at under a quarter of the
	// typical rate is likely on a bad connection, which some servers hand out
	// now and then, and holds up the end of the download; a retry continues on
	// a new one. Before that, other requests keep the link busy.
	began, got := time.Now(), 0.0
	body := readFunc(func(p []byte) (int, error) {
		if el := time.Since(began); el > stallTimeout && 4*got < float64(d.typical.Load())*el.Seconds() && d.queued(b) == 0 {
			d.observe(got, el)
			return 0, errSlow
		}
		k, err := resp.Body.Read(p)
		if k > 0 {
			stall.Reset(stallTimeout)
		}
		got += float64(k)
		return k, err
	})
	// Write in large pieces: writes of a TLS record (16 KB) each into a sparse
	// file make the filesystem, not the network, the bottleneck.
	buf := make([]byte, min(end-off, 1<<20))
	var n int64
	for off+n < end {
		k, err := io.ReadFull(body, buf[:min(int64(len(buf)), end-off-n)])
		if _, err := b.f.WriteAt(buf[:k], off+n); err != nil {
			return n, err
		}
		n += int64(k)
		b.wrote(i, int64(k))
		d.received.Add(int64(k))
		if err != nil {
			return n, stalled(err)
		}
	}
	resp.Body.Read(buf[:1]) // reach EOF so the connection can be reused
	d.observe(got, time.Since(began))
	return n, nil
}

// observe folds the rate of a request that ran long enough to tell into
// typical.
func (d *downloader) observe(bytes float64, elapsed time.Duration) {
	if elapsed < stallTimeout/10 {
		return
	}
	rate := int64(bytes / elapsed.Seconds())
	old := d.typical.Load()
	if old == 0 {
		old = rate
	}
	d.typical.Store((7*old + rate) / 8)
}

type readFunc func([]byte) (int, error)

func (f readFunc) Read(p []byte) (int, error) { return f(p) }

// get requests a byte range of the blob and returns the response that carries
// it. Once a blob is served from somewhere, later requests go straight there.
func (d *downloader) get(ctx context.Context, b *blob, rng string) (*http.Response, error) {
	for refreshed := false; ; refreshed = true {
		u := b.location.Load()
		if u == nil {
			u = d.base.JoinPath("v2", d.repository, "blobs", b.Digest)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("User-Agent", d.userAgent)
		req.Header.Set("Range", rng)
		token := d.authToken()
		if token != "" && u.Host == d.base.Host {
			req.Header.Set("Authorization", "Bearer "+token)
		}

		resp, err := d.client.Do(req)
		if err != nil {
			return nil, err
		}
		final, code := resp.Request.URL, resp.StatusCode
		switch {
		case code == http.StatusOK || code == http.StatusPartialContent:
			b.location.Store(final)
			return resp, nil
		case code == http.StatusUnauthorized && final.Host == d.base.Host && !refreshed:
			resp.Body.Close()
			if err := d.refreshToken(ctx, parseAuthChallenge(resp.Header.Get("WWW-Authenticate")), token); err != nil {
				return nil, err
			}
			continue
		}

		resp.Body.Close()
		b.location.Store(nil) // a redirect target may have expired; ask the registry again
		err = fmt.Errorf("%s: %s", final.Host, resp.Status)
		switch {
		case code == http.StatusTooManyRequests || code == http.StatusServiceUnavailable:
			return nil, &retryAfter{err, parseRetryAfter(resp.Header.Get("Retry-After"))}
		// Retrying won't make a missing blob appear, or the registry change its
		// mind; elsewhere, a refusal is likely an expired link.
		case code == http.StatusNotFound || code == http.StatusRequestedRangeNotSatisfiable,
			final.Host == d.base.Host && code >= 400 && code < 500 && code != http.StatusRequestTimeout:
			return nil, fmt.Errorf("%w: %w", errUnavailable, err)
		}
		return nil, err
	}
}

// retryAfter is a server's request to wait before trying again.
type retryAfter struct {
	err  error
	wait time.Duration
}

func (e *retryAfter) Error() string { return e.err.Error() }
func (e *retryAfter) Unwrap() error { return e.err }

func parseRetryAfter(v string) time.Duration {
	if s, err := strconv.Atoi(v); err == nil {
		return time.Duration(s) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		return time.Until(t)
	}
	return 0
}

func (d *downloader) authToken() string {
	d.tokenMu.Lock()
	defer d.tokenMu.Unlock()
	return d.token
}

// refreshToken fetches a new token unless another request already replaced
// prev, the rejected one. Other requests wait for a fetch in progress.
func (d *downloader) refreshToken(ctx context.Context, challenge AuthChallenge, prev string) error {
	d.tokenMu.Lock()
	defer d.tokenMu.Unlock()
	if d.token != prev {
		return nil
	}
	if d.getToken == nil {
		return fmt.Errorf("%w: unauthorized", errUnavailable)
	}
	token, err := d.getToken(ctx, challenge)
	if err != nil {
		return err
	}
	d.token = token
	return nil
}

// newClient returns a client that, unless allowPrivate is set, connects only
// to public addresses, apart from the registry and proxies the user chose.
// The check runs on the address being dialed, so DNS rebinding can't get
// around it.
func newClient(base *url.URL, allowPrivate bool) *http.Client {
	trusted := map[string]bool{base.Hostname(): true}
	for _, scheme := range []string{"http", "https"} {
		if u, _ := proxyFromEnvironment(&http.Request{URL: &url.URL{Scheme: scheme, Host: "example.com"}}); u != nil {
			trusted[u.Hostname()] = true
		}
	}
	var dialer net.Dialer
	checked := net.Dialer{ControlContext: func(_ context.Context, _, address string, _ syscall.RawConn) error {
		host, _, _ := net.SplitHostPort(address)
		if ip := net.ParseIP(host); ip == nil || !isPublicIP(ip) {
			return fmt.Errorf("%w: %s is not a public address", errRedirectNotAllowed, host)
		}
		return nil
	}}
	return &http.Client{
		Transport: &http.Transport{
			Proxy: proxyFromEnvironment,
			DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
				if host, _, _ := net.SplitHostPort(addr); allowPrivate || trusted[host] {
					return dialer.DialContext(ctx, network, addr)
				}
				return checked.DialContext(ctx, network, addr)
			},
			ForceAttemptHTTP2:   true,
			MaxIdleConnsPerHost: maxStreams,
		},
		CheckRedirect: checkRedirect(base, allowPrivate),
	}
}

// checkRedirect rejects redirects from https to http and, unless allowPrivate
// is set, to other hosts ValidateRedirectTarget refuses. Credentials stay with
// the registry.
func checkRedirect(base *url.URL, allowPrivate bool) func(*http.Request, []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		if err := ValidateRedirectScheme(req.URL, base.String()); err != nil {
			return err
		}
		if req.URL.Host == base.Host {
			return nil
		}
		req.Header.Del("Authorization")
		return ValidateRedirectTarget(req.Context(), req.URL, base.String(), allowPrivate)
	}
}

// permanent reports whether retrying can't help: bad content, a refusal, an
// untrusted certificate, or a local file error such as a full disk. A
// redirect refused only because its host didn't resolve is worth another try.
func permanent(err error) bool {
	var pathErr *os.PathError
	var certErr *tls.CertificateVerificationError
	var dnsErr *net.DNSError
	return errors.Is(err, ErrDigestMismatch) || errors.Is(err, errNoRange) || errors.Is(err, errUnavailable) ||
		errors.Is(err, errResponse) || errors.As(err, &pathErr) || errors.As(err, &certErr) ||
		(errors.Is(err, errRedirectNotAllowed) && !errors.As(err, &dnsErr))
}

// blob is a blob being downloaded. A record next to its partial file keeps
// how much of each range is written, for the next pull to resume from.
type blob struct {
	Blob
	path     string
	received atomic.Int64            // bytes on disk, for progress
	location atomic.Pointer[url.URL] // where the blob was last served from
	release  func()                  // lets other pulls have the blob

	mu       sync.Mutex
	f        *os.File // open from the first range worked on until the blob settles
	written  []int64  // bytes written from the start of each range
	hashed   int      // ranges hashed
	hashing  bool     // a worker is hashing
	h        hash.Hash
	verified bool
}

type partialRecord struct {
	Chunk   int64   `json:"chunk"`
	Written []int64 `json:"written"`
}

func (b *blob) partial() string { return b.path + "-partial" }
func (b *blob) record() string  { return b.path + "-partial.json" }

// queue returns the queue b's ranges go in.
func (b *blob) queue() int {
	if b.Size < smallSize {
		return small
	}
	return large
}

// bounds returns the byte range [start, end) of range i.
func (b *blob) bounds(i int) (start, end int64) {
	start = int64(i) * chunkSize
	return start, min(start+chunkSize, b.Size)
}

// full reports whether range i is all written. The caller holds b.mu, or no
// worker has b yet.
func (b *blob) full(i int) bool {
	start, end := b.bounds(i)
	return b.written[i] == end-start
}

// load restores how much of each range an earlier download wrote, from a
// record that still fits the partial file. Otherwise the blob starts over.
// Hashing starts over either way: a saved hash state could vouch for data a
// crash lost.
func (b *blob) load() {
	n := (b.Size + chunkSize - 1) / chunkSize
	var r partialRecord
	data, err := os.ReadFile(b.record())
	fi, statErr := os.Stat(b.partial())
	ok := err == nil && statErr == nil && json.Unmarshal(data, &r) == nil &&
		r.Chunk == chunkSize && int64(len(r.Written)) == n
	for i, w := range r.Written {
		start, end := b.bounds(i)
		ok = ok && w >= 0 && start+w <= end && (w == 0 || start+w <= fi.Size())
	}
	if !ok {
		os.Remove(b.partial())
		os.Remove(b.record())
		r.Written = make([]int64, n)
	}
	b.written = r.Written
	for _, w := range b.written {
		b.received.Add(w)
	}
}

// open opens the partial file the first time a range of b is worked on.
func (b *blob) open() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.f != nil {
		return nil
	}
	f, err := os.OpenFile(b.partial(), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	setSparse(f)
	b.f, b.h = f, sha256.New()
	return nil
}

func (b *blob) wrote(i int, n int64) {
	b.mu.Lock()
	b.written[i] += n
	b.mu.Unlock()
	b.received.Add(n)
}

// advance hashes the completed ranges after b's hashed prefix, re-reading
// them from the file (usually the page cache). A worker that finds another
// hashing leaves it to them, as they check for more before they stop. It
// reports done to the one caller that hashes the last range.
func (b *blob) advance() (done bool, err error) {
	b.mu.Lock()
	if b.hashing {
		b.mu.Unlock()
		return false, nil
	}
	b.hashing = true
	for b.hashed < len(b.written) && b.full(b.hashed) {
		start, end := b.bounds(b.hashed)
		b.mu.Unlock()
		_, err = io.CopyBuffer(b.h, io.NewSectionReader(b.f, start, end-start), make([]byte, min(end-start, 1<<20)))
		b.mu.Lock()
		if err != nil {
			break
		}
		b.hashed++
	}
	b.hashing = false
	last := err == nil && b.hashed == len(b.written) && !b.verified
	b.verified = b.verified || last
	b.mu.Unlock()

	if !last {
		return false, err
	}
	if got := fmt.Sprintf("sha256:%x", b.h.Sum(nil)); got != b.Digest {
		return false, fmt.Errorf("%w: got %s", ErrDigestMismatch, got)
	}
	return true, nil
}

// save records how much of each range is written. A blob of one range just
// starts over.
func (b *blob) save() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.written) < 2 || b.f == nil {
		return // not worth resuming, or already in place or deleted
	}
	data, _ := json.Marshal(partialRecord{Chunk: chunkSize, Written: b.written})
	if err := os.WriteFile(b.record(), data, 0o644); err != nil {
		slog.Warn("couldn't save download progress", "path", b.record(), "error", err)
	}
}

// finish moves the verified blob into place.
func (b *blob) finish() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	ours, err := b.f.Stat()
	if cerr := b.f.Close(); err == nil {
		err = cerr
	}
	b.f = nil
	if err != nil {
		return err
	}
	// Another process pulling the same blob may have replaced the partial
	// file; only the one that was verified may go into place.
	if fi, err := os.Stat(b.partial()); err != nil || !os.SameFile(ours, fi) {
		return fmt.Errorf("%s was replaced during the download", filepath.Base(b.partial()))
	}
	os.Remove(b.record())
	return os.Rename(b.partial(), b.path)
}

// remove deletes a blob whose content didn't match its digest.
func (b *blob) remove() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.f.Close()
	b.f = nil
	os.Remove(b.partial())
	os.Remove(b.record())
}

// close lets go of what b still holds once its download stops.
func (b *blob) close() {
	if b.f != nil {
		b.f.Close()
	}
	if b.release != nil {
		b.release()
	}
}
