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
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	maxStreams     = 64       // default ceiling
	bulkStreams    = 16       // ordinary multi-range downloads
	largeBlob      = 16 << 30 // at least 256 full-size ranges
	shardWindow    = 8        // ordinary interleaving window
	maxShardWindow = 32       // bound per-dispatch scanning even for a very long manifest
	minChunk       = 16 << 20
	maxBlobSize    = 4 << 40 // larger sizes in a manifest are taken as bogus
)

var (
	chunkSize    int64 = 64 << 20         // maximum range size, also the legacy resume layout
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
// Blobs go into a queue as byte ranges, which workers write at their
// offsets. Whoever completes the next unhashed range hashes forward. A gap
// in the completed prefix can delay verification past the final write.
func Download(ctx context.Context, opts DownloadOptions) error {
	if err := validateBlobs(opts.Blobs); err != nil {
		return err
	}
	d, err := newDownloader(opts)
	if err != nil {
		return err
	}
	defer d.client.CloseIdleConnections()
	defer d.bulk.CloseIdleConnections()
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
		} else if byDigest[b.Digest].Size != b.Size {
			return fmt.Errorf("blob %s: conflicting sizes", b.Digest)
		}
		entries[i] = byDigest[b.Digest]
	}
	d.pending, d.done = len(unique), make(chan struct{})
	if d.pending == 0 {
		close(d.done)
	}
	// Give other shards a chance to resolve their storage URLs before
	// filling the pool with ranges of the first blob.
	d.starting = len(unique) > 1
	for _, b := range unique {
		d.claim(b)
	}
	d.mu.Lock()
	d.starting = false
	d.kick(d.deferred)
	d.mu.Unlock()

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

	d.cancel(nil) // stops the workers and waiters
	d.wg.Wait()
	for _, b := range unique {
		b.close()
	}
	report()

	n, elapsed := d.received.Load(), time.Since(start)
	level := slog.LevelDebug // a manifest or a config
	if n >= 1<<20 || err != nil {
		level = slog.LevelInfo
	}
	slog.Log(ctx, level, "download finished", "repository", opts.Repository, "blobs", len(unique), "bytes", n,
		"duration", elapsed.Round(time.Millisecond), "mb_per_sec", math.Round(float64(n)/elapsed.Seconds()/1e5)/10,
		"retries", d.retries.Load(), "restarts", d.restarts.Load(), "error", err)
	return err
}

// downloader holds the state of one Download.
type downloader struct {
	base       *url.URL
	repository string
	userAgent  string
	client     *http.Client
	bulk       *http.Client // range requests through the storage pool
	streams    int          // most workers at once
	window     int          // maximum number of cursors to compare

	tokenMu  sync.Mutex
	token    string
	getToken func(context.Context, AuthChallenge) (string, error)

	ctx      context.Context
	cancel   context.CancelCauseFunc
	wg       sync.WaitGroup
	received atomic.Int64 // bytes received
	typical  atomic.Int64 // bytes per second a request gets, on average
	retries  atomic.Int64
	restarts atomic.Int64 // requests given up on for being slow

	mu       sync.Mutex
	queue    []work // one cursor per blob with unassigned work
	active   int    // started, unpublished blobs, including those with every range in flight
	starting bool   // still claiming the initial manifest
	deferred int    // additional ranges to admit after the initial pass
	running  int    // workers
	pending  int    // blobs not yet in place
	done     chan struct{}
}

// work is one range of a blob: a range index, or -1 when every range is on
// disk already and only hashing is left.
type work struct {
	b *blob
	i int
}

// rangeTransport chooses the pool per hop. In particular the initial
// registry request and its storage redirect can use different protocols.
// http.Client still checks every redirect and strips credentials.
type rangeTransport struct {
	registry         string
	control, storage *http.Transport
}

func (t *rangeTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Host == t.registry {
		return t.control.RoundTrip(r)
	}
	return t.storage.RoundTrip(r)
}

func (t *rangeTransport) CloseIdleConnections() {
	t.storage.CloseIdleConnections() // the main client owns control
}

func newDownloader(opts DownloadOptions) (*downloader, error) {
	base, err := url.Parse(opts.BaseURL)
	if err != nil {
		return nil, err
	}
	// A single large layer can use the full pool. For sharded models
	// size the pool from the number of substantial layers.
	var largest int64
	var shards int
	for _, b := range opts.Blobs {
		largest = max(largest, b.Size)
		if b.Size >= 1<<30 {
			shards++
		}
	}
	streams, window := maxStreams, shardWindow
	if largest > chunkSize && largest < largeBlob {
		streams = bulkStreams
		if shards > shardWindow {
			// Avoid waves of eight leaving the last shard on its own.
			// Reserve up to four workers per large shard. Some workers
			// will be hashing the preceding ranges as the next ones arrive.
			window = min(shards, maxShardWindow)
			streams = min(maxStreams, 4*window)
		}
	}
	// Keep HTTP/2 for registry lookups and small blobs. Parallel ranges on
	// one HTTP/2 connection share a single TCP congestion window. Use
	// the storage pool even for the first range of each shard, otherwise
	// slow first ranges can block all the hashers at the same time.
	client := newClient(base, opts.AllowPrivateHosts)
	bulk := newClient(base, opts.AllowPrivateHosts)
	protocols := new(http.Protocols)
	protocols.SetHTTP1(true)
	storage := bulk.Transport.(*http.Transport)
	storage.Protocols = protocols
	streams = max(1, cmp.Or(opts.MaxStreams, streams))
	// On macOS, dozens of independently growing receive windows can
	// overwhelm the link and leave gaps in many ranges at once. Limit
	// only the storage pool for downloads that can fill all 64 streams.
	if runtime.GOOS == "darwin" && streams >= maxStreams && (largest >= largeBlob || window > shardWindow) {
		dial := storage.DialContext
		storage.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			start := time.Now()
			conn, err := dial(ctx, network, addr)
			if tcp, ok := conn.(*net.TCPConn); ok && err == nil {
				if size := rangeReadBuffer(time.Since(start)); size > 0 {
					// This is a hint. A socket option failure must not fail a pull.
					_ = tcp.SetReadBuffer(size)
				}
			}
			return conn, err
		}
	}
	bulk.Transport = &rangeTransport{base.Host, client.Transport.(*http.Transport), storage}
	return &downloader{
		base:       base,
		repository: opts.Repository,
		userAgent:  cmp.Or(opts.UserAgent, defaultUserAgent),
		client:     client,
		bulk:       bulk,
		streams:    streams,
		window:     window,
		token:      opts.Token,
		getToken:   opts.GetToken,
	}, nil
}

// rangeReadBuffer budgets 32 MiB across 64 short-RTT connections.
// Dial time includes DNS, so this estimate errs toward larger buffers.
// For longer trips allow about 10 Gb/s across the pool (20 KiB per
// millisecond per stream). Leave very long paths to the OS.
func rangeReadBuffer(dial time.Duration) int {
	if dial > 100*time.Millisecond {
		return 0
	}
	return max(512<<10, int(dial.Milliseconds())*(20<<10))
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
	b.parallel = d.streams >= maxStreams && (b.Size >= largeBlob || (d.window > shardWindow && b.Size >= 1<<30))
	b.load()

	count := 0
	for i := range b.written {
		if !b.full(i) {
			count++
		}
	}
	count = max(count, 1) // even a fully resumed file needs verification
	d.mu.Lock()
	defer d.mu.Unlock()
	d.queue = append(d.queue, work{b, 0})
	if d.starting {
		// Start one request per file immediately. Admit the remaining
		// ranges once the other files have joined the queue.
		d.deferred += count - 1
		count = 1
	}
	d.kick(count)
}

// take selects the least advanced cursor among the first few blobs.
// A different shard can start while an earlier one is still downloading,
// without opening the whole manifest. The caller holds d.mu.
func (d *downloader) take() work {
	pick := 0
	for i := 1; i < min(cmp.Or(d.window, shardWindow), len(d.queue)); i++ {
		// Unstarted cursors form a suffix. If all open slots are in use,
		// the front cursor must already be active: otherwise every slot
		// would still have a worker fetching or verifying its last range.
		if d.queue[i].i == 0 && d.active == d.streams {
			break
		}
		if d.queue[i].i < d.queue[pick].i {
			pick = i
		}
	}
	w := d.queue[pick]
	if w.i == 0 {
		d.active++
		w.i = w.b.nextMissing(0)
	}
	next := w.b.nextMissing(w.i + 1)
	if next < len(w.b.written) {
		d.queue[pick].i = next
	} else {
		// Shift only the bounded prefix, even for thousands of small files.
		copy(d.queue[1:pick+1], d.queue[:pick])
		d.queue[0] = work{}
		d.queue = d.queue[1:]
	}
	if w.i == len(w.b.written) {
		w.i = -1
	}
	return w
}

// kick starts workers while there's room and work for them. The caller holds
// d.mu.
func (d *downloader) kick(added int) {
	// Workers already busy on earlier blobs aren't available to take the
	// newly queued ranges. Only start as many workers as this add needs.
	for ; added > 0 && d.ctx.Err() == nil && d.running < d.streams; added-- {
		d.running++
		d.wg.Go(d.work)
	}
}

// work takes ranges off the front of the queue until it's empty or the
// download stops.
func (d *downloader) work() {
	for {
		d.mu.Lock()
		if len(d.queue) == 0 || d.ctx.Err() != nil {
			d.running--
			d.mu.Unlock()
			return
		}
		w := d.take()
		d.mu.Unlock()

		if err := d.process(w); err != nil {
			d.cancel(fmt.Errorf("pulling %s: %w", w.b.Digest[7:19], err))
		}
	}
}

// queued returns the number of blobs with ranges waiting to start.
func (d *downloader) queued() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.queue)
}

// process fetches one range of a blob, then hashes forward from it.
func (d *downloader) process(w work) error {
	b := w.b
	if err := b.open(); err != nil {
		return err
	}
	if w.i >= 0 {
		err := d.retry(b, w.i)
		b.save(false)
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
	if b.h != nil { // a cache hit never opened a file
		d.active--
	}
	if d.pending--; d.pending == 0 {
		close(d.done)
	}
}

// retry fetches range i of b until it's done, fails permanently, or makes no
// progress for retryWindow.
func (d *downloader) retry(b *blob, i int) error {
	progress := time.Now()
	reconnected := false
	slowRestarts := 0
	for fails := 0; ; {
		n, err := d.fetch(d.ctx, b, i, slowRestarts)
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
			slowRestarts++
			d.restarts.Add(1)
		case !reconnected && n >= 1<<20 && (errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.EOF)):
			// A productive connection that closed early merits one immediate
			// resume. Repeated truncation still backs off.
			reconnected = true
			wait = 0
			d.retries.Add(1)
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

// Most data buffers are full-sized. Don't allocate a MiB for each small
// layer, or a new MiB for each range of a multi-gigabyte model.
var buffers = sync.Pool{New: func() any { return new([1 << 20]byte) }}

func scratch(n int64) ([]byte, func()) {
	if n < 1<<20 {
		return make([]byte, n), func() {}
	}
	b := buffers.Get().(*[1 << 20]byte)
	return b[:], func() { buffers.Put(b) }
}

// fetch downloads what range i of b is missing and returns the number of
// bytes it wrote.
func (d *downloader) fetch(ctx context.Context, b *blob, i, slowRestarts int) (int64, error) {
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
		resp.StatusCode == http.StatusPartialContent && ((resp.ContentLength >= 0 && resp.ContentLength != end-off) ||
			!validContentRange(rng, off, end, b.Size)):
		return 0, fmt.Errorf("%w: %s answered bytes %d-%d with %s, %d bytes, Content-Range %q",
			errResponse, resp.Request.URL.Host, off, end-1, resp.Status, resp.ContentLength, rng)
	case resp.StatusCode == http.StatusOK && (off > 0 || end != b.Size):
		return 0, errNoRange // the server ignored the range and sent the blob from its start
	}

	fresh := off == start
	threshold := b.slowThreshold(fresh, end, slowRestarts)
	began, got := time.Now(), 0.0
	body := readFunc(func(p []byte) (int, error) {
		if el := time.Since(began); el > threshold && 4*got < float64(d.typical.Load())*el.Seconds() &&
			(b.restartSlow(end, slowRestarts) || d.queued() == 0) {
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
	buf, release := scratch(end - off)
	defer release()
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

// A replacement that also trickles can hold up in-order verification
// for another full timeout. Keep the short interval while other workers
// are far ahead. A saved partial or an ordinary retry still gets the
// full interval to get up to speed.
func (b *blob) slowThreshold(fresh bool, end int64, restarts int) time.Duration {
	if fresh && (b.Size >= largeBlob || b.parallel) {
		return stallTimeout / 3
	}
	if b.parallel && restarts > 0 && b.restartSlow(end, restarts) {
		return stallTimeout / 3
	}
	return stallTimeout
}

// A trickling response never trips the stall timer. When enough later
// bytes have arrived, resume at the first missing byte without waiting for
// each preceding gap to reach the hasher. Bound the number of restarts
// per range while work is queued.
func (b *blob) restartSlow(end int64, restarts int) bool {
	if restarts >= 3 {
		return false
	}
	// Interleaved shards each get only a few streams. Waiting for a
	// GiB of later bytes in one shard can take most of the transfer.
	if b.parallel && b.Size < largeBlob {
		return b.received.Load()-end >= 2*b.chunk
	}
	return b.Size >= largeBlob && b.received.Load()-end >= 1<<30
}

// validContentRange checks the inclusive end and the representation size,
// including the RFC 9110 unknown-length form.
func validContentRange(value string, start, end, size int64) bool {
	span, total, ok := strings.Cut(value, "/")
	return ok && strings.EqualFold(span, fmt.Sprintf("bytes %d-%d", start, end-1)) &&
		(total == "*" || total == strconv.FormatInt(size, 10))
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
	// Give one real range a head start to discover the signed URL. Don't
	// make every worker wait out a slow redirect or a stalled first byte.
	if b.ready != nil && b.location.Load() == nil {
		if b.resolving.CompareAndSwap(false, true) {
			defer close(b.ready)
		} else {
			select {
			case <-b.ready:
			case <-time.After(min(500*time.Millisecond, stallTimeout/2)):
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
	}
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
		req.Header.Set("Accept-Encoding", "identity")
		token := d.authToken()
		if token != "" && u.Host == d.base.Host {
			req.Header.Set("Authorization", "Bearer "+token)
		}

		client := d.client
		if b.ready != nil && !b.fallback.Load() {
			client = d.bulk
		}
		resp, err := client.Do(req)
		if err != nil {
			// Allow the normal protocol negotiation on retry, including
			// storage origins that require HTTP/2.
			if client == d.bulk && ctx.Err() == nil {
				b.fallback.Store(true)
			}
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
		case client == d.bulk && final.Host != d.base.Host &&
			(code == http.StatusHTTPVersionNotSupported || code == http.StatusUpgradeRequired):
			b.fallback.Store(true)
			return nil, err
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
	path      string
	received  atomic.Int64            // bytes on disk, for progress
	location  atomic.Pointer[url.URL] // where the blob was last served from
	ready     chan struct{}           // closed after the first lookup of a multi-range blob
	resolving atomic.Bool
	fallback  atomic.Bool
	release   func() // lets other pulls have the blob

	mu       sync.Mutex
	f        *os.File // open from the first range worked on until the blob settles
	written  []int64  // bytes written from the start of each range
	hashed   int      // ranges hashed
	hashing  bool     // a worker is hashing
	h        hash.Hash
	verified bool
	chunk    int64 // retained across restarts, even if the default changes
	saved    time.Time
	parallel bool // large layer or shard sharing a full worker pool
}

type partialRecord struct {
	Chunk   int64   `json:"chunk"`
	Written []int64 `json:"written"`
}

func (b *blob) partial() string { return b.path + "-partial" }
func (b *blob) record() string  { return b.path + "-partial.json" }

// bounds returns the byte range [start, end) of range i.
func (b *blob) bounds(i int) (start, end int64) {
	start = int64(i) * b.chunk
	return start, min(start+b.chunk, b.Size)
}

// full reports whether range i is all written. The caller holds b.mu, or no
// worker has been assigned this range yet.
func (b *blob) full(i int) bool {
	start, end := b.bounds(i)
	return b.written[i] == end-start
}

// nextMissing skips ranges already present at resume. The caller owns
// the queue lock, and no worker has been assigned these indices yet.
func (b *blob) nextMissing(i int) int {
	for i < len(b.written) && b.full(i) {
		i++
	}
	return i
}

// Use smaller ranges on medium blobs to overlap verification and reduce
// the time waiting on the last stream. With 64 workers on a huge file,
// halve the amount that can be in flight ahead of the SHA-256 cursor.
// Keep the original layout beyond 4096 such ranges to bound metadata.
func rangeSize(size int64) int64 {
	// Previously single-request blobs must keep working on non-range hosts.
	if size <= chunkSize {
		return chunkSize
	}
	const fastChunk = 32 << 20
	if size >= largeBlob && size <= 4096*fastChunk {
		return min(chunkSize, fastChunk)
	}
	for n := int64(minChunk); n < chunkSize; n *= 2 {
		if size <= 64*n {
			return n
		}
	}
	return chunkSize
}

// load restores how much of each range an earlier download wrote, from a
// record that still fits the partial file. Otherwise the blob starts over.
// Hashing starts over either way: a saved hash state could vouch for data a
// crash lost.
func (b *blob) load() {
	b.chunk = rangeSize(b.Size)
	var r partialRecord
	data, err := os.ReadFile(b.record())
	fi, statErr := os.Stat(b.partial())
	ok := err == nil && statErr == nil && fi.Size() <= b.Size && json.Unmarshal(data, &r) == nil &&
		(r.Chunk == b.chunk || r.Chunk == chunkSize)
	if ok {
		b.chunk = r.Chunk
		ok = int64(len(r.Written)) == (b.Size+b.chunk-1)/b.chunk
	}
	for i, w := range r.Written {
		start, end := b.bounds(i)
		ok = ok && w >= 0 && w <= end-start && (w == 0 || start+w <= fi.Size())
	}
	if !ok {
		os.Remove(b.partial())
		os.Remove(b.record())
		b.chunk = rangeSize(b.Size)
		r.Written = make([]int64, (b.Size+b.chunk-1)/b.chunk)
	}
	b.written = r.Written
	if len(b.written) > 1 {
		b.ready = make(chan struct{})
	}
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
		buf, release := scratch(end - start)
		var n int64
		n, err = io.CopyBuffer(b.h, io.NewSectionReader(b.f, start, end-start), buf)
		release()
		if err == nil && n != end-start {
			err = io.ErrUnexpectedEOF
		}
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

// save coalesces checkpoints and always saves the latest progress on a
// clean interruption. An incomplete checkpoint must not replace a good one.
func (b *blob) save(force bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.f == nil || (len(b.written) < 2 && (b.Size < 1<<20 || b.full(0))) || (!force && time.Since(b.saved) < time.Second) {
		return
	}
	b.saved = time.Now()
	data, _ := json.Marshal(partialRecord{Chunk: b.chunk, Written: b.written})
	tmp, err := os.CreateTemp(filepath.Dir(b.path), ".partial-*")
	if err == nil {
		_, err = tmp.Write(data)
		if cerr := tmp.Close(); err == nil {
			err = cerr
		}
		if err == nil {
			err = os.Rename(tmp.Name(), b.record())
		}
		if err != nil {
			os.Remove(tmp.Name())
		}
	}
	if err != nil {
		slog.Warn("couldn't save download progress", "path", b.record(), "error", err)
	}
}

// finish moves the verified blob into place.
func (b *blob) finish() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	ours, err := b.f.Stat()
	if err == nil && ours.Size() != b.Size {
		err = fmt.Errorf("%w: file size changed during download", ErrDigestMismatch)
	}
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
	if err := os.Rename(b.partial(), b.path); err != nil {
		return err
	}
	os.Remove(b.record())
	return nil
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
		b.save(true)
		b.f.Close()
	}
	if b.release != nil {
		b.release()
	}
}
