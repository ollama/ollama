package transfer

import (
	"cmp"
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"runtime"
	"strconv"
	"time"
)

// Variables so that tests can make them smaller.
var (
	stallTimeout = 30 * time.Second // how long a request can go without data
	retryDelay   = time.Second

	// How long a download can go without data before it fails: less if it
	// never got any, since then it's more likely misconfigured than cut off.
	startPatience = 30 * time.Second
	patience      = 5 * time.Minute
)

var (
	errStalled  = errors.New("connection stalled")
	errNoRanges = errors.New("server doesn't support range requests")
)

// fetch downloads p, retrying until it's done or another worker takes it over.
func (d *downloader) fetch(ctx context.Context, p *part, buf []byte) error {
	start := time.Now()
	for try := 0; ; try++ {
		err := d.request(ctx, p, buf)
		if err == nil || ctx.Err() != nil || permanent(err) {
			return err
		}
		limit := patience
		if d.received.Load() == 0 {
			limit = startPatience
		}
		quiet := min(time.Since(start), time.Since(time.Unix(0, d.lastByte.Load())))
		if quiet > limit {
			return fmt.Errorf("no data for %s: %w", quiet.Round(time.Second), err)
		}

		if p.got.Load() > 0 {
			try = 0
		}
		wait := retryDelay << min(try, 5)
		wait = wait/2 + rand.N(wait)
		var status *statusError
		if errors.As(err, &status) {
			wait = max(wait, min(status.retryAfter, patience))
		}
		d.retries.Add(1)
		slog.Debug("retrying download", "digest", p.b.Digest, "offset", p.off, "wait", wait, "error", err)
		d.mu.Lock()
		p.began = time.Now().Add(wait)
		p.got.Store(0)
		d.mu.Unlock()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}
	}
}

// request makes one request for what p is missing and writes what it returns.
func (d *downloader) request(ctx context.Context, p *part, buf []byte) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	stall := time.AfterFunc(stallTimeout, func() { cancel(errStalled) })
	defer stall.Stop()

	d.mu.Lock()
	from, to := p.off, p.end
	p.got.Store(0)
	p.began = time.Now()
	d.mu.Unlock()

	resp, err := d.get(ctx, p.b, from, to)
	if err != nil {
		return cmp.Or(stalled(ctx), err)
	}
	defer resp.Body.Close()
	// A server without ranges sends the whole small blob again. Keep the
	// prefix already hashed from disk. Count only new bytes as progress.
	for resp.StatusCode == http.StatusOK && from > 0 {
		n, err := resp.Body.Read(buf[:min(from, int64(len(buf)))])
		if err != nil {
			return cmp.Or(stalled(ctx), err)
		}
		if n > 0 {
			stall.Reset(stallTimeout)
			from -= int64(n)
		}
	}
	for {
		// Write in large pieces when data is coming in fast enough to fill
		// them. A write per read makes the disk the bottleneck.
		n := 0
		for start := time.Now(); n < len(buf) && err == nil && time.Since(start) < time.Second/2; {
			var k int
			k, err = resp.Body.Read(buf[n:])
			n += k
			if k > 0 {
				stall.Reset(stallTimeout)
				p.got.Add(int64(k))
				d.received.Add(int64(k))
				d.lastByte.Store(time.Now().UnixNano())
			}
		}
		done, werr := d.write(p, buf[:n])
		switch {
		case werr != nil:
			return werr
		case done:
			return nil
		case err == io.EOF:
			return io.ErrUnexpectedEOF
		case err != nil:
			return cmp.Or(stalled(ctx), err)
		}
	}
}

func stalled(ctx context.Context) error {
	if errors.Is(context.Cause(ctx), errStalled) {
		return errStalled
	}
	return nil
}

// write adds data to p, less any that belongs to a worker that took over the
// end of it, and reports whether p is done.
func (d *downloader) write(p *part, data []byte) (bool, error) {
	b := p.b
	d.mu.Lock()
	n := min(int64(len(data)), p.end-p.off)
	p.claimed = p.off + n
	d.mu.Unlock()

	if _, err := b.file.WriteAt(data[:n], p.off); err != nil {
		return false, err
	}
	b.received.Add(n)

	d.mu.Lock()
	p.off += n
	done := p.off == p.end
	if got := p.got.Load(); done && got >= minPart {
		d.rate = float64(got) / time.Since(p.began).Seconds()
	}
	b.grew.Signal()
	d.mu.Unlock()
	return done, nil
}

// get requests bytes [from, to) of b and returns the response that has them.
func (d *downloader) get(ctx context.Context, b *blob, from, to int64) (*http.Response, error) {
	refreshed := false
	for {
		u := b.source.Load()
		direct := u != nil
		if !direct {
			u = d.base.JoinPath("v2", d.opts.Repository, "blobs", b.Digest)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("User-Agent", cmp.Or(d.opts.UserAgent, defaultUserAgent))
		req.Header.Set("Accept-Encoding", "identity")
		whole := from == 0 && to == b.Size
		if !whole {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", from, to-1))
		}
		token := d.authToken()
		if token != "" && sameOrigin(u, d.base) {
			req.Header.Set("Authorization", "Bearer "+token)
		}

		resp, err := d.client.Do(req)
		if err != nil {
			return nil, withoutURL(err)
		}
		served := resp.Request.URL
		registry := sameOrigin(served, d.base)
		switch resp.StatusCode {
		case http.StatusOK, http.StatusPartialContent:
			if resp.StatusCode == http.StatusOK && !whole {
				b.noRanges.Store(true)
			}
			if err := checkRange(resp, whole, from, to, b.Size); err != nil {
				resp.Body.Close()
				return nil, err
			}
			if !direct {
				b.source.Store(served)
			}
			return resp, nil
		}

		resp.Body.Close()
		switch {
		case resp.StatusCode == http.StatusUnauthorized && registry && !refreshed && d.opts.GetToken != nil:
			refreshed = true
			challenge := parseAuthChallenge(resp.Header.Get("WWW-Authenticate"))
			if err := d.refreshToken(ctx, challenge, token); err != nil {
				return nil, err
			}
		case direct && !registry && (resp.StatusCode == http.StatusBadRequest ||
			resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden):
			b.source.CompareAndSwap(u, nil) // the link may have expired
		default:
			return nil, &statusError{
				host:       served.Host,
				registry:   registry,
				code:       resp.StatusCode,
				retryAfter: parseRetryAfter(resp.Header.Get("Retry-After")),
			}
		}
	}
}

// withoutURL reduces the URL in a client's error to its host. Links to storage
// are signed, so they don't belong in logs.
func withoutURL(err error) error {
	var e *url.Error
	if errors.As(err, &e) {
		if u, perr := url.Parse(e.URL); perr == nil {
			return fmt.Errorf("%s: %w", u.Host, e.Err)
		}
		return e.Err
	}
	return err
}

// checkRange makes sure a response holds the bytes that were asked for. If a
// proxy or server sent others, writing them would cost the whole blob.
func checkRange(resp *http.Response, whole bool, from, to, size int64) error {
	if resp.StatusCode == http.StatusOK && !whole {
		if size > chunkSize || to != size {
			return fmt.Errorf("%s: %w", resp.Request.URL.Host, errNoRanges)
		}
		from = 0 // a single part can be retried as a whole file
	}
	ok := resp.ContentLength < 0 || resp.ContentLength == to-from
	if resp.StatusCode == http.StatusPartialContent {
		got := resp.Header.Get("Content-Range")
		want := fmt.Sprintf("bytes %d-%d/", from, to-1)
		ok = ok && (got == want+strconv.FormatInt(size, 10) || got == want+"*")
	}
	if !ok {
		return &rangeError{fmt.Sprintf("%s sent %d bytes, range %q, for bytes %d-%d of %d",
			resp.Request.URL.Host, resp.ContentLength, resp.Header.Get("Content-Range"), from, to-1, size)}
	}
	return nil
}

type rangeError struct{ msg string }

func (e *rangeError) Error() string { return e.msg }

type statusError struct {
	host       string
	registry   bool
	code       int
	retryAfter time.Duration
}

func (e *statusError) Error() string {
	return fmt.Sprintf("%s: %d %s", e.host, e.code, http.StatusText(e.code))
}

func parseRetryAfter(v string) time.Duration {
	if s, err := strconv.Atoi(v); err == nil {
		return time.Duration(s) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		return time.Until(t)
	}
	return 0
}

// permanent reports whether trying again can't help: the content is wrong or
// missing, the registry said no, or the problem is on this machine.
func permanent(err error) bool {
	var status *statusError
	if errors.As(err, &status) {
		switch status.code {
		case http.StatusNotFound, http.StatusRequestedRangeNotSatisfiable:
			return true
		case http.StatusRequestTimeout, http.StatusTooEarly, http.StatusTooManyRequests:
			return false
		}
		return status.registry && status.code < 500
	}
	var (
		bad  *rangeError
		file *fs.PathError
		cert *tls.CertificateVerificationError
		dns  *net.DNSError
	)
	return errors.Is(err, errNoRanges) || errors.As(err, &bad) || errors.As(err, &file) || errors.As(err, &cert) ||
		(errors.Is(err, errRedirectNotAllowed) && !errors.As(err, &dns))
}

func (d *downloader) authToken() string {
	d.tokenMu.Lock()
	defer d.tokenMu.Unlock()
	return d.token
}

// refreshToken replaces the rejected token, unless another request already has.
func (d *downloader) refreshToken(ctx context.Context, challenge AuthChallenge, rejected string) error {
	d.tokenMu.Lock()
	defer d.tokenMu.Unlock()
	if d.token != rejected {
		return nil
	}
	token, err := d.opts.GetToken(ctx, challenge)
	if err != nil {
		return err
	}
	d.token = token
	return nil
}

// downloadClient returns a client that follows the redirects a registry is
// allowed to make, without passing on its credentials. It doesn't use HTTP/2,
// which would put every request on one connection to share its speed.
func (d *downloader) downloadClient(pending int64) *http.Client {
	base := d.base.String()
	var client http.Client
	if d.opts.Client != nil {
		client = *d.opts.Client
	} else {
		tr := newCheckedTransport(base, d.opts.AllowPrivateHosts, false)
		if runtime.GOOS == "darwin" && d.streams >= defaultStreams && pending >= largeDownload {
			tr.limitRangeBuffers()
		}
		client.Transport = tr
	}
	client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		if sameOrigin(req.URL, d.base) {
			return nil
		}
		req.Header.Del("Authorization")
		return ValidateRedirectTarget(req.Context(), req.URL, base, d.opts.AllowPrivateHosts)
	}
	return &client
}

// With many streams, independently growing macOS receive windows
// can leave gaps in dozens of ranges at once. Keep the registry,
// proxies and caller-provided transports on their normal settings.
func (tr *checkedTransport) limitRangeBuffers() {
	dial := tr.direct.DialContext
	tr.direct.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		start := time.Now()
		conn, err := dial(ctx, network, addr)
		if tcp, ok := conn.(*net.TCPConn); ok && err == nil && !sameOriginAddr(tr.base, addr) {
			if n := rangeReadBuffer(time.Since(start)); n > 0 {
				_ = tcp.SetReadBuffer(n)
			}
		}
		return conn, err
	}
}

// At 10 Gb/s split over 64 connections each stream needs about 20 KiB
// per millisecond of round trip. Allow some headroom. Dial time includes
// DNS, so leave unusually long dials to the OS.
func rangeReadBuffer(dial time.Duration) int {
	if dial > 100*time.Millisecond {
		return 0
	}
	return max(256<<10, int(dial.Milliseconds())*(24<<10))
}
