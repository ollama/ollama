package transfer

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"
)

const (
	defaultStreams = 64
	largeDownload  = 16 << 30
	checkpoint     = 2 * time.Second

	// Requests beyond the first few have to be worth it: on a slow link, more
	// only add latency for everything else that's using it.
	fewStreams = 16
	streamRate = 1 << 20 // bytes per second
)

// Variables so that tests can make them smaller.
var (
	chunkSize  int64 = 16 << 20
	minPart    int64 = 1 << 20 // the least worth another request
	bufferSize int64 = 256 << 10

	// A request is taken over only once it's this old and this far from done.
	minAge  = time.Second / 2
	minLeft = time.Second
)

// Download fetches blobs into opts.DestDir and verifies each against its
// digest. If it fails or is canceled, the next call picks up where it stopped.
//
// Workers download the blobs in parts while one goroutine per blob hashes the
// parts in order as they land. A worker that runs out of parts takes over some
// of whichever request is furthest from done, so none holds up the rest.
func Download(ctx context.Context, opts DownloadOptions) error {
	if err := validateBlobs(opts.Blobs); err != nil {
		return err
	}
	base, err := url.Parse(opts.BaseURL)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(opts.DestDir, 0o755); err != nil {
		return err
	}

	// A digest can appear twice, as when the config is also a layer.
	entries := make([]*blob, len(opts.Blobs))
	byDigest := make(map[string]*blob)
	var missing []*blob
	var pending int64
	for i, e := range opts.Blobs {
		b := byDigest[e.Digest]
		if b == nil {
			b = &blob{Blob: e, path: filepath.Join(opts.DestDir, digestToPath(e.Digest)), released: make(chan struct{})}
			byDigest[e.Digest] = b
			if b.exists() {
				b.received.Store(b.Size)
			} else {
				missing = append(missing, b)
				pending += b.Size
			}
		}
		if e.Size < 0 || e.Size != b.Size {
			return fmt.Errorf("blob %s: invalid size %d", e.Digest, e.Size)
		}
		entries[i] = b
	}

	report := func() {
		if opts.Progress != nil {
			completed := make([]int64, len(entries))
			for i, b := range entries {
				completed[i] = b.progress()
			}
			opts.Progress(completed)
		}
	}
	defer report()
	if len(missing) == 0 {
		return nil
	}

	d := &downloader{
		opts:    opts,
		base:    base,
		token:   opts.Token,
		streams: cmp.Or(max(0, opts.MaxStreams), defaultStreams),
	}
	d.client = d.downloadClient(pending)
	defer d.client.CloseIdleConnections()
	d.idle.L = &d.mu
	ctx, d.cancel = context.WithCancelCause(ctx)
	defer d.cancel(nil)

	start := time.Now()
	done := make(chan error, 1)
	go func() { done <- d.run(ctx, missing) }()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-tick.C:
			report()
		case err := <-done:
			d.log(ctx, len(missing), time.Since(start), err)
			return err
		}
	}
}

// downloader is the state of one Download.
type downloader struct {
	opts    DownloadOptions
	base    *url.URL
	client  *http.Client
	streams int
	workers sync.WaitGroup
	cancel  context.CancelCauseFunc

	tokenMu sync.Mutex
	token   string

	received atomic.Int64
	lastByte atomic.Int64 // when data last arrived, in Unix nanoseconds
	retries  atomic.Int64

	mu     sync.Mutex
	idle   sync.Cond // there may be work for an idle worker
	queue  []*blob   // blobs with parts no worker has taken
	active []*part   // parts being downloaded
	taken  int64     // bytes in all the parts taken so far
	rate   float64   // bytes per second of the last sizable request to finish
	speed  float64   // bytes per second of all of them lately
	moves  int       // times a worker took over from another
}

func (d *downloader) run(ctx context.Context, blobs []*blob) error {
	workCtx, stop := context.WithCancel(ctx)
	defer stop()
	for range d.streams {
		d.workers.Go(func() { d.work(workCtx) })
	}
	context.AfterFunc(workCtx, func() {
		d.mu.Lock()
		defer d.mu.Unlock()
		d.idle.Broadcast()
	})
	d.workers.Go(func() {
		const interval = 100 * time.Millisecond
		tick := time.NewTicker(interval)
		defer tick.Stop()
		var before int64
		for {
			select {
			case <-tick.C:
			case <-workCtx.Done():
				return
			}
			now := d.received.Load()
			d.mu.Lock()
			d.speed += (float64(now-before)/interval.Seconds() - d.speed) / 4
			before = now
			d.idle.Broadcast()
			d.mu.Unlock()
		}
	})

	var open errgroup.Group
	open.SetLimit(d.streams)
	for _, b := range blobs {
		open.Go(func() error { return d.download(ctx, b) })
	}
	err := open.Wait()
	stop()
	d.workers.Wait()
	return err
}

// fail stops the download and returns what first stopped it.
func (d *downloader) fail(ctx context.Context, b *blob, err error) error {
	d.cancel(fmt.Errorf("pulling %s: %w", b.Digest[7:19], err))
	return context.Cause(ctx)
}

// claims holds the blobs being downloaded in this process, by path.
var claims sync.Map

// claim waits until no other pull is downloading b, so that this one can use
// the result or take over from where the other stopped.
func (b *blob) claim(ctx context.Context) error {
	for ctx.Err() == nil {
		other, busy := claims.LoadOrStore(b.path, b)
		if !busy {
			b.owner.Store(nil)
			return nil
		}
		b.owner.Store(other.(*blob))
		select {
		case <-other.(*blob).released:
		case <-ctx.Done():
		}
	}
	return context.Cause(ctx)
}

func (b *blob) release() {
	claims.Delete(b.path)
	close(b.released)
}

// download gets b's parts to the workers and sees it through to its place.
func (d *downloader) download(ctx context.Context, b *blob) error {
	if err := b.claim(ctx); err != nil {
		return err
	}
	defer b.release()
	if b.exists() {
		b.received.Store(b.Size)
		return nil
	}
	if err := b.open(); err != nil {
		return d.fail(ctx, b, err)
	}

	b.grew.L = &d.mu
	stop := context.AfterFunc(ctx, func() {
		d.mu.Lock()
		defer d.mu.Unlock()
		b.grew.Broadcast()
	})
	defer stop()
	d.mu.Lock()
	if b.next < len(b.parts) {
		d.queue = append(d.queue, b)
		d.idle.Broadcast()
	}
	d.mu.Unlock()

	err := d.verify(ctx, b)
	if err == nil {
		err = b.publish()
	}
	if err != nil {
		bad := errors.Is(err, ErrDigestMismatch)
		err = d.fail(ctx, b, err)
		d.workers.Wait()
		b.abandon(bad || b.noRanges.Load())
	}
	return err
}

func (d *downloader) work(ctx context.Context) {
	var buf []byte
	for {
		partCtx, p := d.take(ctx)
		if p == nil {
			return
		}
		if buf == nil {
			buf = make([]byte, bufferSize)
		}
		if err := d.fetch(partCtx, p, buf); err != nil && partCtx.Err() == nil {
			d.fail(ctx, p.b, err)
		}
		d.finish(p)
	}
}

// take waits for something to download. It returns nil once there won't be.
// The context ends early if another worker takes over all that's left.
func (d *downloader) take(ctx context.Context) (context.Context, *part) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for ctx.Err() == nil {
		var p *part
		if n := len(d.active); n < fewStreams || d.speed >= float64(n*streamRate) {
			// Let each worker get at least two regular chunks ahead.
			p = d.takeOver(2 * int64(d.streams) * chunkSize)
			if p == nil {
				p = d.takeNext()
			}
			if p == nil {
				p = d.takeOver(0)
			}
		}
		if p != nil {
			ctx, p.cancel = context.WithCancel(ctx)
			p.began, p.passed = time.Now(), d.taken
			d.active = append(d.active, p)
			return ctx, p
		}
		d.idle.Wait()
	}
	return ctx, nil
}

// takeNext takes one part from each blob in turn so their hashes advance
// together. The caller holds d.mu.
func (d *downloader) takeNext() *part {
	if len(d.queue) == 0 {
		return nil
	}
	b := d.queue[0]
	p := b.parts[b.next]
	b.next++
	b.skipResumed()
	if b.next == len(b.parts) {
		d.queue = slices.Delete(d.queue, 0, 1)
	} else {
		copy(d.queue, d.queue[1:])
		d.queue[len(d.queue)-1] = b
	}
	d.taken += p.end - p.start
	return p
}

// takeOver gives the caller some of the request that's furthest from done, so
// that both finish at the same time, or all that's left if it's barely moving.
// It only considers requests that have seen workers take at least passed bytes
// of other parts. The caller holds d.mu.
func (d *downloader) takeOver(passed int64) *part {
	if d.rate == 0 {
		return nil
	}
	var slowest *part
	var keep int64
	longest := minLeft.Seconds()
	for _, p := range d.active {
		age := time.Since(p.began)
		left := p.end - p.claimed
		// Wait longer each time, or nothing gets going on a slow network.
		if left == 0 || age < minAge<<p.moves || d.taken-p.passed < passed || p.b.noRanges.Load() {
			continue
		}
		rate := float64(p.got.Load()) / age.Seconds()
		k := int64(float64(left) * rate / (rate + d.rate))
		if k < minPart || left-k < minPart {
			if 4*rate > d.rate {
				continue
			}
			k = 0
		}
		if eta := float64(left) / rate; eta > longest {
			slowest, keep, longest = p, k, eta
		}
	}
	if slowest == nil {
		return nil
	}

	b, at := slowest.b, slowest.claimed+keep
	p := &part{b: b, start: at, off: at, claimed: at, end: slowest.end, moves: slowest.moves + 1}
	b.parts = slices.Insert(b.parts, slices.Index(b.parts, slowest)+1, p)
	b.next++
	b.grew.Signal()
	slowest.end = at
	if keep == 0 {
		slowest.cancel()
	}
	d.moves++
	slog.Debug("taking over from a slow request", "digest", b.Digest, "offset", at, "left", p.end-at, "kept", keep, "seconds", longest)
	return p
}

func (d *downloader) finish(p *part) {
	d.mu.Lock()
	defer d.mu.Unlock()
	p.cancel()
	d.active = slices.DeleteFunc(d.active, func(q *part) bool { return q == p })
}

func (d *downloader) log(ctx context.Context, blobs int, elapsed time.Duration, err error) {
	n := d.received.Load()
	level := slog.LevelDebug
	if n >= 1<<20 || err != nil {
		level = slog.LevelInfo
	}
	slog.Log(ctx, level, "download finished", "repository", d.opts.Repository, "blobs", blobs, "bytes", n,
		"duration", elapsed.Round(time.Millisecond), "mb_per_sec", math.Round(float64(n)/elapsed.Seconds()/1e5)/10,
		"retries", d.retries.Load(), "takeovers", d.moves, "error", err)
}
