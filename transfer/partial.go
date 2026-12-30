package transfer

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/url"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

// ErrDigestMismatch reports a download whose content doesn't match its digest.
var ErrDigestMismatch = errors.New("digest mismatch, file must be downloaded again")

// blob is a blob being downloaded to <path>-partial. A record beside it lists
// the byte ranges written so far, for a later pull to resume from.
type blob struct {
	Blob
	path     string
	received atomic.Int64            // bytes on disk
	source   atomic.Pointer[url.URL] // where the registry last redirected to
	noRanges atomic.Bool             // a partial cannot be resumed at this source

	released chan struct{}        // closed when this pull lets go of the blob
	owner    atomic.Pointer[blob] // the same blob in another pull that has it

	file *os.File

	// Guarded by downloader.mu.
	parts []*part // covers the blob, in order
	next  int     // the first part no worker has taken
	grew  sync.Cond
}

// part is a range of a blob for one worker to download.
type part struct {
	b          *blob
	start, end int64 // end moves down when another worker takes over the rest
	off        int64 // written up to here
	claimed    int64 // being written up to here
	resumed    bool  // on disk before this pull

	// For the request that's downloading it.
	cancel context.CancelFunc
	began  time.Time
	got    atomic.Int64
	passed int64 // downloader.taken when a worker took it
	moves  int   // times a worker took it over from another
}

type record struct {
	Size    int64      `json:"size"`
	Written [][2]int64 `json:"written"`
}

func (b *blob) partial() string { return b.path + "-partial" }
func (b *blob) record() string  { return b.path + "-partial.json" }

// progress returns how much of b is on disk, whichever pull put it there.
func (b *blob) progress() int64 {
	if o := b.owner.Load(); o != nil {
		return o.received.Load()
	}
	return b.received.Load()
}

func (b *blob) exists() bool {
	fi, err := os.Stat(b.path)
	return err == nil && fi.Size() == b.Size
}

// open opens the partial file and plans the parts that are missing from it.
func (b *blob) open() error {
	written := b.load()
	if written == nil {
		b.remove()
	}
	f, err := os.OpenFile(b.partial(), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	setSparse(f)
	b.file = f

	// Double the range only if this file alone can still give the
	// default pool eight waves of work. Keep smaller shards fine-grained.
	size := chunkSize
	if b.Size >= largeDownload {
		size *= 2
	}
	var off, have int64
	for _, w := range append(written, [2]int64{b.Size, b.Size}) {
		for ; off < w[0]; off += size {
			b.parts = append(b.parts, &part{b: b, start: off, off: off, claimed: off, end: min(off+size, w[0])})
		}
		if off = w[1]; w[0] < w[1] {
			b.parts = append(b.parts, &part{b: b, start: w[0], off: w[1], claimed: w[1], end: w[1], resumed: true})
			have += w[1] - w[0]
		}
	}
	b.received.Store(have)
	b.skipResumed()
	return nil
}

func (b *blob) skipResumed() {
	for b.next < len(b.parts) && b.parts[b.next].resumed {
		b.next++
	}
}

// load returns the ranges an earlier pull wrote, or nil if its record is
// missing or doesn't fit the partial file.
func (b *blob) load() [][2]int64 {
	data, err := os.ReadFile(b.record())
	if err != nil {
		return nil
	}
	fi, err := os.Stat(b.partial())
	if err != nil {
		return nil
	}
	var r record
	if json.Unmarshal(data, &r) != nil || r.Size != b.Size {
		return nil
	}
	var off int64
	for _, w := range r.Written {
		if w[0] < off || w[1] <= w[0] || w[1] > min(b.Size, fi.Size()) {
			return nil
		}
		off = w[1]
	}
	return r.Written
}

// written returns the ranges on disk. The caller holds downloader.mu.
func (b *blob) written() [][2]int64 {
	var w [][2]int64
	for _, p := range b.parts {
		switch {
		case p.off == p.start:
		case len(w) > 0 && w[len(w)-1][1] == p.start:
			w[len(w)-1][1] = p.off
		default:
			w = append(w, [2]int64{p.start, p.off})
		}
	}
	return w
}

// save replaces the record. Losing one only costs a later pull the bytes.
func (b *blob) save(written [][2]int64) {
	data, err := json.Marshal(record{Size: b.Size, Written: written})
	tmp := b.record() + ".tmp"
	if err == nil {
		err = os.WriteFile(tmp, data, 0o644)
	}
	if err == nil {
		err = os.Rename(tmp, b.record())
	}
	if err != nil {
		slog.Warn("couldn't save download progress", "path", b.record(), "error", err)
	}
}

// verify hashes b from disk as its parts are written, so that what's checked
// is what's kept.
func (d *downloader) verify(ctx context.Context, b *blob) error {
	h := sha256.New()
	buf := make([]byte, min(b.Size, bufferSize))
	saved := time.Now()
	var submitted int64

	d.mu.Lock()
	// A takeover can insert a part while we read. Check the length anew
	// under the lock instead of ranging over a snapshot of the slice.
	for i := 0; ; i++ {
		if i == len(b.parts) {
			break
		}
		p := b.parts[i]
		for off := p.start; off < p.end; {
			if ctx.Err() != nil {
				d.mu.Unlock()
				return context.Cause(ctx)
			}
			// Save later ranges even if the first one is still missing.
			if time.Since(saved) >= checkpoint {
				written := b.written()
				d.mu.Unlock()
				b.save(written)
				saved = time.Now()
				d.mu.Lock()
				continue
			}
			if off == p.off {
				b.grew.Wait()
				continue
			}
			n := min(p.off-off, int64(len(buf)))
			d.mu.Unlock()
			if _, err := b.file.ReadAt(buf[:n], off); err != nil {
				return err
			}
			h.Write(buf[:n])
			off += n
			// Start writing each chunk once its bytes have been hashed.
			if off-submitted >= chunkSize {
				if err := startWriteback(b.file, submitted, off-submitted); err != nil {
					return err
				}
				submitted = off
			}
			d.mu.Lock()
		}
	}
	d.mu.Unlock()
	if got := fmt.Sprintf("sha256:%x", h.Sum(nil)); got != b.Digest {
		return fmt.Errorf("%w: want %s, got %s", ErrDigestMismatch, b.Digest, got)
	}
	return nil
}

// publish moves the verified file into place. Later pulls only check its size,
// so its data has to be on disk first, in case the machine loses power.
func (b *blob) publish() error {
	if err := b.file.Sync(); err != nil {
		return err
	}
	ours, err := b.file.Stat()
	if err != nil {
		return err
	}
	if ours.Size() != b.Size {
		return fmt.Errorf("%w: expected %d bytes, got %d", ErrDigestMismatch, b.Size, ours.Size())
	}
	if err := b.file.Close(); err != nil {
		return err
	}
	// Another process may be pulling the same blob. Only the file that was
	// verified may go into place.
	if fi, err := os.Stat(b.partial()); err != nil || !os.SameFile(ours, fi) {
		if b.exists() {
			return nil
		}
		return fmt.Errorf("%s was replaced during the download", filepath.Base(b.partial()))
	}
	if err := os.Rename(b.partial(), b.path); err != nil {
		return err
	}
	os.Remove(b.record())
	return nil
}

// abandon keeps what's there for the next pull, unless it's known to be bad.
func (b *blob) abandon(bad bool) {
	written := b.written()
	if len(written) > 0 && !bad {
		b.save(written)
	}
	b.file.Close()
	if len(written) == 0 || bad {
		b.remove()
		b.received.Store(0)
	}
}

func (b *blob) remove() {
	os.Remove(b.partial())
	os.Remove(b.record())
}
