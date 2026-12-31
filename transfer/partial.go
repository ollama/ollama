package transfer

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ErrDigestMismatch reports a download whose content doesn't match its digest.
var ErrDigestMismatch = errors.New("digest mismatch, file must be downloaded again")

const (
	// maxBlobSize bounds untrusted manifest sizes so a crafted manifest cannot
	// overflow int64 offsets or exhaust memory/disk metadata.
	maxBlobSize int64 = 16 << 40 // 16 TiB

	// Bounds on resume record JSON read from disk.
	maxRecordSize   int64 = 16 << 20 // 16 MiB
	maxRecordRanges       = 1 << 20
)

// corruptBlobError wraps ErrDigestMismatch for the specific blob whose own
// verification or size check failed, so other blobs canceled by the shared
// context don't discard their healthy partial downloads.
type corruptBlobError struct{ err error }

func (e *corruptBlobError) Error() string { return e.err.Error() }
func (e *corruptBlobError) Unwrap() error { return e.err }

// blob is a blob being downloaded to an exclusively owned <path>-partial.<id>
// file. A record beside it lists the byte ranges written so far, for a later
// pull to resume from.
type blob struct {
	Blob
	path       string
	workPath   string // exclusively owned partial file for this download attempt
	workRecord string // JSON checkpoint beside workPath
	received   atomic.Int64
	noRanges   atomic.Bool // a partial cannot be resumed at this source
	replaced   bool        // workPath was externally replaced; abandon must not touch it

	sourceMu  sync.Mutex
	source    *url.URL      // where the registry last redirected to
	resolving chan struct{} // non-nil while one worker is resolving source

	released chan struct{}        // closed when this pull lets go of the blob
	owner    atomic.Pointer[blob] // the same blob in another pull that has it

	file *os.File

	// Guarded by downloader.mu.
	partSize int64      // chunk size for this blob
	resumed  [][2]int64 // sorted, non-overlapping ranges on disk past planned
	planned  int64      // byte offset covered by parts so far
	parts    []*part    // materialized parts covering [0, planned), in order
	grew     sync.Cond
}

// part is a range of a blob for one worker to download.
type part struct {
	b          *blob
	start, end int64 // end moves down to claimed if another worker takes over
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
	return err == nil && fi.Mode().IsRegular() && fi.Size() == b.Size
}

func randomSuffix() (string, error) {
	var raw [8]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(raw[:]), nil
}

// open acquires an exclusively owned, OS-locked partial file (resuming an
// unlocked interrupted partial if one is valid) and prepares lazy part planning.
// If candidates is non-nil (even empty), it supplies the pre-scanned partial
// paths for this blob so large populated caches are only scanned once per pull.
func (b *blob) open(candidates []string, hasOrphanRecord bool) error {
	suffix, err := randomSuffix()
	if err != nil {
		return err
	}
	b.workPath = b.path + "-partial." + suffix
	b.workRecord = b.workPath + ".json"

	written := b.claimExisting(candidates, hasOrphanRecord)
	if b.file == nil {
		// O_EXCL guarantees a brand-new regular file (never follows symlinks
		// and never shares an inode with another process).
		f, err := os.OpenFile(b.workPath, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o644)
		if err != nil {
			return err
		}
		if !tryLockFile(f) {
			f.Close()
			os.Remove(b.workPath)
			return fmt.Errorf("couldn't lock partial file %s", filepath.Base(b.workPath))
		}
		setSparse(f)
		b.file = f
	}

	// Double the range only if this file alone can still give the
	// default pool eight waves of work. Keep smaller shards fine-grained.
	b.partSize = chunkSize
	if b.Size >= largeDownload {
		b.partSize *= 2
	}
	b.resumed = written
	var have int64
	for _, w := range written {
		have += w[1] - w[0]
	}
	b.received.Store(have)
	b.planResumed()
	return nil
}

type partialIndex struct {
	files   map[string][]string // blob base name -> partial file paths (legacy first)
	records map[string]bool     // blob base name -> legacy -partial.json exists
}

// scanPartials scans dir once without filepath.Glob (so directory names with
// glob metacharacters such as "[" or "]" work reliably) and indexes any
// interrupted partial files by their blob filename prefix.
func scanPartials(dir string) partialIndex {
	idx := partialIndex{
		files:   make(map[string][]string),
		records: make(map[string]bool),
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return idx
	}
	for _, e := range entries {
		name := e.Name()
		prefix, rest, ok := strings.Cut(name, "-partial")
		if !ok || prefix == "" {
			continue
		}
		switch {
		case rest == "":
			// Prefer the legacy <blob>-partial name first.
			idx.files[prefix] = append([]string{filepath.Join(dir, name)}, idx.files[prefix]...)
		case rest == ".json":
			idx.records[prefix] = true
		case strings.HasPrefix(rest, ".") && !strings.HasSuffix(name, ".json") && !strings.HasSuffix(name, ".tmp"):
			idx.files[prefix] = append(idx.files[prefix], filepath.Join(dir, name))
		}
	}
	return idx
}

// scanPartialsForBlob scans filepath.Dir(blobPath) for partials belonging to a
// single blob, avoiding filepath.Glob metacharacter pitfalls.
func scanPartialsForBlob(blobPath string) ([]string, bool) {
	dir := filepath.Dir(blobPath)
	base := filepath.Base(blobPath)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return []string{}, false
	}
	prefix := base + "-partial"
	candidates := []string{}
	hasRecord := false
	for _, e := range entries {
		name := e.Name()
		rest, ok := strings.CutPrefix(name, prefix)
		if !ok {
			continue
		}
		switch {
		case rest == "":
			candidates = append([]string{filepath.Join(dir, name)}, candidates...)
		case rest == ".json":
			hasRecord = true
		case strings.HasPrefix(rest, ".") && !strings.HasSuffix(name, ".json") && !strings.HasSuffix(name, ".tmp"):
			candidates = append(candidates, filepath.Join(dir, name))
		}
	}
	return candidates, hasRecord
}

// claimExisting looks for an unlocked interrupted partial file for b (either
// legacy <path>-partial or a prior <path>-partial.<id>), claims exclusive
// ownership by locking and renaming it to b.workPath, and returns its valid
// written ranges. Stale, invalid, or oversized unlocked partials are cleaned up.
func (b *blob) claimExisting(candidates []string, hasOrphanRecord bool) [][2]int64 {
	if candidates == nil {
		candidates, hasOrphanRecord = scanPartialsForBlob(b.path)
	}
	if len(candidates) == 0 {
		if hasOrphanRecord {
			os.Remove(b.record())
			os.Remove(b.record() + ".tmp")
		}
		return nil
	}

	for _, cand := range candidates {
		if cand == b.workPath {
			continue
		}
		fi, err := os.Lstat(cand)
		if err != nil || !fi.Mode().IsRegular() {
			if err != nil {
				forgetAbandoned(b.path, cand)
			}
			continue
		}
		recPath := cand + ".json"

		if canRenameOpen {
			f, err := openNoFollow(cand, os.O_RDWR)
			if err != nil {
				continue
			}
			if !tryLockFile(f) {
				// Another live process owns this partial; leave it alone.
				f.Close()
				continue
			}
			ours, statErr := f.Stat()
			lstat, lstatErr := os.Lstat(cand)
			if statErr != nil || lstatErr != nil || !os.SameFile(ours, lstat) || !ours.Mode().IsRegular() {
				f.Close()
				continue
			}
			written := loadRecord(recPath, b.Size, ours.Size())
			if written == nil {
				os.Remove(cand)
				os.Remove(recPath)
				os.Remove(recPath + ".tmp")
				f.Close()
				forgetAbandoned(b.path, cand)
				continue
			}
			if err := os.Rename(cand, b.workPath); err != nil {
				f.Close()
				continue
			}
			os.Remove(recPath)
			os.Remove(recPath + ".tmp")
			forgetAbandoned(b.path, cand)
			setSparse(f)
			b.file = f
			b.save(written)
			return written
		}

		// Windows cannot rename an open file, so renaming cand to our unique
		// b.workPath atomically claims it only if no live process holds it open.
		written := loadRecord(recPath, b.Size, fi.Size())
		if err := os.Rename(cand, b.workPath); err != nil {
			continue
		}
		forgetAbandoned(b.path, cand)
		if written == nil {
			os.Remove(b.workPath)
			os.Remove(recPath)
			os.Remove(recPath + ".tmp")
			continue
		}
		f, err := openNoFollow(b.workPath, os.O_RDWR)
		if err != nil {
			os.Remove(b.workPath)
			os.Remove(recPath)
			os.Remove(recPath + ".tmp")
			continue
		}
		if !tryLockFile(f) {
			f.Close()
			continue
		}
		ours, statErr := f.Stat()
		if statErr != nil || !ours.Mode().IsRegular() || ours.Size() > b.Size {
			f.Close()
			os.Remove(b.workPath)
			os.Remove(recPath)
			os.Remove(recPath + ".tmp")
			continue
		}
		// Re-validate ranges against the file size observed after claim.
		valid := true
		for _, w := range written {
			if w[1] > ours.Size() {
				valid = false
				break
			}
		}
		if !valid {
			f.Close()
			os.Remove(b.workPath)
			os.Remove(recPath)
			os.Remove(recPath + ".tmp")
			continue
		}
		os.Remove(recPath)
		os.Remove(recPath + ".tmp")
		setSparse(f)
		b.file = f
		b.save(written)
		return written
	}

	return nil
}

// planResumed materializes any contiguous resumed ranges starting at b.planned.
// Caller holds downloader.mu (or calls from open before publishing b).
func (b *blob) planResumed() {
	for len(b.resumed) > 0 && b.resumed[0][0] == b.planned {
		w := b.resumed[0]
		b.resumed = b.resumed[1:]
		b.parts = append(b.parts, &part{b: b, start: w[0], off: w[1], claimed: w[1], end: w[1], resumed: true})
		b.planned = w[1]
	}
}

// planNext lazily materializes the next missing range of b for a worker.
// The caller holds downloader.mu.
func (b *blob) planNext() *part {
	b.planResumed()
	if b.planned >= b.Size {
		return nil
	}
	limit := b.Size
	if len(b.resumed) > 0 {
		limit = b.resumed[0][0]
	}
	end := b.planned + min(b.partSize, limit-b.planned)
	p := &part{b: b, start: b.planned, off: b.planned, claimed: b.planned, end: end}
	b.parts = append(b.parts, p)
	b.planned = end
	b.planResumed()
	b.grew.Signal()
	return p
}

// loadRecord reads and validates a resume record against blobSize and fileSize.
// It returns nil if the record is missing, corrupt, oversized, empty, or does
// not fit the partial file.
func loadRecord(recordPath string, blobSize, fileSize int64) [][2]int64 {
	if fileSize > blobSize {
		return nil
	}
	f, err := openNoFollow(recordPath, os.O_RDONLY)
	if err != nil {
		return nil
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() || fi.Size() > maxRecordSize {
		return nil
	}
	data, err := io.ReadAll(io.LimitReader(f, maxRecordSize+1))
	if err != nil || int64(len(data)) > maxRecordSize {
		return nil
	}
	var r record
	if json.Unmarshal(data, &r) != nil || r.Size != blobSize || len(r.Written) == 0 || len(r.Written) > maxRecordRanges {
		return nil
	}
	var off int64
	for _, w := range r.Written {
		if w[0] < off || w[1] <= w[0] || w[1] > fileSize {
			return nil
		}
		off = w[1]
	}
	return r.Written
}

// written returns all byte ranges on disk, merging materialized parts with
// unvisited resumed ranges. The caller holds downloader.mu.
func (b *blob) written() [][2]int64 {
	var w [][2]int64
	add := func(start, end int64) {
		if end <= start {
			return
		}
		if len(w) > 0 && w[len(w)-1][1] == start {
			w[len(w)-1][1] = end
		} else {
			w = append(w, [2]int64{start, end})
		}
	}
	for _, p := range b.parts {
		add(p.start, p.off)
	}
	for _, r := range b.resumed {
		add(r[0], r[1])
	}
	return w
}

// save replaces the active checkpoint record. Losing one only costs a later
// pull the bytes since the last checkpoint.
func (b *blob) save(written [][2]int64) {
	recPath := b.workRecord
	if recPath == "" {
		recPath = b.record()
	}
	data, err := json.Marshal(record{Size: b.Size, Written: written})
	tmp := recPath + ".tmp"
	if err == nil {
		os.Remove(tmp)
		var f *os.File
		f, err = os.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err == nil {
			_, err = f.Write(data)
			if cerr := f.Close(); err == nil {
				err = cerr
			}
		}
	}
	if err == nil {
		err = os.Rename(tmp, recPath)
	}
	if err != nil {
		os.Remove(tmp)
		slog.Warn("couldn't save download progress", "path", recPath, "error", err)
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
	// Lazy planning appends parts and takeovers can insert a part while we
	// read. Re-check len(b.parts) and b.planned under the lock.
	for i := 0; ; i++ {
		for i == len(b.parts) {
			if b.planned >= b.Size {
				goto done
			}
			if ctx.Err() != nil {
				d.mu.Unlock()
				return context.Cause(ctx)
			}
			if time.Since(saved) >= checkpoint {
				written := b.written()
				d.mu.Unlock()
				b.save(written)
				saved = time.Now()
				d.mu.Lock()
				continue
			}
			b.grew.Wait()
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
done:
	d.mu.Unlock()
	if got := fmt.Sprintf("sha256:%x", h.Sum(nil)); got != b.Digest {
		return &corruptBlobError{fmt.Errorf("%w: want %s, got %s", ErrDigestMismatch, b.Digest, got)}
	}
	return nil
}

var (
	abandonedMu       sync.Mutex
	abandonedPartials = make(map[string][]string) // b.path -> saved workPath candidates
)

func recordAbandoned(blobPath, workPath string) {
	if workPath == "" {
		return
	}
	abandonedMu.Lock()
	defer abandonedMu.Unlock()
	if !slices.Contains(abandonedPartials[blobPath], workPath) {
		abandonedPartials[blobPath] = append(abandonedPartials[blobPath], workPath)
	}
}

func abandonedFor(blobPath string) []string {
	abandonedMu.Lock()
	defer abandonedMu.Unlock()
	paths := abandonedPartials[blobPath]
	if len(paths) == 0 {
		return nil
	}
	out := make([]string, len(paths))
	copy(out, paths)
	return out
}

func forgetAbandoned(blobPath, workPath string) {
	abandonedMu.Lock()
	defer abandonedMu.Unlock()
	paths := abandonedPartials[blobPath]
	if len(paths) == 0 {
		return
	}
	paths = slices.DeleteFunc(paths, func(p string) bool { return p == workPath })
	if len(paths) == 0 {
		delete(abandonedPartials, blobPath)
	} else {
		abandonedPartials[blobPath] = paths
	}
}

func clearAbandoned(blobPath string) {
	abandonedMu.Lock()
	delete(abandonedPartials, blobPath)
	abandonedMu.Unlock()
}

func mergeCandidates(lists ...[]string) []string {
	out := []string{}
	for _, list := range lists {
		for _, p := range list {
			if p != "" && !slices.Contains(out, p) {
				out = append(out, p)
			}
		}
	}
	return out
}

// publish moves the verified, exclusively owned file into place. Later pulls
// only check its size, so its data has to be synced to disk first.
func (b *blob) publish() error {
	if err := b.file.Sync(); err != nil {
		return err
	}
	ours, err := b.file.Stat()
	if err != nil {
		return err
	}
	if ours.Size() != b.Size {
		return &corruptBlobError{fmt.Errorf("%w: expected %d bytes, got %d", ErrDigestMismatch, b.Size, ours.Size())}
	}
	if canRenameOpen {
		// Rename while still holding the exclusive OS lock on b.file so there
		// is no unlocked window between verification and publication.
		if fi, err := os.Lstat(b.workPath); err != nil || !os.SameFile(ours, fi) {
			b.replaced = true
			b.file.Close()
			os.Remove(b.workRecord)
			if b.exists() {
				clearAbandoned(b.path)
				return nil
			}
			return fmt.Errorf("%s was replaced during the download", filepath.Base(b.workPath))
		}
		renameErr := os.Rename(b.workPath, b.path)
		closeErr := b.file.Close()
		if renameErr != nil {
			if b.exists() {
				os.Remove(b.workPath)
				os.Remove(b.workRecord)
				clearAbandoned(b.path)
				return nil
			}
			return renameErr
		}
		os.Remove(b.workRecord)
		clearAbandoned(b.path)
		return closeErr
	}

	if err := b.file.Close(); err != nil {
		return err
	}
	if fi, err := os.Lstat(b.workPath); err != nil || !os.SameFile(ours, fi) {
		b.replaced = true
		os.Remove(b.workRecord)
		if b.exists() {
			clearAbandoned(b.path)
			return nil
		}
		return fmt.Errorf("%s was replaced during the download", filepath.Base(b.workPath))
	}
	if err := os.Rename(b.workPath, b.path); err != nil {
		if b.exists() {
			os.Remove(b.workPath)
			os.Remove(b.workRecord)
			clearAbandoned(b.path)
			return nil
		}
		return err
	}
	os.Remove(b.workRecord)
	clearAbandoned(b.path)
	return nil
}

// abandon keeps what's there for the next pull, unless it's known to be bad
// or the working file was externally replaced.
func (b *blob) abandon(bad bool) {
	if b.replaced {
		if b.file != nil {
			b.file.Close()
		}
		return
	}
	written := b.written()
	if len(written) > 0 && !bad {
		b.save(written)
		if b.file != nil {
			b.file.Close()
		}
		recordAbandoned(b.path, b.workPath)
		return
	}
	if canRenameOpen {
		b.removeWork()
		if b.file != nil {
			b.file.Close()
		}
	} else {
		if b.file != nil {
			b.file.Close()
		}
		b.removeWork()
	}
	b.received.Store(0)
}

func (b *blob) removeWork() {
	if b.workPath != "" {
		os.Remove(b.workPath)
	}
	if b.workRecord != "" {
		os.Remove(b.workRecord)
		os.Remove(b.workRecord + ".tmp")
	}
}
