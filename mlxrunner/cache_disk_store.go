package mlxrunner

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/manifest"
)

// cacheDiskStore coordinates reservations and eviction across runners. A shared
// namespace lease protects staging files. Readers lock individual checkpoints so
// cleanup can reclaim idle files even while their model remains loaded.
// OS locks are released on process death, including on Windows.
type cacheDiskStore struct {
	root    string
	dir     string
	lease   *os.File
	limit   int64 // resolved byte limit
	reserve int64
	ttl     time.Duration
}

func validCacheNamespace(name string) bool {
	// Names are two SHA-256 digests: runtime identity and model/layout identity.
	const digestLength = 2 * sha256.Size
	if len(name) != 2*digestLength+1 || name[digestLength] != '-' {
		return false
	}
	_, err := hex.DecodeString(name[:digestLength] + name[digestLength+1:])
	return err == nil
}

func validCachePendingName(name string) bool {
	stem, ok := strings.CutPrefix(name, ".pending-")
	return ok && stem != "" && !strings.ContainsAny(stem, "./\\")
}

func openCacheDiskStore(ctx context.Context, root, namespace string, limit int64, ttl time.Duration) (*cacheDiskStore, error) {
	if !validCacheNamespace(namespace) {
		return nil, fmt.Errorf("invalid cache namespace")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir := filepath.Join(root, namespace)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	total, _, err := cacheDiskSpace(root)
	if err != nil {
		return nil, err
	}
	if limit == 0 {
		limit = diskPercentage(total, cacheDiskPercent)
	}
	s := &cacheDiskStore{root: root, dir: dir, limit: limit, ttl: ttl, reserve: diskPercentage(total, cacheMinFreePercent)}
	// Serialize cleanup and the exclusive-to-shared transition with other
	// openers and namespace GC. Windows cannot downgrade the lease atomically.
	guard, err := s.lock(ctx)
	if err != nil {
		return nil, err
	}
	defer guard.Close()
	lease, err := os.OpenFile(filepath.Join(dir, ".active"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	// Exclusive ownership lets startup cleanup include our own old checkpoints
	// and abandoned staging files. A live peer protects its staging files.
	locked, err := lockCacheFile(lease, true)
	if err != nil {
		lease.Close()
		return nil, err
	}
	// Prune before indexing checkpoints. Active restores protect their files.
	// A full disk must not prevent restoring surviving files.
	if _, err := s.trim(ctx, 0, locked); err != nil {
		lease.Close()
		return nil, err
	}
	// Reopen rather than converting locks: LockFileEx cannot atomically downgrade.
	lease.Close()
	lease, err = os.OpenFile(filepath.Join(dir, ".active"), os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if locked, err := lockCacheFile(lease, false); err != nil || !locked {
		lease.Close()
		return nil, fmt.Errorf("cache namespace busy: %v", err)
	}
	s.lease = lease
	return s, nil
}

func (s *cacheDiskStore) close() {
	if s.lease != nil {
		s.lease.Close()
		s.lease = nil
	}
}

func (s *cacheDiskStore) recordSource(ctx context.Context, source cacheSource) error {
	data, _ := json.Marshal(source)
	guard, err := s.lock(ctx)
	if err != nil {
		return err
	}
	defer guard.Close()
	f, err := os.CreateTemp(s.dir, ".pending-model-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), filepath.Join(s.dir, ".model"))
}

// Missing or unreadable metadata keeps the ordinary TTL policy. In particular,
// an unavailable model disk is not evidence that a model was deleted.
func removedCacheModel(ctx context.Context, dir string) bool {
	path := filepath.Join(dir, ".model")
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxCheckpointMetadata {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var source cacheSource
	data, err := io.ReadAll(io.LimitReader(f, maxCheckpointMetadata+1))
	if err != nil || len(data) > maxCheckpointMetadata || json.Unmarshal(data, &source) != nil || !filepath.IsAbs(source.Blobs) || len(source.Digests) == 0 {
		return false
	}
	for _, digest := range source.Digests {
		if ctx.Err() != nil || manifest.ValidateDigest(digest) != nil {
			return false
		}
	}
	if info, err := os.Stat(source.Blobs); err != nil || !info.IsDir() {
		return false
	}
	for _, digest := range source.Digests {
		if ctx.Err() != nil {
			return false
		}
		_, err := os.Stat(filepath.Join(source.Blobs, strings.ReplaceAll(digest, ":", "-")))
		if os.IsNotExist(err) {
			return true
		}
		if err != nil {
			return false
		}
	}
	return false
}

func (s *cacheDiskStore) lock(ctx context.Context) (*os.File, error) {
	f, err := os.OpenFile(filepath.Join(s.root, ".allocation"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	ticker := time.NewTicker(checkpointLockInterval)
	defer ticker.Stop()
	for {
		if err := ctx.Err(); err != nil {
			f.Close()
			return nil, err
		}
		ok, err := lockCacheFile(f, true)
		if err != nil {
			f.Close()
			return nil, err
		}
		if ok {
			if err := ctx.Err(); err != nil {
				f.Close()
				return nil, err
			}
			return f, nil
		}
		select {
		case <-ctx.Done():
			f.Close()
			return nil, ctx.Err()
		case <-ticker.C:
		}
	}
}

// reserveWrite admits the whole checkpoint before any large transfer. Separate
// reservation files account for pending bytes even while their tensor files are
// still small. Holding the global lock makes admission atomic across runners.
func (s *cacheDiskStore) reserveWrite(ctx context.Context, path string, bytes int64) (*cacheReservation, error) {
	if filepath.Dir(path) != s.dir || !validCachePendingName(filepath.Base(path)) {
		return nil, fmt.Errorf("invalid cache staging path")
	}
	guard, err := s.lock(ctx)
	if err != nil {
		return nil, err
	}
	defer guard.Close()
	if bytes <= 0 || s.limit > 0 && bytes > s.limit {
		return nil, fmt.Errorf("KV checkpoint exceeds disk budget")
	}
	if fits, err := s.trim(ctx, bytes, false); err != nil {
		return nil, err
	} else if !fits {
		return nil, fmt.Errorf("insufficient KV disk budget or free-space reserve")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(path+".reservation", os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	r := &cacheReservation{f}
	// Byte zero carries the ownership lock. Windows enforces byte-range locks
	// on reads too, so the byte count is stored outside that locked range.
	var data [9]byte
	binary.LittleEndian.PutUint64(data[1:], uint64(bytes))
	if _, err := f.Write(data[:]); err != nil {
		r.Close()
		return nil, err
	}
	if ok, err := lockCacheFile(f, true); err != nil || !ok {
		r.Close()
		return nil, fmt.Errorf("lock KV reservation: %v", err)
	}
	if err := ctx.Err(); err != nil {
		r.Close()
		return nil, err
	}
	return r, nil
}

// trim enforces the shared disk capacity and free-space reserve. The caller
// holds the allocation lock; current additionally requires exclusive ownership
// of this namespace, before any of its checkpoints have been opened.
func (s *cacheDiskStore) trim(ctx context.Context, bytes int64, current bool) (bool, error) {
	type victim struct {
		path string
		size int64
		used time.Time
	}
	var victims []victim
	var leases []*os.File
	defer func() {
		for _, f := range leases {
			f.Close()
		}
	}()
	dirs, err := os.ReadDir(s.root)
	if err != nil {
		return false, err
	}
	var used, reserved int64
	for _, dir := range dirs {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if !dir.IsDir() || !validCacheNamespace(dir.Name()) {
			continue
		}
		base := filepath.Join(s.root, dir.Name())
		removable := current && base == s.dir
		if base != s.dir {
			lease, err := os.OpenFile(filepath.Join(base, ".active"), os.O_CREATE|os.O_RDWR, 0o600)
			if err == nil {
				if ok, _ := lockCacheFile(lease, true); ok {
					removable = true
					leases = append(leases, lease)
				} else {
					lease.Close()
				}
			}
		}
		// Cleanup is best effort: entries missed by this scan or shutdown are
		// reconsidered on the next cleanup pass or server start.
		// Only global cleanup checks model lifetime. Write admission must not
		// scan every inactive model's source files, especially on slow disks.
		removed := s.dir == "" && removable && removedCacheModel(ctx, base)
		entries, err := os.ReadDir(base)
		if err != nil {
			return false, err
		}
		for _, entry := range entries {
			if err := ctx.Err(); err != nil {
				return false, err
			}
			if entry.IsDir() || entry.Type()&os.ModeSymlink != 0 {
				continue
			}
			name := filepath.Join(base, entry.Name())
			if pending, ok := strings.CutSuffix(entry.Name(), ".reservation"); ok {
				if !validCachePendingName(pending) {
					continue
				}
				n, err := reclaimCacheReservation(name)
				if err != nil {
					return false, err
				}
				if n < 0 || n > math.MaxInt64-reserved {
					return false, fmt.Errorf("invalid KV reservation size")
				}
				reserved += n
			} else if strings.HasSuffix(name, ".kv") {
				info, err := entry.Info()
				if os.IsNotExist(err) {
					continue // the owning runner evicted this file
				}
				if err != nil {
					return false, err
				}
				if info.Size() < 0 || info.Size() > math.MaxInt64-used {
					return false, fmt.Errorf("invalid KV storage size")
				}
				if removed && removeCacheCheckpoint(name, time.Time{}) {
					continue
				}
				used += info.Size()
				victims = append(victims, victim{name, info.Size(), info.ModTime()})
			} else if removable && validCachePendingName(entry.Name()) {
				_ = os.Remove(name)
			}
		}
	}
	total, free, err := cacheDiskSpace(s.root)
	if err != nil {
		return false, err
	}
	if bytes > math.MaxInt64-reserved {
		return false, fmt.Errorf("KV reservations exceed disk budget")
	}
	limit := s.limit
	required := reserved + bytes
	if bytes > 0 {
		// Do not discard useful history for a write that cannot fit even after
		// reclaiming the cached bytes. Check actual free space after each eviction.
		available := free + min(used, total-free)
		if required > limit || available < s.reserve || required > available-s.reserve {
			return false, nil
		}
	}
	fits := func() bool {
		return used <= limit-required && free >= s.reserve && required <= free-s.reserve
	}
	slices.SortFunc(victims, func(a, b victim) int {
		return a.used.Compare(b.used)
	})
	expires := time.Now().Add(-s.ttl)
	for _, v := range victims {
		if v.used.After(expires) && fits() {
			break
		}
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if removeCacheCheckpoint(v.path, v.used) {
			used -= v.size
			// Sparse files and unrelated disk users make logical bytes removed
			// an unreliable estimate of physical space reclaimed.
			_, free, err = cacheDiskSpace(s.root)
			if err != nil {
				return false, err
			}
		}
	}
	// Re-read free space: sparse allocation and unrelated disk users mean logical
	// bytes removed are not a reliable estimate of physical bytes reclaimed.
	_, free, err = cacheDiskSpace(s.root)
	if err != nil {
		return false, err
	}
	return fits(), nil
}

type cacheReservation struct{ *os.File }

func (r *cacheReservation) Close() error {
	if r == nil {
		return nil
	}
	// Close before removal for Windows. Allocation scans may reclaim it once
	// unlocked; either remover succeeding is sufficient.
	_ = r.File.Close()
	if err := os.Remove(r.Name()); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// reclaimCacheReservation returns the bytes still owned by a live writer,
// or removes an abandoned write. Called under the allocation lock; per-write
// ownership also works when a surviving runner shares the crashed peer's namespace.
func reclaimCacheReservation(path string) (int64, error) {
	f, err := os.OpenFile(path, os.O_RDWR, 0o600)
	if os.IsNotExist(err) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	defer f.Close()
	locked, err := lockCacheFile(f, true)
	if err != nil {
		return 0, err
	}
	if locked {
		if err := os.Remove(strings.TrimSuffix(path, ".reservation")); err != nil && !os.IsNotExist(err) {
			return 0, err
		}
		return 0, (&cacheReservation{f}).Close()
	}
	var data [8]byte
	if _, err := f.ReadAt(data[:], 1); err != nil {
		return 0, fmt.Errorf("read KV reservation: %w", err)
	}
	return int64(binary.LittleEndian.Uint64(data[:])), nil
}

// PruneCache reclaims abandoned writes, expired checkpoints and excess disk cache.
// Build identity controls reuse, not lifetime: caches from all builds share
// the budget, TTL and eviction order. Active restores keep their file locks.
func PruneCache(ctx context.Context) error {
	// Disabling disk caching must not strand checkpoints from previous runs.
	p, _, err := loadCachePolicy()
	if err != nil {
		return err
	}
	total, _, err := cacheDiskSpace(p.dir)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	s := &cacheDiskStore{root: p.dir, limit: p.diskBudget(total), ttl: p.diskTTL, reserve: diskPercentage(total, cacheMinFreePercent)}
	ctx, cancel := context.WithTimeout(ctx, checkpointOpenTimeout)
	defer cancel()
	guard, err := s.lock(ctx)
	if err != nil {
		return err
	}
	defer guard.Close()
	_, err = s.trim(ctx, 0, false)
	return err
}

// lockCheckpoint protects the complete restore, including yields between layers.
// A busy or missing file is an ordinary cache miss.
func lockCheckpoint(path string, exclusive bool) (*os.File, error) {
	f, err := openCheckpointLock(path)
	if err != nil {
		return nil, err
	}
	locked, err := lockCacheFile(f, exclusive)
	if err != nil || !locked {
		f.Close()
		return nil, err
	}
	return f, nil
}

func removeCacheCheckpoint(path string, modified time.Time) bool {
	f, err := lockCheckpoint(path, true)
	if os.IsNotExist(err) {
		return true
	}
	if err != nil || f == nil {
		return false
	}
	defer f.Close()
	// A reader may have refreshed the timestamp after the directory scan.
	info, err := f.Stat()
	if err != nil || !modified.IsZero() && info.ModTime().After(modified) {
		return false
	}
	return os.Remove(path) == nil
}

// RunCacheCleanup serializes periodic and scheduler-triggered cleanup away from
// request handling. A buffered event channel coalesces overlapping requests.
func RunCacheCleanup(ctx context.Context, events <-chan struct{}) {
	if envconfig.NoPrune() {
		return
	}
	ticker := time.NewTicker(checkpointReapInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		case _, ok := <-events:
			if !ok {
				events = nil
				continue
			}
		}
		if err := PruneCache(ctx); err != nil && ctx.Err() == nil {
			slog.Warn("KV cache cleanup deferred", "error", err)
		}
	}
}
