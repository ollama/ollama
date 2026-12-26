package cache

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// RotatingKVCache implements sliding window attention with bounded memory.
type RotatingKVCache struct {
	keys, values *mlx.Array
	scope        *mlx.Scope
	offset       int
	step         int
	maxSize      int
	idx          int
	ordered      bool
	// appendRows is the longest write an ordered cache appends in place
	// (orderedAppendRows by default).
	appendRows int

	snapshots pendingSnapshots

	// lazySnapshots are outstanding snapshots still in their lazy state: they
	// index into the live keys/values buffer by slot rather than owning a copy
	// (see rotatingSnapshot). A write that trims, linearizes, or overwrites the
	// buffer copies them out (copyOutLazySnapshots) before destroying the slots
	// they name; ordered compaction instead moves those whose rows it keeps.
	lazySnapshots []*rotatingSnapshot
}

func NewRotatingKVCache(maxSize int) *RotatingKVCache {
	return &RotatingKVCache{maxSize: maxSize, step: 256, scope: mlx.NewScope()}
}

// NewOrderedWindowKVCache keeps the keys in sequence order for both single
// queries and blocks, so changing query width does not reorder the attention
// reduction over the window.
//
// Its buffer is chronological: slots [0, idx) hold positions
// [offset-idx, offset), with spare capacity after them. Short writes append in
// place and return a view of the window; the buffer is compacted only when
// that capacity runs out.
func NewOrderedWindowKVCache(maxSize int) *RotatingKVCache {
	return NewOrderedWindowKVCacheAppending(maxSize, orderedAppendRows)
}

// NewOrderedWindowKVCacheAppending is NewOrderedWindowKVCache with writes of
// up to appendRows rows appended in place.
func NewOrderedWindowKVCacheAppending(maxSize, appendRows int) *RotatingKVCache {
	c := NewRotatingKVCache(maxSize)
	c.ordered = true
	c.appendRows = appendRows
	return c
}

// orderedAppendRows is NewOrderedWindowKVCache's appendRows: decode and draft
// verification blocks (Inkling verifies up to 8 positions).
// Longer writes are prefill chunks, which keep a contiguous window.
const orderedAppendRows = 8

// Assumes B = 1; heterogeneous batches are not supported.
func (c *RotatingKVCache) Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	start := c.offset
	inPlace := c.ordered && keys.Dim(2) <= c.appendRows
	c.captureStartBoundary(start, inPlace)

	linearized := keys.Dim(2) > 1 || c.ordered
	var newK, newV *mlx.Array
	switch {
	case inPlace:
		newK, newV = c.appendOrdered(keys, values)
	case linearized:
		newK, newV = c.concat(keys, values)
	default:
		newK, newV = c.update(keys, values)
	}

	c.captureLazySnapshots(start, c.offset, linearized)
	return nn.NewKVHistory(newK, newV, rotatingApplier{
		b:       b,
		K:       newK.Dim(2),
		L:       keys.Dim(2),
		window:  c.maxSize,
		ringIdx: c.idx,
		ordered: c.ordered,
		dtype:   keys.DType(),
	})
}

func (c *RotatingKVCache) concat(keys, values *mlx.Array) (newK *mlx.Array, newV *mlx.Array) {
	logutil.Trace("(*RotatingKVCache).concat", "keys_dim", keys.Dims(), "values_dim", values.Dims(), "offset", c.offset, "idx", c.idx, "max_size", c.maxSize)

	// Freeze outstanding lazy snapshots: the linearize/trim/concat below
	// reorders and drops the slots they name.
	c.copyOutLazySnapshots()

	if c.keys == nil {
		c.keys, c.values = keys.Clone(), values.Clone()
		c.scope.Attach(c.keys, c.values)
	} else {
		if c.idx < c.keys.Dim(2) {
			if c.offset <= c.maxSize || c.ordered {
				// Not yet wrapped (an ordered buffer never wraps): slots
				// [c.idx, Dim) are grow padding, spare capacity or stale
				// post-rewind data, not live window content.
				c.keys.Set(c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, c.idx), mlx.Slice()))
				c.values.Set(c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, c.idx), mlx.Slice()))
			} else {
				// Wrapped: logical order is slots[idx..Dim) then slots[0..idx).
				// Linearize so the trim + concat below operate on contiguous
				// positions and preserve the last (maxSize - 1) old tokens.
				tailK := c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.idx, c.keys.Dim(2)), mlx.Slice())
				tailV := c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.idx, c.values.Dim(2)), mlx.Slice())
				headK := c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, c.idx), mlx.Slice())
				headV := c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, c.idx), mlx.Slice())
				c.keys.Set(tailK.Concatenate(2, headK))
				c.values.Set(tailV.Concatenate(2, headV))
				c.idx = c.keys.Dim(2)
			}
		}

		// Trim to max_size to maintain sliding window
		if trim := c.idx - c.maxSize + 1; trim > 0 {
			c.keys.Set(c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(trim, c.keys.Dim(2)), mlx.Slice()))
			c.values.Set(c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(trim, c.values.Dim(2)), mlx.Slice()))
		}

		c.keys.Set(c.keys.Concatenate(2, keys))
		c.values.Set(c.values.Concatenate(2, values))
	}

	c.offset += keys.Dim(2)
	c.idx = c.keys.Dim(2)
	return c.keys, c.values
}

// appendOrdered writes a short block after an ordered buffer's live rows and
// returns a view of the window concat would build: up to maxSize-1 earlier
// keys followed by the block.
func (c *RotatingKVCache) appendOrdered(keys, values *mlx.Array) (*mlx.Array, *mlx.Array) {
	L := keys.Dim(2)
	if c.keys == nil || c.idx+L > c.keys.Dim(2) {
		c.compactOrdered(keys, values, L)
	}
	// Rows past idx can remain after a rewind; copy out snapshots naming them.
	for _, s := range slices.Clone(c.lazySnapshots) {
		if s.sliceEnd > c.idx {
			s.copyOut()
		}
	}
	first := c.idx - min(c.idx, c.maxSize-1)
	end := c.idx + L
	c.keys.Set(c.keys.SliceUpdate(keys, mlx.Slice(), mlx.Slice(), mlx.Slice(c.idx, end), mlx.Slice()))
	c.values.Set(c.values.SliceUpdate(values, mlx.Slice(), mlx.Slice(), mlx.Slice(c.idx, end), mlx.Slice()))
	c.offset += L
	c.idx = end
	return c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(first, end), mlx.Slice()),
		c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(first, end), mlx.Slice())
}

// compactOrdered moves the newest full window to the front of a new buffer
// with room for at least n more rows. Lazy snapshots of kept rows move with
// them; others are copied out first.
func (c *RotatingKVCache) compactOrdered(keys, values *mlx.Array, n int) {
	keep := min(c.idx, c.maxSize)
	drop := c.idx - keep
	for _, s := range slices.Clone(c.lazySnapshots) {
		if s.sliceStart < drop || s.sliceEnd > c.idx {
			s.copyOut()
		} else {
			s.sliceStart -= drop
			s.sliceEnd -= drop
		}
	}
	B, H, spare := keys.Dim(0), keys.Dim(1), max(n, c.step)
	newK := mlx.Zeros(keys.DType(), B, H, spare, keys.Dim(3))
	newV := mlx.Zeros(values.DType(), B, H, spare, values.Dim(3))
	if c.keys == nil {
		c.keys, c.values = newK, newV
		c.scope.Attach(c.keys, c.values)
		return
	}
	if keep > 0 {
		kept := mlx.Slice(drop, c.idx)
		newK = c.keys.Slice(mlx.Slice(), mlx.Slice(), kept, mlx.Slice()).Concatenate(2, newK)
		newV = c.values.Slice(mlx.Slice(), mlx.Slice(), kept, mlx.Slice()).Concatenate(2, newV)
	}
	c.keys.Set(newK)
	c.values.Set(newV)
	c.idx = keep
}

func (c *RotatingKVCache) update(keys, values *mlx.Array) (*mlx.Array, *mlx.Array) {
	logutil.Trace("(*RotatingKVCache).update", "keys_dim", keys.Dims(), "values_dim", values.Dims(), "offset", c.offset, "idx", c.idx, "max_size", c.maxSize)

	// Freeze outstanding lazy snapshots: the trim/rotate/SliceUpdate below
	// overwrites the slots they name.
	c.copyOutLazySnapshots()

	B, H, L, Dk, Dv := keys.Dim(0), keys.Dim(1), keys.Dim(2), keys.Dim(3), values.Dim(3)

	prev := c.offset

	// Grow buffer if not yet at max
	if c.keys == nil || (prev >= c.keys.Dim(2) && c.keys.Dim(2) < c.maxSize) {
		newSize := min(c.step, c.maxSize-prev)
		newKeys := mlx.Zeros(keys.DType(), B, H, newSize, Dk)
		newValues := mlx.Zeros(values.DType(), B, H, newSize, Dv)
		if c.keys != nil {
			c.keys.Set(c.keys.Concatenate(2, newKeys))
			c.values.Set(c.values.Concatenate(2, newValues))
		} else {
			c.keys, c.values = newKeys, newValues
			c.scope.Attach(c.keys, c.values)
		}
		c.idx = prev
	}

	// Trim to max_size to maintain sliding window
	if trim := c.keys.Dim(2) - c.maxSize; trim > 0 {
		c.keys.Set(c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(trim, c.keys.Dim(2)), mlx.Slice()))
		c.values.Set(c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(trim, c.values.Dim(2)), mlx.Slice()))
		c.idx = c.maxSize
	}

	// Rotate when hitting max
	if c.idx >= c.maxSize {
		c.idx = 0
	}

	c.keys.Set(c.keys.SliceUpdate(keys, mlx.Slice(), mlx.Slice(), mlx.Slice(c.idx, c.idx+L), mlx.Slice()))
	c.values.Set(c.values.SliceUpdate(values, mlx.Slice(), mlx.Slice(), mlx.Slice(c.idx, c.idx+L), mlx.Slice()))

	c.offset += L
	c.idx += L

	validLen := min(c.offset, c.maxSize)
	return c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, validLen), mlx.Slice()),
		c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, validLen), mlx.Slice())
}

// View returns the current cache contents as a read-only KV history, used by an
// assistant model that shares this cache. It sets L=1 so rotatingApplier treats
// the buffer as ring-ordered (its stored layout); L=1 is a layout selector, not
// a query length. A post-concat oversize buffer (K > maxSize), like an ordered
// buffer holding spare history, is already in logical order, so View trims to the trailing maxSize tokens and resets ringIdx
// to 0, collapsing the applier's gather to identity.
func (c *RotatingKVCache) View(b *batch.Batch) *nn.KVHistory {
	state := c.State()
	k, v := state[0], state[1]
	K := k.Dim(2)
	ringIdx := c.idx
	if K > c.maxSize {
		// Post-concat oversize buffer: storage is in logical (oldest-first)
		// order, so slice the trailing maxSize tokens. The slice is already
		// in logical layout, so reset ringIdx to make the applier's gather
		// collapse to identity.
		start := K - c.maxSize
		k = k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, K), mlx.Slice())
		v = v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, K), mlx.Slice())
		K = c.maxSize
		ringIdx = 0
	}
	return nn.NewKVHistory(k, v, rotatingApplier{
		b:       b,
		K:       K,
		L:       1,
		window:  c.maxSize,
		ringIdx: ringIdx,
		ordered: c.ordered,
		dtype:   k.DType(),
	})
}

func (c *RotatingKVCache) State() []*mlx.Array {
	if c.keys == nil || c.values == nil {
		return nil
	}
	liveLen := min(c.offset, c.keys.Dim(2))
	if c.ordered {
		liveLen = c.idx
	}
	return []*mlx.Array{
		c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, liveLen), mlx.Slice()),
		c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, liveLen), mlx.Slice()),
	}
}

// replaceBuffer swaps in newK/newV as the cache's keys/values, releasing the
// old buffer and holding the new one.
func (c *RotatingKVCache) replaceBuffer(newK, newV *mlx.Array) {
	c.scope.Discard(c.keys, c.values)
	c.keys, c.values = newK, newV
	c.scope.Attach(c.keys, c.values)
}

func (c *RotatingKVCache) Free() {
	// Freeing drops the buffer lazy snapshots index into; copy them out first.
	c.copyOutLazySnapshots()
	c.scope.Close()
	c.keys, c.values = nil, nil
	c.offset = 0
	c.idx = 0
	c.snapshots = pendingSnapshots{}
}

func (c *RotatingKVCache) Offset() int { return c.offset }

// OrderedWindow is how many of the newest positions a query attends when
// View returns the rows oldest first, and 0 when the buffer can be a ring.
func (c *RotatingKVCache) OrderedWindow() int {
	if !c.ordered {
		return 0
	}
	return c.maxSize
}

func (c *RotatingKVCache) PrepareSnapshots(offsets []int) { c.snapshots.prepare(c.offset, offsets) }
func (c *RotatingKVCache) TakeSnapshots() []Snapshot      { return c.snapshots.take() }

// captureStartBoundary captures a scheduled offset at the pre-write position via
// the clone path (Snapshot), so the rollback point holds the full pre-write
// window before concat/update reorders or drops it. An in-place ordered append
// keeps that window in its slots, so it is captured lazily and the append can
// still write into the buffer.
func (c *RotatingKVCache) captureStartBoundary(start int, inPlace bool) {
	if len(c.snapshots.offsets) == 0 {
		return
	}
	c.snapshots.captureReached(start, func(int) Snapshot {
		if inPlace {
			return c.lazyRotatingSnapshot(start)
		}
		return c.Snapshot(0)
	})
}

// captureLazySnapshots records a snapshot for each scheduled offset the write
// reached after the start boundary. A concat write leaves each window as a
// contiguous slice in logical order, so it can be captured lazily. A ring
// write can change that order and reaches only the end boundary, where it
// captures a clone instead.
func (c *RotatingKVCache) captureLazySnapshots(start, end int, linearized bool) {
	if len(c.snapshots.offsets) == 0 {
		return
	}
	for _, o := range c.snapshots.scheduledIn(start, end) {
		if o == start {
			continue // captured pre-write by captureStartBoundary
		}
		c.snapshots.captureReached(o, func(int) Snapshot {
			if linearized {
				return c.lazyRotatingSnapshot(o)
			}
			return c.Snapshot(o - min(o, c.maxSize))
		})
	}
}

// lazyRotatingSnapshot records the window ending at offset o as a lazy snapshot
// into the current (logically ordered) buffer: window [o-liveLen, o) maps to
// slots [sliceStart, sliceEnd), and restoring sets idx == liveLen so the buffer
// reads back in logical order. Returns nil for a zero-width range.
func (c *RotatingKVCache) lazyRotatingSnapshot(o int) Snapshot {
	if c.keys == nil {
		return nil
	}
	bufBase := c.offset - c.idx
	liveLen := min(o, c.maxSize)
	sliceStart := o - liveLen - bufBase
	sliceEnd := o - bufBase
	if sliceEnd <= sliceStart {
		return nil
	}
	s := &rotatingSnapshot{
		fromOffset: o - liveLen,
		toOffset:   o,
		idx:        liveLen,
		cache:      c,
		sliceStart: sliceStart,
		sliceEnd:   sliceEnd,
	}
	c.lazySnapshots = append(c.lazySnapshots, s)
	return s
}

// rotatingSnapshot holds paged-out data for a RotatingKVCache. Initially lazy:
// the window lives in the issuing cache's buffer at slots [sliceStart, sliceEnd)
// in logical order, and copyOut clones it into owned keys/values before a write
// reorders or drops those slots.
type rotatingSnapshot struct {
	keys, values         *mlx.Array // owned window once copied out; nil while lazy
	scope                *mlx.Scope // holds keys and values once copied out
	fromOffset, toOffset int        // absolute offset range the window covers
	idx                  int        // buffer write position a restore installs

	cache                *RotatingKVCache // issuer while lazy; nil once copied out
	sliceStart, sliceEnd int              // buffer slot range of the window while lazy

	// onMaterialize, if set, is fired once from copyOut with the newly-owned
	// byte count so an owner (e.g. the trie's pagedOutBytes counter) can pick
	// up bytes that were free while the snapshot was lazy.
	onMaterialize func(delta int)
}

func (s *rotatingSnapshot) Size() int {
	if s.keys != nil {
		return s.keys.NumBytes() + s.values.NumBytes()
	}
	// Lazy snapshots own no extra memory: the window still lives in the
	// issuing cache's buffer.
	return 0
}

func (s *rotatingSnapshot) pendingBytes() int {
	if s.cache == nil || s.keys != nil {
		return 0
	}
	c := s.cache
	// A one-head slice is contiguous and can retain the full backing buffer.
	// Its next overwrite may therefore copy the whole live buffer.
	if c.keys.Dim(0)*c.keys.Dim(1) == 1 {
		return c.keys.NumBytes() + c.values.NumBytes()
	}
	return (c.keys.NumBytes() + c.values.NumBytes()) / c.keys.Dim(2) * (s.sliceEnd - s.sliceStart)
}

func (s *rotatingSnapshot) SetMaterializeHook(fn func(delta int)) { s.onMaterialize = fn }

func (s *rotatingSnapshot) Close() {
	s.scope.Close()
	if s.cache != nil {
		s.cache.dropLazySnapshot(s)
		s.cache = nil
	}
}

// copyOut converts a lazy snapshot into an owned clone of its window slots. It
// is a no-op once the snapshot already owns its data. The slots hold the window
// in logical order, so the clone needs no reordering.
func (s *rotatingSnapshot) copyOut() {
	if s.keys != nil {
		return
	}
	c := s.cache
	copies := mlx.ScopedAsyncEval(func() []*mlx.Array {
		kSlice := c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(s.sliceStart, s.sliceEnd), mlx.Slice())
		vSlice := c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(s.sliceStart, s.sliceEnd), mlx.Slice())
		return []*mlx.Array{mlx.Contiguous(kSlice, false), mlx.Contiguous(vSlice, false)}
	})
	s.scope = mlx.NewScope()
	s.scope.Attach(copies...)

	s.keys, s.values = copies[0], copies[1]
	c.dropLazySnapshot(s)
	s.cache = nil

	if s.onMaterialize != nil {
		s.onMaterialize(s.keys.NumBytes() + s.values.NumBytes())
		s.onMaterialize = nil
	}
}

func (c *RotatingKVCache) dropLazySnapshot(s *rotatingSnapshot) {
	if i := slices.Index(c.lazySnapshots, s); i >= 0 {
		c.lazySnapshots = slices.Delete(c.lazySnapshots, i, i+1)
	}
}

// copyOutLazySnapshots clones every outstanding lazy snapshot into owned data.
// The destructive write paths (concat, update) call this before they trim,
// linearize, or overwrite the slots a snapshot names. copyOut removes the
// snapshot from the set, so iterate over a clone.
func (c *RotatingKVCache) copyOutLazySnapshots() {
	for _, s := range slices.Clone(c.lazySnapshots) {
		s.copyOut()
	}
}

func (c *RotatingKVCache) Snapshot(fromOffset int) Snapshot {
	if c.keys == nil || c.offset <= fromOffset {
		return nil
	}

	state, idx := c.State(), c.idx
	if c.ordered && idx > c.maxSize {
		// Rows before the newest window are spare history; keep the window only.
		window := mlx.Slice(idx-c.maxSize, idx)
		state = []*mlx.Array{
			state[0].Slice(mlx.Slice(), mlx.Slice(), window, mlx.Slice()),
			state[1].Slice(mlx.Slice(), mlx.Slice(), window, mlx.Slice()),
		}
		idx = c.maxSize
	}
	k, v := state[0].Clone(), state[1].Clone()
	if c.ordered {
		// An ordered buffer keeps spare capacity past its window. A view would
		// keep all of it alive while the snapshot counts only the window, so
		// copy the window out.
		copies := mlx.ScopedAsyncEval(func() []*mlx.Array {
			return []*mlx.Array{mlx.Contiguous(state[0], false), mlx.Contiguous(state[1], false)}
		})
		k, v = copies[0], copies[1]
	}
	scope := mlx.NewScope()
	scope.Attach(k, v)

	return &rotatingSnapshot{
		keys:       k,
		values:     v,
		scope:      scope,
		fromOffset: fromOffset,
		toOffset:   c.offset,
		idx:        idx,
	}
}

func (c *RotatingKVCache) Restore(snapshot Snapshot, target int) bool {
	if target < 0 {
		return false
	}

	if snapshot == nil {
		if target >= c.offset {
			return target == c.offset
		}
		if c.ordered {
			// A chronological buffer can rewind while it still holds the
			// full window that ends at target.
			idx := c.idx - (c.offset - target)
			if idx < min(target, c.maxSize) {
				return false
			}
			c.offset, c.idx = target, idx
			return true
		}
		// Live rewind is only safe before the buffer fills (offset <= maxSize);
		// once wrapped, rewinding leaves an incomplete window, so a snapshot is
		// required.
		if c.offset > c.maxSize {
			return false
		}
		c.offset = target
		c.idx = target
		return true
	}

	snap := snapshot.(*rotatingSnapshot)

	if target > snap.toOffset {
		return false
	}

	// Reject if clamping would leave an incomplete window.
	if target < snap.toOffset && snap.toOffset > c.maxSize {
		return false
	}

	// Fast path: this cache's own still-lazy snapshot names the restored window
	// in the live buffer, so slice it in as the new buffer (no copy) and re-point
	// the snapshot to slots [0, liveLen), kept lazy.
	if snap.cache == c && snap.keys == nil {
		// Drop snap (re-pointed, not copied), then copy out the siblings: their
		// slots fall outside the restored window.
		c.dropLazySnapshot(snap)
		c.copyOutLazySnapshots()
		liveLen := snap.sliceEnd - snap.sliceStart
		mlx.Scoped(func() {
			c.replaceBuffer(
				c.keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(snap.sliceStart, snap.sliceEnd), mlx.Slice()),
				c.values.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(snap.sliceStart, snap.sliceEnd), mlx.Slice()),
			)
		})
		snap.sliceStart, snap.sliceEnd = 0, liveLen
		c.lazySnapshots = append(c.lazySnapshots, snap)
		c.offset = snap.toOffset
		c.idx = snap.idx
		if target < c.offset {
			c.offset = target
			c.idx = target
		}
		return true
	}

	// snap is owned (cross-cache or already materialized; the lazy-own case is
	// above), so copyOut is a no-op here. Freeze this cache's lazy snapshots off
	// the buffer the assignment below replaces.
	snap.copyOut()
	c.copyOutLazySnapshots()

	mlx.Scoped(func() { c.replaceBuffer(snap.keys.Clone(), snap.values.Clone()) })
	c.offset = snap.toOffset
	c.idx = snap.idx

	// Clamp to target if needed.
	if target < c.offset {
		c.offset = target
		c.idx = target
	}
	return true
}

func (c *RotatingKVCache) Merge(parent, child Snapshot) Snapshot {
	// For rotating caches, the child snapshot supersedes the parent
	// since it contains the full window state.
	if parent != nil {
		parent.Close()
	}
	return child
}

func (c *RotatingKVCache) Split(snapshot Snapshot, at int) (Snapshot, Snapshot) {
	// Rotating cache snapshots contain the full window state.
	// Cannot cleanly split a ring buffer at an arbitrary point.
	return nil, snapshot
}

// rotatingApplier composes the sliding-window storage restriction onto the
// caller's logical mask. ringIdx is the write cursor at Update time: at L=1
// decode the ring is not position-ordered (logical col j lives at slot
// (ringIdx+j) mod K), so tensor masks must be gathered into ring layout. At L>1
// prefill concat has linearized storage, so the gather is identity and — when
// the rest of the mask is pure causal — SDPA can hand the window to the
// kernel instead (NativeWindow), skipping mask materialization entirely.
type rotatingApplier struct {
	b       *batch.Batch
	K       int
	L       int
	window  int
	ringIdx int
	ordered bool
	dtype   mlx.DType
}

// NativeWindow reports the cache's window when the L>1 concat has linearized
// storage into position order: the kernel's window_size then enforces the
// causal sliding-window lower bound exactly, since a query row r sits at
// tensor column (K-L)+r — the same constant shift on both axes. At L=1 the
// ring is not position-ordered and storage already bounds the window, so a
// kernel window has nothing to add (and would only force the slow kernel).
func (r rotatingApplier) NativeWindow() int {
	if r.L > 1 {
		return r.window
	}
	return 0
}

func (r rotatingApplier) ApplyMask(logical nn.AttentionMask) nn.AttentionMask {
	if r.L == 1 {
		// Single-query decode: storage already enforces the window and every
		// stored key's position <= absQ, so a zero or causal logical mask
		// reduces to no mask — let SDPA dispatch to mode="".
		if logical.IsZero() || logical.IsCausal() {
			return nn.AttentionMask{}
		}

		// Chronological keys already use the logical mask's column order.
		// Leave its precision to the attention operation.
		if r.ordered {
			return logical
		}

		// Tensor-backed mask: materialize in logical order, then gather K cols
		// into ring-slot order to align with the cache output.
		arr := logical.AsArray(r.b, r.K, r.dtype)
		arr = gatherRingCols(arr, r.ringIdx, r.K)
		return nn.ArrayMask(arr)
	}

	return logical.IntersectSlidingWindow(r.b, r.K, r.window, r.dtype)
}

// gatherRingCols reorders a [B, 1, L, K] mask's K axis from logical order
// (col 0 = oldest) into ring-slot order (col 0 = slot 0): logical col j lives at
// slot (ringIdx+j) mod K. A no-op when ringIdx % K == 0 or the K axis broadcasts
// (dim 3 == 1, Q-padding-shaped masks where every key shares one value).
func gatherRingCols(arr *mlx.Array, ringIdx, K int) *mlx.Array {
	if w := arr.Dim(3); w != 1 && w != K {
		panic(fmt.Sprintf("gatherRingCols: K-axis width %d must be 1 or %d", w, K))
	}
	ringIdx %= K
	if ringIdx == 0 || arr.Dim(3) == 1 {
		return arr
	}
	shift := K - ringIdx
	tail := arr.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(shift, K))
	head := arr.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, shift))
	return tail.Concatenate(3, head)
}
