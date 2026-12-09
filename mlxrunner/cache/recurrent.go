package cache

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Recurrent is the read/write state needed by a recurrent model layer.
type Recurrent interface {
	Layer
	Get(b *batch.Batch, dtype mlx.DType) *nn.RecurrentHistory
	Put(b *batch.Batch, convStates, deltaStates []*mlx.Array)
	SnapshotSplits(forwardLen int) []int
}

// RecurrentCache stores state for linear-recurrent layers.
//
// Conv state takes its dtype from the first Get call (the activation dtype).
// Delta state is always float32: the gated-delta recurrent accumulator runs
// for the full sequence length and needs the extra precision regardless of
// activation dtype.
//
// Conv state shape: [B, convTail, convDim]
// Delta state shape: [B, numVHeads, headVDim, headKDim]
type RecurrentCache struct {
	convState    *mlx.Array
	deltaState   *mlx.Array
	scope        *mlx.Scope
	offset       int
	needsCompact bool

	convTail  int
	convDim   int
	numVHeads int
	headVDim  int
	headKDim  int

	snapshots pendingSnapshots

	// batched is set while the live state is one row of the states a batched
	// Put stored, so the next batched Get of the same rows can reuse them.
	batched *batchedRow
}

// recurrentGroup holds the states one batched Put produced, shared by its
// rows' caches until the last of them lets go.
type recurrentGroup struct {
	conv, delta *mlx.Array
	scope       *mlx.Scope
	refs        int
}

func newRecurrentGroup(conv, delta *mlx.Array) *recurrentGroup {
	g := &recurrentGroup{conv: conv.Clone(), delta: delta.Clone(), scope: mlx.NewScope()}
	g.scope.Attach(g.conv, g.delta)
	return g
}

// batchedRow records that a cache's live state is one row of group's states.
// convRef and deltaRef are the live handles the batched Put stored, so any
// later change of the live state shows.
type batchedRow struct {
	group             *recurrentGroup
	row               int
	convRef, deltaRef *mlx.Array
}

// current returns the batched row the live state still is, or nil.
func (c *RecurrentCache) current() *batchedRow {
	if b := c.batched; b != nil && c.convState == b.convRef && c.deltaState == b.deltaRef {
		return b
	}
	return nil
}

// setBatched records that the live state is the given row of group's states.
func (c *RecurrentCache) setBatched(group *recurrentGroup, row int) {
	c.forgetBatched()
	group.refs++
	c.batched = &batchedRow{group: group, row: row, convRef: c.convState, deltaRef: c.deltaState}
}

// forgetBatched drops the batched record, freeing the group's states when no
// other row still holds them.
func (c *RecurrentCache) forgetBatched() {
	if b := c.batched; b != nil {
		c.batched = nil
		if b.group.refs--; b.group.refs == 0 {
			b.group.scope.Close()
		}
	}
}

// capturesWithin reports whether a forward of n tokens reaches an offset
// scheduled for a snapshot.
func (c *RecurrentCache) capturesWithin(n int) bool {
	return slices.ContainsFunc(c.snapshots.offsets, func(o int) bool { return o > c.offset && o <= c.offset+n })
}

// PrepareSnapshots schedules snapshot capture. Recurrent state is cumulative;
// an interior offset within a forward has no state unless the recurrent kernel
// is run in segments cut at that offset (see SnapshotSplits + Put). The
// current offset is a boundary now (the pre-forward state) and is captured
// immediately. Interior offsets are captured when Put receives the matching
// per-boundary state; the end offset is captured by Put's final state.
func (c *RecurrentCache) PrepareSnapshots(offsets []int) {
	c.snapshots.prepare(c.offset, offsets)
	// The current offset is a valid boundary right now, so capture it.
	conv, delta := c.ownState()
	c.captureBoundary(c.offset, conv, delta, c.needsCompact)
}

// ownState returns the live state, copied out when it is a row view of a
// batched group's states, so that a snapshot of it holds only this row.
func (c *RecurrentCache) ownState() (conv, delta *mlx.Array) {
	if c.current() == nil {
		return c.convState, c.deltaState
	}
	index := mlx.FromValues([]int32{0}, 1)
	return c.convState.TakeAxis(index, 0), c.deltaState.TakeAxis(index, 0)
}

func (c *RecurrentCache) TakeSnapshots() []Snapshot { return c.snapshots.take() }

// SnapshotSplits returns the scheduled offsets strictly interior to the upcoming
// forward [offset, offset+forwardLen), expressed relative to the forward
// start — the points at which the caller must segment the recurrent kernel so
// each interior state can be captured. Empty when nothing is scheduled or no
// interior offsets fall in range.
func (c *RecurrentCache) SnapshotSplits(forwardLen int) []int {
	start := c.offset
	end := start + forwardLen
	var splits []int
	for _, o := range c.snapshots.offsets {
		if o > start && o < end {
			splits = append(splits, o-start)
		}
	}
	return splits
}

// captureBoundary snapshots the boundary state (conv, delta) at reached if
// reached is a scheduled offset — the live state at a forward boundary, or a
// kernel segment state at an interior split.
func (c *RecurrentCache) captureBoundary(reached int, conv, delta *mlx.Array, mayShareBacking bool) {
	c.snapshots.captureReached(reached, func(int) Snapshot {
		// Nothing exists to page out yet; a zero-width capture is a nil entry.
		if conv == nil && delta == nil {
			return nil
		}
		return newRecurrentSnapshot(conv, delta, reached, mayShareBacking)
	})
}

func (c *RecurrentCache) setState(old, v *mlx.Array) *mlx.Array {
	v = v.Clone()
	c.scope.Attach(v)
	c.scope.Discard(old)
	return v
}

func NewRecurrentCache(convTail, convDim, numVHeads, headVDim, headKDim int32) *RecurrentCache {
	return &RecurrentCache{
		scope:     mlx.NewScope(),
		convTail:  int(convTail),
		convDim:   int(convDim),
		numVHeads: int(numVHeads),
		headVDim:  int(headVDim),
		headKDim:  int(headKDim),
	}
}

// Get returns the current conv/delta state for the SSM layer's read
// phase. On first call it lazy-initializes zero-filled state tensors
// sized from b.InputIDs and dtyped from the caller's activation dtype.
// On subsequent calls it returns the existing state; batch size and
// dtype must match the first call, since recurrent state is cumulative
// and cannot be reshaped without losing history.
func (c *RecurrentCache) Get(b *batch.Batch, dtype mlx.DType) *nn.RecurrentHistory {
	batch := b.InputIDs.Dim(0)
	if batch <= 0 {
		batch = 1
	}

	if c.convState != nil {
		if got := c.convState.Dim(0); got != batch {
			panic(fmt.Sprintf("recurrent cache: batch size changed mid-sequence (have %d, got %d)", got, batch))
		}
		if got := c.convState.DType(); got != dtype {
			panic(fmt.Sprintf("recurrent cache: conv dtype changed mid-sequence (have %v, got %v)", got, dtype))
		}
		return nn.NewRecurrentHistory(c.convState, c.deltaState)
	}

	c.convState = c.setState(nil, mlx.Zeros(dtype, batch, c.convTail, c.convDim))
	c.deltaState = c.setState(nil, mlx.Zeros(mlx.DTypeFloat32, batch, c.numVHeads, c.headVDim, c.headKDim))
	return nn.NewRecurrentHistory(c.convState, c.deltaState)
}

// Put stores the conv/delta states produced by the SSM layer's write phase.
// convStates/deltaStates are the per-boundary recurrent states, one per
// boundary ending with the forward-end state. The boundaries align with this
// forward's snapshot splits plus the end: the leading entries are captured as
// snapshots at the scheduled interior offsets, and the final entry becomes the
// committed live state, advancing the cache offset by the forward's real token
// count.
//
// In the common (unsegmented) case both slices have length 1 — just the
// forward-end state.
//
// Assumes B = 1; heterogeneous batches are not supported.
func (c *RecurrentCache) Put(b *batch.Batch, convStates, deltaStates []*mlx.Array) {
	if len(convStates) != len(deltaStates) || len(convStates) == 0 {
		panic(fmt.Sprintf("recurrent cache: %d conv / %d delta boundary states", len(convStates), len(deltaStates)))
	}
	c.forgetBatched()

	start := c.offset
	splits := c.SnapshotSplits(int(b.SeqQueryLens[0]))
	if len(splits) != len(convStates)-1 {
		panic(fmt.Sprintf("recurrent cache: %d interior splits but %d boundary states", len(splits), len(convStates)))
	}

	// Per-token capture returns views of one allocation holding every interior
	// delta state. With one split, a two-token capture has only one state in
	// that allocation; a longer forward computes the split as a separate output.
	// The final state is always a separate output.
	mayShareBacking := len(splits) > 1 && len(splits) == b.InputIDs.Dim(1)-1
	// Leading entries are the interior split boundaries; capture each as a
	// snapshot at its scheduled offset.
	for i, s := range splits {
		c.captureBoundary(start+s, convStates[i], deltaStates[i], mayShareBacking)
	}

	// The final entry is the forward-end state — the committed live state.
	last := len(convStates) - 1
	c.convState = c.setState(c.convState, convStates[last])
	c.deltaState = c.setState(c.deltaState, deltaStates[last])
	c.needsCompact = false
	c.offset += int(b.SeqQueryLens[0])
	c.captureBoundary(c.offset, c.convState, c.deltaState, false)
}

func (c *RecurrentCache) State() []*mlx.Array {
	state := []*mlx.Array{c.convState, c.deltaState}
	// Captured snapshots own array handles still needing eval; fold them into
	// the caller's batched State eval instead of an async eval per snapshot per
	// layer. They drain at TakeSnapshots.
	for _, s := range c.snapshots.captured {
		if s != nil {
			rs := s.(*recurrentSnapshot)
			state = append(state, rs.convState, rs.deltaState)
		}
	}
	return state
}

// PrepareCompaction returns nil unless the live delta state may share a
// multi-state backing allocation. The caller must evaluate a returned copy
// while the source remains in scope, then commit it. A normal Put replaces
// the restored state with the kernel's final state and needs no copy.
func (c *RecurrentCache) PrepareCompaction() *mlx.Array {
	if !c.needsCompact {
		return nil
	}
	// For an oversized per-token state buffer, Contiguous materializes the
	// selected view instead of retaining that buffer.
	return mlx.Contiguous(c.deltaState, false)
}

// CommitCompaction replaces the live state only after the copy has evaluated.
func (c *RecurrentCache) CommitCompaction(compact *mlx.Array) {
	c.deltaState = c.setState(c.deltaState, compact)
	c.needsCompact = false
}

// recurrentSnapshot holds paged-out recurrent state. Self-contained —
// does not depend on any parent state.
type recurrentSnapshot struct {
	convState, deltaState *mlx.Array
	scope                 *mlx.Scope
	offset                int
	mayShareBacking       bool
}

func (s *recurrentSnapshot) Size() int { return s.convState.NumBytes() + s.deltaState.NumBytes() }
func (s *recurrentSnapshot) Close()    { s.scope.Close() }

// SetMaterializeHook is a no-op: recurrent snapshots retain their source handles.
func (s *recurrentSnapshot) SetMaterializeHook(func(int)) {}

// newRecurrentSnapshot retains shallow conv/delta handles at offset. It does
// not schedule the eval — capture-path snapshots ride the cache's State into
// the caller's batched eval.
func newRecurrentSnapshot(conv, delta *mlx.Array, offset int, mayShareBacking bool) *recurrentSnapshot {
	snap := &recurrentSnapshot{
		convState:       conv.Clone(),
		deltaState:      delta.Clone(),
		scope:           mlx.NewScope(),
		offset:          offset,
		mayShareBacking: mayShareBacking,
	}
	snap.scope.Attach(snap.convState, snap.deltaState)
	return snap
}

func (c *RecurrentCache) Snapshot(fromOffset int) Snapshot {
	// Recurrent state is not position-sliceable — always snapshot the full state.
	if c.convState == nil && c.deltaState == nil {
		return nil
	}

	// Page-out snapshots go straight to the trie and never ride State, so
	// schedule the eval here instead of through the batched State eval.
	conv, delta := c.ownState()
	snap := newRecurrentSnapshot(conv, delta, c.offset, c.needsCompact)
	mlx.AsyncEval(snap.convState, snap.deltaState)
	return snap
}

func (c *RecurrentCache) Restore(snapshot Snapshot, target int) bool {
	if snapshot == nil {
		// Recurrent state is cumulative and can't rewind. Only succeed
		// if we're already at the target (no-op).
		return target == c.offset
	}

	snap := snapshot.(*recurrentSnapshot)

	// Recurrent snapshots encode cumulative state up to exactly
	// snap.offset. Target must match — rewinding would leave stale
	// state, and advancing isn't possible without feeding tokens.
	if target != snap.offset {
		return false
	}

	c.forgetBatched()
	mlx.Scoped(func() {
		c.convState = c.setState(c.convState, snap.convState)
		c.deltaState = c.setState(c.deltaState, snap.deltaState)
	})
	c.offset = snap.offset
	c.needsCompact = snap.mayShareBacking

	return true
}

func (c *RecurrentCache) Merge(parent, child Snapshot) Snapshot {
	// Recurrent snapshots are self-contained — child supersedes parent.
	if parent != nil {
		parent.Close()
	}
	return child
}

func (c *RecurrentCache) Split(snapshot Snapshot, at int) (Snapshot, Snapshot) {
	// Recurrent state is cumulative and not position-sliceable.
	// Cannot recover intermediate state at the split point.
	return nil, snapshot
}

func (c *RecurrentCache) Free() {
	c.scope.Close()
	c.convState, c.deltaState = nil, nil
	c.forgetBatched()
	c.offset = 0
	c.needsCompact = false
	c.snapshots = pendingSnapshots{}
}

func (c *RecurrentCache) Offset() int { return c.offset }
