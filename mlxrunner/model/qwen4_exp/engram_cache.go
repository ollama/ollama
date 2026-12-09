package qwen4_exp

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// engramCache keeps the two raw token IDs and nine normalized
// convolution inputs preceding the current chunk. Both Engram operations span
// forward boundaries, so this state follows the model cache lifecycle.
type engramCache struct {
	history     *mlx.Array
	convHistory *mlx.Array
	scope       *mlx.Scope
	offset      int
	eosID       int64
	width       int
	convTail    int
	convDim     int

	scheduled []int
	captured  []cache.Snapshot
}

type engramSnapshot struct {
	history     *mlx.Array
	convHistory *mlx.Array
	scope       *mlx.Scope
	offset      int
}

func newEngramCache(width, convTail, convDim int, eosID int64) *engramCache {
	return &engramCache{width: width, convTail: convTail, convDim: convDim, eosID: eosID, scope: mlx.NewScope()}
}

func (c *engramCache) setHistory(value *mlx.Array) {
	value = value.Clone()
	c.scope.Attach(value)
	c.scope.Discard(c.history)
	c.history = value
	// The host-side n-gram hash reads the history's values between forwards;
	// keep it materialized so that read is a copy, not a device wait.
	mlx.AsyncEval(value)
}

func (c *engramCache) setConvHistory(value *mlx.Array) {
	value = value.Clone()
	c.scope.Attach(value)
	c.scope.Discard(c.convHistory)
	c.convHistory = value
}

func (c *engramCache) get(b *batch.Batch) *mlx.Array {
	if c.history == nil {
		batchSize := b.InputIDs.Dim(0)
		values := make([]int64, batchSize*c.width)
		for i := range values {
			values[i] = c.eosID
		}
		c.setHistory(mlx.FromValues(values, batchSize, c.width))
	}
	return c.history
}

func (c *engramCache) getConvHistory(b *batch.Batch, dtype mlx.DType) *mlx.Array {
	if c.convHistory == nil {
		c.setConvHistory(mlx.Zeros(dtype, b.InputIDs.Dim(0), c.convTail, c.convDim))
	}
	return c.convHistory
}

func tailAfter(history, values *mlx.Array, count, width int) *mlx.Array {
	if count > 0 && count < values.Dim(1) {
		start := make([]int32, values.NumDims())
		stop := make([]int32, values.NumDims())
		for i, dim := range values.Dims() {
			stop[i] = int32(dim)
		}
		stop[1] = int32(count)
		values = mlx.SliceStartStop(values, start, stop)
	}
	joined := history
	if count > 0 {
		joined = mlx.Concatenate([]*mlx.Array{history, values}, 1)
	}
	dims := joined.Dims()
	start := make([]int32, len(dims))
	stop := make([]int32, len(dims))
	for i, dim := range dims {
		stop[i] = int32(dim)
	}
	start[1] = int32(joined.Dim(1) - width)
	// Keep the tail from retaining the full chunk's backing storage.
	return mlx.Contiguous(mlx.SliceStartStop(joined, start, stop), false)
}

func (c *engramCache) put(b *batch.Batch, inputIDs, convInput *mlx.Array) {
	if b.InputIDs.Dim(0) != 1 || len(b.SeqQueryLens) != 1 {
		panic("Engram cache requires a single sequence")
	}
	history := c.get(b)
	convHistory := c.getConvHistory(b, convInput.DType())
	length := int(b.SeqQueryLens[0])
	start, end := c.offset, c.offset+length
	for i, boundary := range c.scheduled {
		if c.captured[i] != nil || boundary < start || boundary > end {
			continue
		}
		c.captured[i] = newEngramSnapshot(
			tailAfter(history, inputIDs, boundary-start, c.width),
			tailAfter(convHistory, convInput, boundary-start, c.convTail),
			boundary,
		)
	}
	c.setHistory(tailAfter(history, inputIDs, length, c.width))
	c.setConvHistory(tailAfter(convHistory, convInput, length, c.convTail))
	c.offset = end
}

func (c *engramCache) State() []*mlx.Array {
	state := []*mlx.Array{c.history, c.convHistory}
	for _, snapshot := range c.captured {
		if snapshot != nil {
			value := snapshot.(*engramSnapshot)
			state = append(state, value.history, value.convHistory)
		}
	}
	return state
}

func (c *engramCache) Free() {
	c.scope.Close()
	c.history = nil
	c.convHistory = nil
	c.offset = 0
	c.scheduled = nil
	c.captured = nil
}

func (c *engramCache) Offset() int { return c.offset }

// EstimateMemory counts the bounded tails like recurrent state: the live
// tails, a copy on resume or rewind, and one pair per prompt checkpoint.
func (c *engramCache) EstimateMemory(tokens, checkpoints int) (int64, bool) {
	if c.history == nil || c.convHistory == nil {
		return 0, false
	}
	bytes := int64(c.history.NumBytes() + c.convHistory.NumBytes())
	return bytes * int64(2+checkpoints), true
}

func (c *engramCache) PrepareSnapshots(offsets []int) {
	if c.captured != nil {
		panic("Engram cache: previous snapshot schedule was not drained")
	}
	for i, offset := range offsets {
		if offset < c.offset || (i > 0 && offset <= offsets[i-1]) {
			panic(fmt.Sprintf("Engram cache: invalid snapshot offsets %v at current offset %d", offsets, c.offset))
		}
	}
	c.scheduled = append([]int(nil), offsets...)
	c.captured = make([]cache.Snapshot, len(offsets))
	for i, offset := range offsets {
		if offset == c.offset && c.history != nil && c.convHistory != nil {
			c.captured[i] = newEngramSnapshot(c.history, c.convHistory, c.offset)
		}
	}
}

func (c *engramCache) TakeSnapshots() []cache.Snapshot {
	result := c.captured
	c.scheduled = nil
	c.captured = nil
	return result
}

func (c *engramCache) Snapshot(int) cache.Snapshot {
	if c.history == nil || c.convHistory == nil {
		return nil
	}
	return newEngramSnapshot(c.history, c.convHistory, c.offset)
}

func (c *engramCache) SnapshotData(snapshot cache.Snapshot) cache.SnapshotData {
	if snapshot == nil {
		return cache.SnapshotData{Arrays: []*mlx.Array{c.history, c.convHistory}, End: c.offset, SequenceAxis: -1}
	}
	s := snapshot.(*engramSnapshot)
	return cache.SnapshotData{Arrays: []*mlx.Array{s.history, s.convHistory}, End: s.offset, SequenceAxis: -1}
}

func (c *engramCache) RestoreData(data cache.SnapshotData, target int) bool {
	if data.SequenceAxis != -1 || data.Start != 0 || data.End <= 0 || data.Cursor != 0 || len(data.Arrays) != 2 || slices.Contains(data.Arrays, nil) ||
		!slices.Equal(data.Arrays[0].Dims(), []int{1, c.width}) || !slices.Equal(data.Arrays[1].Dims(), []int{1, c.convTail, c.convDim}) {
		return false
	}
	return c.Restore(&engramSnapshot{history: data.Arrays[0], convHistory: data.Arrays[1], offset: data.End}, target)
}

func (c *engramCache) Restore(snapshot cache.Snapshot, target int) bool {
	if snapshot == nil {
		return target == c.offset
	}
	value, ok := snapshot.(*engramSnapshot)
	if !ok || value.offset != target {
		return false
	}
	mlx.Scoped(func() {
		c.setHistory(value.history)
		c.setConvHistory(value.convHistory)
	})
	c.offset = target
	return true
}

func (c *engramCache) Merge(parent, child cache.Snapshot) cache.Snapshot {
	if parent != nil {
		parent.Close()
	}
	return child
}

func (c *engramCache) Split(snapshot cache.Snapshot, _ int) (cache.Snapshot, cache.Snapshot) {
	return nil, snapshot
}

func newEngramSnapshot(history, convHistory *mlx.Array, offset int) *engramSnapshot {
	snapshot := &engramSnapshot{history: history.Clone(), convHistory: convHistory.Clone(), scope: mlx.NewScope(), offset: offset}
	snapshot.scope.Attach(snapshot.history, snapshot.convHistory)
	mlx.AsyncEval(snapshot.history, snapshot.convHistory)
	return snapshot
}

func (s *engramSnapshot) Size() int                    { return s.history.NumBytes() + s.convHistory.NumBytes() }
func (s *engramSnapshot) SetMaterializeHook(func(int)) {}
func (s *engramSnapshot) Close()                       { s.scope.Close() }

// engramState is the history borrowed by PLE, either from one request or from
// several independent owners during a shared decode.
type engramState interface {
	get(*batch.Batch) *mlx.Array
	getConvHistory(*batch.Batch, mlx.DType) *mlx.Array
	put(*batch.Batch, *mlx.Array, *mlx.Array)
}

type engramBatch struct{ rows []*engramCache }

// rowCaches exposes a batched view's per-request rows as cache.Cache for
// packed forwards.
func rowCaches[T cache.Cache](rows []T) []cache.Cache {
	out := make([]cache.Cache, len(rows))
	for i, row := range rows {
		out[i] = row
	}
	return out
}

// RowCaches exposes the per-request engram caches for packed forwards.
func (c *engramBatch) RowCaches() []cache.Cache { return rowCaches(c.rows) }

func (c *engramCache) Batch(owners []cache.Cache) (cache.Layer, error) {
	view := &engramBatch{rows: make([]*engramCache, len(owners))}
	for i, owner := range owners {
		row, ok := owner.(*engramCache)
		if !ok || row.width != c.width || row.convTail != c.convTail || row.convDim != c.convDim || row.eosID != c.eosID {
			return nil, fmt.Errorf("incompatible Engram cache in row %d", i)
		}
		view.rows[i] = row
	}
	return view, nil
}

func (c *engramBatch) State() []*mlx.Array {
	var arrays []*mlx.Array
	for _, row := range c.rows {
		arrays = append(arrays, row.State()...)
	}
	return arrays
}

func (c *engramBatch) get(b *batch.Batch) *mlx.Array {
	histories := make([]*mlx.Array, len(c.rows))
	for i, row := range c.rows {
		histories[i] = row.get(b.Row(i))
	}
	joined := mlx.Concatenate(histories, 0)
	// The host-side n-gram hash reads the joined history's values; keep it
	// materialized so that read is a copy, not a device wait.
	mlx.AsyncEval(joined)
	return joined
}

func (c *engramBatch) getConvHistory(b *batch.Batch, dtype mlx.DType) *mlx.Array {
	histories := make([]*mlx.Array, len(c.rows))
	for i, row := range c.rows {
		histories[i] = row.getConvHistory(b.Row(i), dtype)
	}
	return mlx.Concatenate(histories, 0)
}

func (c *engramBatch) put(b *batch.Batch, inputIDs, convInput *mlx.Array) {
	if b.InputIDs.Dim(0) != len(c.rows) || len(b.SeqQueryLens) != len(c.rows) {
		panic("Engram batch row count does not match cache owners")
	}
	for _, n := range b.SeqQueryLens {
		if int(n) != b.InputIDs.Dim(1) {
			panic("Engram batch requires unpadded query rows")
		}
	}
	for i, row := range c.rows {
		row.put(b.Row(i), inputIDs.Slice(mlx.Slice(i, i+1), mlx.Slice()), convInput.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()))
	}
}
