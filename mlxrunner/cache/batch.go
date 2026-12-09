package cache

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Batcher adapts model-specific cache state to a shared forward. Batch
// must validate every row before returning, without mutating any owner. The
// returned Layer borrows the owners and does not manage their lifetime.
type Batcher interface {
	Batch([]Cache) (Layer, error)
}

// Batch borrows one cache bundle per request for a forward over the rows of
// one input. A row whose query length is less than the input's width is
// padded at its end: its caches take only its live tokens, so each owner
// ends as if it had run its own tokens alone. It neither owns nor rearranges
// the original caches.
// Keep every owner alive until the forward and its state evaluate.
// Rebuild the views when the participating requests or their order changes.
// A single row returns its original layers.
//
// Standard attention and recurrent caches are adapted here. Model-specific
// caches implement Batcher. This validates cache compatibility, not whether a
// model's computation supports multiple rows.
func Batch(rows [][]Cache) ([]Layer, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("cache batch: no rows")
	}
	if len(rows) == 1 {
		return Layers(rows[0]), nil
	}
	for i, row := range rows {
		if len(row) != len(rows[0]) {
			return nil, fmt.Errorf("cache batch: row %d has %d layers, want %d", i, len(row), len(rows[0]))
		}
	}
	layers := make([]Layer, len(rows[0]))
	seen := make(map[Cache]bool)
	for l, first := range rows[0] {
		view := batchedLayer{rows: make([]Cache, len(rows))}
		for i, row := range rows {
			c := row[l]
			var compatible bool
			switch a := first.(type) {
			case nil:
				compatible = c == nil
			case *KVCache:
				_, compatible = c.(*KVCache)
			case *RotatingKVCache:
				b, ok := c.(*RotatingKVCache)
				compatible = ok && a.maxSize == b.maxSize
			case *RecurrentCache:
				b, ok := c.(*RecurrentCache)
				compatible = ok && a.convTail == b.convTail && a.convDim == b.convDim &&
					a.numVHeads == b.numVHeads && a.headVDim == b.headVDim && a.headKDim == b.headKDim
			case Batcher:
				compatible = true // The model validates its rows below.
			default:
				return nil, fmt.Errorf("cache batch: unsupported layer %d cache %T", l, first)
			}
			if !compatible {
				return nil, fmt.Errorf("cache batch: incompatible row %d layer %d cache %T (first %T)", i, l, c, first)
			}
			if c != nil {
				if seen[c] {
					return nil, fmt.Errorf("cache batch: reused cache owner in row %d layer %d", i, l)
				}
				seen[c] = true
			}
			view.rows[i] = c
		}
		switch first := first.(type) {
		case *KVCache, *RotatingKVCache:
			layers[l] = &attentionBatch{view}
		case *RecurrentCache:
			layers[l] = &recurrentBatch{batchedLayer: view}
		case Batcher:
			var err error
			layers[l], err = first.Batch(view.rows)
			if err != nil {
				return nil, fmt.Errorf("cache batch: layer %d: %w", l, err)
			}
		}
	}
	return layers, nil
}

type batchedLayer struct {
	rows []Cache
}

func (c *batchedLayer) State() []*mlx.Array {
	var state []*mlx.Array
	for _, row := range c.rows {
		state = append(state, row.State()...)
	}
	return state
}

func (c *batchedLayer) check(b *batch.Batch) {
	if b.InputIDs.Dim(0) != len(c.rows) || b.InputIDs.Dim(1) < 1 ||
		len(b.SeqOffsets) != len(c.rows) || len(b.SeqQueryLens) != len(c.rows) {
		panic("cache batch: expected equal-length query rows")
	}
	for _, n := range b.SeqQueryLens {
		if n < 1 || int(n) > b.InputIDs.Dim(1) {
			panic("cache batch: query length outside the input width")
		}
	}
}

// padded reports whether any row of b ends in padding.
func padded(b *batch.Batch) bool {
	for _, n := range b.SeqQueryLens {
		if int(n) != b.InputIDs.Dim(1) {
			return true
		}
	}
	return false
}

// liveRow is row i of b without its padding.
func liveRow(b *batch.Batch, i int) *batch.Batch {
	n := int(b.SeqQueryLens[i])
	if n == b.InputIDs.Dim(1) {
		return b.Row(i)
	}
	return &batch.Batch{
		InputIDs:     b.InputIDs.Slice(mlx.Slice(i, i+1), mlx.Slice(0, n)),
		SeqOffsets:   b.SeqOffsets[i : i+1],
		SeqQueryLens: b.SeqQueryLens[i : i+1],
	}
}

type attentionBatch struct{ batchedLayer }

func (c *attentionBatch) Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	c.check(b)
	if keys.Dim(0) != len(c.rows) || values.Dim(0) != len(c.rows) || keys.Dim(2) != b.InputIDs.Dim(1) || values.Dim(2) != b.InputIDs.Dim(1) {
		panic("cache batch: key/value shape does not match query rows")
	}
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		var k, v *mlx.Array
		n := int(b.SeqQueryLens[i])
		if row.Offset() == 0 && keys.Dim(2) > 1 {
			// An empty cache may retain its first prompt directly. Give it
			// its own row so a snapshot cannot pin the entire batch.
			index := mlx.FromValues([]int32{int32(i)}, 1)
			k, v = keys.TakeAxis(index, 0), values.TakeAxis(index, 0)
			if n < keys.Dim(2) {
				k = k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
				v = v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
			}
		} else {
			k = keys.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
			v = values.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
		}
		histories[i] = row.(Attention).Update(liveRow(b, i), k, v)
	}
	if padded(b) {
		return nn.NewLiveRowKVHistory(histories)
	}
	return nn.NewRowKVHistory(histories)
}

func (c *attentionBatch) View(b *batch.Batch) *nn.KVHistory {
	c.check(b)
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		histories[i] = row.(Attention).View(liveRow(b, i))
	}
	if padded(b) {
		return nn.NewLiveRowKVHistory(histories)
	}
	return nn.NewRowKVHistory(histories)
}

type recurrentBatch struct {
	batchedLayer

	// joinedDelta is the delta state Get returned and rowDeltas the rows'
	// own: a Put that writes joinedDelta back unchanged keeps rowDeltas, so
	// a layer that never updates its delta state never runs the join.
	joinedDelta *mlx.Array
	rowDeltas   []*mlx.Array

	// lens are the rows' live lengths in the forward Get began, when some
	// row is padded.
	lens []int32
}

func (c *recurrentBatch) Get(b *batch.Batch, dtype mlx.DType) *nn.RecurrentHistory {
	c.check(b)
	c.lens = nil
	if padded(b) {
		c.lens = b.SeqQueryLens
	}
	conv, delta := make([]*mlx.Array, len(c.rows)), make([]*mlx.Array, len(c.rows))
	for i, row := range c.rows {
		h := row.(Recurrent).Get(b.Row(i), dtype)
		conv[i], delta[i] = h.ConvState(), h.DeltaState()
	}
	c.rowDeltas = delta
	if joinedConv, joinedDelta := c.previous(dtype); joinedConv != nil {
		c.joinedDelta = joinedDelta
		return nn.NewRecurrentHistory(joinedConv, joinedDelta)
	}
	if zzFakeStack { // PROBE: timing upper bound only
		c.joinedDelta = zzFake(delta[0], len(c.rows))
		return nn.NewRecurrentHistory(zzFake(conv[0], len(c.rows)), c.joinedDelta)
	}
	c.joinedDelta = stackRows(delta)
	return nn.NewRecurrentHistory(stackRows(conv), c.joinedDelta)
}

func (c *recurrentBatch) SnapshotSplits(forwardLen int) []int {
	var splits []int
	for i, row := range c.rows {
		n := forwardLen
		if c.lens != nil {
			// A padded row ends at its live length.
			n = int(c.lens[i])
			if n < forwardLen {
				splits = append(splits, n)
			}
		}
		splits = append(splits, row.(Recurrent).SnapshotSplits(n)...)
	}
	slices.Sort(splits)
	return slices.Compact(splits)
}

func (c *recurrentBatch) Put(b *batch.Batch, convStates, deltaStates []*mlx.Array) {
	c.check(b)
	n := b.InputIDs.Dim(1)
	boundaries := append(c.SnapshotSplits(n), n)
	if len(convStates) != len(boundaries) || len(deltaStates) != len(boundaries) {
		panic("cache batch: recurrent states do not match snapshot boundaries")
	}
	for i := range boundaries {
		if convStates[i].Dim(0) != len(c.rows) || deltaStates[i].Dim(0) != len(c.rows) {
			panic("cache batch: recurrent state row count does not match caches")
		}
	}
	last := len(boundaries) - 1
	// Small states stay views of the batched states, which the next batched
	// Get then reuses; larger ones are copied out so that no owner retains
	// its peers' states.
	views := rowBytes(convStates[last])+rowBytes(deltaStates[last]) <= batchedRecurrentViewBytes && c.lens == nil
	var group *recurrentGroup
	if views {
		group = &recurrentGroup{rows: len(c.rows)}
	}
	for i, row := range c.rows {
		owner := row.(Recurrent)
		live := int(b.SeqQueryLens[i])
		wanted := append(owner.SnapshotSplits(live), live)
		conv, delta := make([]*mlx.Array, len(wanted)), make([]*mlx.Array, len(wanted))
		var index *mlx.Array
		if !views {
			index = mlx.FromValues([]int32{int32(i)}, 1)
		}
		for j, boundary := range wanted {
			at, _ := slices.BinarySearch(boundaries, boundary)
			if deltaStates[at] == c.joinedDelta && c.joinedDelta != nil && len(c.rowDeltas) == len(c.rows) {
				delta[j] = c.rowDeltas[i]
			} else if views {
				delta[j] = deltaStates[at].Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
			} else {
				delta[j] = deltaStates[at].TakeAxis(index, 0)
			}
			if views {
				conv[j] = convStates[at].Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
			} else {
				conv[j] = convStates[at].TakeAxis(index, 0)
			}
		}
		owner.Put(liveRow(b, i), conv, delta)
		if recurrent, ok := owner.(*RecurrentCache); ok && group != nil {
			recurrent.setBatched(group, i, convStates[last], deltaStates[last])
		}
	}
}

// batchedRecurrentViewBytes bounds the per-row recurrent state that a batched
// Put leaves as views of the batched states. Short convolution states fit;
// gated-delta states are copied out.
const batchedRecurrentViewBytes = 64 << 10

func rowBytes(a *mlx.Array) int {
	if a.Dim(0) == 0 {
		return 0
	}
	return a.NumBytes() / a.Dim(0)
}

// previous returns the batched states of the last batched Put when every
// row's live state is still its row of them, in this order, and nils
// otherwise.
func (c *recurrentBatch) previous(dtype mlx.DType) (conv, delta *mlx.Array) {
	var group *recurrentGroup
	for i, row := range c.rows {
		owner, ok := row.(*RecurrentCache)
		if !ok {
			return nil, nil
		}
		b := owner.current()
		if b == nil || b.row != i || (group != nil && b.group != group) {
			zzPrevMiss(owner, b, i, group) // PROBE
			return nil, nil
		}
		group = b.group
	}
	if group == nil || group.rows != len(c.rows) {
		return nil, nil
	}
	first := c.rows[0].(*RecurrentCache).batched
	if first.conv.DType() != dtype {
		return nil, nil
	}
	// New handles in the caller's scope: the next Put discards the record's.
	return first.conv.Clone(), first.delta.Clone()
}
