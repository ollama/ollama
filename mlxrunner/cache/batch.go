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
	width := b.InputIDs.Dim(1)
	if b.InputIDs.Dim(0) != len(c.rows) || width < 1 ||
		len(b.SeqOffsets) != len(c.rows) || len(b.SeqQueryLens) != len(c.rows) {
		panic("cache batch: expected equal-length query rows")
	}
	for _, n := range b.SeqQueryLens {
		if n < 1 || int(n) > width {
			panic("cache batch: query length outside the input width")
		}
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
		n := int(b.SeqQueryLens[i])
		k := keys.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
		v := values.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
		if row.Offset() == 0 && keys.Dim(2) > 1 {
			// An empty cache may retain its first prompt directly. Give it
			// its own copy so a snapshot cannot pin the entire batch.
			index := mlx.FromValues([]int32{0}, 1)
			k, v = k.TakeAxis(index, 0), v.TakeAxis(index, 0)
		}
		histories[i] = row.(Attention).Update(b.LiveRow(i), k, v)
	}
	return nn.NewLiveRowKVHistory(histories)
}

func (c *attentionBatch) View(b *batch.Batch) *nn.KVHistory {
	c.check(b)
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		histories[i] = row.(Attention).View(b.LiveRow(i))
	}
	return nn.NewLiveRowKVHistory(histories)
}

type recurrentBatch struct {
	batchedLayer

	// joinedDelta is the delta state Get returned and rowDeltas the rows'
	// own: a Put that writes joinedDelta back unchanged keeps rowDeltas, so
	// a layer that never updates its delta state never splits it back out.
	joinedDelta *mlx.Array
	rowDeltas   []*mlx.Array

	// lens are the rows' live lengths in the forward Get began, when some
	// row is padded.
	lens []int32
}

func (c *recurrentBatch) Get(b *batch.Batch, dtype mlx.DType) *nn.RecurrentHistory {
	c.check(b)
	c.lens = nil
	if b.Padded() {
		c.lens = b.SeqQueryLens
	}
	c.rowDeltas = make([]*mlx.Array, len(c.rows))
	if conv, delta := c.previous(dtype); conv != nil {
		for i, row := range c.rows {
			c.rowDeltas[i] = row.(*RecurrentCache).deltaState
		}
		c.joinedDelta = delta
		return nn.NewRecurrentHistory(conv, delta)
	}
	conv := make([]*mlx.Array, len(c.rows))
	for i, row := range c.rows {
		h := row.(Recurrent).Get(b.Row(i), dtype)
		conv[i], c.rowDeltas[i] = h.ConvState(), h.DeltaState()
	}
	c.joinedDelta = stackRows(c.rowDeltas)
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
	if len(c.rows) == 1 {
		// One request's own cache, wrapped for a speculative batch, wants
		// the same boundaries and needs no row copies.
		c.rows[0].(Recurrent).Put(b, convStates, deltaStates)
		return
	}
	last := len(boundaries) - 1
	// Small states stay views of the batched states, which the next batched
	// Get then reuses. Every row is copied out instead when the states are
	// large, a row is padded, or any row captures a snapshot in this forward,
	// so that no owner or snapshot retains its peers' states.
	var group *recurrentGroup
	if !b.Padded() && !c.capturing(n) &&
		rowBytes(convStates[last])+rowBytes(deltaStates[last]) <= batchedRecurrentViewBytes {
		group = newRecurrentGroup(convStates[last], deltaStates[last])
	}
	for i, row := range c.rows {
		owner := row.(*RecurrentCache)
		rowOf := func(a *mlx.Array) *mlx.Array {
			if group != nil {
				return sliceRow(a, i)
			}
			return a.TakeAxis(mlx.FromValues([]int32{int32(i)}, 1), 0)
		}
		live := int(b.SeqQueryLens[i])
		wanted := append(owner.SnapshotSplits(live), live)
		conv, delta := make([]*mlx.Array, len(wanted)), make([]*mlx.Array, len(wanted))
		for j, boundary := range wanted {
			at, _ := slices.BinarySearch(boundaries, boundary)
			conv[j] = rowOf(convStates[at])
			if deltaStates[at] == c.joinedDelta {
				delta[j] = c.rowDeltas[i]
			} else {
				delta[j] = rowOf(deltaStates[at])
			}
		}
		owner.Put(b.LiveRow(i), conv, delta)
		if group != nil {
			owner.setBatched(group, i)
		}
	}
}

// batchedRecurrentViewBytes bounds the per-row recurrent state that a batched
// Put leaves as views of the batched states. Short convolution states fit;
// gated-delta states are copied out.
const batchedRecurrentViewBytes = 64 << 10

func rowBytes(a *mlx.Array) int { return a.NumBytes() / a.Dim(0) }

// sliceRow is a view of row i of a recurrent state, keeping its leading
// dimension.
func sliceRow(a *mlx.Array, i int) *mlx.Array {
	switch a.NumDims() {
	case 3:
		return a.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
	case 4:
		return a.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
	}
	panic(fmt.Sprintf("cache batch: recurrent state has %d dimensions", a.NumDims()))
}

// capturing reports whether a forward of n tokens reaches a snapshot that
// some row has scheduled.
func (c *recurrentBatch) capturing(n int) bool {
	for i, row := range c.rows {
		live := n
		if c.lens != nil {
			live = int(c.lens[i])
		}
		if row.(*RecurrentCache).capturesWithin(live) {
			return true
		}
	}
	return false
}

// previous returns the batched states of the last batched Put when every
// row's live state is still its row of them, in this order, and nils
// otherwise.
func (c *recurrentBatch) previous(dtype mlx.DType) (conv, delta *mlx.Array) {
	first := c.rows[0].(*RecurrentCache).current()
	if first == nil || first.row != 0 {
		return nil, nil
	}
	group := first.group
	for i, row := range c.rows[1:] {
		if b := row.(*RecurrentCache).current(); b == nil || b.group != group || b.row != i+1 {
			return nil, nil
		}
	}
	if group.conv.Dim(0) != len(c.rows) || group.conv.DType() != dtype {
		return nil, nil
	}
	// New handles in the caller's scope: the group may be freed by this
	// forward's Put while the caller still reads them.
	return group.conv.Clone(), group.delta.Clone()
}
