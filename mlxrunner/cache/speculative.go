package cache

import (
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// RecurrentReplay is available only inside a speculative verification batch.
// Ordinary cache writes and persistent snapshots retain their existing contract.
type RecurrentReplay interface {
	Recurrent
	// PutReplay defers one forward's recurrence: the conv window — the
	// [rows, convTail + L, convDim] rows the causal conv read, prior state
	// first — the forward-end delta state, and the scan inputs. The forward
	// runs unsegmented; resolve reconstructs each row's boundary conv tail
	// from the window instead of the forward capturing one per boundary.
	PutReplay(b *batch.Batch, window *mlx.Array, end *mlx.Array, inputs nn.GatedDeltaReplay)
}

// PackedRecurrentReplay is available inside a packed speculative verification
// batch, whose requests' rows share one forward but run separate scans: each
// request's recurrent inputs defer together with the batch and resolve with it.
type PackedRecurrentReplay interface {
	Recurrent
	PutReplayRows(b *batch.Batch, windows []*mlx.Array, ends []*mlx.Array, inputs []nn.GatedDeltaReplay)
}

// SpeculativeBatch owns deferred recurrent inputs until acceptance selects each
// row's exact storage offset. Resolve installs ordinary live states; Close only
// releases these transient inputs. It never publishes recipe snapshots.
type SpeculativeBatch struct {
	Layers    []Layer
	scope     *mlx.Scope
	recurrent []*speculativeRecurrent
	resolved  bool
}

// NewSpeculativeBatch wraps the batch's recurrent layers, including the plain
// singleton a one-request round carries: every round then defers through the
// same interface whether it verifies alone or shared. Attention-only batches
// need no wrapper and return nil.
func NewSpeculativeBatch(layers []Layer) *SpeculativeBatch {
	s := &SpeculativeBatch{Layers: slices.Clone(layers), scope: mlx.NewScope()}
	for i, layer := range layers {
		var view *recurrentBatch
		var single *RecurrentCache
		switch recurrent := layer.(type) {
		case *recurrentBatch:
			view = recurrent
		case *RecurrentCache:
			view, single = &recurrentBatch{batchedLayer{rows: []Cache{recurrent}}}, recurrent
		}
		if view != nil {
			wrapped := &speculativeRecurrent{recurrentBatch: view, single: single, batch: s}
			s.Layers[i] = wrapped
			s.recurrent = append(s.recurrent, wrapped)
		}
	}
	if len(s.recurrent) == 0 {
		s.Close()
		return nil
	}
	return s
}

// State returns the deferred layers' arrays still to evaluate: before Resolve,
// the forward-end states the forward's outputs do not cover; after it, the
// states Resolve installed. Layers that captured per-token snapshots instead
// are left out, since a rollback reads only one of them.
func (s *SpeculativeBatch) State() []*mlx.Array {
	if s == nil {
		return nil
	}
	var state []*mlx.Array
	for _, c := range s.recurrent {
		if c.window == nil && len(c.deferred) == 0 && c.convPrior == nil {
			continue
		}
		if !s.resolved {
			// A deferred convolution's inputs are the forward's own.
			if c.convPrior == nil {
				state = append(state, c.State()...)
			}
			continue
		}
		for _, row := range c.rows {
			owner := row.(*RecurrentCache)
			state = append(state, owner.convState, owner.deltaState)
		}
	}
	return state
}

func (s *SpeculativeBatch) keep(a *mlx.Array) *mlx.Array {
	a = a.Clone()
	s.scope.Attach(a)
	return a
}

func (s *SpeculativeBatch) Close() {
	if s != nil {
		s.scope.Close()
	}
}

type speculativeRecurrent struct {
	*recurrentBatch
	// single is the cache a one-request round wraps. Only the deferral needs
	// the wrapper, so its ordinary reads and writes go straight to the cache.
	single *RecurrentCache
	batch  *SpeculativeBatch
	inputs *nn.GatedDeltaReplay
	window *mlx.Array
	end    *mlx.Array
	starts []int
	// boundaries holds the forward's boundary offsets relative to its start —
	// the rollback points acceptance may select — retained as metadata even
	// though the deferred forward captures no per-boundary state.
	boundaries []int
	// deferred holds a packed forward's per-request scans, one entry per batch
	// row, when the requests' rows ran separately.
	deferred []*deferredRow
	// convPrior and convInputs are a deferred convolution's prior states and
	// inputs (see ConvDeferrer).
	convPrior, convInputs *mlx.Array
}

// ConvDeferrer is implemented by speculative-batch layers that can select a
// convolution-only recurrence's states after acceptance. DeferConv records
// the prior states [rows, tail, width] and the forward's inputs [rows, tokens,
// width] in place of a Put; resolve takes each row's tail of [prior; x] at its
// accepted boundary. It reports false if the layer cannot defer; the caller
// then Puts as usual.
type ConvDeferrer interface {
	DeferConv(b *batch.Batch, prior, x *mlx.Array) bool
}

// supplied reports whether the forward already deferred its recurrence.
func (c *speculativeRecurrent) supplied() bool {
	return c.window != nil || len(c.deferred) > 0 || c.convPrior != nil
}

// DeferConv defers a convolution-only forward. See ConvDeferrer.
func (c *speculativeRecurrent) DeferConv(b *batch.Batch, prior, x *mlx.Array) bool {
	c.check(b)
	if c.supplied() || c.batch.resolved || b.Packed() ||
		prior == nil || x == nil || prior.NumDims() != 3 || x.NumDims() != 3 ||
		prior.Dim(0) != len(c.rows) || x.Dim(0) != len(c.rows) || prior.Dim(2) != x.Dim(2) ||
		prior.DType() != x.DType() || prior.Dim(1) == 0 {
		return false
	}
	n := b.InputIDs.Dim(1)
	if x.Dim(1) != n || slices.ContainsFunc(b.SeqQueryLens, func(l int32) bool { return int(l) != n }) {
		return false
	}
	for _, row := range c.rows {
		if owner, ok := row.(*RecurrentCache); !ok || owner.convState == nil {
			return false
		}
	}
	c.starts = make([]int, len(c.rows))
	for i, owner := range c.rows {
		c.starts[i] = owner.Offset()
		if c.starts[i] != int(b.SeqOffsets[i]) {
			panic("speculative recurrence: input offset does not match owner")
		}
	}
	c.boundaries = append(c.recurrentBatch.SnapshotSplits(n), n)
	c.convPrior, c.convInputs = c.batch.keep(prior), c.batch.keep(x)
	return true
}

// deferredRow is one request's deferred scan inside a packed forward: its conv
// window, its forward-end delta state, and its inputs. boundaries holds the
// row's rollback points relative to its own forward start.
type deferredRow struct {
	inputs     *nn.GatedDeltaReplay
	window     *mlx.Array
	end        *mlx.Array
	boundaries []int
}

func (c *speculativeRecurrent) Get(b *batch.Batch, dtype mlx.DType) *nn.RecurrentHistory {
	if c.single != nil {
		return c.single.Get(b, dtype)
	}
	return c.recurrentBatch.Get(b, dtype)
}

func (c *speculativeRecurrent) Put(b *batch.Batch, convStates, deltaStates []*mlx.Array) {
	if c.single != nil {
		c.single.Put(b, convStates, deltaStates)
		return
	}
	c.recurrentBatch.Put(b, convStates, deltaStates)
}

// PutReplay defers one shared forward's recurrence. See RecurrentReplay.
func (c *speculativeRecurrent) PutReplay(b *batch.Batch, window *mlx.Array, end *mlx.Array, inputs nn.GatedDeltaReplay) {
	c.check(b)
	if b.Packed() {
		panic("speculative recurrence: packed rows defer per row")
	}
	if c.supplied() || c.batch.resolved {
		panic("speculative recurrence: forward already supplied")
	}
	n := b.InputIDs.Dim(1)
	for _, length := range b.SeqQueryLens {
		if int(length) != n {
			panic("speculative recurrence: deferred rows must be unpadded")
		}
	}
	c.boundaries = append(c.recurrentBatch.SnapshotSplits(n), n)
	if window.Dim(0) != len(c.rows) || window.Dim(1) < n || end.Dim(0) != len(c.rows) {
		panic("speculative recurrence: window or end states do not match rows")
	}
	c.starts = make([]int, len(c.rows))
	for i, owner := range c.rows {
		c.starts[i] = owner.Offset()
		if c.starts[i] != int(b.SeqOffsets[i]) {
			panic("speculative recurrence: input offset does not match owner")
		}
	}
	// The replay inputs are borrowed for one forward; the batch keeps every
	// handle it reads at resolve.
	inputs.Packed, inputs.BA = c.batch.keep(inputs.Packed), c.batch.keep(inputs.BA)
	inputs.DtBias, inputs.AExp = c.batch.keep(inputs.DtBias), c.batch.keep(inputs.AExp)
	inputs.Prior = c.batch.keep(inputs.Prior)
	inputs.ValidLengths = slices.Clone(inputs.ValidLengths)
	c.inputs, c.window, c.end = &inputs, c.batch.keep(window), c.batch.keep(end)
}

// PutReplayRows defers one multi-request forward's per-request scans: row i's
// conv window, its forward-end delta state, and its scan inputs. Each entry
// matches the row's own solo forward. Used for packed verifies and for
// equal-length rectangular verifies that isolate recurrence per request.
func (c *speculativeRecurrent) PutReplayRows(b *batch.Batch, windows []*mlx.Array, ends []*mlx.Array, inputs []nn.GatedDeltaReplay) {
	c.check(b)
	if c.supplied() || c.batch.resolved {
		panic("speculative recurrence: forward already supplied")
	}
	if len(windows) != len(c.rows) || len(ends) != len(c.rows) || len(inputs) != len(c.rows) {
		panic("speculative recurrence: boundary states do not match rows")
	}
	c.deferred = make([]*deferredRow, len(c.rows))
	for i, owner := range c.rows {
		row := &deferredRow{}
		c.deferred[i] = row
		length := int(b.SeqQueryLens[i])
		if length < 2 {
			panic("speculative recurrence: deferred rows must be unpadded")
		}
		if b.Packed() {
			if b.InputIDs.Dim(1) < length {
				panic("speculative recurrence: deferred rows must be unpadded")
			}
		} else if b.InputIDs.Dim(1) != length {
			panic("speculative recurrence: deferred rows must be unpadded")
		}
		row.boundaries = append(owner.(Recurrent).SnapshotSplits(length), length)
		if windows[i].Dim(1) < length || owner.Offset() != int(b.SeqOffsets[i]) {
			panic("speculative recurrence: window does not match rows")
		}
		inputs[i].Packed, inputs[i].BA = c.batch.keep(inputs[i].Packed), c.batch.keep(inputs[i].BA)
		inputs[i].DtBias, inputs[i].AExp = c.batch.keep(inputs[i].DtBias), c.batch.keep(inputs[i].AExp)
		inputs[i].Prior = c.batch.keep(inputs[i].Prior)
		inputs[i].ValidLengths = slices.Clone(inputs[i].ValidLengths)
		row.inputs, row.window, row.end = &inputs[i], c.batch.keep(windows[i]), c.batch.keep(ends[i])
	}
}

func (c *speculativeRecurrent) State() []*mlx.Array {
	if !c.batch.resolved {
		var state []*mlx.Array
		// The forward-end delta states are the only deferred arrays the
		// forward's own outputs do not cover: the rest of the deferral — the
		// conv window, the scan's packed inputs — are dependencies of the
		// logits the round reads, so the forward's eval computes them without
		// folding each one in as a root.
		if c.end != nil {
			state = append(state, c.end)
		}
		for _, row := range c.deferred {
			if row.end != nil {
				state = append(state, row.end)
			}
		}
		if state != nil {
			return state
		}
	}
	return c.recurrentBatch.State()
}

// convTailAt returns row i's conv state at boundary n of a retained conv
// window: the trailing convTail window rows through n — the same tail the
// forward's segmented conv captures at that boundary, reconstructed only for
// the rows acceptance keeps.
func convTailAt(window *mlx.Array, i, n, convTail int) *mlx.Array {
	tail := mlx.SliceStartStop(window,
		[]int32{int32(i), int32(n), 0},
		[]int32{int32(i + 1), int32(n + convTail), int32(window.Dim(2))})
	return mlx.Contiguous(tail, false)
}

// Resolve builds at most one replay per deferred layer — one shared pass, or
// one per packed row — then installs the selected states together. No owner
// changes while the result graphs are built.
func (s *SpeculativeBatch) Resolve(offsets []int) {
	if s == nil {
		return
	}
	if s.resolved {
		panic("speculative recurrence: batch already resolved")
	}
	for _, c := range s.recurrent {
		if !c.supplied() { // An ordinary Put, including other recurrent models.
			continue
		}
		if len(offsets) != len(c.rows) {
			panic("speculative recurrence: selected offsets do not match rows")
		}
		if c.convPrior != nil {
			for i, offset := range offsets {
				n := offset - c.starts[i]
				if n < 0 || n > c.convInputs.Dim(1) || (n != 0 && !slices.Contains(c.boundaries, n)) {
					panic("speculative recurrence: selected offset is not a boundary")
				}
			}
			continue
		}
		if c.window == nil {
			// A packed forward deferred each row on its own, so each row's
			// start and boundaries are its own.
			for i, owner := range c.rows {
				n := offsets[i] - owner.Offset()
				if n < 0 || n > c.deferred[i].inputs.Packed.Dim(1) || (n != 0 && !slices.Contains(c.deferred[i].boundaries, n)) {
					panic("speculative recurrence: selected offset is not a boundary")
				}
			}
			continue
		}
		for i, offset := range offsets {
			n := offset - c.starts[i]
			if n < 0 || n > c.inputs.Packed.Dim(1) || (n != 0 && !slices.Contains(c.boundaries, n)) {
				panic("speculative recurrence: selected offset is not a boundary")
			}
		}
	}
	mlx.Scoped(func() {
		var states []selectedState
		var convs []*speculativeRecurrent
		for _, c := range s.recurrent {
			if c.convPrior != nil {
				convs = append(convs, c)
				continue
			}
			if c.window != nil {
				L := c.inputs.Packed.Dim(1)
				convTail := c.window.Dim(1) - L
				prefixes := make([]int32, len(c.rows))
				interior := false
				for i, offset := range offsets {
					prefixes[i] = int32(offset - c.starts[i])
					interior = interior || (prefixes[i] > 0 && int(prefixes[i]) < L)
				}
				var replay *mlx.Array
				if interior {
					replay = c.inputs.Replay(prefixes)
				}
				for i := range c.rows {
					n := int(prefixes[i])
					if n == 0 {
						continue // Keep the original state and its compaction requirement.
					}
					owner := c.rows[i].(*RecurrentCache)
					conv := convTailAt(c.window, i, n, convTail)
					state := replay
					if n == L {
						state = c.end
					}
					delta := state.TakeAxis(mlx.FromValues([]int32{int32(i)}, 1), 0)
					states = append(states, selectedState{owner, conv, delta, offsets[i]})
				}
				continue
			}
			for i, row := range c.deferred {
				L := row.inputs.Packed.Dim(1)
				convTail := row.window.Dim(1) - L
				owner := c.rows[i].(*RecurrentCache)
				n := offsets[i] - owner.Offset()
				if n == 0 {
					continue
				}
				conv := convTailAt(row.window, 0, n, convTail)
				state := row.end
				if n < L {
					state = row.inputs.Replay([]int32{int32(n)})
				}
				states = append(states, selectedState{owner, conv, state, offsets[i]})
			}
		}
		states = append(states, selectConvs(convs, offsets)...)
		for _, state := range states {
			state.install()
		}
	})
	s.resolved = true
}

// selectedState is an owner's state after its accepted inputs.
type selectedState struct {
	owner       *RecurrentCache
	conv, delta *mlx.Array // a nil delta keeps the owner's
	offset      int
}

func (s selectedState) install() {
	c := s.owner
	c.convState = c.setState(c.convState, s.conv)
	if s.delta != nil {
		c.deltaState = c.setState(c.deltaState, s.delta)
	}
	c.offset, c.needsCompact = s.offset, false
}

// selectConvs selects each deferred convolution's row states after the
// accepted inputs, for every layer in a few launches. A row that accepted
// nothing keeps its state. The states are views into their layer's selection
// of rows*tail*width values.
func selectConvs(convs []*speculativeRecurrent, offsets []int) []selectedState {
	if len(convs) == 0 {
		return nil
	}
	prefixes := make([]int32, len(offsets))
	for i, offset := range offsets {
		prefixes[i] = int32(offset - convs[0].starts[i])
	}
	prior, x := make([]*mlx.Array, len(convs)), make([]*mlx.Array, len(convs))
	for i, c := range convs {
		if !slices.Equal(c.starts, convs[0].starts) {
			panic("speculative recurrence: deferred layers disagree on row offsets")
		}
		prior[i], x[i] = c.convPrior, c.convInputs
	}
	selected := selectConvStates(prior, x, prefixes)
	if selected == nil { // The kernels cannot run here.
		selected = sliceConvStates(prior, x, prefixes)
	}
	var states []selectedState
	for l, c := range convs {
		for i, row := range c.rows {
			if prefixes[i] == 0 {
				continue
			}
			conv := selected[l].Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
			states = append(states, selectedState{row.(*RecurrentCache), conv, nil, offsets[i]})
		}
	}
	return states
}
