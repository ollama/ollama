package cache

import (
	"slices"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// RecurrentReplay is available only inside a speculative verification batch.
// Ordinary cache writes and persistent snapshots retain their existing contract.
type RecurrentReplay interface {
	Recurrent
	PutReplay(*batch.Batch, []*mlx.Array, *mlx.Array, nn.GatedDeltaReplay)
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

// NewSpeculativeBatch wraps the recurrent layers of a verification batch:
// batched layers, or one request's own recurrent caches as one-row batches, so
// a single request defers its states the same way. An attention-only batch
// needs no wrapper and returns nil.
func NewSpeculativeBatch(layers []Layer) *SpeculativeBatch {
	s := &SpeculativeBatch{Layers: slices.Clone(layers), scope: mlx.NewScope()}
	for i, layer := range layers {
		recurrent, ok := layer.(*recurrentBatch)
		if c, single := layer.(*RecurrentCache); single {
			recurrent, ok = &recurrentBatch{batchedLayer: batchedLayer{rows: []Cache{c}}}, true
		}
		if ok {
			wrapped := &speculativeRecurrent{recurrentBatch: recurrent, batch: s}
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
	batch      *SpeculativeBatch
	inputs     *nn.GatedDeltaReplay
	conv       []*mlx.Array
	end        *mlx.Array
	starts     []int
	boundaries []int

	// A deferred convolution keeps the forward's prior states and inputs;
	// acceptance selects each row's state from them (see DeferConv).
	convPrior, convInputs, convDelta *mlx.Array
}

// ConvDeferrer is a convolution-only recurrent layer of a speculative
// verification batch. DeferConv records the batched prior states [rows,
// tail, width] and the forward's inputs [rows, tokens, width] in place of
// the per-boundary states a Put takes; acceptance then selects each row's
// state after its accepted inputs. It reports false when the layer cannot
// defer, and the caller then Puts as usual.
type ConvDeferrer interface {
	DeferConv(b *batch.Batch, prior, x *mlx.Array) bool
}

func (c *speculativeRecurrent) DeferConv(b *batch.Batch, prior, x *mlx.Array) bool {
	c.check(b)
	if c.inputs != nil || c.convPrior != nil || c.batch.resolved || !mlx.MetalIsAvailable() ||
		prior == nil || x == nil || prior.NumDims() != 3 || x.NumDims() != 3 ||
		prior.Dim(0) != len(c.rows) || x.Dim(0) != len(c.rows) || prior.Dim(2) != x.Dim(2) ||
		prior.DType() != x.DType() || prior.Dim(1) == 0 || c.joinedDelta == nil {
		return false
	}
	n := b.InputIDs.Dim(1)
	if x.Dim(1) != n {
		return false
	}
	starts := make([]int, len(c.rows))
	for i, row := range c.rows {
		owner, ok := row.(*RecurrentCache)
		if !ok || owner.convState == nil {
			return false
		}
		starts[i] = owner.Offset()
		if starts[i] != int(b.SeqOffsets[i]) {
			panic("speculative recurrence: input offset does not match owner")
		}
	}
	c.starts = starts
	c.boundaries = make([]int, n)
	for i := range c.boundaries {
		c.boundaries[i] = i + 1
	}
	c.convPrior, c.convInputs = c.batch.keep(prior), c.batch.keep(x)
	c.convDelta = c.batch.keep(c.joinedDelta)
	return true
}

func (c *speculativeRecurrent) deferred() bool {
	return (c.inputs != nil || c.convPrior != nil) && !c.batch.resolved
}

func (c *speculativeRecurrent) PutReplay(b *batch.Batch, conv []*mlx.Array, end *mlx.Array, inputs nn.GatedDeltaReplay) {
	c.check(b)
	if c.inputs != nil || c.batch.resolved {
		panic("speculative recurrence: forward already supplied")
	}
	n := b.InputIDs.Dim(1)
	c.boundaries = append(c.SnapshotSplits(n), n)
	if len(conv) != len(c.boundaries) || end.Dim(0) != len(c.rows) {
		panic("speculative recurrence: boundary states do not match rows")
	}
	c.starts = make([]int, len(c.rows))
	for i, owner := range c.rows {
		c.starts[i] = owner.Offset()
		if c.starts[i] != int(b.SeqOffsets[i]) {
			panic("speculative recurrence: input offset does not match owner")
		}
	}
	inputs.Packed, inputs.BA = c.batch.keep(inputs.Packed), c.batch.keep(inputs.BA)
	inputs.DtBias, inputs.AExp = c.batch.keep(inputs.DtBias), c.batch.keep(inputs.AExp)
	inputs.Prior = c.batch.keep(inputs.Prior)
	inputs.ValidLengths = slices.Clone(inputs.ValidLengths)
	c.inputs, c.end = &inputs, c.batch.keep(end)
	for _, state := range conv {
		c.conv = append(c.conv, c.batch.keep(state))
	}
}

func (c *speculativeRecurrent) State() []*mlx.Array {
	if c.deferred() {
		panic("speculative recurrence: resolve before requesting state")
	}
	return c.recurrentBatch.State()
}

// ForwardState returns the states a verification forward wrote that do not
// wait on acceptance: every state except a deferred replay's.
func ForwardState(layer Layer) []*mlx.Array {
	if c, ok := layer.(*speculativeRecurrent); ok && c.deferred() {
		return nil
	}
	return layer.State()
}

// Resolve builds at most one replay per deferred layer, then installs the
// selected states together. No owner changes while the result graphs are built.
func (s *SpeculativeBatch) Resolve(offsets []int) {
	if s == nil {
		return
	}
	if s.resolved {
		panic("speculative recurrence: batch already resolved")
	}
	for _, c := range s.recurrent {
		if c.inputs == nil && c.convPrior == nil { // An ordinary Put, including other recurrent models.
			continue
		}
		if len(offsets) != len(c.rows) {
			panic("speculative recurrence: selected offsets do not match rows")
		}
		inputs := c.convInputs
		if c.inputs != nil {
			inputs = c.inputs.Packed
		}
		for i, offset := range offsets {
			n := offset - c.starts[i]
			if n < 0 || n > inputs.Dim(1) || (n != 0 && !slices.Contains(c.boundaries, n)) {
				panic("speculative recurrence: selected offset is not a boundary")
			}
		}
	}
	mlx.Scoped(func() {
		type selected struct {
			owner       *RecurrentCache
			conv, delta *mlx.Array
			offset      int
		}
		var states []selected
		var convs []*speculativeRecurrent
		for _, c := range s.recurrent {
			if c.convPrior != nil {
				convs = append(convs, c)
				continue
			}
			if c.inputs == nil {
				continue
			}
			L := c.inputs.Packed.Dim(1)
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
			for i, row := range c.rows {
				n := int(prefixes[i])
				if n == 0 {
					continue // Keep the original state and its compaction requirement.
				}
				owner := row.(*RecurrentCache)
				index := mlx.FromValues([]int32{int32(i)}, 1)
				at, _ := slices.BinarySearch(c.boundaries, n)
				conv := c.conv[at].TakeAxis(index, 0)
				state := replay
				if n == L {
					state = c.end
				}
				delta := state.TakeAxis(index, 0)
				states = append(states, selected{owner, conv, delta, offsets[i]})
			}
		}
		zzT := time.Now() // PROBE
		resolveConvs(convs, offsets)
		zzResolveTime(time.Since(zzT), len(convs)) // PROBE
		for _, state := range states {
			c := state.owner
			c.convState = c.setState(c.convState, state.conv)
			c.deltaState = c.setState(c.deltaState, state.delta)
			c.offset, c.needsCompact = state.offset, false
		}
	})
	s.resolved = true
}

// resolveConvs installs each deferred convolution's rows: their states
// after the accepted inputs, selected for every layer in a few launches. The
// owners keep their rows as views of their layer's selection, so the next
// batched Get of the same rows reuses it without stacking them.
func resolveConvs(convs []*speculativeRecurrent, offsets []int) {
	if len(convs) == 0 {
		return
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
	if selected == nil {
		panic("speculative recurrence: convolution state selection failed")
	}
	for l, c := range convs {
		group := newRecurrentGroup(selected[l], c.convDelta)
		for i, row := range c.rows {
			owner := row.(*RecurrentCache)
			// Drop the previous batched record first: its views of an
			// earlier round's states must not survive as this round's.
			owner.forgetBatched()
			owner.convState = owner.setState(owner.convState, sliceRow(selected[l], i))
			owner.offset, owner.needsCompact = offsets[i], false
			owner.setBatched(group, i)
		}
	}
}
