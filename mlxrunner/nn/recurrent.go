package nn

import (
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// RecurrentOption configures a call to CausalConv1D, GatedDelta or Mamba2Scan.
type RecurrentOption func(*recurrentConfig)

// recurrentConfig is the resolved set of inputs supplied via
// RecurrentOption. Exactly one of history or (convState/deltaState)
// must be supplied per call.
type recurrentConfig struct {
	history      *RecurrentHistory
	convState    *mlx.Array
	deltaState   *mlx.Array
	splits       []int
	convSiLU     bool
	preciseDecay bool
}

// WithRecurrentHistory supplies a cache's per-layer view of conv and
// delta state. The cache hides any storage layout (per-row, paged,
// gather/scatter) behind the history.
func WithRecurrentHistory(h *RecurrentHistory) RecurrentOption {
	return func(c *recurrentConfig) { c.history = h }
}

// WithRecurrentState supplies explicit conv and delta state tensors
// for the no-cache path. Each wrapper consumes one of the two — pass
// nil for the unused slot when calling only one wrapper.
func WithRecurrentState(convState, deltaState *mlx.Array) RecurrentOption {
	return func(c *recurrentConfig) {
		c.convState = convState
		c.deltaState = deltaState
	}
}

// WithConvSiLU applies SiLU to the conv output inside CausalConv1D, fused
// into the conv kernel when the conv fits its contract. The scan wrappers
// ignore it, so it can ride a shared option list.
func WithConvSiLU() RecurrentOption {
	return func(c *recurrentConfig) { c.convSiLU = true }
}

// WithPreciseGatedDeltaDecay selects the FP32 decay gate for models trained
// with that recurrence. Other recurrent wrappers ignore this option.
func WithPreciseGatedDeltaDecay() RecurrentOption {
	return func(c *recurrentConfig) { c.preciseDecay = true }
}

// WithSnapshotSplits requests that the scan run in segments cut at the given
// offsets within this forward (0 < offset < L), capturing the recurrent state
// at each boundary. The wrapper returns those per-boundary states to the
// caller. Offsets must be sorted ascending, unique, and strictly interior.
func WithSnapshotSplits(offsets []int) RecurrentOption {
	return func(c *recurrentConfig) { c.splits = offsets }
}

// seg is a half-open token range [start, end) within a forward.
type seg struct{ start, end int32 }

// segmentRanges expands the interior cut offsets into consecutive [a,c) ranges
// covering [0, L). Cuts are assumed sorted, deduped, and strictly interior; an
// empty slice yields a single {0, L} segment.
func segmentRanges(splits []int, L int32) []seg {
	segs := make([]seg, 0, len(splits)+1)
	start := int32(0)
	for _, c := range splits {
		segs = append(segs, seg{start, int32(c)})
		start = int32(c)
	}
	return append(segs, seg{start, L})
}

// sliceSeg slices x to the segment's window [s.start, s.end) along the L axis
// (axis 1), keeping all other axes whole. Works for any rank — [B, L],
// [B, L, H], [B, L, H, D] — so the padding mask and the packed projections
// slice the same L range and stay aligned. Returns nil when x is nil (the
// no-padding-mask fast path). Slicing the full-forward mask this way yields
// the segment's own mask, so masks are built once per forward and reused
// across segments and layers.
func sliceSeg(x *mlx.Array, s seg) *mlx.Array {
	if x == nil {
		return nil
	}
	rank := x.NumDims()
	start := make([]int32, rank)
	stop := make([]int32, rank)
	for d := range rank {
		start[d], stop[d] = 0, int32(x.Dim(d))
	}
	start[1], stop[1] = s.start, s.end
	return mlx.SliceStartStop(x, start, stop)
}

// resolve applies opts and panics if WithRecurrentHistory and
// WithRecurrentState were combined or neither was supplied.
func resolveRecurrentConfig(opts []RecurrentOption) recurrentConfig {
	var cfg recurrentConfig
	for _, opt := range opts {
		opt(&cfg)
	}

	haveHistory := cfg.history != nil
	haveState := cfg.convState != nil || cfg.deltaState != nil
	if haveHistory && haveState {
		panic("WithRecurrentHistory and WithRecurrentState are mutually exclusive")
	}
	if !haveHistory && !haveState {
		panic("no recurrent state supplied (use WithRecurrentHistory or WithRecurrentState)")
	}

	return cfg
}

// CausalConv1D runs a depthwise causal 1D convolution with recurrent
// state management. Prepends the prior conv state along axis 1 and runs
// the conv over the combined window.
//
// Shapes: input [B, L, D]; prior state [B, convTail, D]; output
// [B, L, D] (the causal conv strips the prepended state).
//
// Prior state comes from exactly one of WithRecurrentHistory (cache
// path) or WithRecurrentState (no-cache path).
//
// Returns the output and the conv states at each boundary, ending with the
// forward-end conv tail. Without WithSnapshotSplits there is one boundary (the
// end), so states has length 1. With splits, the conv still runs as a single
// pass over the whole window and each boundary's conv tail is sliced out of the
// shared input buffer (a boundary state is purely the trailing convTail input
// positions, so no extra conv launch is needed); out is identical to the
// unsegmented conv.
func CausalConv1D(b *batch.Batch, input *mlx.Array, conv *Conv1d, convTail int, opts ...RecurrentOption) (out *mlx.Array, states []*mlx.Array) {
	cfg := resolveRecurrentConfig(opts)
	L := int32(input.Dim(1))
	window := causalConvInput(b, input, cfg, L)
	if cfg.convSiLU {
		if w := depthwiseConvWeight(conv); w != nil {
			out = mlx.DepthwiseConvSiLU(window, w, conv.Bias, int(L))
		} else {
			out = mlx.SiLU(conv.Forward(window))
		}
	} else {
		out = conv.Forward(window)
	}
	return out, causalConvTails(b, window, convTail, cfg.splits, L)
}

// CausalConv1DWindow runs CausalConv1D's forward without its boundary tails
// and returns the conv window it read — the [B, convTail + L, D] rows, prior
// state first — for callers that defer their boundary states instead of
// capturing them: a speculative replay reconstructs each boundary's tail from
// the window, so the forward slices no tails at all.
func CausalConv1DWindow(b *batch.Batch, input *mlx.Array, conv *Conv1d, convTail int, opts ...RecurrentOption) (out, window *mlx.Array) {
	cfg := resolveRecurrentConfig(opts)
	L := int32(input.Dim(1))
	window = causalConvInput(b, input, cfg, L)
	if cfg.convSiLU {
		if w := depthwiseConvWeight(conv); w != nil {
			out = mlx.DepthwiseConvSiLU(window, w, conv.Bias, int(L))
		} else {
			out = mlx.SiLU(conv.Forward(window))
		}
	} else {
		out = conv.Forward(window)
	}
	return out, window
}

// CausalConvWindow returns a window prefixed with the cached history and the
// input tails to save at snapshot boundaries. Use it for convolutions whose
// coefficients depend on the current token.
func CausalConvWindow(b *batch.Batch, input *mlx.Array, convTail int, opts ...RecurrentOption) (window *mlx.Array, states []*mlx.Array) {
	cfg := resolveRecurrentConfig(opts)
	L := int32(input.Dim(1))
	window = causalConvInput(b, input, cfg, L)
	return window, causalConvTails(b, window, convTail, cfg.splits, L)
}

func causalConvInput(b *batch.Batch, input *mlx.Array, cfg recurrentConfig, L int32) *mlx.Array {
	var prior *mlx.Array
	if cfg.history != nil {
		prior = cfg.history.ConvState()
	} else {
		prior = cfg.convState
	}

	// concat is [prior(convTail); input]; each boundary tail is sliced from it
	// below.
	if mask := paddingMask(b, L); mask != nil {
		zero := mlx.FromValue(float32(0)).AsType(input.DType())
		input = mlx.Where(mlx.ExpandDims(mask, 2), input, zero)
	}
	return mlx.Concatenate([]*mlx.Array{prior, input}, 1)
}

func causalConvTails(b *batch.Batch, concat *mlx.Array, convTail int, splits []int, L int32) []*mlx.Array {
	// Snapshot the conv tail at each segment boundary: interior splits in
	// ascending order, then the forward end at L. Each boundary at offset O
	// captures input positions [O-convTail, O) — the trailing convTail rows of
	// the window through token O.
	segs := segmentRanges(splits, L)
	states := make([]*mlx.Array, 0, len(segs))
	for _, s := range segs {
		st := convStateAt(concat, b.SeqQueryLens, convTail, s.end)
		if L > 1 {
			// Detach the small window from the forward-sized concat; at L==1 it's tiny.
			st = mlx.Contiguous(st, false)
		}
		states = append(states, st)
	}
	return states
}

// depthwiseConvWeight returns the [C, K] weight view the fused conv kernel
// takes, or nil when the conv is not a plain depthwise causal conv.
func depthwiseConvWeight(c *Conv1d) *mlx.Array {
	if c.Stride != 1 || c.Padding != 0 || c.Dilation != 1 {
		return nil
	}
	if c.Weight.NumDims() != 3 || c.Weight.Dim(2) != 1 || int(c.Groups) != c.Weight.Dim(0) {
		return nil
	}
	return mlx.Reshape(c.Weight, int32(c.Weight.Dim(0)), int32(c.Weight.Dim(1)))
}

// convStateAt returns the conv state to cache at boundary: the trailing convTail
// input positions ending at boundary, clamped per row to the row's real length so
// a padded row freezes at its real end rather than capturing padding. The prior
// prefixed in concat shifts those positions to columns [boundary, boundary+convTail).
func convStateAt(concat *mlx.Array, queryLens []int32, convTail int, boundary int32) *mlx.Array {
	B := int32(concat.Dim(0))
	D := int32(concat.Dim(2))

	// A row shorter than boundary ends its window at its own real length (inputs
	// are right-padded), so when any row falls short we gather per row instead of
	// one shared slice. boundary itself is still batch-wide — per-sequence
	// boundaries (real batching) are a future change to this gather and the callers.
	clamped := slices.ContainsFunc(queryLens, func(q int32) bool { return boundary > q })

	if clamped && convTail > 0 {
		offsets := make([]int32, int(B)*convTail)
		for i := range int(B) {
			end := min(boundary, queryLens[i])
			for k := range convTail {
				offsets[i*convTail+k] = end + int32(k)
			}
		}
		positions := mlx.NewArrayInt32(offsets, []int32{B, int32(convTail), 1})
		return mlx.TakeAlongAxis(concat, positions, 1)
	}

	return mlx.SliceStartStop(concat,
		[]int32{0, boundary, 0},
		[]int32{B, boundary + int32(convTail), D})
}

// GatedDelta runs the whole gated-delta step over the activated causal-conv
// output: q/k norms, decay gate, and the scan. convOut rows are packed
// [q | k | v]; ba is the packed [beta | alpha] projection output. Per-token
// splits map to the kernels' captureAll shape — one launch emitting every
// interior state — and any other split pattern composes mlx.GatedDelta per
// segment, threading the delta state, so each segment runs the fused kernel
// when it fits. Returns the output and the delta states at each boundary,
// ending with the forward-end state; without WithSnapshotSplits there is one
// boundary (the end), so states has length 1.
func GatedDelta(b *batch.Batch, convOut, ba, dtBias, aExp *mlx.Array, opts ...RecurrentOption) (*mlx.Array, []*mlx.Array) {
	cfg := resolveRecurrentConfig(opts)
	prior := cfg.deltaState
	if cfg.history != nil {
		prior = cfg.history.DeltaState()
	}

	L := int32(convOut.Dim(1))
	mask := paddingMask(b, L)
	run := mlx.GatedDelta
	if cfg.preciseDecay {
		run = mlx.GatedDeltaPrecise
	}

	// No splits and per-token splits are both a single whole-forward call:
	// len(splits) == L-1 means the sorted interior offsets are exactly
	// 1..L-1, the kernels' captureAll shape.
	if n := len(cfg.splits); n == 0 || n == int(L)-1 {
		y, end, interior := run(convOut, ba, dtBias, aExp, prior, mask, n > 0)
		return y, append(interior, end)
	}

	segs := segmentRanges(cfg.splits, L)
	outs := make([]*mlx.Array, 0, len(segs))
	states := make([]*mlx.Array, 0, len(segs))
	state := prior
	for _, seg := range segs {
		var y *mlx.Array
		y, state, _ = run(sliceSeg(convOut, seg), sliceSeg(ba, seg), dtBias, aExp, state, sliceSeg(mask, seg), false)
		outs = append(outs, y)
		states = append(states, state)
	}
	return mlx.Concatenate(outs, 1), states
}

// GatedDeltaProduct runs the Gated DeltaProduct recurrence: per token the state
// decays once, takes P delta-rule (Householder) updates, then is read with q.
// It is the gated delta rule over L*P steps in which only a token's first step
// decays and only its last step reads the state, the layout the reference
// implementation runs.
//
// q is [B, L, H, Dk] and k is [B, L, H, P, Dk], both already normalized and
// scaled; v is [B, L, H, P, Dv]; logDecay is [B, L, H] and beta [B, L, H, P].
// Padded positions leave the state unchanged. Prior state comes from exactly
// one of WithRecurrentHistory or WithRecurrentState. Splits behave as in
// GatedDelta, in tokens. Returns the output [B, L, H, Dv] and the delta state
// at each boundary, ending with the forward-end state.
func GatedDeltaProduct(b *batch.Batch, q, k, v, logDecay, beta *mlx.Array, opts ...RecurrentOption) (*mlx.Array, []*mlx.Array) {
	cfg := resolveRecurrentConfig(opts)
	state := cfg.deltaState
	if cfg.history != nil {
		state = cfg.history.DeltaState()
	}

	B, L := int32(k.Dim(0)), int32(k.Dim(1))
	H, P, Dk, Dv := int32(k.Dim(2)), int32(k.Dim(3)), int32(k.Dim(4)), int32(v.Dim(4))
	decay := mlx.Exp(logDecay)
	if mask := paddingMask(b, L); mask != nil {
		// A padded step neither decays nor updates the state.
		zero := mlx.FromValue(float32(0)).AsType(beta.DType())
		one := mlx.FromValue(float32(1)).AsType(decay.DType())
		decay = mlx.Where(mlx.ExpandDims(mask, 2), decay, one)
		beta = mlx.Where(mlx.ExpandDims(mlx.ExpandDims(mask, 2), 3), beta, zero)
	}

	// Steps are laid out [B, L, P, H, ...] and flattened to L*P.
	stepQ := mlx.Concatenate([]*mlx.Array{mlx.Zeros(q.DType(), int(B), int(L), int(P-1), int(H), int(Dk)), mlx.ExpandDims(q, 2)}, 2)
	stepK := mlx.Transpose(k, 0, 1, 3, 2, 4)
	stepV := mlx.Transpose(v, 0, 1, 3, 2, 4)
	ones := mlx.AddScalar(mlx.Zeros(decay.DType(), int(B), int(L), int(P-1), int(H)), 1)
	stepDecay := mlx.Concatenate([]*mlx.Array{mlx.ExpandDims(decay, 2), ones}, 2)
	stepBeta := mlx.Transpose(beta, 0, 1, 3, 2)

	flat := func(x *mlx.Array, s seg) *mlx.Array {
		x = sliceSeg(x, s)
		dims := x.Dims()
		shape := []int32{B, int32(dims[1] * dims[2])}
		for _, d := range dims[3:] {
			shape = append(shape, int32(d))
		}
		return mlx.Reshape(x, shape...)
	}
	segs := segmentRanges(cfg.splits, L)
	outs := make([]*mlx.Array, 0, len(segs))
	states := make([]*mlx.Array, 0, len(segs))
	for _, s := range segs {
		var y *mlx.Array
		y, state = mlx.GatedDeltaRecurrence(flat(stepQ, s), flat(stepK, s), flat(stepV, s), flat(stepDecay, s), flat(stepBeta, s), state)
		n := s.end - s.start
		y = mlx.Reshape(y, B, n, P, H, Dv)
		outs = append(outs, mlx.Squeeze(mlx.SliceStartStop(y, []int32{0, 0, P - 1, 0, 0}, []int32{B, n, P, H, Dv}), 2))
		states = append(states, state)
	}
	return mlx.Concatenate(outs, 1), states
}

// Mamba2Scan runs the Mamba2 selective-scan step with recurrent state
// management. hidden is [B, L, H, D], bState/cState are [B, L, G, S] with
// H%G == 0, dt is [B, L, H], and a/d/dtBias are [H]. Prior state comes from
// exactly one of WithRecurrentHistory or WithRecurrentState.
//
// Splits behave as in GatedDelta. Returns the delta state at each boundary,
// ending with the forward-end state.
func Mamba2Scan(b *batch.Batch, hidden, bState, cState, dt, a, d, dtBias *mlx.Array, opts ...RecurrentOption) (*mlx.Array, []*mlx.Array) {
	cfg := resolveRecurrentConfig(opts)
	prior := cfg.deltaState
	if cfg.history != nil {
		prior = cfg.history.DeltaState()
	}

	L := int32(hidden.Dim(1))
	mask := paddingMask(b, L)

	// len(splits) == L-1 means the offsets are exactly 1..L-1, the kernels'
	// captureAll shape, so both it and the no-split case are one call.
	if n := len(cfg.splits); n == 0 || n == int(L)-1 {
		y, end, interior := mlx.Mamba2Scan(hidden, bState, cState, dt, prior, a, d, dtBias, mask, n > 0)
		return y, append(interior, end)
	}

	segs := segmentRanges(cfg.splits, L)
	outs := make([]*mlx.Array, 0, len(segs))
	states := make([]*mlx.Array, 0, len(segs))
	state := prior
	for _, seg := range segs {
		var y *mlx.Array
		y, state, _ = mlx.Mamba2Scan(
			sliceSeg(hidden, seg), sliceSeg(bState, seg), sliceSeg(cState, seg), sliceSeg(dt, seg),
			state, a, d, dtBias, sliceSeg(mask, seg), false)
		outs = append(outs, y)
		states = append(states, state)
	}
	return mlx.Concatenate(outs, 1), states
}

// RecurrentHistory is an opaque per-forward view a recurrent cache
// hands to the SSM kernel wrappers — prior conv and delta state
// tensors. Models do not construct this directly; pass it through
// via WithRecurrentHistory, or use WithRecurrentState on the no-cache
// path.
//
// Opaque structure to model code; accessors ConvState/DeltaState
// provide the escape hatch for custom SSM paths.
type RecurrentHistory struct {
	convState, deltaState *mlx.Array
}

// NewRecurrentHistory constructs a RecurrentHistory. Intended for
// cache implementations across packages; model code uses
// WithRecurrentHistory / WithRecurrentState instead.
func NewRecurrentHistory(convState, deltaState *mlx.Array) *RecurrentHistory {
	return &RecurrentHistory{convState: convState, deltaState: deltaState}
}

// ConvState returns the current convolution state tensor.
//
// Last-resort escape hatch for custom SSM paths — may force a slow
// materialization to canonical form depending on the cache's
// internal storage. Prefer CausalConv1D via WithRecurrentHistory.
func (h *RecurrentHistory) ConvState() *mlx.Array { return h.convState }

// DeltaState returns the current delta state tensor.
//
// Last-resort escape hatch for custom SSM paths — may force a slow
// materialization to canonical form depending on the cache's
// internal storage. Prefer GatedDelta via WithRecurrentHistory.
func (h *RecurrentHistory) DeltaState() *mlx.Array { return h.deltaState }

type paddingMaskInputs struct {
	batch *batch.Batch
	L     int32
}

func (in paddingMaskInputs) build() *mlx.Array {
	B := len(in.batch.SeqQueryLens)

	if !slices.ContainsFunc(in.batch.SeqQueryLens, func(q int32) bool { return q < in.L }) {
		return nil
	}

	L := int(in.L)
	vals := make([]bool, B*L)
	for i := range B {
		n := int(in.batch.SeqQueryLens[i])

		base := i * L
		for j := range n {
			vals[base+j] = true
		}
	}

	return mlx.FromValues(vals, B, L)
}

// paddingMask derives a [B, L] bool mask from b.SeqQueryLens for
// right-padded inputs (real tokens at [0, len_i), padding at
// [len_i, L)). Returns nil when b has no rows or every row is full —
// the no-padding fast path that costs nothing extra.
func paddingMask(b *batch.Batch, L int32) *mlx.Array {
	inputs := paddingMaskInputs{batch: b, L: L}
	if cached, ok := b.Memo.Get(inputs); ok {
		return cached.(*mlx.Array)
	}

	mask := inputs.build()
	b.Memo.Put(inputs, mask)

	return mask
}
