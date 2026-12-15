package inkling2

import (
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type selfAttention struct {
	// Projection stacks the rows that read the query input (query, relative,
	// gate, sink), then the key rows and the value rows, each followed by
	// its dynamic convolution rows. The three groups are views of it.
	Projection, QueryRows, KeyRows, ValueRows *nn.Linear
	// Q8 copies of the projections (group 64), quantized at load; the BF16
	// weights are dropped (see attention_q8.go).
	ProjectionQ8, QueryRowsQ8, KeyRowsQ8, ValueRowsQ8 *q8Linear
	OutputQ8                                          *q8Linear
	Output                                            *nn.Linear
	PositionProjection                                *mlx.Array
	// PositionProjectionFP32 is the prologue's FP32 copy of PositionProjection,
	// made at load on GPUs that convert BF16 in software (generation < 14).
	// PositionProjectionTransposed is the inline-bias core's contiguous BF16
	// transpose of PositionProjection, made at load on GPUs that inline the
	// bias (generation >= 16).
	PositionProjectionFP32       *mlx.Array
	PositionProjectionTransposed *mlx.Array
	QueryScale, RelativeScale    *mlx.Array
	KeyConv, ValueConv           shortConv
	headDim, heads, kvHeads      int
	window                       int
	rmsEpsilon                   float32
	qkClip, relativeClip         float32
	logFloor, logAlpha           float32
}

func (a selfAttention) forward(qInput, kInput, vInput *mlx.Array, b *batch.Batch, kvCache, keyCache, valueCache cache.Layer, deferOutput bool) *mlx.Array {
	qp, kp, vp := a.project(qInput, kInput, vInput)
	return a.attend(qp, kp, vp, qInput.DType(), b, kvCache, keyCache, valueCache, deferOutput)
}

// forwardStacked is forward from the product of the whole stacked projection,
// which has its inputs' dtype.
func (a selfAttention) forwardStacked(all *mlx.Array, b *batch.Batch, kvCache, keyCache, valueCache cache.Layer, deferOutput bool) *mlx.Array {
	qRows, kRows := a.QueryRows.Weight.Dim(0), a.KeyRows.Weight.Dim(0)
	return a.attend(all, columns(all, qRows, qRows+kRows), columns(all, qRows+kRows, all.Dim(2)), all.DType(), b, kvCache, keyCache, valueCache, deferOutput)
}

// attend runs attention from the projections. qp starts with the query,
// relative, gate and sink columns; dtype is the projections' input dtype.
// deferOutput returns the gated attention without its output projection, for
// a caller that fuses that projection with the attention convolution.
func (a selfAttention) attend(qp, kp, vp *mlx.Array, dtype mlx.DType, b *batch.Batch, kvCache, keyCache, valueCache cache.Layer, deferOutput bool) *mlx.Array {
	rows, tokens := qp.Dim(0), qp.Dim(1)
	padGlobal := canPadGlobalVerification(b, rows, tokens, a.window, keyCache)
	width, relative, kvWidth := a.heads*a.headDim, a.heads*a.PositionProjection.Dim(0), a.kvHeads*a.headDim
	gate := columns(qp, width+relative, 2*width+relative)
	tau := a.temperature(b, rows, tokens)
	var tokenTau *mlx.Array
	if tau != nil {
		tokenTau = tau.Reshape(rows, tokens)
	}
	var k, v, q, fusedK, fusedV, table, sink *mlx.Array
	var pending *inlineBias
	var q1Profile *mlx.Array
	// The key and value short convolutions fuse into the attention input
	// kernel where their guards allow.
	q, fusedK, fusedV, table, sink = a.inputsConv(qp, kp, vp, tokenTau, b, keyCache, valueCache)
	if q == nil {
		k = a.KeyConv.forward(columns(kp, 0, kvWidth), columns(kp, kvWidth, kp.Dim(2)), b, keyCache)
		v = a.ValueConv.forward(columns(vp, 0, kvWidth), columns(vp, kvWidth, vp.Dim(2)), b, valueCache)
		// Prefill visits the plan gates write each token's rounded relative
		// profile instead of the bias table; the core recomputes the bias.
		if a.inlineBiasVisit(b, rows, tokens) {
			var profile *mlx.Array
			q, fusedK, fusedV, profile, sink = relativeAttentionProfile(qp, k, v, a.QueryScale, a.RelativeScale,
				a.prologueProjection(), tokenTau, a.heads, a.kvHeads, a.qkClip, a.relativeClip, a.rmsEpsilon)
			if q != nil {
				table = relativeTableFromProfile(profile, a.PositionProjection)
				pending = &inlineBias{table: table, profile: profile, projectionT: a.PositionProjectionTransposed}
			}
		}
		if q == nil {
			q, fusedK, fusedV, table, sink = relativeAttentionInputs(qp, k, v, a.QueryScale, a.RelativeScale,
				a.prologueProjection(), tokenTau, a.heads, a.kvHeads, a.qkClip, a.relativeClip, a.rmsEpsilon)
		}
	}
	if q != nil {
		k, v = fusedK, fusedV
	} else {
		var r *mlx.Array
		if clipQ1SupportsRows(rows) && tokens == 1 && a.heads == clipQ1Heads && a.kvHeads == clipQ1KeyHeads &&
			a.headDim == clipQ1HeadWidth && relative == clipQ1Heads*clipQ1RelativeWidth && mlx.KernelArchitecture() == "sm_121" {
			var clippedKey *mlx.Array
			q, clippedKey, r = clipPackCUDAQ1(qp, k, a.QueryScale, a.RelativeScale, tau, a.qkClip, a.relativeClip)
			if clippedKey != nil {
				k = clippedKey
			}
		}
		if q == nil {
			q = columns(qp, 0, width).Reshape(rows, tokens, a.heads, a.headDim)
			r = columns(qp, width, width+relative).Reshape(rows, tokens, a.heads, a.PositionProjection.Dim(0))
			q = clipL2(q, a.QueryScale, tau, a.qkClip).Transpose(0, 2, 1, 3)
			k = clipL2(k.Reshape(rows, tokens, a.kvHeads, a.headDim), nil, nil, a.qkClip).Transpose(0, 2, 1, 3)
			r = clipL2(r, a.RelativeScale, tau, a.relativeClip)
		}
		sink = columns(qp, 2*width+relative, 2*width+relative+a.heads).Transpose(0, 2, 1).ExpandDims(-1)
		v = mlx.RMSNormFn(v.Reshape(rows, tokens, a.kvHeads, a.headDim), nil, a.rmsEpsilon).Transpose(0, 2, 1, 3)
		if tokens == 1 && mlx.KernelArchitecture() == "sm_121" && eligibleRelativeBiasQ1(b) {
			q1Profile = r
		} else {
			table = r.Matmul(a.PositionProjection).Transpose(0, 2, 1, 3)
		}
	}

	var history *nn.KVHistory
	if kvCache != nil {
		history = kvCache.(cache.Attention).Update(b, k, v)
	}
	scale := float32(1 / math.Sqrt(float64(a.headDim)))
	var attended *mlx.Array
	if q1Profile != nil {
		attended, table = relativeBiasQ1ForHistory(b, q, q1Profile, a.PositionProjection, sink, history, a.window, scale)
	}
	// The fused attention reproduces compiledAttentionGate's rounding, so it may
	// replace the gate only where that gate runs.
	metal := mlx.MetalIsAvailable()
	compiledGate := (metal || mlx.CUDAIsAvailable()) && gate.DType() == dtype
	if compiledGate && metal {
		if gated := gatedShortAttention(b, q, table, sink, gate, history, a.window, scale); gated != nil {
			return a.output(gated, deferOutput)
		}
	}
	if attended == nil && padGlobal && history != nil && history.Rows() == nil &&
		int(b.SeqOffsets[0])+tokens == history.K().Dim(2) {
		attended = padShortGlobalVerification(q, history.K(), history.V(), table, sink, scale)
	}
	if attended == nil {
		attended = relativeSDPA(b, q, k, v, table, sink, history, a.window, scale, pending)
	}
	attended = attended.Transpose(0, 2, 1, 3).Reshape(rows, tokens, a.heads*a.headDim)
	if compiledGate {
		return a.output(compiledAttentionGate(attended, gate), deferOutput)
	}
	return a.output(gateAttention(attended, gate, dtype), deferOutput)
}

// output applies the output projection, or returns the gated attention for
// a caller fusing that projection with the attention convolution.
func (a selfAttention) output(gated *mlx.Array, deferOutput bool) *mlx.Array {
	if deferOutput {
		return gated
	}
	return projectTargetQ8(a.Output, a.OutputQ8, gated)
}

// inlineBias hands the visit's relative profile from attend to the attention
// core, keyed by the lazy table it stands in for.
type inlineBias struct {
	table, profile, projectionT *mlx.Array
}

// prologueProjection is the position projection the prologue kernels read:
// an FP32 copy on GPUs that convert BF16 in software, made once at load.
func (a selfAttention) prologueProjection() *mlx.Array {
	if a.PositionProjectionFP32 != nil {
		return a.PositionProjectionFP32
	}
	return a.PositionProjection
}

// inputsConv returns relativeAttentionInputs' results with the key and
// value convolutions fused in, or nils where that launch cannot run.
func (a selfAttention) inputsConv(qp, kp, vp, tokenTau *mlx.Array, b *batch.Batch, keyCache, valueCache cache.Layer) (q, k, v, table, sink *mlx.Array) {
	tokens := qp.Dim(1)
	kvWidth := a.kvHeads * a.headDim
	if a.Projection == nil || a.QueryRows == nil || a.KeyRows == nil || a.KeyConv.Weight == nil || a.ValueConv.Weight == nil ||
		a.QueryScale == nil || a.RelativeScale == nil || a.PositionProjection == nil {
		return
	}
	if qp.Dim(2) != a.Projection.Weight.Dim(0) || qp.DType() != mlx.DTypeBFloat16 ||
		slices.ContainsFunc(b.SeqQueryLens, func(n int32) bool { return int(n) != tokens }) {
		return
	}
	kRec, ok := keyCache.(cache.Recurrent)
	if !ok {
		return
	}
	vRec, ok := valueCache.(cache.Recurrent)
	if !ok {
		return
	}
	qRows, kRows := a.QueryRows.Weight.Dim(0), a.KeyRows.Weight.Dim(0)
	dynamic := kp.Dim(2) > kvWidth
	taps := a.KeyConv.Weight.Dim(0)
	terms := taps + 1
	if dynamic {
		terms += taps
	}
	kHist, vHist := kRec.Get(b, mlx.DTypeBFloat16), vRec.Get(b, mlx.DTypeBFloat16)
	var kNext, vNext *mlx.Array
	q, k, v, table, sink, kNext, vNext = relativeAttentionInputsConv(qp, qRows, qRows+kRows, dynamic,
		kHist.ConvState(), vHist.ConvState(), a.KeyConv.Weight, a.ValueConv.Weight, a.QueryScale, a.RelativeScale,
		a.prologueProjection(), tokenTau, a.heads, a.kvHeads, a.qkClip, a.relativeClip, a.rmsEpsilon,
		float32(1/math.Sqrt(float64(terms))))
	if q == nil {
		return
	}
	putConvStates(kRec, b, kHist, columns(kp, 0, kvWidth), kNext)
	putConvStates(vRec, b, vHist, columns(vp, 0, kvWidth), vNext)
	return q, k, v, table, sink
}

// Inkling 2's local layers attend over a 1024-key window and its global
// layers over the whole history (window 0), with relative biases over 1024
// distances.
const (
	inkling2Window    = 1024
	inkling2Distances = 1024
)

// prefillCoreShape reports whether attention with these heads, window and
// relative distances fits the BF16-probability prefill core: Inkling 2's
// window and range, and any number of query heads per KV head.
func prefillCoreShape(heads, kvHeads, window, distances int) bool {
	return kvHeads > 0 && heads%kvHeads == 0 && (window == inkling2Window || window == 0) && distances == inkling2Distances
}

// inlineBiasVisit reports whether this forward is a single-sequence prefill
// chunk at the shape the inline-bias core serves (the prefill core's gate in
// relativeCachedSDPA) and the device plan inlines the bias for its span.
func (a selfAttention) inlineBiasVisit(b *batch.Batch, rows, tokens int) bool {
	if rows != 1 || tokens <= shortTargetRows || len(b.SeqOffsets) != 1 || len(b.SeqQueryLens) != 1 ||
		!prefillCoreShape(a.heads, a.kvHeads, a.window, a.PositionProjection.Dim(1)) {
		return false
	}
	keys := int(b.SeqOffsets[0]) + tokens
	span := a.window
	if span == 0 {
		span = keys
	}
	return relativeInlineBiasRuns(keys, span, mlx.KernelArchitecture())
}

// temperature scales global attention queries by the log of their length
// past the floor. It returns nil when every query is within the floor, where
// the scale is exactly one.
func (a selfAttention) temperature(b *batch.Batch, rows, tokens int) *mlx.Array {
	if a.window != 0 || a.logFloor <= 0 || a.logAlpha == 0 ||
		!slices.ContainsFunc(b.SeqOffsets, func(offset int32) bool { return float32(int(offset)+tokens) > a.logFloor }) {
		return nil
	}
	offsets := mlx.FromValues(b.SeqOffsets, rows, 1)
	indices := mlx.Arange(1, float64(tokens+1), 1, mlx.DTypeInt32)
	length := offsets.Add(indices).AsType(mlx.DTypeFloat32)
	ratio := mlx.Maximum(mlx.DivScalar(length, a.logFloor), mlx.FromValue(float32(1)))
	return mlx.AddScalar(mlx.MulScalar(mlx.Log(ratio), a.logAlpha), 1).Reshape(rows, tokens, 1, 1)
}

// gatedShortAttention is relativeSDPA followed by compiledAttentionGate for
// unpadded blocks of up to shortTargetRows queries, in one launch that merges
// every request's partial sums and applies the gate. It returns nil wherever a
// row would take another attention route.
func gatedShortAttention(b *batch.Batch, q, table, sink, gate *mlx.Array, history *nn.KVHistory, window int, scale float32) *mlx.Array {
	if history == nil || q.Dim(2) > shortTargetRows {
		return nil
	}
	if history.Rows() == nil {
		// A rectangular single-request history can use the same fused merge;
		// padded blocks keep the separate route's trimming behavior.
		if len(b.SeqQueryLens) != 1 || b.SeqQueryLens[0] != int32(q.Dim(2)) {
			return nil
		}
		return relativePositionAttentionGated(
			[]*mlx.Array{q.AsType(mlx.DTypeFloat32)}, []*mlx.Array{history.K()}, []*mlx.Array{history.V()},
			[]*mlx.Array{table}, []*mlx.Array{sink}, gate, window, scale)
	}
	queries, rows := q.Dim(2), history.Rows()
	n := len(rows)
	if q.Dim(0) != n || len(b.SeqQueryLens) != n {
		return nil
	}
	qs, ks, vs, tables, sinks := make([]*mlx.Array, n), make([]*mlx.Array, n), make([]*mlx.Array, n), make([]*mlx.Array, n), make([]*mlx.Array, n)
	for i, h := range rows {
		if b.SeqQueryLens[i] != int32(queries) {
			return nil
		}
		row := func(x *mlx.Array) *mlx.Array {
			return x.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		}
		qs[i], ks[i], vs[i], tables[i], sinks[i] = row(q).AsType(mlx.DTypeFloat32), h.K(), h.V(), row(table), row(sink)
	}
	return relativePositionAttentionGated(qs, ks, vs, tables, sinks, gate, window, scale)
}

// project applies the three row groups to their inputs. Inputs shared by all
// groups take one product over the whole stack, and q then holds every column.
func (a selfAttention) project(qInput, kInput, vInput *mlx.Array) (q, k, v *mlx.Array) {
	if qInput == kInput && kInput == vInput {
		all := projectTargetQ8(a.Projection, a.ProjectionQ8, qInput)
		qRows, kRows := a.QueryRows.Weight.Dim(0), a.KeyRows.Weight.Dim(0)
		return all, columns(all, qRows, qRows+kRows), columns(all, qRows+kRows, all.Dim(2))
	}
	return projectTargetQ8(a.QueryRows, a.QueryRowsQ8, qInput), projectTargetQ8(a.KeyRows, a.KeyRowsQ8, kInput),
		projectTargetQ8(a.ValueRows, a.ValueRowsQ8, vInput)
}

// columns returns x[..., start:end], or nil for an empty range.
func columns(x *mlx.Array, start, end int) *mlx.Array {
	if start == end {
		return nil
	}
	if start == 0 && end == x.Dim(-1) {
		return x
	}
	return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end))
}

func gateAttention(value, gate *mlx.Array, dtype mlx.DType) *mlx.Array {
	return mlx.Mul(value.AsType(mlx.DTypeFloat32), gate.AsType(mlx.DTypeFloat32).Sigmoid()).AsType(dtype)
}

var compiledAttentionGate = mlx.Compile2("InklingAttentionGate", func(value, gate *mlx.Array) *mlx.Array {
	return gateAttention(value, gate, gate.DType())
}, mlx.Shapeless())

func clipL2(x, weight, temperature *mlx.Array, threshold float32) *mlx.Array {
	inputs := []*mlx.Array{x, mlx.FromValue(threshold)}
	if weight != nil {
		inputs = append(inputs, weight)
	}
	if temperature != nil {
		if weight == nil {
			inputs = append(inputs, mlx.FromValue(float32(1)))
		}
		inputs = append(inputs, temperature)
	}
	if mlx.MetalIsAvailable() || mlx.CUDAIsAvailable() {
		return compiledClipL2(inputs...)[0]
	}
	return clipL2Tensors(inputs...)[0]
}

var compiledClipL2 = mlx.Compile("InklingClipL2", clipL2Tensors, mlx.Shapeless())

func clipL2Tensors(inputs ...*mlx.Array) []*mlx.Array {
	x, threshold := inputs[0], inputs[1]
	values := x.AsType(mlx.DTypeFloat32)
	if len(inputs) > 2 {
		values = mlx.Mul(values, inputs[2].AsType(mlx.DTypeFloat32))
	}
	norm := mlx.Sum(mlx.Mul(values, values), -1, true).Sqrt()
	factor := mlx.Div(threshold, mlx.AddScalar(norm, residualEpsilon))
	values = mlx.Mul(values, mlx.Minimum(factor, mlx.FromValue(float32(1))))
	if len(inputs) > 3 {
		values = mlx.Mul(values, inputs[3])
	}
	return []*mlx.Array{values.AsType(x.DType())}
}

func relativeSDPA(b *batch.Batch, q, k, v, table, sink *mlx.Array, history *nn.KVHistory, window int, scale float32, pending *inlineBias) *mlx.Array {
	if history != nil && history.Rows() != nil {
		if mlx.KernelArchitecture() == "sm_121" && q.Dim(2) == 1 {
			if result := directRowAttention(b, q, table, sink, history.Rows(), window, scale); result != nil {
				return result
			}
		}
		output := make([]*mlx.Array, q.Dim(0))
		for i, row := range history.Rows() {
			selectRow := func(x *mlx.Array) *mlx.Array {
				return x.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
			}
			output[i] = relativeSDPA(b.Row(i), selectRow(q), nil, nil, selectRow(table), selectRow(sink), row, window, scale, nil)
		}
		return mlx.Concatenate(output, 0)
	}
	if history == nil {
		// Attention stays in FP32 through its output gate. Preserve the stored
		// BF16 keys and values, and widen only the views used by this forward.
		q = q.AsType(mlx.DTypeFloat32)
		k, v = k.AsType(mlx.DTypeFloat32), v.AsType(mlx.DTypeFloat32)
		return relativeWindowSDPA(b, q, table, sink, k.Dim(2), window, scale, nn.WithKV(k, v, b.SeqQueryLens))
	}
	queries, keys := q.Dim(2), history.K().Dim(2)
	if len(b.SeqQueryLens) == 1 && int(b.SeqOffsets[0])+queries >= keys {
		// Cache writes include the physical query width. Remove matching Q and K
		// tails so live rows use the same positions and kernel as serial.
		if live := int(b.SeqQueryLens[0]); live > 0 && live < queries {
			pad := queries - live
			trim := func(x *mlx.Array) *mlx.Array {
				return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, x.Dim(2)-pad), mlx.Slice())
			}
			row := &batch.Batch{InputIDs: b.InputIDs.Slice(mlx.Slice(), mlx.Slice(0, live)), SeqOffsets: b.SeqOffsets, SeqQueryLens: b.SeqQueryLens}
			h := nn.NewKVHistory(trim(history.K()), trim(history.V()), nil)
			out := fusedBlockSDPA(row, trim(q), trim(table), trim(sink), h, window, scale)
			if out == nil {
				out = relativeCachedSDPA(row, trim(q).AsType(mlx.DTypeFloat32), trim(table), trim(sink), h, window, window, scale, nil)
			}
			return mlx.PadConstant(out, []int{2}, []int{0}, []int{pad})
		}
	}
	if out := fusedBlockSDPA(b, q, table, sink, history, window, scale); out != nil {
		return out
	}
	// Attention stays in FP32 through its output gate. Preserve the stored
	// BF16 keys and values, and widen only the views used by this forward.
	// The CUDA prefill keeps Q in BF16 so the flash SDPA (cuDNN, BF16/FP16
	// only) is selected instead of the generic matmul+softmax fallback. A
	// decode block takes the same route in fusedBlockSDPA above.
	if !(mlx.CUDAIsAvailable() && queries > shortTargetRows) {
		q = q.AsType(mlx.DTypeFloat32)
	}
	return relativeCachedSDPA(b, q, table, sink, history, window, 0, scale, pending)
}

// fusedBlockSDPA applies the CUDA tiled bias and cuDNN flash attention to a
// verification block of up to shortTargetRows queries whose history ends at the
// block, the route relativePositionAttentionBlock supplies. It returns nil
// wherever another route must serve the block: another platform, a single query
// or an FP32 query (or a wider block, which relativeCachedSDPA's prefill branch
// takes), a padded or multi-request batch, a history that does not end at the
// block, or a head width the flash kernel rejects.
func fusedBlockSDPA(b *batch.Batch, q, table, sink *mlx.Array, history *nn.KVHistory, window int, scale float32) *mlx.Array {
	if !mlx.CUDAIsAvailable() || history == nil || history.Rows() != nil {
		return nil
	}
	queries := q.Dim(2)
	// Ordering matters as much as the shapes: the tiled bias numbers keys from
	// the end of the history, so the block's own positions must be the last
	// rows of the view. Every cache Inkling 2 Mini builds for attention keeps
	// that layout, and b records the write that produced it.
	if queries < 2 || queries > shortTargetRows || q.DType() != mlx.DTypeBFloat16 ||
		len(b.SeqQueryLens) != 1 || int(b.SeqQueryLens[0]) != queries ||
		int(b.SeqOffsets[0])+queries < history.K().Dim(2) {
		return nil
	}
	return relativePositionAttentionBlock(q, history.K(), history.V(), table, sink, window, scale)
}

// cudaCachedDecodeSDPA applies CUDA attention to one query over an ordered
// history containing only visible keys. Only the learned relative bias needs
// a mask tensor. Native SDPA promotes Q, K and V to a common dtype.
func cudaCachedDecodeSDPA(q, table, sink *mlx.Array, history *nn.KVHistory, scale float32) *mlx.Array {
	keys := history.K().Dim(2)
	shifted := relativePositionDecodeBias(table, sink, keys)
	if shifted == nil {
		shifted = relativeBiasGraph(table, sink, keys)
	}
	return mlx.FastScaledDotProductAttentionWithSinks(
		q, history.K(), history.V(), scale, mlx.FastSDPANoWindow, "", shifted,
		mlx.Zeros(q.DType(), q.Dim(1)))
}

// A cache history normally supplies its own sliding mask. A trimmed chronological
// view has no storage applier, so its fallback must use the model's window.
func relativeCachedSDPA(b *batch.Batch, q, table, sink *mlx.Array, history *nn.KVHistory, window, maskWindow int, scale float32, pending *inlineBias) *mlx.Array {
	queries, keys := q.Dim(2), history.K().Dim(2)
	// An ordered prefill history can contain padding beyond its last query.
	if len(b.SeqQueryLens) == 1 && b.SeqQueryLens[0] == int32(queries) &&
		(queries <= shortTargetRows || int(b.SeqOffsets[0])+queries >= keys) {
		// The local attention variant rounds the unnormalized probabilities before P times V.
		// Global prefill takes the same kernel over its whole history, since tiled SDPA writes a
		// dense bias for every visible score and widens the keys and values to FP32. Unlike the
		// FP32 graph it replaces, this rounds the global layers' probabilities to BF16.
		if queries > shortTargetRows && prefillCoreShape(q.Dim(1), history.K().Dim(1), window, table.Dim(3)) {
			span := window
			if window == 0 {
				span = keys
			}
			firstKey := int(b.SeqOffsets[0]) + queries - keys
			// A visit that wrote its relative profile instead of the table runs
			// the core with the bias recomputed from it.
			if p := pending; p != nil && p.table == table {
				if out := relativeAttentionInlineBias(q, history.K(), history.V(), p.profile, p.projectionT, sink, firstKey, span, scale); out != nil {
					return out
				}
			}
			if out := relativePositionAttentionBF16Probabilities(q, history.K(), history.V(), table, sink, firstKey, span, scale); out != nil {
				return out
			}
		}
		if out := relativePositionAttention(q, history.K(), history.V(), table, sink, window, scale); out != nil {
			return out
		}
	}
	stored := history
	if queries == 1 && mlx.CUDAIsAvailable() && maskWindow == 0 {
		if out := cudaCachedDecodeSDPA(q, table, sink, history, scale); out != nil {
			return out
		}
	}
	history = history.AsType(mlx.DTypeFloat32)
	if queries == 1 || queries > shortTargetRows {
		return relativeWindowSDPA(b, q, table, sink, keys, maskWindow, scale, nn.WithKVHistory(history))
	}

	// Short blocks share their projections and cache write. Give each query
	// the same ordered window, kernel and extent it sees in single-token decode:
	// the stock kernels choose their reduction by history length, and a block
	// can straddle a change.
	output := make([]*mlx.Array, queries)
	for i := range queries {
		row := &batch.Batch{
			InputIDs:     b.InputIDs.Slice(mlx.Slice(), mlx.Slice(i, i+1)),
			SeqOffsets:   []int32{b.SeqOffsets[0] + int32(i)},
			SeqQueryLens: []int32{min(max(b.SeqQueryLens[0]-int32(i), 0), 1)},
		}
		selectQuery := func(x *mlx.Array) *mlx.Array {
			return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice())
		}
		end := keys - queries + i + 1
		start := 0
		if window > 0 {
			start = max(0, end-window)
		}
		rows := func(x *mlx.Array) *mlx.Array {
			return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
		}
		if out := relativePositionAttention(selectQuery(q), rows(stored.K()), rows(stored.V()), selectQuery(table), selectQuery(sink), window, scale); out != nil {
			output[i] = out
			continue
		}
		if mlx.CUDAIsAvailable() && row.SeqQueryLens[0] == 1 && int(row.SeqOffsets[0])+1 >= end-start {
			// This live query's chronological view contains only visible keys.
			// Reuse the shared FP32 casts without constructing an all-zero causal mask.
			h := nn.NewKVHistory(rows(history.K()), rows(history.V()), nil)
			output[i] = cudaCachedDecodeSDPA(selectQuery(q), selectQuery(table), selectQuery(sink), h, scale)
			continue
		}
		output[i] = relativeWindowSDPA(row, selectQuery(q), selectQuery(table), selectQuery(sink),
			end-start, 0, scale, nn.WithKV(rows(history.K()), rows(history.V()), nil))
	}
	return mlx.Concatenate(output, 2)
}

func relativeWindowSDPA(b *batch.Batch, q, table, sink *mlx.Array, keys, window int, scale float32, kv nn.SDPAOption) *mlx.Array {
	shifted := relativePositionDecodeBias(table, sink, keys)
	if shifted == nil {
		shifted = relativeBiasGraph(table, sink, keys)
	}
	mask := nn.DeviceCausalMask().Intersect(nn.ArrayMask(shifted))
	if window > 0 {
		mask = mask.Intersect(nn.SlidingWindowMaskDevice(b, keys, window, q.DType()))
	}
	return nn.ScaledDotProductAttention(b, q, scale, kv, nn.WithMask(mask), nn.WithSinks(mlx.Zeros(q.DType(), q.Dim(1))))
}

func relativeBiasGraph(table, sink *mlx.Array, keys int) *mlx.Array {
	queries := table.Dim(2)
	shiftedQueries := mlx.Arange(float64(keys-queries), float64(keys), 1, mlx.DTypeInt32).Reshape(1, 1, queries, 1)
	keyPositions := mlx.Arange(0, float64(keys), 1, mlx.DTypeInt32)
	distance := shiftedQueries.Subtract(keyPositions)
	index := mlx.Clip(distance, mlx.FromValue(0), mlx.FromValue(table.Dim(-1)-1))
	// The relative bias is already in the same score domain as the sink.
	bias := table.TakeAlongAxis(index, -1).AsType(mlx.DTypeFloat32)
	bias = mlx.Where(index.Equal(distance), bias, mlx.FromValue(float32(0)))
	// Shifting the real logits by the token's sink value lets the kernel use
	// a single zero-logit sink per head with the same softmax denominator.
	return bias.Subtract(sink.AsType(mlx.DTypeFloat32))
}
