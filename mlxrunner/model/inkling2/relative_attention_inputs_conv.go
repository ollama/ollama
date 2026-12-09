package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// relativeAttentionInputsConv is ShortConvolution for the keys and the
// values followed by RelativeAttentionInputs, in one launch, with each step's
// arithmetic and roundings unchanged. all [rows, tokens, stride] holds the whole
// attention projection: query, relative, gate and sink columns first, then
// the key rows at kOffset and the value rows at vOffset, each kvHeads*128 wide
// and, for a dynamic convolution, followed by kvHeads*taps per-token taps.
// kState and vState are BF16 [rows, taps-1, kvHeads*128]; kWeight and vWeight
// [taps, kvHeads*128]. It returns RelativeAttentionInputs' results plus each
// convolution's next state, or nils where it cannot run. Exploration only.
func relativeAttentionInputsConv(all *mlx.Array, kOffset, vOffset int, dynamic bool, kState, vState, kWeight, vWeight,
	queryScale, relativeScale, projection, temperature *mlx.Array, heads, kvHeads int, queryClip, relativeClip, epsilon, convScale float32,
) (q, keys, values, table, sink, kNext, vNext *mlx.Array) {
	const width = 128
	if !mlx.MetalIsAvailable() || all == nil || all.NumDims() != 3 || all.Dim(0) < 1 || all.DType() != mlx.DTypeBFloat16 ||
		kState == nil || vState == nil || kWeight == nil || vWeight == nil ||
		kState.DType() != mlx.DTypeBFloat16 || vState.DType() != mlx.DTypeBFloat16 {
		return
	}
	rows, tokens, stride := all.Dim(0), all.Dim(1), all.Dim(2)
	kvWidth := kvHeads * width
	taps := kWeight.Dim(0)
	tail := taps - 1
	relDim, distances := projection.Dim(0), projection.Dim(1)
	extra := 0
	if dynamic {
		extra = kvHeads * taps
	}
	if tokens < 1 || tokens > 16 || heads < kvHeads || kvHeads < 1 || relDim > 32 || distances%width != 0 || tail < 1 ||
		stride < heads*(2*width+relDim+1) || kOffset+kvWidth+extra > stride || vOffset+kvWidth+extra > stride ||
		kState.Dim(0) != rows || vState.Dim(0) != rows ||
		kState.Dim(1) != tail || kState.Dim(2) != kvWidth || vState.Dim(1) != tail || vState.Dim(2) != kvWidth ||
		kWeight.Dim(1) != kvWidth || vWeight.Dim(0) != taps || vWeight.Dim(1) != kvWidth ||
		queryScale.Size() != heads*width || relativeScale.Size() != heads*relDim ||
		uint64(rows)*uint64(tokens)*uint64(heads)*uint64(distances) > math.MaxInt32 {
		return
	}
	hasTemperature := 0
	if temperature != nil {
		if temperature.Size() != rows*tokens || temperature.DType() != mlx.DTypeFloat32 {
			return
		}
		hasTemperature = 1
	} else {
		temperature = queryScale
	}
	isDynamic := 0
	if dynamic {
		isDynamic = 1
	}
	shape := func(h, w int) []int32 { return []int32{int32(rows), int32(h), int32(tokens), int32(w)} }
	out, ok := relativePrologueConvKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{all, kState, vState, kWeight, vWeight, queryScale, relativeScale, projection, temperature},
		Ints: []mlx.KernelIntArg{
			{Name: "Stride", Value: stride},
			{Name: "Heads", Value: heads},
			{Name: "KVHeads", Value: kvHeads},
			{Name: "RelDim", Value: relDim},
			{Name: "Distances", Value: distances},
			{Name: "HasTemperature", Value: hasTemperature},
			{Name: "QueryClipBits", Value: int(math.Float32bits(queryClip))},
			{Name: "RelativeClipBits", Value: int(math.Float32bits(relativeClip))},
			{Name: "EpsBits", Value: int(math.Float32bits(epsilon))},
			{Name: "KOff", Value: kOffset},
			{Name: "VOff", Value: vOffset},
			{Name: "Taps", Value: taps},
			{Name: "Dynamic", Value: isDynamic},
			{Name: "ConvScaleBits", Value: int(math.Float32bits(convScale))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "relative_q", Shape: shape(heads, width), DType: mlx.DTypeFloat32},
			{Name: "relative_k", Shape: shape(kvHeads, width), DType: mlx.DTypeBFloat16},
			{Name: "relative_v", Shape: shape(kvHeads, width), DType: mlx.DTypeBFloat16},
			{Name: "relative_table", Shape: shape(heads, distances), DType: mlx.DTypeBFloat16},
			{Name: "relative_sink", Shape: shape(heads, 1), DType: mlx.DTypeBFloat16},
			{Name: "k_next", Shape: []int32{int32(rows), int32(tail), int32(kvWidth)}, DType: mlx.DTypeBFloat16},
			{Name: "v_next", Shape: []int32{int32(rows), int32(tail), int32(kvWidth)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{width, heads, rows * tokens},
		ThreadGroup: [3]int{width, 1, 1},
	})
	if !ok {
		return
	}
	return out[0], out[1], out[2], out[3], out[4], out[5], out[6]
}

// relativePrologueHeader holds the prologue-style threadgroup reductions as
// plain functions: Metal before version 4 (macOS 14 and 15) rejects lambdas.
const relativePrologueHeader = `
// threadgroup_total sums x across a threadgroup of Groups SIMD groups.
template <uint Groups>
inline float threadgroup_total(float x, threadgroup float* partial, uint lane, uint group) {
    float s = simd_sum(x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[group] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint g = 0; g < Groups; ++g) sum += partial[g];
    return sum;
}

// clip_norm scales x so a vector with this sum of squares has at most the
// threshold's norm.
inline float clip_norm(float x, float sum, float threshold) {
    float factor = threshold / (metal::precise::sqrt(sum) + 1e-6f);
    return x * min(factor, 1.0f);
}
`

// inputsConvHeader is ShortConvolution's per-output arithmetic for one
// channel of a projection read in place.
const inputsConvHeader = `
template <uint Taps, uint Dynamic, typename W>
inline float inputs_conv(const device bfloat16_t* source, uint stride, uint offset, uint channels,
                          const device bfloat16_t* state, const device W* weight,
                          uint c, uint head, uint t, float scale, thread float& window_out, uint window_at) {
#pragma clang fp contract(off)
    constexpr uint Tail = Taps - 1;
#define INPUTS_CONV_WINDOW(j) ((j) < Tail ? float(state[size_t(j) * channels + c]) : float(source[size_t((j) - Tail) * stride + offset + c]))
    float sum = 0.0f;
    for (uint i = 0; i < Taps; ++i) {
        float coef = float(weight[size_t(i) * channels + c]);
        float value;
        if (Dynamic) {
            coef = coef + float(source[size_t(t) * stride + offset + channels + head * Taps + i]);
            value = INPUTS_CONV_WINDOW(t + Tail - i);
        } else {
            value = INPUTS_CONV_WINDOW(t + i);
        }
        float product = value * coef;
        sum = i == 0 ? product : sum + product;
    }
    sum = sum + float(source[size_t(t) * stride + offset + c]);
    window_out = INPUTS_CONV_WINDOW(window_at);
#undef INPUTS_CONV_WINDOW
    return float(bfloat(sum * scale));
}
`

var relativePrologueConvKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_prologue_conv",
	Inputs:  []string{"source", "k_state", "v_state", "k_weight", "v_weight", "query_scale", "relative_scale", "projection", "temperature"},
	Outputs: []string{"q_out", "k_out", "v_out", "table", "sink", "k_next", "v_next"},
	Metal: mlx.KernelSource{Header: relativePrologueHeader + inputsConvHeader, Source: `
constexpr uint Width = 128, Groups = Width / 32, Tail = Taps - 1;
const uint i = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
const uint tokens = source_shape[1];
const uint h = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z / tokens;
const uint t = threadgroup_position_in_grid.z % tokens, rt = row * tokens + t;
const float tau = HasTemperature ? temperature[rt] : 1.0f;
threadgroup float partial[Groups];
threadgroup float relative[32];
const device auto* src = source + size_t(rt) * Stride;
// Query.
float qv = float(src[h * Width + i]) * float(query_scale[h * Width + i]);
qv = clip_norm(qv, threadgroup_total<Groups>(qv * qv, partial, lane, group), as_type<float>(QueryClipBits));
if (HasTemperature) qv = qv * tau;
q_out[((size_t(row) * Heads + h) * tokens + t) * Width + i] = float(bfloat(qv));
// Relative profile and its bias table.
float rv = 0.0f;
if (i < RelDim) rv = float(src[Heads * Width + h * RelDim + i]) * float(relative_scale[h * RelDim + i]);
rv = clip_norm(rv, threadgroup_total<Groups>(rv * rv, partial, lane, group), as_type<float>(RelativeClipBits));
if (HasTemperature) rv = rv * tau;
if (i < RelDim) relative[i] = float(bfloat(rv));
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint d = i; d < Distances; d += Width) {
    float acc = 0.0f;
    for (uint j = 0; j < RelDim; ++j) acc = fma(relative[j], float(projection[j * Distances + d]), acc);
    table[((size_t(row) * Heads + h) * tokens + t) * Distances + d] = bfloat(acc);
}
if (i == 0) sink[(size_t(row) * Heads + h) * tokens + t] = src[2 * Heads * Width + Heads * RelDim + h];
if (h >= KVHeads) return;
// Key and value: the short convolutions in place, then the clip and norm.
const uint kvWidth = KVHeads * Width, c = h * Width + i;
const float convScale = as_type<float>(ConvScaleBits);
float unusedWindow;
// Each row reads its own block of the source and its own states.
const device auto* rowSource = source + size_t(row) * tokens * Stride;
const device auto* kState = k_state + size_t(row) * Tail * kvWidth;
const device auto* vState = v_state + size_t(row) * Tail * kvWidth;
float kx = inputs_conv<Taps, Dynamic>(rowSource, Stride, KOff, kvWidth, kState, k_weight, c, h, t, convScale, unusedWindow, 0);
float vx = inputs_conv<Taps, Dynamic>(rowSource, Stride, VOff, kvWidth, vState, v_weight, c, h, t, convScale, unusedWindow, 0);
for (uint j = t; j < Tail; j += tokens) {
    float kw, vw;
    inputs_conv<Taps, Dynamic>(rowSource, Stride, KOff, kvWidth, kState, k_weight, c, h, t, convScale, kw, tokens + j);
    inputs_conv<Taps, Dynamic>(rowSource, Stride, VOff, kvWidth, vState, v_weight, c, h, t, convScale, vw, tokens + j);
    k_next[(size_t(row) * Tail + j) * kvWidth + c] = bfloat(kw);
    v_next[(size_t(row) * Tail + j) * kvWidth + c] = bfloat(vw);
}
size_t out = ((size_t(row) * KVHeads + h) * tokens + t) * Width + i;
k_out[out] = bfloat(clip_norm(kx, threadgroup_total<Groups>(kx * kx, partial, lane, group), as_type<float>(QueryClipBits)));
float inv = metal::precise::rsqrt(threadgroup_total<Groups>(vx * vx, partial, lane, group) / float(Width) + as_type<float>(EpsBits));
v_out[out] = bfloat(vx * inv);
`},
})
