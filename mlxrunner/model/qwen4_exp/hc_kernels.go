package qwen4_exp

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Hyper-connection glue fused around the connection's two projections. Each
// returns nil when the Metal kernel cannot take the inputs, and the caller
// keeps the graph path, which stays the reference.

// hcActivationMetal is the connection's bf16 elementwise chain as MLX computes
// it, with every step's result rounded to bf16.
const hcActivationMetal = mlxSigmoidMetal + `
// mlx_silu is silu(x / count) as the compiled graph computes it in bf16: the
// divide, the sigmoid and the product each round to bf16.
template <typename T>
inline T mlx_silu(T x, float count) {
    T a = T(float(x) / float(T(count)));
    return T(float(a) * float(mlx_sigmoid<T>(float(a))));
}
`

// hcStreamRows checks the flat stream layout before sizing the grid. The
// output shape keeps the leading dimensions, so a matching total size alone
// cannot establish how many rows the kernel can write.
func hcStreamRows(x *mlx.Array, streams, hidden int) int {
	// Float16 sigmoid and arithmetic round differently in the MLX graph.
	if dtype := x.DType(); dtype != mlx.DTypeBFloat16 && dtype != mlx.DTypeFloat32 {
		return 0
	}
	if x.NumDims() != 2 && x.NumDims() != 3 || streams < 1 || hidden < 1 ||
		streams > math.MaxInt32/hidden || x.Dim(-1) != streams*hidden {
		return 0
	}
	return x.Size() / (streams * hidden)
}

// mxfp8ProjectSiLU keeps the packed projection for the inject logits and
// writes the activated head from the same rounded BF16 values.
func mxfp8ProjectSiLU(l nn.LinearLayer, x *mlx.Array, count float32, siluWidth int) (raw, silu *mlx.Array) {
	q := mxfp8Linear(l)
	if q == nil {
		return nil, nil
	}
	rows := mxfp8ProjectionShape(x, q.Weight, q.Scales)
	outputs := q.Weight.Dim(0)
	if rows == 0 || x.Dim(-1) > 8192 || siluWidth < 1 || siluWidth > outputs || x.Dim(-1) >= 1024 && outputs >= 1024 {
		return nil, nil
	}
	// One threadgroup per column, at most 8 KiB of unscaled dots
	// (8 rows by 256 blocks) in threadgroup memory.
	const threads = 256
	out, ok := hcDownKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, q.Weight, q.Scales},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Inputs", Value: x.Dim(-1)},
			{Name: "Outputs", Value: outputs},
			{Name: "Threads", Value: threads},
			{Name: "SiluWidth", Value: siluWidth},
			{Name: "CountBits", Value: int(math.Float32bits(count))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: kernelTailShape(x, outputs), DType: mlx.DTypeBFloat16},
			{Name: "silu", Shape: kernelTailShape(x, siluWidth), DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{outputs * threads, 1, 1},
		ThreadGroup: [3]int{threads, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

var hcDownKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_down",
	Inputs:  []string{"x", "weight", "scales"},
	Outputs: []string{"out", "silu"},
	Metal: mlx.KernelSource{Header: mxfp8DotMetal + hcActivationMetal, Source: `
constexpr uint Lanes = Rows == 1 ? 32 : 16;
constexpr uint Width = Rows == 1 ? 8 : 32;
constexpr uint Dots = Inputs / Width;
uint col = threadgroup_position_in_grid.x;
uint t = thread_index_in_threadgroup;
threadgroup float parts[Rows][Dots];
for (uint i = t; i < Dots; i += Threads) {
    float v[Rows] = {};
#pragma unroll
    for (uint j = 0; j < Width / 4; ++j) {
        uint k = i * Width / 4 + j;
        float4 w = e4m3_values(weight[size_t(col) * (Inputs / 4) + k]);
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            float4 a = bf16_values(x + r * Inputs + 4 * k);
            v[r] = add_products<Rows>(v[r], a, w);
        }
    }
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        parts[r][i] = v[r];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// All independent dots are ready. Sum them in the same lane order as
// the stock projection, regardless of how many threads computed them.
uint r = t / Lanes;
if (r < Rows) {
    uint slot = t % Lanes;
    float value = 0.0f;
#pragma unroll
    for (uint i = slot; i < Dots; i += Lanes) {
        float scale = mxfp8_scale(scales[size_t(col) * (Inputs / 32) + i * Width / 32]);
        value = add_scaled_dot<Rows>(value, parts[r][i], scale);
    }
    value = reduce_projection<Rows>(value);
    if (slot == 0) {
        T down = T(value);
        out[r * Outputs + col] = down;
        if (col < SiluWidth) {
            silu[r * SiluWidth + col] = mlx_silu<T>(down, as_type<float>(uint(CountBits)));
        }
    }
}
`},
})

// hcMix is a connection's branch input: the streams of normed
// [B, L, streams*hidden], each gated by sigmoid(mix of the same shape),
// averaged over the S streams. Each step rounds to normed's dtype in the
// graph's order. It returns [B, L, hidden] in normed's dtype, or nil when the Metal
// kernel cannot take the inputs.
func hcMix(normed, mix *mlx.Array, streams, hidden int) *mlx.Array {
	// MLX skips the sum for one stream (preserving negative zero) and
	// groups streams eight apart for larger reductions.
	if streams < 2 || streams > 8 || !mlx.MetalIsAvailable() {
		return nil
	}
	rows := hcStreamRows(normed, streams, hidden)
	if rows < 1 || mix.DType() != normed.DType() || hcStreamRows(mix, streams, hidden) != rows {
		return nil
	}
	out, ok := hcMixKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{normed, mix},
		DTypes:      []mlx.KernelDTypeArg{{Name: "T", DType: normed.DType()}},
		Ints:        []mlx.KernelIntArg{{Name: "Streams", Value: streams}, {Name: "Hidden", Value: hidden}},
		Outputs:     []mlx.KernelOutput{{Name: "branch", Shape: kernelTailShape(normed, hidden), DType: normed.DType()}},
		Grid:        [3]int{hidden, rows, 1},
		ThreadGroup: [3]int{min(hidden, 256), 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var hcMixKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_mix",
	Inputs:  []string{"normed", "mix"},
	Outputs: []string{"branch"},
	Metal: mlx.KernelSource{Header: mlxSigmoidMetal, Source: `
uint j = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (j >= Hidden) {
    return;
}
T sum = T(0.0f);
for (uint s = 0; s < Streams; ++s) {
    uint i = (row * Streams + s) * Hidden + j;
    T gated = T(float(normed[i]) * float(mlx_sigmoid<T>(float(mix[i]))));
    sum = T(float(sum) + float(gated));
}
branch[row * Hidden + j] = T(float(sum) / float(Streams));
`},
})

// hcInjectRows requires one logit per stream within each packed row.
func hcInjectRows(residual, branch, logits *mlx.Array, streams, hidden, stride, offset int) int {
	// Above 256 the stream count can round when stored as BF16. Leave
	// those counts to the graph, which uses the model's typed scalar.
	if streams > 256 || !mlx.MetalIsAvailable() || stride < streams || stride > math.MaxInt32 || offset < 0 || offset > stride-streams {
		return 0
	}
	rows := hcStreamRows(residual, streams, hidden)
	if rows < 1 || branch.DType() != residual.DType() || logits.DType() != residual.DType() || branch.Size() != rows*hidden || logits.Size() != rows*stride {
		return 0
	}
	return rows
}

// hcInject adds a branch result back into the residual streams: residual
// [rows, S, H] plus 2*sigmoid(logit/S) times branch [rows, H], where each
// row's S logits sit at logitOffset within packed rows of logitStride
// elements (the connection's packed input projection output).
// hcInject reads the residual [B, L, streams*hidden], branch [B, L, hidden]
// and logits [B, L, logitStride] flat, so the caller passes them as they
// arrive; it returns the residual's shape. streamCount and hidden come as
// parameters, not from the arrays' dimensions.
func hcInject(residual, branch, logits *mlx.Array, streamCount, hidden, logitStride, logitOffset int) *mlx.Array {
	rows := hcInjectRows(residual, branch, logits, streamCount, hidden, logitStride, logitOffset)
	if rows == 0 {
		return nil
	}
	out, ok := hcInjectKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{residual, branch, logits},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: residual.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Streams", Value: streamCount},
			{Name: "Hidden", Value: hidden},
			{Name: "LogitStride", Value: logitStride},
			{Name: "LogitOffset", Value: logitOffset},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: kernelTailShape(residual, streamCount*hidden), DType: residual.DType()}},
		Grid:        [3]int{streamCount * hidden, rows, 1},
		ThreadGroup: [3]int{min(streamCount*hidden, 256), 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

// The graph rounds the sigmoid and the weighted branch before adding
// the residual. A rounding error near cancellation can dominate the norm.
const hcInjectWeight = mlxSigmoidMetal + `
template <typename T>
inline float hc_inject_weight(float logit, float streams) {
    return 2.0f * float(mlx_sigmoid<T>(logit / streams));
}

template <typename T>
inline T hc_update(T residual, T branch, float weight) {
    T update = T(weight * float(branch));
    return T(float(residual) + float(update));
}
`

var hcInjectKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_inject",
	Inputs:  []string{"residual", "branch", "logits"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: hcInjectWeight, Source: `
uint i = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (i >= Streams * Hidden) {
    return;
}
uint s = i / Hidden, j = i % Hidden;
float w = hc_inject_weight<T>(float(logits[row * LogitStride + LogitOffset + s]), float(Streams));
uint index = row * Streams * Hidden + i;
out[index] = hc_update<T>(residual[index], branch[row * Hidden + j], w);
`},
})

// hcInjectNorm is hcInject followed by the next connection's stream RMS norm
// over each stream of the injected residual, with weight [S, H] already
// offset by one. It returns the residual and its normalization.
// hcInjectNorm reads the same flat inputs as hcInject and returns both the
// injected residual and its stream norm in the residual's shape.
func hcInjectNorm(residual, branch, logits *mlx.Array, streamCount, hidden, logitStride, logitOffset int, weight *mlx.Array, eps float32) (*mlx.Array, *mlx.Array) {
	rows := hcInjectRows(residual, branch, logits, streamCount, hidden, logitStride, logitOffset)
	// Match StreamRMSNorm’s four adjacent values per lane.
	threads := hidden / 4
	if rows == 0 || hidden%256 != 0 || threads > 512 || weight.Size() != streamCount*hidden ||
		weight.DType() != mlx.DTypeFloat32 && weight.DType() != mlx.DTypeBFloat16 {
		return nil, nil
	}
	shape := kernelTailShape(residual, streamCount*hidden)
	out, ok := hcInjectNormKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{residual, branch, logits, weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: residual.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Streams", Value: streamCount},
			{Name: "Hidden", Value: hidden},
			{Name: "LogitStride", Value: logitStride},
			{Name: "LogitOffset", Value: logitOffset},
			{Name: "Threads", Value: threads},
			{Name: "EpsBits", Value: int(math.Float32bits(eps))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: shape, DType: residual.DType()},
			{Name: "normed", Shape: shape, DType: residual.DType()},
		},
		Grid:        [3]int{threads, streamCount, rows},
		ThreadGroup: [3]int{threads, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

var hcInjectNormKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_hc_inject_norm",
	Inputs:  []string{"residual", "branch", "logits", "weight"},
	Outputs: []string{"out", "normed"},
	Metal: mlx.KernelSource{Header: hcInjectWeight, Source: `
#pragma clang fp contract(off)
uint t = thread_index_in_threadgroup;
uint s = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z;
constexpr uint per = Hidden / Threads;
uint base = (row * Streams + s) * Hidden;
float w = hc_inject_weight<T>(float(logits[row * LogitStride + LogitOffset + s]), float(Streams));
float v[per];
float square = 0.0f;
for (uint k = 0; k < per; ++k) {
    uint j = t * per + k;
    // The norm reads the stored residual, as the unfused path does.
    T stored = hc_update<T>(residual[base + j], branch[row * Hidden + j], w);
    out[base + j] = stored;
    v[k] = float(stored);
    square += v[k] * v[k];
}
threadgroup float partial[32];
square = simd_sum(square);
if (thread_index_in_simdgroup == 0) {
    partial[simdgroup_index_in_threadgroup] = square;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0) {
    float total = thread_index_in_simdgroup < Threads / 32 ? partial[thread_index_in_simdgroup] : 0.0f;
    total = simd_sum(total);
    if (thread_index_in_simdgroup == 0) {
        partial[0] = total;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float invRMS = 1.0f / metal::precise::sqrt(partial[0] * (1.0f / float(Hidden)) + as_type<float>(uint(EpsBits)));
for (uint k = 0; k < per; ++k) {
    uint j = t * per + k;
    normed[base + j] = T(v[k] * invRMS * float(weight[s * Hidden + j]));
}
`},
})
