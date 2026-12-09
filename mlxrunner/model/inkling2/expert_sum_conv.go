package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// expertSumConv is ExpertSum (NVFP4-scaled, routes in order) followed
// by ShortConvolutionAdd with fixed taps over the sums, in one launch, with
// each step's arithmetic and roundings unchanged. One request of up to sixteen
// tokens: inner FP32 [tokens*topK, N]; amax [tokens*topK]; ids [tokens, topK];
// state BF16 [1, taps-1, N]; conv [taps, N]; residual [1, tokens, N]. It
// returns the sum in dtype, the BF16 expert sum (the convolution's input)
// [1, tokens, N] and the next state, or nils.
func expertSumConv(inner, amax, maxima, denominator, ids, state, conv, residual *mlx.Array, topK, maxProduct int, scale float32, dtype mlx.DType) (out, sum, next *mlx.Array) {
	if !mlx.MetalIsAvailable() || inner == nil || amax == nil || maxima == nil || denominator == nil || ids == nil ||
		state == nil || conv == nil || residual == nil || inner.NumDims() != 2 || state.NumDims() != 3 ||
		conv.NumDims() != 2 || residual.NumDims() != 3 || state.DType() != mlx.DTypeBFloat16 ||
		maxima.DType() != mlx.DTypeFloat32 || denominator.DType() != mlx.DTypeFloat32 {
		return nil, nil, nil
	}
	routes, width := inner.Dim(0), inner.Dim(1)
	taps := conv.Dim(0)
	if topK < 1 || routes%topK != 0 || routes/topK > shortTargetRows || amax.Size() != routes || ids.Size() != routes ||
		state.Dim(0) != 1 || state.Dim(1) != taps-1 || state.Dim(2) != width || conv.Dim(1) != width ||
		residual.Dim(0) != 1 || residual.Dim(1) != routes/topK || residual.Dim(2) != width ||
		uint64(inner.Size()) > math.MaxInt32 || (dtype != mlx.DTypeBFloat16 && dtype != mlx.DTypeFloat32) {
		return nil, nil, nil
	}
	tokens := routes / topK
	denominator = denominator.Reshape(1)
	result, ok := expertSumConvKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{inner, amax, maxima, denominator, ids, state, conv, residual},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Tokens", Value: tokens},
			{Name: "TopK", Value: topK},
			{Name: "Taps", Value: taps},
			{Name: "MaxProduct", Value: maxProduct},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "sum_conv", Shape: []int32{1, int32(tokens), int32(width)}, DType: dtype},
			{Name: "sum_conv_sum", Shape: []int32{1, int32(tokens), int32(width)}, DType: mlx.DTypeBFloat16},
			{Name: "sum_conv_next", Shape: []int32{1, int32(taps - 1), int32(width)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{(width + 31) / 32 * 32, max(tokens, taps-1), 1},
		ThreadGroup: [3]int{32, max(tokens, taps-1), 1},
	})
	if !ok {
		return nil, nil, nil
	}
	return result[0], result[1], result[2]
}

var expertSumConvKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_expert_sum_conv",
	Inputs:  []string{"inner", "amax", "maxima", "denominator", "ids", "state", "conv", "residual"},
	Outputs: []string{"out", "sum", "next"},
	Metal: mlx.KernelSource{Source: `
#pragma clang fp contract(off) reassociate(off)
constexpr uint Tail = Taps - 1;
// One thread per (channel, token); a threadgroup holds 32 channels.
const uint cx = thread_position_in_threadgroup.x, t = thread_position_in_threadgroup.y;
const uint c = threadgroup_position_in_grid.x * 32 + cx;
threadgroup float sums[Tokens][32];
if (c < Width && t < Tokens) {
    // ExpertSum: routes in order, FP32 sum, BF16 result.
    float total = 0.0f;
    for (uint k = 0; k < TopK; ++k) {
        const uint route = t * TopK + k;
        float value = float(inner[size_t(route) * Width + c]);
        value *= (float(amax[route]) * float(maxima[uint(ids[route])])) / (float(denominator[0]) * float(MaxProduct));
        value = float(bfloat(value));
        total = k == 0 ? value : total + value;
    }
    const bfloat rounded = bfloat(total);
    sum[size_t(t) * Width + c] = rounded;
    sums[t][cx] = float(rounded);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (c >= Width) return;
// ShortConvolutionAdd with fixed taps over [state; sums].
#define WINDOW(j) ((j) < Tail ? float(state[size_t(j) * Width + c]) : sums[(j) - Tail][cx])
if (t < Tokens) {
    float acc = 0.0f;
    for (uint i = 0; i < Taps; ++i) {
        const float p = WINDOW(t + i) * float(conv[size_t(i) * Width + c]);
        acc = i == 0 ? p : acc + p;
    }
    acc = acc + sums[t][cx];
    const bfloat r = bfloat(acc * as_type<float>(ScaleBits));
    const size_t at = size_t(t) * Width + c;
    out[at] = OutT(float(residual[at]) + float(r));
}
if (t < Tail) next[size_t(t) * Width + c] = bfloat(WINDOW(Tokens + t));
#undef WINDOW
`},
})
