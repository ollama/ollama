package inkling2

import (
	"math"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// projectConv is ShortMatmul(x, weight) followed by ShortConvolution
// with fixed taps over the product (ShortConvolutionAdd when residual is
// given), in one launch, with each step's arithmetic and roundings unchanged.
// It covers up to eight rows over one or more requests of equal length:
// x is BF16 [requests*tokens, K], weight BF16 [N, K] or, with scales and
// biases, the 8-bit affine copy uint32 [N, K/4] with BF16 scales and biases
// [N, K/64]; state is BF16 [requests, taps-1, N], conv [taps, N] and residual
// [requests, tokens, N] or nil. Each request's rows are computed as a lone
// request's would be. It returns the convolution result in dtype, the BF16
// product (the convolution's input) [requests, tokens, N] and the next states,
// or nils where it cannot run.
func projectConv(x, weight, scales, biases, state, conv, residual *mlx.Array, scale float32, dtype mlx.DType) (out, product, next *mlx.Array) {
	if !mlx.MetalIsAvailable() || x == nil || weight == nil || state == nil || conv == nil ||
		x.NumDims() != 2 || weight.NumDims() != 2 || state.NumDims() != 3 || conv.NumDims() != 2 ||
		x.DType() != mlx.DTypeBFloat16 || state.DType() != mlx.DTypeBFloat16 {
		return nil, nil, nil
	}
	total, width, columns := x.Dim(0), x.Dim(1), weight.Dim(0)
	seqs, taps := state.Dim(0), conv.Dim(0)
	if seqs < 1 || total%seqs != 0 || total+seqs*(taps-1) > 32 {
		return nil, nil, nil
	}
	tokens := total / seqs
	kernel := projectConvKernel
	if scales != nil || biases != nil {
		if scales == nil || biases == nil || weight.DType() != mlx.DTypeUint32 || scales.DType() != mlx.DTypeBFloat16 ||
			biases.DType() != mlx.DTypeBFloat16 || width%256 != 0 || weight.Dim(1)*4 != width || scales.Dim(1)*64 != width {
			return nil, nil, nil
		}
		kernel = projectConvQ8Kernel
	} else if weight.DType() != mlx.DTypeBFloat16 || width%8 != 0 || weight.Dim(1) != width || uint64(weight.Size()) > math.MaxUint32 {
		return nil, nil, nil
	}
	if tokens < 1 || total > shortMatmulRows || columns >= 32768 || columns < 1024 ||
		state.Dim(1) != taps-1 || state.Dim(2) != columns || conv.Dim(1) != columns ||
		(dtype != mlx.DTypeBFloat16 && dtype != mlx.DTypeFloat32) {
		return nil, nil, nil
	}
	hasResidual := 0
	if residual != nil {
		if residual.NumDims() != 3 || residual.Dim(0) != seqs || residual.Dim(1) != tokens || residual.Dim(2) != columns ||
			(residual.DType() != mlx.DTypeBFloat16 && residual.DType() != mlx.DTypeFloat32) {
			return nil, nil, nil
		}
		hasResidual = 1
	} else {
		residual, dtype = state, mlx.DTypeBFloat16
	}
	if scales == nil {
		if out, product, next := tensorProjectConv(x, weight, state, conv, residual, total, tokens, taps, hasResidual, scale, dtype); out != nil {
			return out, product, next
		}
	} else if batchedTensorQ8(seqs, total) {
		if out, product, next := tensorProjectConvQ8(x, weight, scales, biases, state, conv, residual, total, tokens, taps, hasResidual, scale, dtype); out != nil {
			return out, product, next
		}
	}
	inputs := []*mlx.Array{x, weight, state, conv, residual}
	if scales != nil {
		inputs = []*mlx.Array{x, weight, scales, biases, state, conv, residual}
	}
	const simdgroups = 8
	perSimdgroup := shortColumns(total)
	span := simdgroups * perSimdgroup
	result, ok := kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: inputs,
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: total},
			{Name: "Acc", Value: shortRowsCompiled(total)},
			{Name: "Columns", Value: perSimdgroup},
			{Name: "Tokens", Value: tokens},
			{Name: "Width", Value: width},
			{Name: "Taps", Value: taps},
			{Name: "HasResidual", Value: hasResidual},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "project_conv", Shape: []int32{int32(seqs), int32(tokens), int32(columns)}, DType: dtype},
			{Name: "project_conv_product", Shape: []int32{int32(seqs), int32(tokens), int32(columns)}, DType: mlx.DTypeBFloat16},
			{Name: "project_conv_next", Shape: []int32{int32(seqs), int32(taps - 1), int32(columns)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{(columns + span - 1) / span * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil, nil, nil
	}
	return result[0], result[1], result[2]
}

var projectConvKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_project_conv",
	Inputs:  []string{"x", "weight", "state", "conv", "residual"},
	Outputs: []string{"out", "product", "next"},
	Metal:   mlx.KernelSource{Header: load8Header, Source: projectConvSource},
})

const (
	projectConvWeightLoad = "load8(weight + size_t(col) * Width + k, wv[c]);"
	projectConvSource     = `
constexpr uint Tail = Taps - 1, Seqs = Rows / Tokens;
const uint columns = weight_shape[0];
const uint lane = thread_index_in_simdgroup, threads = threads_per_threadgroup.x;
const uint first = (threadgroup_position_in_grid.x * (threads / 32) + simdgroup_index_in_threadgroup) * Columns;
if (first >= columns) return;
// ShortMatmul with Columns columns per SIMD group, unstaged: each column's
// weights, then each row read once for all of them, every (column, row) sum
// running over k in order.
// Acc is a power of two at least Rows: the loops below unroll well for it.
float acc[Columns][Acc] = {};
const uint base = threadgroup_position_in_grid.y * Acc; // run-time zero (see shortRowsCompiled)
for (uint k0 = 0; k0 < Width; k0 += 256) {
    const uint k = k0 + lane * 8;
    if (k < Width) {
        float wv[Columns][8];
        for (uint c = 0; c < Columns; ++c) {
            const uint col = min(first + c, columns - 1);
            load8(weight + size_t(col) * Width + k, wv[c]);
        }
        for (uint m = 0; m < Acc && base + m < Rows; ++m) {
            float xv[8];
            load8(x + m * Width + k, xv);
            for (uint c = 0; c < Columns; ++c) {
                for (uint j = 0; j < 8; ++j) acc[c][m] = fma(xv[j], wv[c][j], acc[c][m]);
            }
        }
    }
}
for (uint cc = 0; cc < Columns; ++cc) {
    const uint c = first + cc;
    if (c >= columns) break;
    float rounded[Rows];
    for (uint m = 0; m < Rows; ++m) {
        const bfloat value = bfloat(simd_sum(acc[cc][m]));
        rounded[m] = float(value);
        if (lane == m) product[size_t(m) * columns + c] = value;
    }
    // ShortConvolution(Add) with fixed taps over each sequence's [state; product].
    if (lane < Rows + Seqs * Tail) {
#pragma clang fp contract(off)
#define WINDOW(s, j) ((j) < Tail ? float(state[(size_t(s) * Tail + (j)) * columns + c]) : rounded[(s) * Tokens + (j) - Tail])
        if (lane < Rows) {
            const uint s = lane / Tokens, t = lane % Tokens;
            float sum = 0.0f;
            for (uint i = 0; i < Taps; ++i) {
                const float p = WINDOW(s, t + i) * float(conv[size_t(i) * columns + c]);
                sum = i == 0 ? p : sum + p;
            }
            sum = sum + rounded[lane];
            const bfloat r = bfloat(sum * as_type<float>(ScaleBits));
            const size_t at = size_t(lane) * columns + c;
            out[at] = HasResidual ? OutT(float(residual[at]) + float(r)) : OutT(r);
        } else {
            const uint s = (lane - Rows) / Tail, j = (lane - Rows) % Tail;
            next[(size_t(s) * Tail + j) * columns + c] = bfloat(WINDOW(s, Tokens + j));
        }
#undef WINDOW
    }
}
`
)

// projectConvQ8Kernel is projectConv reading an 8-bit affine weight.
var projectConvQ8Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_project_conv_q8",
	Inputs:  []string{"x", "weight", "scales", "biases", "state", "conv", "residual"},
	Outputs: []string{"out", "product", "next"},
	Metal: mlx.KernelSource{Header: load8Header + q8Header, Source: strings.Replace(projectConvSource, projectConvWeightLoad,
		"load8q(weight + size_t(col) * (Width / 4) + k / 4, float(scales[size_t(col) * (Width / 64) + k / 64]), float(biases[size_t(col) * (Width / 64) + k / 64]), wv[c]);", 1)},
})
