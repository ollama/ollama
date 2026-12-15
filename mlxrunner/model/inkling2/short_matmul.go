package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// shortMatmulRows bounds the rows of one short product. Every lane holds
// each row's sums, and more rows rereading the inputs cost more than a second
// read of the weight.
const shortMatmulRows = 8

// shortMatmul multiplies a few rows x [rows, K] by weight [N, K] transposed,
// reading the weight once. Each row accumulates in FP32 in the same order
// whatever the number of rows, so a row's result does not depend on the rows
// computed with it. The result has the promoted dtype of x and weight.
// It returns nil when the Metal kernel cannot run.
func shortMatmul(x, weight *mlx.Array) *mlx.Array {
	return shortMatmulLaunch(x, weight, false, 0)
}

// shortMatmulSoftcap is shortMatmul with FP32 results, followed by
// cap * tanh(y / cap) in FP32 when cap is positive.
func shortMatmulSoftcap(x, weight *mlx.Array, cap float32) *mlx.Array {
	return shortMatmulLaunch(x, weight, true, max(cap, 0))
}

func shortMatmulLaunch(x, weight *mlx.Array, wide bool, cap float32) *mlx.Array {
	if !mlx.MetalIsAvailable() || x == nil || weight == nil || x.NumDims() != 2 || weight.NumDims() != 2 {
		return nil
	}
	rows, width, columns := x.Dim(0), x.Dim(1), weight.Dim(0)
	if rows < 1 || rows > shortMatmulRows || width%8 != 0 || weight.Dim(1) != width || columns < 1 ||
		uint64(weight.Size()) > math.MaxUint32 {
		return nil
	}
	floats := func(a *mlx.Array) bool { return a.DType() == mlx.DTypeFloat32 || a.DType() == mlx.DTypeBFloat16 }
	if !floats(x) || !floats(weight) {
		return nil
	}
	out := mlx.DTypeBFloat16
	if wide || x.DType() == mlx.DTypeFloat32 || weight.DType() == mlx.DTypeFloat32 {
		out = mlx.DTypeFloat32
	}
	// Vocabulary-sized products stage the rows once per threadgroup for four
	// columns per SIMD group. Narrow ones spread over more threadgroups.
	staged, perSimdgroup, simdgroups := 0, 1, 8
	if columns >= 32768 {
		staged, perSimdgroup = 1, 4
	}
	if columns < 1024 {
		simdgroups = 2
	}
	span := simdgroups * perSimdgroup
	result, ok := shortMatmulKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: out}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Width", Value: width},
			{Name: "Columns", Value: perSimdgroup},
			{Name: "Staged", Value: staged},
			{Name: "CapBits", Value: int(math.Float32bits(cap))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "short_matmul", Shape: []int32{int32(rows), int32(columns)}, DType: out}},
		Grid:        [3]int{(columns + span - 1) / span * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return result[0]
}

// load8 reads eight consecutive values as FP32.
const load8Header = `
inline void load8(const device bfloat16_t* p, thread float* out) {
    uint4 v = *((const device uint4*)p);
    out[0] = as_type<float>(v.x << 16); out[1] = as_type<float>(v.x & 0xffff0000u);
    out[2] = as_type<float>(v.y << 16); out[3] = as_type<float>(v.y & 0xffff0000u);
    out[4] = as_type<float>(v.z << 16); out[5] = as_type<float>(v.z & 0xffff0000u);
    out[6] = as_type<float>(v.w << 16); out[7] = as_type<float>(v.w & 0xffff0000u);
}
inline void load8(const device float* p, thread float* out) {
    float4 a = *((const device float4*)p), b = *((const device float4*)(p + 4));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
`

var shortMatmulKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_matmul",
	Inputs:  []string{"x", "weight"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: load8Header, Source: `
// Each lane reduces 8 consecutive values of every 256 in the same order
// whether or not the rows are staged, for any row count.
const uint columns = weight_shape[0];
const uint lane = thread_index_in_simdgroup, threads = threads_per_threadgroup.x;
const uint first = (threadgroup_position_in_grid.x * (threads / 32) + simdgroup_index_in_threadgroup) * Columns;
threadgroup float staged[Staged ? Rows * 256 : 1];
static_assert(Columns * Rows <= 32, "one lane per result");
float acc[Columns][Rows] = {};
for (uint k0 = 0; k0 < Width; k0 += 256) {
    if (Staged) {
        for (uint i = thread_index_in_threadgroup; i < Rows * 256; i += threads) {
            uint k = k0 + i % 256;
            staged[i] = k < Width ? float(x[(i / 256) * Width + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint k = k0 + lane * 8;
    for (uint c = 0; c < Columns && k < Width; ++c) {
        if (first + c >= columns) break;
        float wv[8];
        load8(weight + size_t(first + c) * Width + k, wv);
        for (uint m = 0; m < Rows; ++m) {
            float xv[8];
            if (Staged) {
                for (uint j = 0; j < 8; ++j) xv[j] = staged[m * 256 + lane * 8 + j];
            } else {
                load8(x + m * Width + k, xv);
            }
            for (uint j = 0; j < 8; ++j) acc[c][m] = fma(xv[j], wv[j], acc[c][m]);
        }
    }
    if (Staged) threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (CapBits == 0) {
    for (uint c = 0; c < Columns; ++c) {
        for (uint m = 0; m < Rows; ++m) {
            float sum = simd_sum(acc[c][m]);
            if (lane == 0 && first + c < columns) y[m * columns + first + c] = OutT(sum);
        }
    }
    return;
}
// A capped result's tanh is costly; lane c * Rows + m finishes result (c, m).
float mine = 0.0f;
for (uint c = 0; c < Columns; ++c) {
    for (uint m = 0; m < Rows; ++m) {
        float sum = simd_sum(acc[c][m]);
        if (lane == c * Rows + m) mine = sum;
    }
}
const uint c = lane / Rows, m = lane % Rows;
if (c < Columns && first + c < columns) {
    float cap = as_type<float>(CapBits);
    y[m * columns + first + c] = OutT(metal::precise::tanh(mine / cap) * cap);
}
`},
})
