package inkling2

// ShortMatmul and
// GroupedShortMatmul on 8-bit affine weights (MLX's packing: four values per
// uint32, low byte first; BF16 scale and bias per 64 columns of K). Each lane
// reads 8 bytes instead of 16 and accumulates in the BF16 kernels' order, so a
// row's result still does not depend on the rows computed with it.

import (
	"math"
	"strings"

	"github.com/ollama/ollama/mlx"
)

const q8Header = `
inline void load8q(const device uint32_t* q, float s, float b, thread float* out) {
    uint2 v = *((const device uint2*)q);
    for (uint j = 0; j < 4; ++j) {
        out[j] = fma(float((v.x >> (8 * j)) & 0xffu), s, b);
        out[j + 4] = fma(float((v.y >> (8 * j)) & 0xffu), s, b);
    }
}
`

var shortMatmulQ8Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_matmul_q8",
	Inputs:  []string{"x", "weight", "scales", "biases"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: load8Header + q8Header, Source: `
const uint columns = weight_shape[0];
// Rows is at least Total, the row count. Where they differ the loops stop at
// Total through base, a run-time zero, which keeps them rolled (see
// shortRowsCompiled); a bound computed once measured slower.
const uint base = Rows == Total ? 0 : threadgroup_position_in_grid.y * Rows;
const uint lane = thread_index_in_simdgroup;
const uint col = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
if (col >= columns) return;
const device uint32_t* w = weight + size_t(col) * (Width / 4);
const device bfloat16_t* s = scales + size_t(col) * (Width / 64);
const device bfloat16_t* b = biases + size_t(col) * (Width / 64);
float acc[Rows] = {};
for (uint k0 = 0; k0 < Width; k0 += 256) {
    const uint k = k0 + lane * 8;
    if (k >= Width) continue;
    float wv[8];
    load8q(w + k / 4, float(s[k / 64]), float(b[k / 64]), wv);
    for (uint m = 0; m < Rows && (Rows == Total || base + m < Total); ++m) {
        float xv[8];
        load8(x + m * Width + k, xv);
        for (uint j = 0; j < 8; ++j) acc[m] = fma(xv[j], wv[j], acc[m]);
    }
}
for (uint m = 0; m < Rows && (Rows == Total || base + m < Total); ++m) {
    float sum = simd_sum(acc[m]);
    if (lane == 0) y[m * columns + col] = OutT(sum);
}
`},
})

// shortMatmulQ8 is ShortMatmul for an 8-bit affine weight [N, K/4]
// (uint32) with BF16 scales and biases [N, K/64], for up to eight rows of x
// [rows, K]. It returns nil when the kernel cannot run.
func shortMatmulQ8(x, weight, scales, biases *mlx.Array) *mlx.Array {
	if !mlx.MetalIsAvailable() || x == nil || x.NumDims() != 2 || weight.NumDims() != 2 || weight.DType() != mlx.DTypeUint32 ||
		scales.DType() != mlx.DTypeBFloat16 || biases.DType() != mlx.DTypeBFloat16 ||
		(x.DType() != mlx.DTypeFloat32 && x.DType() != mlx.DTypeBFloat16) {
		return nil
	}
	rows, width, columns := x.Dim(0), x.Dim(1), weight.Dim(0)
	if rows < 1 || rows > 8 || width%256 != 0 || weight.Dim(1)*4 != width || scales.Dim(1)*64 != width ||
		uint64(weight.Size()) > math.MaxUint32 {
		return nil
	}
	out := mlx.DTypeBFloat16
	if x.DType() == mlx.DTypeFloat32 {
		out = mlx.DTypeFloat32
	}
	const simdgroups = 8
	result, ok := shortMatmulQ8Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{x, weight, scales, biases},
		DTypes:      []mlx.KernelDTypeArg{{Name: "OutT", DType: out}},
		Ints:        []mlx.KernelIntArg{{Name: "Rows", Value: shortRowsCompiled(rows)}, {Name: "Total", Value: rows}, {Name: "Width", Value: width}},
		Outputs:     []mlx.KernelOutput{{Name: "short_matmul_q8", Shape: []int32{int32(rows), int32(columns)}, DType: out}},
		Grid:        [3]int{(columns + simdgroups - 1) / simdgroups * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return result[0]
}

// groupedShortMatmulQ8Kernel is groupedShortMatmul reading an 8-bit affine
// weight: the BF16 source with its weight pointers and loads replaced by load8q.
var groupedShortMatmulQ8Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_grouped_short_matmul_q8",
	Inputs:  []string{"x", "squares", "weight", "scales", "biases"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: load8Header + q8Header, Source: strings.Replace(strings.Replace(groupedShortMatmulSource,
		"const device bfloat16_t* w = weight + size_t(col) * Width;",
		"const device uint32_t* w = weight + size_t(col) * (Width / 4);\nconst device bfloat16_t* sc = scales + size_t(col) * (Width / 64);\nconst device bfloat16_t* bi = biases + size_t(col) * (Width / 64);", 1),
		"load8(w + k, wv);", "load8q(w + k / 4, float(sc[k / 64]), float(bi[k / 64]), wv);", 1)},
})
