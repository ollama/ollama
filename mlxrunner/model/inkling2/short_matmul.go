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
// It returns nil when no supported kernel can run.
func shortMatmul(x, weight *mlx.Array) *mlx.Array {
	return shortMatmulLaunch(x, weight, false, 0)
}

// shortMatmulSoftcap is shortMatmul with FP32 results, followed by
// cap * tanh(y / cap) in FP32 when cap is positive.
func shortMatmulSoftcap(x, weight *mlx.Array, cap float32) *mlx.Array {
	return shortMatmulLaunch(x, weight, true, max(cap, 0))
}

func shortMatmulLaunch(x, weight *mlx.Array, wide bool, cap float32) *mlx.Array {
	metal := mlx.MetalIsAvailable()
	if (!metal && !mlx.CUDAIsAvailable()) || x == nil || weight == nil || x.NumDims() != 2 || weight.NumDims() != 2 {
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
	if !metal {
		return shortMatmulBandedApply(x, weight, rows, width, columns, out, cap)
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

// MLX derives CUDA pointer types from the actual inputs but caches compiled
// variants by template arguments. Both input types belong in that key.
func shortMatmulCUDATypes(x, weight *mlx.Array, out mlx.DType) []mlx.KernelDTypeArg {
	return []mlx.KernelDTypeArg{
		{Name: "OutT", DType: out},
		{Name: "InputT", DType: x.DType()},
		{Name: "WeightT", DType: weight.DType()},
	}
}

// shortMatmulChunk is the width of the reduction slice a warp walks in one
// step, and of the activation tile a threadgroup stages in shared memory.
const shortMatmulChunk = 256

// shortMatmulPlan is the launch geometry of the banded CUDA kernel: each warp
// takes plan.columns output columns over a contiguous slice of the reduction,
// plan.bands warps split that reduction and add their partial sums in shared
// memory, and plan.groups column groups share one threadgroup.
type shortMatmulPlan struct {
	columns, bands, groups int
}

// tuneShortMatmul picks a launch geometry for rows of width values against a
// weight of columns rows of width. It depends on the shape alone, never on the
// row count, so a row's result does not depend on the rows computed with it.
func tuneShortMatmul(width, columns int) shortMatmulPlan {
	chunks := (width + shortMatmulChunk - 1) / shortMatmulChunk
	switch {
	case columns >= 32768:
		// A vocabulary-sized product stages the rows once per threadgroup for
		// 32 columns.
		return shortMatmulPlan{columns: 4, bands: 1, groups: 8}
	case columns >= 2048:
		// A wide product: four columns per warp read the staged rows once for
		// four weights, four warps to a threadgroup, so 2304 columns still
		// cover the device.
		return shortMatmulPlan{columns: 4, bands: 1, groups: 4}
	case columns >= 1024:
		return shortMatmulPlan{columns: 2, bands: 1, groups: 4}
	case columns >= 512:
		return shortMatmulPlan{columns: 1, bands: 1, groups: 4}
	}
	// A narrow product has too few columns to fill the device, so its warps
	// split the reduction instead: one column per warp, one warp per
	// threadgroup, and every band covers whole 256-wide chunks.
	bands := 1
	for _, candidate := range []int{9, 8, 6, 4, 3, 2} {
		if chunks%candidate == 0 {
			bands = candidate
			break
		}
	}
	return shortMatmulPlan{columns: 1, bands: bands, groups: 1}
}

// shortMatmulBandedApply launches the banded CUDA kernel, or returns nil.
func shortMatmulBandedApply(x, weight *mlx.Array, rows, width, columns int, out mlx.DType, cap float32) *mlx.Array {
	plan := tuneShortMatmul(width, columns)
	span := plan.columns * plan.groups
	threads := 32 * plan.bands * plan.groups
	// gpuLaunch grid is in threads: mlx divides it by the thread group.
	blocks := (columns + span - 1) / span
	staged := 0
	if plan.groups > 1 {
		// The rows are worth staging once per threadgroup only when more than
		// one warp reads them.
		staged = 1
	}
	launch := mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight},
		DTypes: shortMatmulCUDATypes(x, weight, out),
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Width", Value: width},
			{Name: "Columns", Value: plan.columns},
			{Name: "Bands", Value: plan.bands},
			{Name: "Groups", Value: plan.groups},
			{Name: "Staged", Value: staged},
			{Name: "CapBits", Value: int(math.Float32bits(cap))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "short_matmul_banded", Shape: []int32{int32(rows), int32(columns)}, DType: out}},
		Grid:        [3]int{blocks * threads, 1, 1},
		ThreadGroup: [3]int{threads, 1, 1},
	}
	result, ok := shortMatmulBanded.ApplyCUDA(launch)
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

// shortMatmulBandedLoad reads eight consecutive values as FP32; the BF16 case
// widens a 16-byte load in place, and a lane's eight values are the eight
// products it adds to each row's sum, in ascending k.
const shortMatmulBandedLoad = `
inline void short_load8(const __nv_bfloat16* p, float* out) {
    uint4 v = *((const uint4*)p);
    out[0] = __uint_as_float(v.x << 16); out[1] = __uint_as_float(v.x & 0xffff0000u);
    out[2] = __uint_as_float(v.y << 16); out[3] = __uint_as_float(v.y & 0xffff0000u);
    out[4] = __uint_as_float(v.z << 16); out[5] = __uint_as_float(v.z & 0xffff0000u);
    out[6] = __uint_as_float(v.w << 16); out[7] = __uint_as_float(v.w & 0xffff0000u);
}
inline void short_load8(const float* p, float* out) {
    float4 a = *((const float4*)p), b = *((const float4*)(p + 4));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
// short_total sums the 32 lanes' partial sums; every lane ends with the same
// total, in a lane order that does not depend on how many rows a lane holds.
inline float short_total(float v) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
`

// shortMatmulBanded is the CUDA short-product kernel. Each warp owns Columns
// output columns and a contiguous slice of the reduction; a lane holds eight
// consecutive values of every 256, so the products of one row land in
// ascending k and the lanes are summed in a fixed tree. A row's sums are the
// same whichever rows share its launch, and Bands partial sums are added in
// ascending band order.
//
// With Groups above one, the rows of one 256-wide chunk are staged in shared
// memory for every warp of the threadgroup, so staging costs the threadgroup
// one read of the rows instead of one per warp.
var shortMatmulBanded = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_matmul_banded",
	Inputs:  []string{"x", "weight"},
	Outputs: []string{"y"},
	CUDA: mlx.KernelSource{Header: shortMatmulBandedLoad, Source: `const int columns = weight_shape[0];
const int lane = threadIdx.x % 32;
const int warp = threadIdx.x / 32;
const int band = warp / Groups;
const int group = warp - band * Groups;
const int perBand = (Width + 255) / 256 / Bands;
const int bandStart = band * perBand * 256;
const int first = (blockIdx.x * Groups + group) * Columns;
static_assert(Columns * Rows <= 32, "one lane pair per result");
__shared__ float staged[Staged ? Rows * 256 : 1];
__shared__ float partial[Bands * Groups * Columns * Rows];

float acc[Columns][Rows] = {};
for (int t = 0; t < perBand; ++t) {
    const int k0 = bandStart + t * 256;
    if (Staged) {
        for (int run = threadIdx.x; run < Rows * 32; run += (int)blockDim.x) {
            const int row = run / 32, offset = (run % 32) * 8;
            const int k = k0 + offset;
            float v[8];
            if (k + 8 <= Width) {
                short_load8(x + (size_t)row * Width + k, v);
            } else {
                for (int j = 0; j < 8; ++j) v[j] = k + j < Width ? (float)x[(size_t)row * Width + k + j] : 0.0f;
            }
            float* slot = staged + row * 256 + offset;
            *(float4*)slot = make_float4(v[0], v[1], v[2], v[3]);
            *(float4*)(slot + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
        __syncthreads();
    }
    const int k = k0 + lane * 8;
    if (k < Width) {
        for (int c = 0; c < Columns; ++c) {
            const int column = first + c;
            if (column >= columns) break;
            float wv[8];
            short_load8(weight + (size_t)column * Width + k, wv);
            for (int m = 0; m < Rows; ++m) {
                float xv[8];
                if (Staged) {
                    short_load8(staged + m * 256 + lane * 8, xv);
                } else {
                    short_load8(x + (size_t)m * Width + k, xv);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[c][m] = __fmaf_rn(xv[j], wv[j], acc[c][m]);
            }
        }
    }
    if (Staged) __syncthreads();
}
if (Bands == 1) {
    if (CapBits == 0) {
        for (int c = 0; c < Columns; ++c) {
            const int column = first + c;
            if (column >= columns) break;
            for (int m = 0; m < Rows; ++m) {
                const float sum = short_total(acc[c][m]);
                if (lane == 0) y[(size_t)m * columns + column] = (OutT)sum;
            }
        }
        return;
    }
    // A capped result's tanh is costly: lane c * Rows + m finishes result (c, m).
    float mine = 0.0f;
    for (int c = 0; c < Columns; ++c) {
        for (int m = 0; m < Rows; ++m) {
            const float sum = short_total(acc[c][m]);
            if (lane == c * Rows + m) mine = sum;
        }
    }
    const int c = lane / Rows, m = lane % Rows;
    if (c < Columns && first + c < columns) {
        const float cap = __uint_as_float(CapBits);
        y[(size_t)m * columns + first + c] = (OutT)(tanhf(mine / cap) * cap);
    }
    return;
}
for (int c = 0; c < Columns; ++c) {
    for (int m = 0; m < Rows; ++m) {
        const float sum = short_total(acc[c][m]);
        if (lane == 0) partial[(band * Groups + group) * Columns * Rows + c * Rows + m] = sum;
    }
}
__syncthreads();
if (threadIdx.x < Columns * Rows) {
    const int c = threadIdx.x / Rows, m = threadIdx.x % Rows;
    const int column = blockIdx.x * Groups * Columns + c;
    float sum = 0.0f;
    #pragma unroll
    for (int b = 0; b < Bands; ++b) sum += partial[b * Groups * Columns * Rows + c * Rows + m];
    if (column < columns) {
        if (CapBits == 0) {
            y[(size_t)m * columns + column] = (OutT)sum;
        } else {
            const float cap = __uint_as_float(CapBits);
            y[(size_t)m * columns + column] = (OutT)(tanhf(sum / cap) * cap);
        }
    }
}`},
})
