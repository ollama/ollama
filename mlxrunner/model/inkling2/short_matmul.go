package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// shortMatmulRows bounds the rows of one short product: a verification tree
// of up to sixteen rows reads the weight once. Every lane holds each row's
// sums.
const shortMatmulRows = 16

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
	// BF16 products below vocabulary size run on the matrix units where the
	// device has them, at every row count, so decode and verification agree.
	// The capped vocabulary head keeps the SIMD order its exact rescoring
	// reproduces.
	if !wide && columns < 32768 {
		if result := tensorShortMatmul(x, weight, out, cap); result != nil {
			return result
		}
	}
	// Vocabulary-sized products compute several columns per SIMD group (see
	// vocabularyColumns). Narrow ones spread over more threadgroups, one
	// column per SIMD group up to a block of eight rows, where the weight
	// read bounds them; a larger block reads its rows once for several
	// columns.
	staged, perSimdgroup, simdgroups := 0, shortColumns(rows), 8
	if columns >= 32768 {
		staged, perSimdgroup = vocabularyColumns(rows)
		if probeHeadCols > 0 { // PROBE
			perSimdgroup = probeHeadCols
		}
		if probeHeadSG > 0 { // PROBE
			simdgroups = probeHeadSG
		}
		if probeHeadUnstaged { // PROBE
			staged = 0
		}
		if probeHeadStaged { // PROBE
			staged, perSimdgroup = 1, 4
		}
	}
	if columns < 1024 {
		simdgroups = 2
	}
	if probeSMCols > 0 && columns < 32768 { // PROBE
		perSimdgroup, staged = probeSMCols, probeSMStaged
		if probeSMSG > 0 {
			simdgroups = probeSMSG
		}
	}
	probeShape("short_matmul", rows, width, columns) // PROBE
	// Staged rows fill threadgroup memory, so they compile for their count.
	compiledRows := rows
	if staged == 0 {
		compiledRows = shortRowsCompiled(rows)
	}
	span := simdgroups * perSimdgroup
	result, ok := shortMatmulKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: out}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: compiledRows},
			{Name: "Total", Value: rows},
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

// shortColumns is the columns one SIMD group of a short product computes
// for rows. Before M5, past eight rows, reading each row once for four
// columns beat one column per SIMD group and two eight-row tiles. On M5
// Ultra one column per SIMD group spreads the remaining SIMD products over
// four times the SIMD groups: 16-row verify steps took 28.3 ms against
// 29.1. Each column's sums run in the same order either way.
func shortColumns(rows int) int {
	if probeCols16 > 0 && rows > 8 { // PROBE
		return probeCols16
	}
	if generation, _ := mlx.AppleGPU(mlx.KernelArchitecture()); rows > 8 && generation < 17 {
		return 4
	}
	return 1
}

// vocabularyColumns is whether a vocabulary-sized product stages its rows in
// threadgroup memory, and the columns one SIMD group computes. Before M5 the
// rows are staged once per threadgroup for four columns. On M5 the rows read
// straight from device memory: a 16-row capped head over 201k columns took
// 1.62 ms for three columns against 2.90 staged, and eight rows 1.27 ms for
// two columns against 1.46. Each column's sums run in the same order either
// way.
func vocabularyColumns(rows int) (staged, columns int) {
	if generation, _ := mlx.AppleGPU(mlx.KernelArchitecture()); generation < 17 {
		return 1, 4
	}
	if rows > 8 {
		return 0, 3
	}
	return 0, 2
}

// shortRowsCompiled is the row count a short product's kernel compiles for:
// the next power of two. The actual count bounds the loops through a
// run-time zero offset, which keeps them from unrolling for the actual count
// alone. Each row's sums run in the same order either way. On M5 Ultra the
// grouped 8-bit projections of a five-row step took 65 us a launch compiled
// for five rows against 38 compiled for eight.
func shortRowsCompiled(rows int) int {
	n := 1
	for n < rows {
		n *= 2
	}
	return n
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
// Rows is a power of two at least Total, the row count, which bounds the
// loops through base, a run-time zero (see shortRowsCompiled).
const uint base = threadgroup_position_in_grid.y * Rows;
const uint lane = thread_index_in_simdgroup, threads = threads_per_threadgroup.x;
const uint first = (threadgroup_position_in_grid.x * (threads / 32) + simdgroup_index_in_threadgroup) * Columns;
threadgroup float staged[Staged ? Rows * 256 : 1];
float acc[Columns][Rows] = {};
for (uint k0 = 0; k0 < Width; k0 += 256) {
    if (Staged) {
        for (uint i = thread_index_in_threadgroup; i < Rows * 256; i += threads) {
            uint k = k0 + i % 256;
            staged[i] = k < Width && i / 256 < Total ? float(x[(i / 256) * Width + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint k = k0 + lane * 8;
    if (k < Width) {
        // Load every column's weights, then read each row once for all of
        // them: each (column, row) sum still runs over k in order.
        float wv[Columns][8];
        for (uint c = 0; c < Columns; ++c) {
            if (first + c < columns) {
                load8(weight + size_t(first + c) * Width + k, wv[c]);
            } else {
                for (uint j = 0; j < 8; ++j) wv[c][j] = 0.0f;
            }
        }
        for (uint m = 0; m < Rows && base + m < Total; ++m) {
            float xv[8];
            if (Staged) {
                for (uint j = 0; j < 8; ++j) xv[j] = staged[m * 256 + lane * 8 + j];
            } else {
                load8(x + m * Width + k, xv);
            }
            for (uint c = 0; c < Columns; ++c) {
                for (uint j = 0; j < 8; ++j) acc[c][m] = fma(xv[j], wv[c][j], acc[c][m]);
            }
        }
    }
    if (Staged) threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (CapBits == 0) {
    for (uint c = 0; c < Columns; ++c) {
        for (uint m = 0; m < Rows && base + m < Total; ++m) {
            float sum = simd_sum(acc[c][m]);
            if (lane == 0 && first + c < columns) y[m * columns + first + c] = OutT(sum);
        }
    }
    return;
}
// A capped result's tanh is costly; lane r % 32 finishes result r = c * Rows + m.
constexpr uint Results = Columns * Rows;
float mine[(Results + 31) / 32] = {};
for (uint c = 0; c < Columns; ++c) {
    for (uint m = 0; m < Rows && base + m < Total; ++m) {
        float sum = simd_sum(acc[c][m]);
        if (lane == (c * Rows + m) % 32) mine[(c * Rows + m) / 32] = sum;
    }
}
for (uint r = lane; r < Results; r += 32) {
    const uint c = r / Rows, m = r % Rows;
    if (first + c < columns && base + m < Total) {
        float cap = as_type<float>(CapBits);
        y[m * columns + first + c] = OutT(metal::precise::tanh(mine[r / 32] / cap) * cap);
    }
}
`},
})
