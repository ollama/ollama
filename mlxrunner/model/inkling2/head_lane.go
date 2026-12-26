package inkling2

import "github.com/ollama/ollama/mlx"

// The two-stage head's 4-bit scorer with one column per lane. A lane reads
// whole 128-byte lines of its own weight row, and every lane of a SIMD group
// reads the same staged activations, so activation traffic does not grow with
// the number of rows.

// head4LaneScores is head4Scores for 64-value groups. It returns nil when
// Metal declines the launch.
func head4LaneScores(x, weight, scales, biases *mlx.Array) *mlx.Array {
	rows, width, columns := x.Dim(0), x.Dim(1), weight.Dim(0)
	sums := x.AsType(mlx.DTypeFloat32).Reshape(rows, width/64, 64).SumAxis(-1, false)
	const span = 256
	out, ok := head4LaneKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, sums, weight, scales, biases},
		DTypes: []mlx.KernelDTypeArg{{Name: "XT", DType: x.DType()}, {Name: "ST", DType: scales.DType()}},
		Ints:   []mlx.KernelIntArg{{Name: "Rows", Value: rows}, {Name: "Width", Value: width}},
		Outputs: []mlx.KernelOutput{
			{Name: "head4_scores", Shape: []int32{int32(rows), int32(columns)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{(columns + span - 1) / span * span, 1, 1},
		ThreadGroup: [3]int{span, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var head4LaneKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_head4_lane",
	Inputs:  []string{"x", "sums", "w", "scales", "biases"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Source: `
constexpr uint Groups = Width / 64, Lines = Width / 256;
const uint columns = w_shape[0];
const uint col = thread_position_in_grid.x;
const uint row = min(col, columns - 1);
const device uint4* line = (const device uint4*)(w + size_t(row) * (Width / 8));
threadgroup float staged[Rows * 256];
float acc[Rows] = {};
for (uint block = 0; block < Lines; ++block) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index_in_threadgroup; i < Rows * 256; i += threads_per_threadgroup.x) {
        staged[i] = float(x[(i / 256) * Width + block * 256 + i % 256]);
    }
    uint4 words[8];
    for (uint i = 0; i < 8; ++i) words[i] = line[block * 8 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint group = 0; group < 4; ++group) {
        const uint g = block * 4 + group;
        const float s = float(scales[size_t(row) * Groups + g]), b = float(biases[size_t(row) * Groups + g]);
        float dot[Rows] = {};
        for (uint i = 0; i < 8; ++i) {
            const uint q = words[group * 2 + i / 4][i % 4];
            const float4 even = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
            const float4 odd = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
            for (uint m = 0; m < Rows; ++m) {
                const threadgroup float4* xp = (const threadgroup float4*)(staged + m * 256 + group * 64 + i * 8);
                const float4 lo = xp[0], hi = xp[1];
                float d = dot[m];
                d = fma(even.x, lo.x, d); d = fma(odd.x, lo.y, d);
                d = fma(even.y, lo.z, d); d = fma(odd.y, lo.w, d);
                d = fma(even.z, hi.x, d); d = fma(odd.z, hi.y, d);
                d = fma(even.w, hi.z, d); d = fma(odd.w, hi.w, d);
                dot[m] = d;
            }
        }
        for (uint m = 0; m < Rows; ++m) acc[m] = fma(s, dot[m], fma(b, sums[m * Groups + g], acc[m]));
    }
}
if (col < columns) {
    for (uint m = 0; m < Rows; ++m) y[size_t(m) * columns + col] = acc[m];
}
`},
})

// headPlan returns how the two-stage head scores rows rows on this
// GPU: "scalar" (columns per SIMD group), "lane" (column per lane), "gemm"
// (MLX tiled GEMM over rows padded to a multiple of 16), or "" for the BF16
// head. Past 8 rows every GPU takes the GEMM, where the BF16 head would read
// its whole weight once per 8 rows.
func headPlan(rows int, architecture string) string {
	if rows < 1 || rows > twoStageHeadRows {
		return ""
	}
	if rows > 8 {
		return "gemm"
	}
	// Older GPUs take the M2 plan.
	switch generation, _ := mlx.AppleGPU(architecture); {
	case generation >= 17, generation == 15:
		if rows <= 4 {
			return "scalar"
		}
		return "gemm"
	case generation == 16:
		return "lane"
	}
	switch {
	case rows <= 2:
		return "lane"
	case rows == 8:
		return "gemm"
	}
	return ""
}
