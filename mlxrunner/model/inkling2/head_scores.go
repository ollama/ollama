package inkling2

// A two-stage vocabulary head. A 4-bit copy of the head scores every token for
// up to twoStageHeadRows rows in one pass; only tokens within a margin of each
// row's 4-bit top k are recomputed with the BF16 head, in the same arithmetic
// as ShortMatmulSoftcap, and every other logit is -inf.

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// head4Columns is the scorer's columns per SIMD group: one lane per
// result with at most 32 lanes a group (the kernel's
// static_assert(Columns * Rows <= 32)), so at the 8-row maximum a group
// carries 32/8 columns.
const head4Columns = 4

// rescoreSlice is the rescore's tokens per SIMD group.
const rescoreSlice = 256

// head4Scores returns x [rows, width] times an affine 4-bit weight
// [columns, width/8] (scales and biases [columns, width/groupSize]) as FP32
// [rows, columns], for rows <= 8. The arithmetic is not MLX's. It returns nil
// when Metal declines the launch.
func head4Scores(x, weight, scales, biases *mlx.Array, groupSize int) *mlx.Array {
	rows, width, columns := x.Dim(0), x.Dim(1), weight.Dim(0)
	if rows < 1 || rows > 8 || width%256 != 0 || weight.Dim(1)*8 != width || groupSize%8 != 0 {
		return nil
	}
	perSimdgroup, simdgroups := head4Columns, 8
	if perSimdgroup*rows > 32 {
		perSimdgroup = 32 / rows
	}
	span := perSimdgroup * simdgroups
	out, ok := head4Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, biases},
		DTypes: []mlx.KernelDTypeArg{{Name: "XT", DType: x.DType()}, {Name: "ST", DType: scales.DType()}},
		Ints:   []mlx.KernelIntArg{{Name: "Rows", Value: rows}, {Name: "Width", Value: width}, {Name: "Columns", Value: perSimdgroup}, {Name: "GroupSize", Value: groupSize}},
		Outputs: []mlx.KernelOutput{
			{Name: "head4_scores", Shape: []int32{int32(rows), int32(columns)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{(columns + span - 1) / span * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

// headRescore returns FP32 [rows, columns] logits: for every token
// whose score is at least its row's threshold, x times the BF16 weight row
// softcapped exactly as ShortMatmulSoftcap does; -inf for every other token.
// It returns nil when Metal declines the launch.
func headRescore(scores, threshold, x, weight *mlx.Array, cap float32) *mlx.Array {
	rows, columns := scores.Dim(0), scores.Dim(1)
	slice, simdgroups := rescoreSlice, 8
	slices := (columns + slice - 1) / slice
	out, ok := headRescoreKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{scores, threshold, x, weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "XT", DType: x.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: x.Dim(1)},
			{Name: "Slices", Value: slices},
			{Name: "Slice", Value: slice},
			{Name: "CapBits", Value: int(math.Float32bits(max(cap, 0)))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "head_logits", Shape: []int32{int32(rows), int32(columns)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{(slices + simdgroups - 1) / simdgroups * 32 * simdgroups, rows, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var head4Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_head4_scores",
	Inputs:  []string{"x", "w", "scales", "biases"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: load8Header, Source: `
// Lane l reads packed word (k0 + 8l) / 8 of each column, so a SIMD group
// reads 128 contiguous bytes per column per block of 256 values.
const uint columns = w_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint first = (threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup) * Columns;
constexpr uint Groups = Width / GroupSize, Words = Width / 8;
static_assert(Columns * Rows <= 32, "one lane per result");
float acc[Columns][Rows] = {};
for (uint k0 = 0; k0 < Width; k0 += 256) {
    const uint k = k0 + lane * 8, g = k / GroupSize;
    float qv[Columns][8], s[Columns], b[Columns];
    for (uint c = 0; c < Columns; ++c) {
        const uint col = min(first + c, columns - 1);
        const uint q = w[size_t(col) * Words + k / 8];
        s[c] = float(scales[size_t(col) * Groups + g]);
        b[c] = float(biases[size_t(col) * Groups + g]);
        const float4 even = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
        const float4 odd = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
        qv[c][0] = even.x; qv[c][1] = odd.x; qv[c][2] = even.y; qv[c][3] = odd.y;
        qv[c][4] = even.z; qv[c][5] = odd.z; qv[c][6] = even.w; qv[c][7] = odd.w;
    }
    for (uint m = 0; m < Rows; ++m) {
        float xv[8];
        load8(x + m * Width + k, xv);
        const float xs = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
        for (uint c = 0; c < Columns; ++c) {
            float d = 0.0f;
            for (uint j = 0; j < 8; ++j) d = fma(qv[c][j], xv[j], d);
            acc[c][m] = fma(s[c], d, fma(b[c], xs, acc[c][m]));
        }
    }
}
float mine = 0.0f;
for (uint c = 0; c < Columns; ++c) {
    for (uint m = 0; m < Rows; ++m) {
        float sum = simd_sum(acc[c][m]);
        if (lane == c * Rows + m) mine = sum;
    }
}
const uint c = lane / Rows, m = lane % Rows;
if (c < Columns && first + c < columns) y[m * columns + first + c] = mine;
`},
})

var headRescoreKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_head_rescore",
	Inputs:  []string{"scores", "threshold", "x", "weight"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: load8Header, Source: `
// Per candidate, the reduction is ShortMatmulSoftcap's: lane l accumulates
// values k0 + 8l .. k0 + 8l + 7 of every block of 256 with ordered FMAs, then
// simd_sum, then the precise tanh cap.
constexpr uint PerLane = Slice / 32;
const uint columns = scores_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint slice = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
const uint m = threadgroup_position_in_grid.y;
if (slice >= uint(Slices)) return;
const float limit = threshold[m];
for (uint j = 0; j < PerLane; ++j) {
    const uint col = slice * Slice + j * 32 + lane;
    const bool live = col < columns;
    const bool pick = live && scores[size_t(m) * columns + col] >= limit;
    if (live && !pick) y[size_t(m) * columns + col] = -INFINITY;
    uint ballot = uint(static_cast<simd_vote::vote_t>(simd_ballot(pick)));
    while (ballot != 0) {
        const uint b = ctz(ballot);
        ballot &= ballot - 1;
        const uint target = slice * Slice + j * 32 + b;
        float acc = 0.0f;
        for (uint k0 = 0; k0 < Width; k0 += 256) {
            const uint k = k0 + lane * 8;
            if (k < Width) {
                float wv[8], xv[8];
                load8(weight + size_t(target) * Width + k, wv);
                load8(x + m * Width + k, xv);
                for (uint i = 0; i < 8; ++i) acc = fma(xv[i], wv[i], acc);
            }
        }
        const float sum = simd_sum(acc);
        if (lane == b) {
            float out = sum;
            if (CapBits != 0) {
                const float cap = as_type<float>(CapBits);
                out = metal::precise::tanh(sum / cap) * cap;
            }
            y[size_t(m) * columns + target] = out;
        }
    }
}
`},
})
