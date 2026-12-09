package inkling2

// Prototype (local): a full-vocabulary head for sampling. 4-bit scores for
// every token; tokens within Margin of the row's 4-bit max get the exact BF16
// product; the rest keep their (softcapped) 4-bit score. INK_APPROXHEAD=margin.

import (
	"math"
	"os"
	"strconv"

	"github.com/ollama/ollama/mlx"
)

var ApproxHeadMargin = func() float32 {
	v, err := strconv.ParseFloat(os.Getenv("INK_APPROXHEAD"), 32)
	if err != nil {
		return 0
	}
	return float32(v)
}()

func (m *targetModel) approxHead(hidden *mlx.Array) *mlx.Array {
	if ApproxHeadMargin <= 0 || m.ShortOutput == nil || m.Head4 == nil || hidden.NumDims() != 3 ||
		hidden.Dim(0)*hidden.Dim(1) > shortTargetRows {
		return nil
	}
	rows, tokens, width := hidden.Dim(0), hidden.Dim(1), hidden.Dim(2)
	flat := hidden.Reshape(rows*tokens, width)
	scores := head4PlanScores(m.Head4, flat)
	if scores == nil {
		return nil
	}
	top, _ := topKValues(scores, 1)
	threshold := mlx.AddScalar(top.Reshape(rows*tokens), -ApproxHeadMargin)
	columns := scores.Dim(1)
	slices := (columns + rescoreSlice - 1) / rescoreSlice
	logits := approxRescoreKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{scores, threshold, flat, m.ShortOutput.Weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "XT", DType: flat.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Slices", Value: slices},
			{Name: "Slice", Value: rescoreSlice},
			{Name: "CapBits", Value: int(math.Float32bits(max(m.config.LogitCap, 0)))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "head_logits", Shape: []int32{int32(rows * tokens), int32(columns)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{(slices + 7) / 8 * 32 * 8, rows * tokens, 1},
		ThreadGroup: [3]int{32 * 8, 1, 1},
	})[0]
	return logits.Reshape(rows, tokens, columns)
}

var approxRescoreKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_head_rescore_approx",
	Inputs:  []string{"scores", "threshold", "x", "weight"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: load8Header, Source: `
constexpr uint PerLane = Slice / 32;
const uint columns = scores_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint slice = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
const uint m = threadgroup_position_in_grid.y;
if (slice >= uint(Slices)) return;
const float limit = threshold[m];
const float cap = as_type<float>(CapBits);
for (uint j = 0; j < PerLane; ++j) {
    const uint col = slice * Slice + j * 32 + lane;
    const bool live = col < columns;
    const float sc = live ? scores[size_t(m) * columns + col] : 0.0f;
    const bool pick = live && sc >= limit;
    if (live && !pick) y[size_t(m) * columns + col] = CapBits != 0 ? metal::precise::tanh(sc / cap) * cap : sc;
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
            if (CapBits != 0) out = metal::precise::tanh(sum / cap) * cap;
            y[size_t(m) * columns + target] = out;
        }
    }
}
`},
})
