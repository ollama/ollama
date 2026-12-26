package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// routeSigmoidTopK selects experts for each row of FP32 logits [rows, experts].
// Experts rank by sigmoid(logit) plus an optional FP32 bias [experts], highest
// first with ties to the lower index. Each chosen expert's weight is its
// sigmoid divided by the sum over the chosen experts, times scale. It returns
// uint32 indices and FP32 weights, both [rows, topK], or nils when the Metal
// kernel cannot run.
func routeSigmoidTopK(logits, bias *mlx.Array, topK int, scale float32) (indices, weights *mlx.Array) {
	if !mlx.MetalIsAvailable() || logits == nil || logits.NumDims() != 2 || logits.DType() != mlx.DTypeFloat32 {
		return nil, nil
	}
	rows, experts := logits.Dim(0), logits.Dim(1)
	if rows < 1 || experts < 1 || experts > 1024 || topK < 1 || topK > 32 || topK > experts ||
		uint64(logits.Size()) > math.MaxInt32 {
		return nil, nil
	}
	hasBias := 0
	if bias != nil {
		if bias.DType() != mlx.DTypeFloat32 || bias.Size() != experts {
			return nil, nil
		}
		hasBias = 1
	} else {
		bias = logits
	}
	out, ok := routeSigmoidTopKKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{logits, bias},
		Ints: []mlx.KernelIntArg{
			{Name: "Experts", Value: experts},
			{Name: "TopK", Value: topK},
			{Name: "HasBias", Value: hasBias},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "route_indices", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeUint32},
			{Name: "route_weights", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{experts, rows, 1},
		ThreadGroup: [3]int{experts, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

// routerTopKHeader holds the sigmoid top-k selection's shared arithmetic:
// the two-launch kernel and the fused one must rank and weight experts
// identically.
const routerTopKHeader = `
inline float log_sigmoid(float x) {
    return -(metal::max(-x, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-metal::fabs(x))));
}
inline float route_gate(float logit) {
    return 1.0f / (1.0f + metal::precise::exp(-logit));
}
// route_score adds the optional bias, with NaN ranked last so the ranks
// stay a permutation and every slot is chosen.
inline float route_score(float gate, float bias, int hasBias) {
    float score = hasBias ? gate + bias : gate;
    return isnan(score) ? -INFINITY : score;
}
// route_weight is a chosen gate's share of the chosen gates' total; when a
// chosen gate underflowed (logits below about -87) and lost its share, the
// log-sigmoids are normalized relative to the largest instead.
inline float route_weight(uint topK, const threadgroup float* gates, const threadgroup float* logits, uint e) {
    float total = 0.0f;
    bool underflow = false;
    for (uint k = 0; k < topK; ++k) {
        total += gates[k];
        underflow = underflow || gates[k] < FLT_MIN;
    }
    float weight = gates[e] / total;
    if (underflow) {
        float top = -INFINITY;
        for (uint k = 0; k < topK; ++k) top = max(top, log_sigmoid(logits[k]));
        float sum = 0.0f;
        for (uint k = 0; k < topK; ++k) sum += metal::precise::exp(log_sigmoid(logits[k]) - top);
        weight = metal::precise::exp(log_sigmoid(logits[e]) - top) / sum;
    }
    return weight;
}
`

// Model-owned kernels carry the model name so JIT'd kernel names cannot
// collide with kernels from other packages.
var routeSigmoidTopKKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_route_sigmoid_topk",
	Inputs:  []string{"logits", "bias"},
	Outputs: []string{"indices", "weights"},
	Metal: mlx.KernelSource{Source: `
uint row = threadgroup_position_in_grid.y, e = thread_index_in_threadgroup;
float logit = logits[row * Experts + e];
const float gate = route_gate(logit);
threadgroup float ranked[Experts];
threadgroup float chosenGate[TopK];
threadgroup float chosenLogit[TopK];
threadgroup uint chosen[TopK];
// NaN ranks last, so the ranks stay a permutation and every slot is chosen.
const float score = route_score(gate, bias[e], HasBias);
ranked[e] = score;
threadgroup_barrier(mem_flags::mem_threadgroup);
// An expert's rank counts the experts ahead of it: higher scores, and equal
// scores at lower indices.
uint rank = 0;
for (uint other = 0; other < Experts; ++other) {
    float s = ranked[other];
    rank += (s > score || (s == score && other < e)) ? 1u : 0u;
}
if (rank < TopK) {
    chosen[rank] = e;
    chosenGate[rank] = gate;
    chosenLogit[rank] = logit;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (e < TopK) {
    const float weight = route_weight(TopK, chosenGate, chosenLogit, e);
    indices[row * TopK + e] = chosen[e];
    weights[row * TopK + e] = weight * as_type<float>(ScaleBits);
}
`, Header: routerTopKHeader},
})
