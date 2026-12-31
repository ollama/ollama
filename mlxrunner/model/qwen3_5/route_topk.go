package qwen3_5

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// RouteSoftmaxTopK selects each row's topK experts from router logits in one
// launch: softmax, top-k and renormalization over the chosen experts, which
// reduces to exp(l - lmax) over the chosen exps' sum. The kernel reads the
// logits flat, so the rows are every dimension but the last. Experts rank by
// logit, highest first, ties to the lower index. It returns uint32 indices
// and weights in the logits' dtype, both [rows, topK], or nils when no GPU
// kernel can take the shape.
func RouteSoftmaxTopK(logits *mlx.Array, topK int) (indices, weights *mlx.Array) {
	// The kernel's ordering key reads the logit's BF16 bits.
	if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) || logits.NumDims() < 2 || logits.DType() != mlx.DTypeBFloat16 {
		return nil, nil
	}
	rows, experts := logits.Size()/logits.Dim(logits.NumDims()-1), logits.Dim(logits.NumDims()-1)
	if rows < 1 || rows > math.MaxInt32/32 || experts < topK || experts > 1024 || topK < 1 || topK > 32 {
		return nil, nil
	}
	padded := 32
	for padded < experts {
		padded <<= 1
	}
	out := routeSoftmaxTopKKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{logits},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: logits.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Experts", Value: experts},
			{Name: "Padded", Value: padded},
			{Name: "TopK", Value: topK},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "indices", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeUint32},
			{Name: "weights", Shape: []int32{int32(rows), int32(topK)}, DType: logits.DType()},
		},
		// One simdgroup/warp per row along x avoids CUDA's 65535 grid-height
		// limit: the keys never leave registers and each round's winner comes
		// from the hardware warp max.
		Grid:        [3]int{32 * rows, 1, 1},
		ThreadGroup: [3]int{32, 1, 1},
	})
	if out[0] == nil {
		return nil, nil
	}
	return out[0], out[1]
}

var routeSoftmaxTopKKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_route_softmax_topk",
	Inputs:  []string{"logits"},
	Outputs: []string{"indices", "weights"},
	Metal: mlx.KernelSource{Source: `
uint row = threadgroup_position_in_grid.x, lane = thread_index_in_threadgroup;
// One 32-bit order key per expert: the logits are bfloat16, so the whole
// score fits the high half as its 16-bit monotone uint image, and the low
// ten bits carry the bit-inverted expert id — a higher logit sorts first,
// equal logits fall to the lower id, the same total order a pairwise rank
// count defines. NaN ranks last; a negative zero folds onto positive zero
// so zero ties stay id-ordered the way a float compare orders them. The GPU
// compares these natively where 64-bit keys would emulate, and the key
// carries the winner's identity, so a max is a selection.
const uint Per = Padded / 32u;
uint vals[Per];
#pragma unroll
for (uint j = 0; j < Per; ++j) {
    uint e = lane + 32u * j;
    float score = -INFINITY;
    if (e < Experts) {
        score = float(logits[row * Experts + e]);
        if (isnan(score)) {
            score = -INFINITY;
        } else if (score == 0.0f) {
            score = 0.0f;
        }
    }
    uint b16 = as_type<uint>(score) >> 16;
    uint image = (b16 & 0x8000u) ? (~b16 & 0xFFFFu) : (b16 | 0x8000u);
    vals[j] = (image << 10) | (1023u - e);
}
// Tournament extraction: TopK rounds of the lane-local max folded into one
// simdgroup max, the winner's register zeroed between rounds. Greedy max over
// a strict total order visits the winners in sorted order, so round r's key
// is rank r exactly as the rank formulation numbered it.
uint headKeys[TopK];
float chosenScore[TopK];
#pragma unroll
for (uint r = 0; r < TopK; ++r) {
    uint laneMax = vals[0];
#pragma unroll
    for (uint j = 1; j < Per; ++j) {
        laneMax = max(laneMax, vals[j]);
    }
    uint winner = simd_max(laneMax);
    headKeys[r] = winner;
    uint image = winner >> 10;
    uint b16 = (image & 0x8000u) ? (image ^ 0x8000u) : (~image & 0xFFFFu);
    chosenScore[r] = as_type<float>(b16 << 16);
#pragma unroll
    for (uint j = 0; j < Per; ++j) {
        if (vals[j] == winner) {
            vals[j] = 0u;
        }
    }
}
// The renormalized softmax runs the rank formulation's arithmetic bit for
// bit: one total over the chosen exps in rank order. Every lane holds the
// head already, so only the writes branch.
if (lane < TopK) {
    float head = chosenScore[0];
    float total = 0.0f;
#pragma unroll
    for (uint k = 0; k < TopK; ++k) {
        total += metal::precise::exp(chosenScore[k] - head);
    }
    indices[row * TopK + lane] = 1023u - (headKeys[lane] & 1023u);
    weights[row * TopK + lane] = T(metal::precise::exp(chosenScore[lane] - head) / total);
}
`},
	CUDA: mlx.KernelSource{
		Header: `
__device__ __forceinline__ unsigned int route_topk_warp_max(unsigned int v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        unsigned int other = __shfl_xor_sync(0xffffffffu, v, offset);
        v = other > v ? other : v;
    }
    return v;
}
`,
		Source: `
unsigned int row = blockIdx.x, lane = threadIdx.x;
constexpr unsigned int Per = Padded / 32u;
unsigned int vals[Per];
#pragma unroll
for (unsigned int j = 0; j < Per; ++j) {
    unsigned int e = lane + 32u * j;
    float score = -cuda::std::numeric_limits<float>::infinity();
    if (e < static_cast<unsigned int>(Experts)) {
        score = static_cast<float>(logits[static_cast<size_t>(row) * Experts + e]);
        if (isnan(score)) {
            score = -cuda::std::numeric_limits<float>::infinity();
        } else if (score == 0.0f) {
            score = 0.0f;
        }
    }
    unsigned int b16 = __float_as_uint(score) >> 16;
    unsigned int image = (b16 & 0x8000u) ? (~b16 & 0xFFFFu) : (b16 | 0x8000u);
    vals[j] = (image << 10) | (1023u - e);
}
unsigned int headKeys[TopK];
float chosenScore[TopK];
#pragma unroll
for (unsigned int r = 0; r < static_cast<unsigned int>(TopK); ++r) {
    unsigned int laneMax = vals[0];
#pragma unroll
    for (unsigned int j = 1; j < Per; ++j) {
        laneMax = vals[j] > laneMax ? vals[j] : laneMax;
    }
    unsigned int winner = route_topk_warp_max(laneMax);
    headKeys[r] = winner;
    unsigned int image = winner >> 10;
    unsigned int b16 = (image & 0x8000u) ? (image ^ 0x8000u) : (~image & 0xFFFFu);
    chosenScore[r] = __uint_as_float(b16 << 16);
#pragma unroll
    for (unsigned int j = 0; j < Per; ++j) {
        if (vals[j] == winner) {
            vals[j] = 0u;
        }
    }
}
if (lane < static_cast<unsigned int>(TopK)) {
    float head = chosenScore[0];
    float total = 0.0f;
#pragma unroll
    for (unsigned int k = 0; k < static_cast<unsigned int>(TopK); ++k) {
        total += expf(chosenScore[k] - head);
    }
    indices[static_cast<size_t>(row) * TopK + lane] = 1023u - (headKeys[lane] & 1023u);
    weights[static_cast<size_t>(row) * TopK + lane] = static_cast<T>(expf(chosenScore[lane] - head) / total);
}
`,
	},
	Fallback: func(mlx.KernelLaunch) []*mlx.Array { return make([]*mlx.Array, 2) },
})
