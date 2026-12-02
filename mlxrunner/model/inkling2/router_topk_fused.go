package inkling2

// The router product and the sigmoid top-k selection in one launch. Each SIMD
// group computes one router
// column for every row in ShortMatmul's arithmetic (lane l holds values
// k0 + 8l .. k0 + 8l + 7 of every block of 256, ordered FMAs, simd_sum). Each
// threadgroup then counts itself done on a zeroed counter, and the last one
// to finish runs RouteSigmoidTopK's selection on the finished logits. The
// logits, indices and weights match the two-launch path bit for bit.

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// routerTopKFused returns route indices (uint32) and weights (FP32), both
// [rows, topK], for x [rows, width] (rows <= 8) and an FP32 router [experts,
// width], or nils where it cannot run.
func routerTopKFused(x, router, bias *mlx.Array, topK int, scale float32) (indices, weights *mlx.Array) {
	if !mlx.MetalIsAvailable() || x == nil || router == nil || x.NumDims() != 2 || router.NumDims() != 2 ||
		router.DType() != mlx.DTypeFloat32 || (x.DType() != mlx.DTypeBFloat16 && x.DType() != mlx.DTypeFloat32) {
		return nil, nil
	}
	rows, width, experts := x.Dim(0), x.Dim(1), router.Dim(0)
	if rows < 1 || rows > shortMatmulRows || width%8 != 0 || router.Dim(1) != width || experts > 1024 || topK < 1 || topK > 32 {
		return nil, nil
	}
	hasBias := 0
	if bias != nil {
		if bias.DType() != mlx.DTypeFloat32 || bias.Size() != experts {
			return nil, nil
		}
		hasBias = 1
	} else {
		bias = router
	}
	// Eight SIMD groups per threadgroup: more threads for the last arriver's
	// selection; 8 x 32 stays under the M2 384-thread limit.
	const simdgroups = 8
	groups := (experts + simdgroups - 1) / simdgroups
	out := routerTopKKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, router, bias},
		DTypes: []mlx.KernelDTypeArg{{Name: "XT", DType: x.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Width", Value: width},
			{Name: "Experts", Value: experts},
			{Name: "TopK", Value: topK},
			{Name: "HasBias", Value: hasBias},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
			{Name: "Groups", Value: groups},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "router_logits", Shape: []int32{int32(rows), int32(experts)}, DType: mlx.DTypeFloat32},
			{Name: "route_indices", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeUint32},
			{Name: "route_weights", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeFloat32},
			{Name: "router_done", Shape: []int32{1}, DType: mlx.DTypeUint32},
		},
		Grid:        [3]int{groups * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
		ZeroOutputs: true,
	})
	return out[1], out[2]
}

var routerTopKKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:          "inkling2_router_topk",
	Inputs:        []string{"x", "router", "bias"},
	Outputs:       []string{"logits", "indices", "weights", "done"},
	AtomicOutputs: true,
	Metal: mlx.KernelSource{Header: load8Header + routerTopKHeader, Source: `
const uint lane = thread_index_in_simdgroup, t = thread_index_in_threadgroup;
const uint threads = threads_per_threadgroup.x;
const uint column = threadgroup_position_in_grid.x * (threads / 32) + simdgroup_index_in_threadgroup;
if (column < uint(Experts)) {
    float acc[Rows] = {};
    for (uint k0 = 0; k0 < uint(Width); k0 += 256) {
        const uint k = k0 + lane * 8;
        if (k < uint(Width)) {
            float wv[8];
            load8(router + size_t(column) * Width + k, wv);
            for (uint m = 0; m < uint(Rows); ++m) {
                float xv[8];
                load8(x + m * Width + k, xv);
                for (uint j = 0; j < 8; ++j) acc[m] = fma(xv[j], wv[j], acc[m]);
            }
        }
    }
    for (uint m = 0; m < uint(Rows); ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0) atomic_store_explicit(&logits[m * Experts + column], sum, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_device);
threadgroup uint last;
if (t == 0) last = atomic_fetch_add_explicit(&done[0], 1u, memory_order_relaxed) == uint(Groups) - 1 ? 1u : 0u;
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
if (last == 0) return;
// RouteSigmoidTopK's selection for all rows at once: the same comparisons,
// spread over rows x experts with three barriers in total.
threadgroup float ranked[Rows][Experts], gates[Rows][Experts], raw[Rows][Experts];
threadgroup float chosenGate[Rows][TopK], chosenLogit[Rows][TopK];
threadgroup uint chosen[Rows][TopK];
for (uint p = t; p < uint(Rows) * uint(Experts); p += threads) {
    const uint m = p / uint(Experts), e = p % uint(Experts);
    const float logit = atomic_load_explicit(&logits[m * Experts + e], memory_order_relaxed);
    const float gate = route_gate(logit);
    const float score = route_score(gate, bias[e], HasBias);
    ranked[m][e] = score;
    gates[m][e] = gate;
    raw[m][e] = logit;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint p = t; p < uint(Rows) * uint(Experts); p += threads) {
    const uint m = p / uint(Experts), e = p % uint(Experts);
    const float score = ranked[m][e];
    uint rank = 0;
    for (uint other = 0; other < uint(Experts); ++other) {
        const float s = ranked[m][other];
        rank += (s > score || (s == score && other < e)) ? 1u : 0u;
    }
    if (rank < uint(TopK)) {
        chosen[m][rank] = e;
        chosenGate[m][rank] = gates[m][e];
        chosenLogit[m][rank] = raw[m][e];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint p = t; p < uint(Rows) * uint(TopK); p += threads) {
    const uint m = p / uint(TopK), e = p % uint(TopK);
    const float weight = route_weight(uint(TopK), &chosenGate[m][0], &chosenLogit[m][0], e);
    atomic_store_explicit(&indices[m * TopK + e], chosen[m][e], memory_order_relaxed);
    atomic_store_explicit(&weights[m * TopK + e], weight * as_type<float>(ScaleBits), memory_order_relaxed);
}
`},
})
