package inkling2

import "github.com/ollama/ollama/mlx"

// routeSortThreads is the one threadgroup's width: 32 SIMD groups that rank
// a tile of 1024 routes at a time.
const routeSortThreads = 1024

// routeSortKernel is a stable counting sort of route expert IDs: order lists
// the routes grouped by expert, ascending, each expert's routes in their
// original order (what a stable argsort returns), and inverse[order[i]] = i.
// One threadgroup counts the experts, then ranks the routes tile by tile: a
// route's place is its expert's start, the routes of that expert in earlier
// tiles and SIMD groups, and its rank among its SIMD group's matching lanes.
var routeSortKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_route_sort",
	Inputs:  []string{"ids"},
	Outputs: []string{"order", "inverse"},
	Metal: mlx.KernelSource{Source: `
constexpr uint groups = Threads / 32;
threadgroup atomic_uint counts[Experts];
threadgroup uint base[Experts];
threadgroup uint before[groups * Experts];
threadgroup uint tile_total[Experts];
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint total = uint(ids_shape[0]);
for (uint e = tid; e < Experts; e += Threads) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < total; i += Threads) {
    const uint e = uint(ids[i]);
    if (e < Experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    uint run = 0;
    for (uint e = 0; e < Experts; ++e) {
        base[e] = run;
        run += atomic_load_explicit(&counts[e], memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint start = 0; start < total; start += Threads) {
    for (uint i = tid; i < groups * Experts; i += Threads) before[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = start + tid;
    // Out-of-range IDs and the tail past the routes sort as no expert.
    const uint e = i < total ? min(uint(ids[i]), uint(Experts)) : uint(Experts);
    uint lower = 0, upper = 0;
    for (uint j = 0; j < 32; ++j) {
        const uint other = simd_shuffle(e, j);
        lower += (other == e && j < lane) ? 1u : 0u;
        upper += (other == e && j > lane) ? 1u : 0u;
    }
    // The last lane of each expert in the SIMD group posts the group's count.
    if (e < Experts && upper == 0) before[sg * Experts + e] = lower + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = tid; x < Experts; x += Threads) {
        uint run = 0;
        for (uint g = 0; g < groups; ++g) {
            const uint n = before[g * Experts + x];
            before[g * Experts + x] = run;
            run += n;
        }
        tile_total[x] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < Experts) {
        const uint place = base[e] + before[sg * Experts + e] + lower;
        order[place] = i;
        inverse[i] = place;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = tid; x < Experts; x += Threads) base[x] += tile_total[x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
`},
})

// routeSort returns a stable argsort of the flat route IDs [routes] by expert
// and its inverse permutation, both uint32, or nils where the kernel cannot
// run. Every ID must be below experts.
func routeSort(ids *mlx.Array, experts int) (order, inverse *mlx.Array) {
	if !mlx.MetalIsAvailable() || ids.NumDims() != 1 || experts <= 0 || experts > 192 ||
		(ids.DType() != mlx.DTypeUint32 && ids.DType() != mlx.DTypeInt32) {
		return nil, nil
	}
	routes := int32(ids.Dim(0))
	outs, ok := routeSortKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{ids},
		Ints: []mlx.KernelIntArg{
			{Name: "Experts", Value: experts},
			{Name: "Threads", Value: routeSortThreads},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "order", Shape: []int32{routes}, DType: mlx.DTypeUint32},
			{Name: "inverse", Shape: []int32{routes}, DType: mlx.DTypeUint32},
		},
		Grid:        [3]int{routeSortThreads, 1, 1},
		ThreadGroup: [3]int{routeSortThreads, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return outs[0], outs[1]
}
