package qwen3_5

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// The counting scatter for the prefill MoE route order. The stock path sorts
// every route's expert with two full argsorts (MLX's merge sort over the
// whole route axis) and then permutes the activation rows and the expert
// ids through the sort order, all to hand the routed GEMMs expert-major
// rows. The GEMMs only need each expert's rows contiguous — the order
// within an expert is irrelevant, every row's product is independent — so
// a counting scatter reaches the same layout without any sort: a histogram
// launch counts each expert's routes and prefixes them into slot offsets,
// and a scatter launch gives every route its slot with one atomic per
// route, carrying the activation row and the expert id along and writing
// the slot map the combine gathers through. The model output is identical:
// the same routes reach the same experts, each row's routed product and
// the combine's slot gather are order-invariant.

// MoERouteScatter orders the routes expert-major. indices is [rows, topK]
// uint32/int32 and contiguous; x is [rows, hidden] bf16, the per-row
// activations every route of a row reads. It returns the expert-major
// activation [rows*topK, hidden], the expert-major ids [rows*topK, 1]
// int32, and the slot map [rows*topK] int32 (route position -> expert-major
// slot), or nils when no GPU kernel can take the shape.
func MoERouteScatter(x, indices *mlx.Array, topK, experts int) (xSorted, idsSorted, slots *mlx.Array) {
	if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) || indices.NumDims() != 2 || x.NumDims() != 2 ||
		x.DType() != mlx.DTypeBFloat16 || topK < 1 || experts < 1 || experts > 256 ||
		(indices.DType() != mlx.DTypeUint32 && indices.DType() != mlx.DTypeInt32) {
		return nil, nil, nil
	}
	routes := indices.Dim(0) * indices.Dim(1)
	if indices.Dim(1) != topK || x.Dim(0)*topK != routes || routes < 1 || routes > math.MaxInt32/256 || x.Dim(1)%8 != 0 {
		return nil, nil, nil
	}
	ids := indices
	if ids.DType() != mlx.DTypeInt32 {
		ids = ids.AsType(mlx.DTypeInt32)
	}
	// The histogram: per-expert counts and their prefix, plus the zeroed
	// per-expert cursors the scatter's atomics advance.
	counts := moeRouteCountKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{ids, mlx.FromValue(experts)},
		Outputs: []mlx.KernelOutput{
			{Name: "offsets", Shape: []int32{int32(experts + 1)}, DType: mlx.DTypeInt32},
			{Name: "cursor", Shape: []int32{int32(experts)}, DType: mlx.DTypeInt32},
		},
		Grid:        [3]int{256, 1, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if counts[0] == nil {
		return nil, nil, nil
	}
	hidden := x.Dim(1)
	out := moeRouteScatterKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{
			x, ids, counts[0], counts[1],
			mlx.FromValue(experts), mlx.FromValue(topK),
		},
		Ints: []mlx.KernelIntArg{{Name: "Hidden", Value: hidden}},
		Outputs: []mlx.KernelOutput{
			{Name: "x_sorted", Shape: []int32{int32(routes), int32(hidden)}, DType: mlx.DTypeBFloat16},
			{Name: "ids_sorted", Shape: []int32{int32(routes), 1}, DType: mlx.DTypeInt32},
			{Name: "slots", Shape: []int32{int32(routes)}, DType: mlx.DTypeInt32},
		},
		// One axis avoids CUDA's 65535 grid-height limit on long prompts.
		Grid:        [3]int{256 * routes, 1, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if out[0] == nil {
		return nil, nil, nil
	}
	return out[0], out[1], out[2]
}

var moeRouteCountKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_moe_route_count",
	Inputs:  []string{"ids", "Experts"},
	Outputs: []string{"offsets", "cursor"},
	// The kernel writes every element of offsets[0..experts] and
	// cursor[0..experts-1]; the ids arrive contiguous (the router materializes
	// them).
	Metal: mlx.KernelSource{Source: `
using namespace metal;

const uint tid = thread_index_in_threadgroup;
const int experts = int(Experts);
const uint count = uint(ids_shape[0]) * uint(ids_shape[1]);

// One threadgroup of 256: each expert's counter lives in threadgroup
// memory, every thread strides the routes, and one prefix pass publishes
// the offsets.
threadgroup uint hist[256];
hist[tid] = 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint at = tid; at < count; at += 256) {
    const int expert = ids[at];
    if (expert >= 0 && expert < experts) {
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[expert], 1u, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    int running = 0;
    for (int e = 0; e < experts; ++e) {
        offsets[e] = running;
        cursor[e] = 0;
        running += int(hist[e]);
    }
    offsets[experts] = running;
}
`},
	CUDA: mlx.KernelSource{Source: `
const unsigned int tid = threadIdx.x;
const int experts = *Experts;
const unsigned int count = static_cast<unsigned int>(ids_shape[0]) * static_cast<unsigned int>(ids_shape[1]);

__shared__ unsigned int hist[256];
hist[tid] = 0u;
__syncthreads();
for (unsigned int at = tid; at < count; at += 256u) {
    const int expert = ids[at];
    if (expert >= 0 && expert < experts) {
        atomicAdd(&hist[expert], 1u);
    }
}
__syncthreads();
if (tid == 0u) {
    int running = 0;
    for (int e = 0; e < experts; ++e) {
        offsets[e] = running;
        cursor[e] = 0;
        running += static_cast<int>(hist[e]);
    }
    offsets[experts] = running;
}
`},
	Fallback: func(mlx.KernelLaunch) []*mlx.Array { return make([]*mlx.Array, 2) },
})

var moeRouteScatterKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_moe_route_scatter",
	Inputs:  []string{"x", "ids", "offsets", "cursor", "Experts", "TopK"},
	Outputs: []string{"x_sorted", "ids_sorted", "slots"},
	Strided: true,
	Metal: mlx.KernelSource{Source: `
using namespace metal;

// One threadgroup per route: thread 0 takes the route's slot with one
// atomic, then the group copies the route's activation row to its slot.
// A route reads the row its (row, k) position names, so the caller hands
// over the unduplicated activations.
const uint route = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const int experts = int(Experts);
const int topK = int(TopK);

const int expert = ids[route];
// One thread takes the route's slot with a single atomic and hands it to
// the whole group through threadgroup memory.
threadgroup int taken;
if (tid == 0) {
    taken = expert >= 0 && expert < experts
        ? offsets[expert] + atomic_fetch_add_explicit(
              (device atomic_int*)cursor + expert, 1, memory_order_relaxed)
        : -1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int slot = taken;
if (tid == 0) {
    slots[route] = slot;
    if (slot >= 0) {
        ids_sorted[slot] = expert;
    }
}
if (slot < 0) {
    return;
}

// The activation row: hidden bf16, sixteen bytes a thread.
const uint chunks = uint(Hidden) * 2 / 16;
const device uint4* src = reinterpret_cast<const device uint4*>(
    (const device bfloat16_t*)x + (route / uint(topK)) * x_strides[0]);
device uint4* dst = reinterpret_cast<device uint4*>(
    (device bfloat16_t*)x_sorted + size_t(slot) * Hidden);
for (uint c = tid; c < chunks; c += 256) {
    dst[c] = src[c];
}
`},
	CUDA: mlx.KernelSource{Source: `
const unsigned int route = blockIdx.x;
const unsigned int tid = threadIdx.x;
const int experts = *Experts;
const int topK = *TopK;

const unsigned int row = route / static_cast<unsigned int>(topK);
const unsigned int k = route - row * static_cast<unsigned int>(topK);
const int expert = ids[static_cast<size_t>(row) * ids_strides[0] + static_cast<size_t>(k) * ids_strides[1]];

__shared__ int taken;
if (tid == 0u) {
    taken = (expert >= 0 && expert < experts)
        ? offsets[expert] + atomicAdd(const_cast<int*>(cursor) + expert, 1)
        : -1;
}
__syncthreads();
const int slot = taken;
if (tid == 0u) {
    slots[route] = slot;
    if (slot >= 0) {
        ids_sorted[slot] = expert;
    }
}
if (slot < 0) {
    return;
}

const auto* src_row = x + static_cast<size_t>(row) * x_strides[0];
auto* dst_row = x_sorted + static_cast<size_t>(slot) * Hidden;
if (x_strides[1] == 1 &&
    ((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u) {
    const unsigned int chunks = static_cast<unsigned int>(Hidden) * 2u / 16u;
    const uint4* src = reinterpret_cast<const uint4*>(src_row);
    uint4* dst = reinterpret_cast<uint4*>(dst_row);
    for (unsigned int c = tid; c < chunks; c += 256u) {
        dst[c] = src[c];
    }
} else {
    const int64_t col_stride = x_strides[1];
    for (unsigned int j = tid; j < static_cast<unsigned int>(Hidden); j += 256u) {
        dst_row[j] = src_row[static_cast<size_t>(j) * col_stride];
    }
}
`},
	Fallback: func(mlx.KernelLaunch) []*mlx.Array { return make([]*mlx.Array, 3) },
})
