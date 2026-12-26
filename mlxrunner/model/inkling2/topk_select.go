package inkling2

// The two-stage vocabulary head's top-k, as an Inkling custom kernel on
// the exported mlx kernel API.

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
)

// One SIMD group of 32 lanes selects one slice of topKSlice values, each
// lane holding topKSlice/32 candidates in registers (the kernel v[PerLane]
// budget); the row is covered slice by slice.
const topKSlice = 1024

// topKSelect returns, for each row of values [rows, n], the k largest
// of every slice of topKSlice values as (value, index) pairs
// [rows, slices, k], ordered by value descending and then index ascending,
// which is a stable descending sort's order. indices [rows, n] carries each
// value's index; nil means the position itself. It returns nils when Metal
// declines the launch.
func topKSelect(values, indices *mlx.Array, k int) (outValues, outIndices *mlx.Array) {
	rows, n := values.Dim(0), values.Dim(1)
	slices := (n + topKSlice - 1) / topKSlice
	positions := 0
	if indices == nil {
		indices, positions = values, 1
	}
	const simdgroups = 8
	out, ok := topKSelectKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{values, indices},
		DTypes: []mlx.KernelDTypeArg{{Name: "ValueT", DType: values.DType()}, {Name: "IndexT", DType: indices.DType()}},
		Ints: []mlx.KernelIntArg{
			{Name: "N", Value: n},
			{Name: "K", Value: k},
			{Name: "Positions", Value: positions},
			{Name: "Slices", Value: slices},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "topk_values", Shape: []int32{int32(rows), int32(slices * k)}, DType: mlx.DTypeFloat32},
			{Name: "topk_indices", Shape: []int32{int32(rows), int32(slices * k)}, DType: mlx.DTypeInt32},
		},
		Grid:        [3]int{(slices + simdgroups - 1) / simdgroups * 32 * simdgroups, rows, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

// topKFast is the selection-kernel fast path topKValues uses: the k
// largest (value, index) pairs of every floating row at 1 <= k <= 64 and
// n > k, as [rows, k] FP32 values and int32 indices in a stable
// descending sort order, or nils when the kernel cannot take the input.
func topKFast(a *mlx.Array, k int) (values, indices *mlx.Array) {
	if !mlx.MetalIsAvailable() || (a.DType() != mlx.DTypeFloat32 && a.DType() != mlx.DTypeBFloat16 && a.DType() != mlx.DTypeFloat16) || k < 1 || k > 64 || a.NumDims() < 1 {
		return nil, nil
	}
	n := a.Dim(a.NumDims() - 1)
	if n <= k {
		return nil, nil
	}
	rows := a.Size() / n
	values, indices = topKSelect(a.Reshape(rows, n), nil, k)
	for values != nil && values.Dim(1) > k {
		values, indices = topKSelect(values, indices, k)
	}
	return values, indices
}

var topKSelectKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_topk_select",
	Inputs:  []string{"values", "indices"},
	Outputs: []string{"out_values", "out_indices"},
	Metal: mlx.KernelSource{Source: fmt.Sprintf(`
constexpr uint Slice = %d, PerLane = Slice / 32;
const uint lane = thread_index_in_simdgroup;
const uint slice = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y;
if (slice >= uint(Slices)) return;
float v[PerLane];
int id[PerLane];
for (uint j = 0; j < PerLane; ++j) {
    const uint pos = slice * Slice + j * 32 + lane;
    const bool live = pos < uint(N);
    v[j] = live ? float(values[ulong(row) * N + pos]) : -INFINITY;
    id[j] = live ? (Positions ? int(pos) : int(indices[ulong(row) * N + pos])) : INT_MAX;
}
const ulong out = (ulong(row) * Slices + slice) * K;
for (uint k = 0; k < uint(K); ++k) {
    float best = -INFINITY;
    int bestId = INT_MAX;
    for (uint j = 0; j < PerLane; ++j) {
        if (v[j] > best || (v[j] == best && id[j] < bestId)) {
            best = v[j];
            bestId = id[j];
        }
    }
    const float top = simd_max(best);
    const int topId = simd_min(best == top ? bestId : INT_MAX);
    // The owner retires the winner; retired entries lose every comparison.
    for (uint j = 0; j < PerLane; ++j) {
        if (id[j] == topId && v[j] == top) {
            v[j] = -INFINITY;
            id[j] = INT_MAX;
        }
    }
    if (lane == 0) {
        out_values[out + k] = top;
        out_indices[out + k] = topId;
    }
}
`, topKSlice)},
})

// topKValues returns the k largest values of each row of a [rows, n]
// FP32/BF16/FP16 array as FP32 and their int32 indices, ordered by value
// descending and then index ascending. The selection kernel serves
// Metal, float dtype, 1 <= k <= 64, and n > k; every other input takes a
// descending argsort of the row, so the result is always defined and
// callers need no nil fallback.
// k outside [1, n) panics.
func topKValues(a *mlx.Array, k int) (values, indices *mlx.Array) {
	if a.NumDims() < 1 {
		panic("topKValues: input must have at least one dimension")
	}
	n := a.Dim(a.NumDims() - 1)
	if k < 1 || k >= n {
		panic(fmt.Sprintf("topKValues: k %d out of range [1, %d)", k, n))
	}
	if v, i := topKFast(a, k); v != nil {
		return v, i
	}
	rows := a.Size() / n
	x := a.Reshape(rows, n)
	// A descending argsort of the negated row is the order the kernel
	// produces, ties included.
	indices = x.Negative().ArgsortAxis(-1).Slice(mlx.Slice(), mlx.Slice(0, k)).AsType(mlx.DTypeInt32)
	return x.TakeAlongAxis(indices, -1).AsType(mlx.DTypeFloat32), indices
}
