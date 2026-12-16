package qwen3_5

import "github.com/ollama/ollama/mlx"

// MoECombine is a MoE block's output in one launch: each row's routed expert
// outputs down [rows, topK, hidden] weighted by scores [rows, topK], plus the
// shared expert [rows, hidden] gated by sigmoid(gate [rows, 1]), accumulated
// in fp32. It returns nil when no GPU kernel can take the inputs.
func MoECombine(down, scores, shared, gate *mlx.Array) *mlx.Array {
	if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) || down.NumDims() != 3 {
		return nil
	}
	rows, topK, hidden := down.Dim(0), down.Dim(1), down.Dim(2)
	dtype := shared.DType()
	if rows < 1 || topK < 1 || hidden < 1 || hidden > 1<<20 {
		return nil
	}
	if mlx.CUDAIsAvailable() && rows > 65535 {
		return nil
	}
	out := moeCombineKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{down, scores, shared, gate},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "TopK", Value: topK},
			{Name: "Hidden", Value: hidden},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(rows), int32(hidden)}, DType: dtype}},
		Grid:        [3]int{hidden, rows, 1},
		ThreadGroup: [3]int{min(hidden, 256), 1, 1},
	})
	return out[0]
}

var moeCombineKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_moe_combine",
	Inputs:  []string{"down", "scores", "shared", "gate"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
uint j = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (j >= Hidden) {
    return;
}
float acc = 0.0f;
for (uint k = 0; k < TopK; ++k) {
    acc += float(down[size_t(row * TopK + k) * Hidden + j]) * float(scores[row * TopK + k]);
}
float g = float(gate[row]);
acc += float(shared[size_t(row) * Hidden + j]) / (1.0f + metal::precise::exp(-g));
out[size_t(row) * Hidden + j] = T(acc);
`},
	CUDA: mlx.KernelSource{Source: `
unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
unsigned int row = blockIdx.y;
if (j >= static_cast<unsigned int>(Hidden)) {
    return;
}
float acc = 0.0f;
#pragma unroll
for (unsigned int k = 0; k < static_cast<unsigned int>(TopK); ++k) {
    size_t route = static_cast<size_t>(row) * TopK + k;
    acc += static_cast<float>(down[route * Hidden + j]) * static_cast<float>(scores[route]);
}
float g = static_cast<float>(gate[row]);
acc += static_cast<float>(shared[static_cast<size_t>(row) * Hidden + j]) / (1.0f + expf(-g));
out[static_cast<size_t>(row) * Hidden + j] = static_cast<T>(acc);
`},
	Fallback: func(mlx.KernelLaunch) []*mlx.Array { return make([]*mlx.Array, 1) },
})

// MoECombineSorted is MoECombine over routed outputs the GEMM left in
// expert-sorted order: down [routes, hidden] holds the row slots[route]
// names, so the combine gathers each row's topK rows through the slot map
// instead of a whole separate inverse permutation pass over the routed
// outputs. The k-order of the accumulation is the route order, so the
// result is bit-identical to MoECombine over the permuted tensor. It
// returns nil when no GPU kernel can take the inputs.
func MoECombineSorted(down, slots, scores, shared, gate *mlx.Array, topK int) *mlx.Array {
	if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) || down.NumDims() != 2 || slots.NumDims() != 1 {
		return nil
	}
	if topK < 1 {
		return nil
	}
	routes, hidden := down.Dim(0), down.Dim(1)
	rows := routes / topK
	dtype := shared.DType()
	if rows*topK != routes || rows < 1 || hidden < 1 || hidden > 1<<20 || slots.Size() != routes {
		return nil
	}
	if mlx.CUDAIsAvailable() && rows > 65535 {
		return nil
	}
	if slots.DType() != mlx.DTypeInt32 {
		slots = slots.AsType(mlx.DTypeInt32)
	}
	out := moeCombineSortedKernel.Run(mlx.KernelLaunch{
		Inputs: []*mlx.Array{down, slots, scores, shared, gate},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "TopK", Value: topK},
			{Name: "Hidden", Value: hidden},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(rows), int32(hidden)}, DType: dtype}},
		Grid:        [3]int{hidden, rows, 1},
		ThreadGroup: [3]int{min(hidden, 256), 1, 1},
	})
	return out[0]
}

var moeCombineSortedKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_moe_combine_sorted",
	Inputs:  []string{"down", "slots", "scores", "shared", "gate"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
uint j = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (j >= Hidden) {
    return;
}
float acc = 0.0f;
for (uint k = 0; k < TopK; ++k) {
    const uint slot = uint(slots[row * TopK + k]);
    acc += float(down[size_t(slot) * Hidden + j]) * float(scores[row * TopK + k]);
}
float g = float(gate[row]);
acc += float(shared[size_t(row) * Hidden + j]) / (1.0f + metal::precise::exp(-g));
out[size_t(row) * Hidden + j] = T(acc);
`},
	CUDA: mlx.KernelSource{Source: `
unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
unsigned int row = blockIdx.y;
if (j >= static_cast<unsigned int>(Hidden)) {
    return;
}
float acc = 0.0f;
#pragma unroll
for (unsigned int k = 0; k < static_cast<unsigned int>(TopK); ++k) {
    size_t route = static_cast<size_t>(row) * TopK + k;
    const unsigned int slot = static_cast<unsigned int>(slots[route]);
    acc += static_cast<float>(down[static_cast<size_t>(slot) * Hidden + j]) * static_cast<float>(scores[route]);
}
float g = static_cast<float>(gate[row]);
acc += static_cast<float>(shared[static_cast<size_t>(row) * Hidden + j]) / (1.0f + expf(-g));
out[static_cast<size_t>(row) * Hidden + j] = static_cast<T>(acc);
`},
	Fallback: func(mlx.KernelLaunch) []*mlx.Array { return make([]*mlx.Array, 1) },
})
