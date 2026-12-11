package inkling2

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// A zero extent leaves naturally aligned and longer histories on the normal path.
func globalVerificationExtent(keys int) int {
	const minimum, maximum, step = 256, 1024, 128
	switch {
	case keys <= 0 || keys >= maximum:
		return 0
	case keys < minimum:
		return minimum
	case keys%step != 0:
		return (keys + step - 1) / step * step
	default:
		return 0
	}
}

func canPadGlobalVerification(b *batch.Batch, rows, queries, window int, keyCache cache.Layer) bool {
	if window != 0 || rows != 1 || queries < 2 || queries > shortTargetRows ||
		!mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() ||
		mlx.KernelArchitecture() != "sm_121" || len(b.SeqOffsets) != 1 ||
		len(b.SeqQueryLens) != 1 || b.SeqOffsets[0] <= 0 || int(b.SeqQueryLens[0]) != queries ||
		globalVerificationExtent(int(b.SeqOffsets[0])+queries) == 0 {
		return false
	}
	// Check before the key convolution captures the rollback boundaries.
	owner, ok := keyCache.(*cache.RecurrentCache)
	return ok && owner.Offset() == int(b.SeqOffsets[0]) && len(owner.SnapshotSplits(queries)) == queries-1
}

func padShortGlobalVerification(q, k, v, table, sink *mlx.Array, scale float32) *mlx.Array {
	if !relativeAttentionShapes(q, k, v, table, sink, 0) || !relativeAttentionTiledBlock(q) ||
		q.Dim(2) > shortTargetRows || q.Dim(1) != 24 || q.Dim(3) != 128 || k.Dim(1) != 8 ||
		table.Dim(3) != 1024 {
		return nil
	}
	keys := k.Dim(2)
	extent := globalVerificationExtent(keys)
	if extent == 0 {
		return nil
	}
	// Keep the live columns in their original positions in the SDPA tile.
	trailing := extent - keys
	bias := globalVerifyPaddedMask(table, sink, keys, extent)
	if bias == nil {
		return nil
	}
	pad := func(x *mlx.Array) *mlx.Array {
		return mlx.PadConstant(x, []int{2}, []int{0}, []int{trailing})
	}
	return mlx.FastScaledDotProductAttentionWithSinks(q, pad(k), pad(v), scale, mlx.FastSDPANoWindow,
		"", bias, mlx.Zeros(q.DType(), q.Dim(1)))
}

func globalVerifyPaddedMask(table, sink *mlx.Array, keys, extent int) *mlx.Array {
	heads, queries := table.Dim(1), table.Dim(2)
	bias, ok := relativeAttentionMaskVerifyPadded.ApplyCUDA(mlx.KernelLaunch{
		Inputs: []*mlx.Array{
			table.Transpose(0, 2, 1, 3), sink.Transpose(0, 2, 1, 3),
			mlx.FromValue(queries), mlx.FromValue(keys),
		},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints:   []mlx.KernelIntArg{{Name: "Heads", Value: heads}, {Name: "Distances", Value: table.Dim(3)}, {Name: "Extent", Value: extent}},
		Outputs: []mlx.KernelOutput{{
			Name: "relative_bias", DType: mlx.DTypeBFloat16,
			Shape: []int32{1, int32(heads), int32(queries), int32(extent)},
		}},
		Grid: [3]int{extent, queries, heads}, ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	return bias[0]
}

var relativeAttentionMaskVerifyPadded = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_mask_verify_padded",
	Inputs:  []string{"table", "sinks", "queries", "keys"},
	Outputs: []string{"bias"},
	CUDA: mlx.KernelSource{Source: `
int key = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
if (key >= Extent) return;
int query = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
int head = static_cast<int>(blockIdx.z);
int queriesValue = static_cast<int>(*queries);
int keysValue = static_cast<int>(*keys);
// Synthetic keys have negative distance and remain masked.
int distance = keysValue - queriesValue + query - key;
int row = query * Heads + head;
float relative = (distance >= 0 && distance < Distances) ? static_cast<float>(table[row * Distances + distance]) : 0.0f;
float shifted = relative - static_cast<float>(sinks[row]);
bias[(head * queriesValue + query) * Extent + key] = static_cast<T>(distance < 0 ? -INFINITY : shifted);
`},
})
