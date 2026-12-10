package qwen4_exp

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// Automatic parallelism stays at one request unless every cache the model
// creates can be sized, so both model-owned cache types must estimate.
func TestCacheMemoryEstimates(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		index := newQSAIndexCache(nil, &Config{IndexerCompressRatio: 4})
		defer index.Free()
		if _, ok := cache.EstimateMemory(index, 1024, 2); ok {
			t.Fatal("empty index cache was treated as known")
		}
		index.raw.Update(nil, mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 1, 8), mlx.Zeros(mlx.DTypeInt32, 1, 1, 1, 3))
		// A raw row is 8 bf16 keys and 3 int32 positions; 1024 tokens reserve
		// two 1024-row buffers, and the compressed set adds a quarter.
		if got, ok := cache.EstimateMemory(index, 1024, 2); !ok || got != 2*1024*28*5/4 {
			t.Fatalf("index cache: bytes=%d known=%v", got, ok)
		}

		engram := newEngramCache(2, 3, 1, 9)
		defer engram.Free()
		b := &batch.Batch{InputIDs: mlx.FromValues([]int32{1}, 1, 1), SeqQueryLens: []int32{1}}
		engram.put(b, b.InputIDs.AsType(mlx.DTypeInt64), mlx.FromValues([]float32{10}, 1, 1, 1))
		// Two int64 token IDs and three float32 conv inputs, held live, as a
		// copy, and at each of two checkpoints.
		if got, ok := cache.EstimateMemory(engram, 1024, 2); !ok || got != (2*8+3*4)*4 {
			t.Fatalf("engram cache: bytes=%d known=%v", got, ok)
		}
	})
}
