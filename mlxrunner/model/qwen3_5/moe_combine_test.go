package qwen3_5

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The fused combine matches the graph's weighted expert sum plus gated shared
// expert within bf16 rounding.
func TestMoECombineMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		const topK = 8
		for _, tc := range []struct{ rows, hidden int }{{1, 2048}, {8, 2048}, {4, 300}} {
			rows, hidden := tc.rows, tc.hidden
			bf := func(v []float32, shape ...int) *mlx.Array {
				return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
			}
			down := bf(combinePattern(rows*topK*hidden, 31, 0.02), rows, topK, hidden)
			scores := bf(combinePattern(rows*topK, 7, 0.02), rows, topK)
			shared := bf(combinePattern(rows*hidden, 17, 0.02), rows, hidden)
			gate := bf(combinePattern(rows, 5, 0.02), rows, 1)
			got := MoECombine(down, scores, shared, gate)
			if got == nil {
				t.Fatal("kernel declined a supported shape")
			}
			f := func(a *mlx.Array) *mlx.Array { return a.AsType(mlx.DTypeFloat32) }
			want := mlx.Add(mlx.Sum(mlx.Mul(f(down), mlx.ExpandDims(f(scores), -1)), 1, false), mlx.Mul(f(shared), mlx.Sigmoid(f(gate))))
			mlx.Eval(got, want)
			g, w := got.AsType(mlx.DTypeFloat32).Floats(), want.Floats()
			for i := range w {
				// One bf16 rounding of the fp32 result.
				if d := math.Abs(float64(g[i] - w[i])); d > math.Abs(float64(w[i]))/128+1e-6 {
					t.Fatalf("rows %d [%d] = %v, want %v", rows, i, g[i], w[i])
				}
			}
		}
	})
}

// The sorted-order combine matches the permuted combine bit for bit: the
// same routed rows, read through the slot map the inverse permutation would
// have materialized.
func TestMoECombineSortedMatchesPermuted(t *testing.T) {
	mlxtest.SkipHeavy(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		const topK, hidden = 8, 2048
		for _, rows := range []int{8, 64, 2048} {
			bf := func(v []float32, shape ...int) *mlx.Array {
				return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
			}
			downSorted := bf(combinePattern(rows*topK*hidden, 31, 0.02), rows*topK, hidden)
			scores := bf(combinePattern(rows*topK, 7, 0.02), rows, topK)
			shared := bf(combinePattern(rows*hidden, 17, 0.02), rows, hidden)
			gate := bf(combinePattern(rows, 5, 0.02), rows, 1)
			// A slot map with a realistic mix of duplicates and gaps: the
			// permutation the GEMM's sorted order leaves.
			slots := make([]int32, rows*topK)
			for i := range slots {
				slots[i] = int32((i * 16447) % (rows * topK))
			}
			slotMap := mlx.FromValues(slots, rows*topK)
			mlx.Eval(downSorted, scores, shared, gate, slotMap)

			permuted := mlx.Reshape(mlx.Take(downSorted, slotMap, 0), int32(rows), topK, hidden)
			want := MoECombine(permuted, scores, shared, gate)
			if want == nil {
				t.Fatal("permuted combine declined a supported shape")
			}
			got := MoECombineSorted(downSorted, slotMap, scores, shared, gate, topK)
			if got == nil {
				t.Fatal("sorted combine declined a supported shape")
			}
			mlx.Eval(got, want)
			g, w := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
			for i := range w {
				if g[i] != w[i] {
					t.Fatalf("rows %d [%d] = %v, want %v (bit-exact)", rows, i, g[i], w[i])
				}
			}
		}
	})
}

// TestMoECombineDeclines checks the two combine entries' layout predicates:
// the wrong-rank activations and slot maps must decline rather than read
// garbage.
func TestMoECombineDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		const rows, topK, hidden = 2, 8, 2048
		bf := func(v []float32, shape ...int) *mlx.Array {
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}
		// The sorted layout's flat down output: what MoECombineSorted reads.
		flat := bf(combinePattern(rows*topK*hidden, 31, 0.02), rows*topK, hidden)
		scores := bf(combinePattern(rows*topK, 7, 0.02), rows, topK)
		shared := bf(combinePattern(rows*hidden, 17, 0.02), rows, hidden)
		gate := bf(combinePattern(rows, 5, 0.02), rows, 1)
		slots := make([]int32, rows*topK)
		for i := range slots {
			slots[i] = int32((i * 16447) % (rows * topK))
		}
		if got := MoECombine(flat, scores, shared, gate); got != nil {
			t.Fatal("combine took the sorted layout's flat down output")
		}
		if got := MoECombineSorted(flat, mlx.FromValues(slots, rows, topK), scores, shared, gate, topK); got != nil {
			t.Fatal("sorted combine took a 2-D slot map")
		}
		if got := MoECombineSorted(flat, mlx.FromValues(slots[:rows*topK/2], rows*topK/2), scores, shared, gate, topK); got != nil {
			t.Fatal("sorted combine took a slot map shorter than the routes")
		}
	})
}
