package qwen3_5

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The fused router picks the graph path's experts with its renormalized
// softmax weights.
func TestRouteSoftmaxTopKMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		const experts, topK = 256, 8
		for _, rows := range []int{1, 8, 33} {
			values := make([]float32, rows*experts)
			for i := range values {
				values[i] = float32((i*7919)%1009-504) * 0.011
			}
			logits := mlx.FromValues(values, rows, experts).AsType(mlx.DTypeBFloat16)
			indices, weights := RouteSoftmaxTopK(logits, topK)
			if indices == nil {
				t.Fatal("kernel declined a supported shape")
			}
			if wide, _ := RouteSoftmaxTopK(logits.AsType(mlx.DTypeFloat32), topK); wide != nil {
				t.Fatal("kernel took float32 logits its BF16 ordering key would misrank")
			}
			probs := mlx.SoftmaxAxis(logits, -1, true)
			want := mlx.Argpartition(mlx.Neg(probs), topK-1, -1).Slice(mlx.Slice(), mlx.Slice(0, topK))
			wantScores := mlx.TakeAlongAxis(probs, want, -1)
			wantScores = mlx.Div(wantScores, mlx.Sum(wantScores, -1, true))
			mlx.Eval(indices, weights, want, wantScores)

			got, gotW := indices.AsType(mlx.DTypeInt32).Ints(), weights.AsType(mlx.DTypeFloat32).Floats()
			ref, refW := want.AsType(mlx.DTypeInt32).Ints(), wantScores.AsType(mlx.DTypeFloat32).Floats()
			for r := range rows {
				expected := map[int32]float32{}
				for k := range topK {
					expected[ref[r*topK+k]] = refW[r*topK+k]
				}
				for k := range topK {
					e := got[r*topK+k]
					w, ok := expected[e]
					if !ok {
						t.Fatalf("rows %d row %d: expert %d not in the graph's top-%d", rows, r, e, topK)
					}
					if math.Abs(float64(gotW[r*topK+k]-w)) > 4e-3 {
						t.Fatalf("rows %d row %d expert %d: weight %v, want %v", rows, r, e, gotW[r*topK+k], w)
					}
				}
			}
		}
	})
}

// The kernel's chosen slots must appear in rank order: experts sorted by
// logit, highest first, equal logits to the lower id — the order the combine
// accumulates in, so a tie that lands on the other side of the cut changes
// the routed set and a swapped pair changes the accumulation order.
func TestRouteSoftmaxTopKRankOrder(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		const topK = 8
		for _, experts := range []int{256, 200, 32, 8} {
			for _, rows := range []int{1, 8, 33} {
				values := make([]float32, rows*experts)
				for i := range values {
					v := float32((i*7919)%1009-504) * 0.011
					// Quantize to a coarse lattice so exact ties — including
					// ties across the top-k cut — are common, and seed the
					// row with NaNs and both zero signs.
					if i%7 == 0 {
						v = float32(int(v*4)) * 0.25
					}
					if i%11 == 0 {
						v = float32(math.NaN())
					}
					if i%13 == 0 {
						v = 0
					}
					if i%17 == 0 {
						v = float32(math.Copysign(0, -1))
					}
					if i%19 == 0 {
						v = float32(math.Inf(-1))
					}
					values[i] = v
				}
				logits := mlx.FromValues(values, rows, experts).AsType(mlx.DTypeBFloat16)
				indices, weights := RouteSoftmaxTopK(logits, topK)
				if indices == nil {
					t.Fatalf("kernel declined experts %d rows %d", experts, rows)
				}
				mlx.Eval(indices, weights)
				got := indices.AsType(mlx.DTypeInt32).Ints()
				gotW := weights.AsType(mlx.DTypeFloat32).Floats()
				lg := logits.AsType(mlx.DTypeFloat32).Floats()
				for r := range rows {
					// The reference rank order: sort by logit, NaN last, ties
					// to the lower id — over the bf16-rounded logits.
					order := make([]int, experts)
					for e := range order {
						order[e] = e
					}
					row := lg[r*experts : (r+1)*experts]
					slices.SortFunc(order, func(a, b int) int {
						sa, sb := row[a], row[b]
						if math.IsNaN(float64(sa)) {
							sa = float32(math.Inf(-1))
						}
						if math.IsNaN(float64(sb)) {
							sb = float32(math.Inf(-1))
						}
						if sa != sb {
							if sa > sb {
								return -1
							}
							return 1
						}
						return a - b
					})
					var total float32
					for k := range topK {
						s := row[order[k]]
						if math.IsNaN(float64(s)) {
							s = float32(math.Inf(-1))
						}
						total += float32(math.Exp(float64(s - row[order[0]])))
					}
					for k := range topK {
						if int(got[r*topK+k]) != order[k] {
							t.Fatalf("experts %d row %d slot %d: expert %d, want %d in rank order",
								experts, r, k, int(got[r*topK+k]), order[k])
						}
						s := row[order[k]]
						if math.IsNaN(float64(s)) {
							s = float32(math.Inf(-1))
						}
						want := float32(math.Exp(float64(s-row[order[0]]))) / total
						if math.Abs(float64(gotW[r*topK+k]-want)) > 2e-3+math.Abs(float64(want))/64 {
							t.Fatalf("experts %d row %d expert %d: weight %v, want %v",
								experts, r, order[k], gotW[r*topK+k], want)
						}
					}
				}
			}
		}
	})
}
