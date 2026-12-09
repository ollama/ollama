package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDAWidePackedExpertsFullPrefill(t *testing.T) {
	testCUDAWidePackedExpertsPrefill(t, 2048)
}

func TestCUDAWidePackedExpertsShortBody(t *testing.T) {
	testCUDAWidePackedExpertsPrefill(t, 256)
}

func TestCUDAPackedVerificationExperts(t *testing.T) {
	for _, shape := range []struct{ requests, queries int }{{2, 8}, {4, 5}, {4, 8}, {8, 8}} {
		t.Run(fmt.Sprintf("requests%d/queries%d", shape.requests, shape.queries), func(t *testing.T) {
			withMLXThread(t, func(mt *mlxtest.T) {
				if !packedExpertCUDAAvailable() {
					mt.Skip("requires CUDA SM120 or SM121 with packed expert headers")
				}
				rows := shape.requests * shape.queries
				e, x, ids, scores := packedExpertPrefillFixture(rows)
				ids = ids.AsType(mlx.DTypeUint32)
				if rows == 20 {
					// The 17-route expert starts at sorted position 63. Give
					// each token distinct experts in a different slot order.
					values := make([]uint32, rows*e.topK)
					position := 0
					for id, count := range []int{1, 7, 8, 15, 16, 16, 17, 18, 19, 20, 20, 3} {
						for range count {
							row := position % rows
							slot := (position/rows + row) % e.topK
							values[row*e.topK+slot] = uint32(id)
							position++
						}
					}
					ids = mlx.FromValues(values, rows, e.topK)
				}
				want := e.combineQuantized(x, ids, scores, shape.requests, false)
				got := e.combinePackedNVFP4(x, ids, scores, shape.requests, false)
				if want == nil || got == nil {
					mt.Fatal("packed or ordinary verification declined")
				}
				requireIdentical(mt, "expert sum in original route order", got, want)
			})
		})
	}
}

func testCUDAWidePackedExpertsPrefill(t *testing.T, rows int) {
	t.Helper()
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() || (mlx.KernelArchitecture() != "sm_120" && mlx.KernelArchitecture() != "sm_121") {
			t.Skip("requires Blackwell CUDA")
		}
		mlx.Scoped(func() {
			e, x, ids, gains := packedExpertPrefillFixture(rows)
			got := e.packedExpertPrefill(x, ids, gains)
			if got == nil {
				t.Fatalf("packed CUDA gather or fused epilogue declined %d prefill rows", rows)
			}
			want := e.combineQuantized(x, ids, gains, 1, true)
			if want == nil {
				t.Fatalf("stock CUDA gather declined %d prefill rows", rows)
			}
			requireDrift(t, "both expert projections and packed SwiGLU", got, want, 0.003)
		})
	})
}

func packedExpertPrefillFixture(rows int) (routedExperts, *mlx.Array, *mlx.Array, *mlx.Array) {
	const experts, width, shortWidth, topK = packedTestExperts, packedTestColumns, 1152, 8
	e := routedExperts{GateUp: packedTestExpertBank(width, 271), Down: packedTestExpertBank(shortWidth, 592), topK: topK, gateCap: 5, upCap: 4}
	rng := rand.New(rand.NewPCG(791, 509))
	x := draftTestValues(rng, 0.65, rows, width)
	expertIDs := make([]int32, rows*topK)
	scores := make([]float32, rows*topK)
	for row := range rows {
		head := rng.IntN(experts)
		for slot := range topK {
			expertIDs[row*topK+slot] = int32((head + slot*19) % experts)
			scores[row*topK+slot] = 0.025 + rng.Float32()*0.18
		}
	}
	return e, x, mlx.FromValues(expertIDs, rows, topK), mlx.FromValues(scores, rows, topK)
}

func BenchmarkCUDAPackedExpertPrefill(b *testing.B) {
	for _, rows := range []int{256, 2048} {
		for _, variant := range []struct {
			name string
			run  func(routedExperts, *mlx.Array, *mlx.Array, *mlx.Array) *mlx.Array
		}{
			{"stock", func(e routedExperts, x, ids, gains *mlx.Array) *mlx.Array {
				return e.combineQuantized(x, ids, gains, 1, true)
			}},
			{"packed", routedExperts.packedExpertPrefill},
		} {
			b.Run(fmt.Sprintf("rows%d/%s", rows, variant.name), func(b *testing.B) {
				benchmarkInklingKernel(b, "requires Blackwell CUDA with the packed expert headers", packedExpertCUDAAvailable, func() func() *mlx.Array {
					e, x, ids, gains := packedExpertPrefillFixture(rows)
					return func() *mlx.Array { return variant.run(e, x, ids, gains) }
				})
			})
		}
	}
}
