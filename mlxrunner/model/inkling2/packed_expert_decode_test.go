package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

const packedTestExperts, packedTestColumns = 128, 2304

func packedTestExpertBank(width int, seed uint32) expertBank {
	const experts, columns = packedTestExperts, packedTestColumns
	words := mlx.Arange(0, float64(experts*columns*width/8), 1, mlx.DTypeUint32).
		Multiply(uint32Scalar(0x9e3779b1)).Add(uint32Scalar(seed))
	scales := mlx.Arange(0, float64(experts*columns*width/16), 1, mlx.DTypeUint32).
		BitwiseAnd(uint32Scalar(15)).Add(uint32Scalar(48))
	return expertBank{
		Weight:      words.Reshape(experts, columns, width/8),
		BlockScales: scales.AsType(mlx.DTypeUint8).Reshape(experts, columns, width/16),
		Maxima:      mlx.Arange(1, experts+1, 1, mlx.DTypeFloat32).Multiply(mlx.FromValue(float32(0.006))),
		Denominator: mlx.FromValue(float32(8)),
	}
}

func TestCUDANarrowPackedExperts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() || (mlx.KernelArchitecture() != "sm_120" && mlx.KernelArchitecture() != "sm_121") {
			t.Skip("requires Blackwell CUDA")
		}
		mlx.Scoped(func() {
			const rows, experts, width, inner, topK = 8, packedTestExperts, packedTestColumns, 1152, 8
			e := routedExperts{GateUp: packedTestExpertBank(width, 271), Down: packedTestExpertBank(inner, 592), topK: topK, gateCap: 5, upCap: 4}
			rng := rand.New(rand.NewPCG(791, 509))
			x := draftTestValues(rng, 0.65, rows, width)
			for _, fixture := range []struct {
				name   string
				expert func(row, slot int) int
			}{
				{"different experts", func(row, slot int) int { return (39 + row*topK + 2*slot + row%2) % experts }},
				{"shared experts", func(row, slot int) int { return (25 + (row+slot)%topK*11) % experts }},
			} {
				expertIDs := make([]int32, rows*topK)
				scores := make([]float32, rows*topK)
				for row := range rows {
					for slot := range topK {
						expertIDs[row*topK+slot] = int32(fixture.expert(row, slot))
						scores[row*topK+slot] = 0.025 + rng.Float32()*0.18
					}
				}
				ids := mlx.FromValues(expertIDs, rows, topK)
				gains := mlx.FromValues(scores, rows, topK)
				got := e.packedExpertDecode(x, ids, gains)
				want := e.combineQuantized(x, ids, gains, rows, false)
				if got == nil || want == nil {
					t.Fatalf("packed or stock CUDA gather declined %s", fixture.name)
				}
				requireDrift(t, fixture.name, got, want, 0.003)
			}
		})
	})
}

var packedGatherShapes = [...]struct {
	name          string
	width, stride int
}{
	{"gate-up", 2304, 8},
	{"down", 1152, 1},
}

func testExpertRoutes(experts int) [64]int32 {
	const rows, topK = 8, 8
	var ids [rows * topK]int32
	for row := range rows {
		for slot := range topK {
			id := (row*topK + slot) % experts
			if experts == 32 {
				// Four hot experts appear on every row. Use the other slots
				// for 28 experts, mostly with one route each.
				id = slot
				if slot >= 4 {
					id = 4 + (row*4+slot-4)%28
				}
			}
			ids[row*topK+slot] = int32(id)
		}
	}
	return ids
}

func newPackedGatherFixture(width, stride, experts int) func(*mlx.Kernel) *mlx.Array {
	const rows, topK = 8, 8
	ids := testExpertRoutes(experts)
	routes := mlx.FromValues(ids[:], rows, topK)
	bank := packedTestExpertBank(width, 271)
	rng := rand.New(rand.NewPCG(791, 509))
	x := draftTestValues(rng, 0.65, len(ids)/stride, width)
	packed, scales, _ := mlx.QuantizeNVFP4Activation4Over6Packed(x, nvfp4ActivationDenominator)
	return func(kernel *mlx.Kernel) *mlx.Array {
		if packed == nil {
			return nil
		}
		return packedDecodeGatherKernelApply(kernel, bank, packed, scales, routes, stride)
	}
}

func TestCUDACanonicalPackedExpertGather(t *testing.T) {
	for _, shape := range packedGatherShapes {
		for _, experts := range []int{8, 32, 64} {
			mlxtest.RunSubtest(t, fmt.Sprintf("%s/experts%d", shape.name, experts), func(t *mlxtest.T) {
				if !mlx.CUDAIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
					t.Skip("requires SM121 CUDA")
				}
				mlx.Scoped(func() {
					run := newPackedGatherFixture(shape.width, shape.stride, experts)
					want := run(packedDecodeGatherKernel)
					if want == nil {
						t.Fatal("ordinary packed gather did not run")
					}
					got := run(packedQ1StripeGatherKernel)
					if got == nil || got.DType() != mlx.DTypeFloat32 {
						t.Fatal("canonical stripe gather must run and return FP32")
					}
					if err := requireExact("canonical stripe gather", got, want); err != nil {
						t.Fatal(err)
					}
				})
			})
		}
	}
}

func BenchmarkCUDACanonicalPackedExpertGather(b *testing.B) {
	for _, shape := range packedGatherShapes {
		for _, variant := range []struct {
			name   string
			kernel *mlx.Kernel
		}{
			{"ordinary", packedDecodeGatherKernel},
			{"stripes", packedQ1StripeGatherKernel},
		} {
			b.Run(shape.name+"/"+variant.name, func(b *testing.B) {
				benchmarkInklingKernel(b, "requires SM121 CUDA", func() bool {
					return mlx.CUDAIsAvailable() && mlx.KernelArchitecture() == "sm_121"
				}, func() func() *mlx.Array {
					run := newPackedGatherFixture(shape.width, shape.stride, 32)
					return func() *mlx.Array { return run(variant.kernel) }
				})
			})
		}
	}
}
