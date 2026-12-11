package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestCUDAControllerInputPrepare(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() {
			t.Skip("requires the CUDA controller preparation kernel")
		}
		mlx.Scoped(func() {
			const rows, width, rank = 8, 2304, 64
			rng := rand.New(rand.NewPCG(189, 77))
			projection := nn.NewLinear(draftTestValues(rng, 0.02, rank, 2*width), nil)
			values := func(channels int, scales [rows]float64) *mlx.Array {
				data := make([]float32, rows*channels)
				for row, scale := range scales {
					for col := range channels {
						data[row*channels+col] = float32(rng.NormFloat64() * scale)
					}
				}
				return mlx.FromValues(data, rows, 1, channels)
			}
			probe := func(label string, input, message *mlx.Array) {
				candidate := cudaControllerInputPrepare(input, message)
				if candidate == nil {
					t.Fatalf("%s: expected supported CUDA preparation", label)
				}
				reference := controllerInputGraph(input, message)
				requireIdentical(t, label+" normalized activation", candidate, reference)
				requireIdentical(t, label+" rank-64 projection", projectTarget(projection, candidate), projectTarget(projection, reference))
			}
			var regular [rows]float64
			for i := range regular {
				regular[i] = 1
			}
			for repeat := range 8 {
				probe(fmt.Sprintf("contiguous %d", repeat), values(width, regular), values(width, regular))
			}
			var scaled [rows]float64
			for row := range scaled {
				scaled[row] = math.Pow(10, float64(row)-4)
			}
			scaled[0] = 0
			input := values(width, scaled)
			messages := mlx.Stack([]*mlx.Array{values(width, scaled), values(width, scaled), values(width, scaled), values(width, scaled)}, 0).Transpose(1, 2, 0, 3)
			for slot := range 4 {
				probe(fmt.Sprintf("query-major message %d", slot), input, selectMessage(messages, slot))
			}
			interleaved := values(2*width, regular)
			probe("strided channel input", interleaved.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 2*width, 2)),
				interleaved.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(1, 2*width, 2)))
			if cudaControllerInputPrepare(input.AsType(mlx.DTypeBFloat16), input) != nil ||
				cudaControllerInputPrepare(input.Slice(mlx.Slice(0, 1), mlx.Slice(), mlx.Slice()), input) != nil {
				t.Fatal("the prepared path must decline other dtypes and batch widths")
			}
			t.Log("controller_input_prepare exact packed BF16 activations and rank-64 products")
		})
	})
}

func BenchmarkCUDAControllerInputPrepare(b *testing.B) {
	for _, variant := range []struct {
		name string
		run  func(*mlx.Array, *mlx.Array) *mlx.Array
	}{
		{"stock", controllerInputGraph},
		{"packed", cudaControllerInputPrepare},
	} {
		b.Run(variant.name, func(b *testing.B) {
			benchmarkInklingKernel(b, "requires CUDA", mlx.CUDAIsAvailable, func() func() *mlx.Array {
				const rows, width, messages = 8, 2304, 4
				input := patternArray(mlx.DTypeFloat32, []int{rows, 1, width}, 0.1, 0.02, 11, 89)
				updates := patternArray(mlx.DTypeFloat32, []int{rows, 1, messages, width}, -0.1, 0.03, 7, 97)
				message := selectMessage(updates, 1)
				mlx.Eval(input, message)
				return func() *mlx.Array { return variant.run(input, message) }
			})
		})
	}
}
