package inkling2

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDAQ1ClipPackBitwise(t *testing.T) {
	for _, name := range []string{"finite", "fp32_query_scale", "fp32_relative_scale", "strided_temperature", "large_and_zero"} {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			if mlx.KernelArchitecture() != "sm_121" {
				t.Skip("requires SM121 CUDA")
			}
			mlx.Scoped(func() {
				const rows, heads, keyHeads = clipQ1Rows, clipQ1Heads, clipQ1KeyHeads
				const width, relWidth = clipQ1HeadWidth, clipQ1RelativeWidth
				const qCols, relCols = heads * width, heads * relWidth
				const qkClip, relClip = float32(22.627416610717773), float32(6.4)
				rng := rand.New(rand.NewPCG(316819, 2363))
				values := func(scale float64, dims ...int) *mlx.Array { return draftTestValues(rng, scale, dims...) }
				projected := values(5, rows, 1, qCols+relCols)
				keys := values(5, rows, 1, keyHeads*width)
				queryScale := values(2, heads, width)
				relativeScale := values(2, heads, relWidth)
				var tau *mlx.Array
				switch name {
				case "fp32_query_scale":
					queryScale = queryScale.AsType(mlx.DTypeFloat32)
				case "fp32_relative_scale":
					relativeScale = relativeScale.AsType(mlx.DTypeFloat32)
				case "strided_temperature":
					projected = columns(values(5, rows, 1, qCols+relCols+16), 4, qCols+relCols+4)
					keys = columns(values(8, rows, 1, keyHeads*width+16), 1, keyHeads*width+1)
					queryScale = values(2, heads, width+4).Slice(mlx.Slice(), mlx.Slice(2, width+2)).AsType(mlx.DTypeFloat32)
					relativeScale = values(2, heads, relWidth+4).Slice(mlx.Slice(), mlx.Slice(2, relWidth+2))
					tau = mlx.FromValues([]float32{1, 1.0625, 1.3125, 1.17, 1.75, 2, .75, .5}, rows, 1, 1, 1)
				case "large_and_zero":
					keys = mlx.Concatenate([]*mlx.Array{
						values(16, 4, 1, keyHeads*width),
						mlx.Zeros(mlx.DTypeBFloat16, 4, 1, keyHeads*width),
					}, 0)
					projected = values(40, rows, 1, qCols+relCols)
				}
				q, k, profile := clipPackCUDAQ1(projected, keys, queryScale, relativeScale, tau, qkClip, relClip)
				if q == nil || k == nil || profile == nil {
					t.Fatal("eligible Q1 arrays did not reach the CUDA kernel")
				}
				wantQ := clipL2(columns(projected, 0, qCols).Reshape(rows, 1, heads, width), queryScale, tau, qkClip).Transpose(0, 2, 1, 3)
				wantK := clipL2(keys.Reshape(rows, 1, keyHeads, width), nil, nil, qkClip).Transpose(0, 2, 1, 3)
				wantProfile := clipL2(columns(projected, qCols, qCols+relCols).Reshape(rows, 1, heads, relWidth), relativeScale, tau, relClip)
				for _, trial := range []struct {
					name      string
					got, want *mlx.Array
				}{{"Q", q, wantQ}, {"K", k, wantK}, {"relative", profile, wantProfile}} {
					got := trial.got.AsType(mlx.DTypeFloat32).Floats()
					want := trial.want.AsType(mlx.DTypeFloat32).Floats()
					if len(got) != len(want) {
						t.Fatalf("%s returned %d elements, wanted %d", trial.name, len(got), len(want))
					}
					mismatches, first := 0, -1
					for i := range got {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							if first < 0 {
								first = i
							}
							mismatches++
						}
					}
					if mismatches > 0 {
						t.Fatalf("%s has %d bit differences in %d values; index %d got %08x want %08x",
							trial.name, mismatches, len(got), first, math.Float32bits(got[first]), math.Float32bits(want[first]))
					}
				}
			})
		})
	}
}
