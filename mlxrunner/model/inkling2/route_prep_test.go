package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestRoutePrep checks the fused routing launch bit for bit against the
// three launches it replaces.
func TestRoutePrep(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		rng := rand.New(rand.NewPCG(1, 2))
		normal := func(n int, scale float64) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64() * scale)
			}
			return v
		}
		type routeCase struct {
			name                       string
			rows, experts, topK, width int
			chunk                      int
			logits, bias, x            []float32
		}
		var cases []routeCase
		for rows := 1; rows <= routePrepMaxRows; rows++ {
			for _, chunk := range []int{8, 16} {
				cases = append(cases, routeCase{
					name: fmt.Sprintf("rows%d/chunk%d", rows, chunk), rows: rows, experts: 128, topK: 8, width: 2304, chunk: chunk,
					logits: normal(rows*128, 2), bias: normal(128, 0.01), x: normal(rows*2304, 1),
				})
			}
		}
		// Seven logit levels tie many scores; rows repeat so experts recur
		// across rows and runs exceed the chunk.
		tied := make([]float32, 16*128)
		for i := range tied {
			tied[i] = float32((i*3)%7-3) * 0.5
		}
		cases = append(cases, routeCase{name: "ties", rows: 16, experts: 128, topK: 8, width: 2304, chunk: 4, logits: tied, x: normal(16*2304, 3)})
		same := make([]float32, 12*64)
		for r := range 12 {
			for e := range 64 {
				same[r*64+e] = float32(e%9) * 0.25
			}
		}
		cases = append(cases, routeCase{name: "shared", rows: 12, experts: 64, topK: 4, width: 256, chunk: 3, logits: same, bias: normal(64, 0.1), x: normal(12*256, 0.01)})
		nan := normal(3*128, 1)
		for i := range 128 {
			nan[i] = float32(math.NaN())
		}
		nan[128+7] = float32(math.NaN())
		cases = append(cases, routeCase{name: "nan", rows: 3, experts: 128, topK: 8, width: 2304, chunk: 8, logits: nan, x: normal(3*2304, 1)})
		zeros := make([]float32, 2*2304)
		copy(zeros[2304:], normal(2304, 100))
		cases = append(cases, routeCase{name: "zero-row", rows: 2, experts: 128, topK: 8, width: 2304, chunk: 8, logits: normal(2*128, 1), x: zeros})

		for _, c := range cases {
			mlx.Scoped(func() {
				logits := mlx.FromValues(c.logits, c.rows, c.experts)
				var bias *mlx.Array
				if c.bias != nil {
					bias = mlx.FromValues(c.bias, c.experts)
				}
				x := mlx.FromValues(c.x, c.rows, c.width).AsType(mlx.DTypeBFloat16)
				const scale = 2.5
				indices, weights, values, xmax, table := routePrep(logits, bias, x, c.topK, scale, c.chunk, nvfp4ActivationDenominator)
				if indices == nil {
					t.Fatalf("%s: fused launch did not run", c.name)
				}
				wantIndices, wantWeights := routeSigmoidTopK(logits, bias, c.topK, scale)
				wantValues, wantMax := mlx.QuantizeNVFP4Activation4Over6(x.ExpandDims(1).ExpandDims(1), nvfp4ActivationDenominator)
				wantTable := shortGatherRouteTableFor(wantIndices, c.chunk)
				for _, pair := range []struct {
					label     string
					got, want *mlx.Array
				}{
					{"indices", indices, wantIndices},
					{"weights", weights, wantWeights},
					{"values", values, wantValues},
					{"maxima", xmax, wantMax},
					{"table", table, wantTable},
				} {
					if err := requireSameBits(pair.got, pair.want); err != nil {
						t.Fatalf("%s %s: %v", c.name, pair.label, err)
					}
				}
			})
		}
	})
}

// requireSameBits is requireExact that also compares dtypes and shapes.
func requireSameBits(got, want *mlx.Array) error {
	if got.DType() != want.DType() {
		return fmt.Errorf("dtype %v, want %v", got.DType(), want.DType())
	}
	if fmt.Sprint(got.Dims()) != fmt.Sprint(want.Dims()) {
		return fmt.Errorf("shape %v, want %v", got.Dims(), want.Dims())
	}
	return requireExact("", got, want)
}
