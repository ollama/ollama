package inkling2

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestNVFP4SwiGLUQuantizeWidths covers each per-thread value count: from M3
// on, blocks that span 8, 4 and 2 lanes for a few routes, and one lane for
// many routes or wide rows.
func TestNVFP4SwiGLUQuantizeWidths(t *testing.T) {
	const stride, maxProduct = 2, 1536
	// A cap of zero leaves the gate or up projection uncapped, as the graph's softcap does.
	softcap := func(x *mlx.Array, c float32) *mlx.Array {
		if c <= 0 {
			return x
		}
		return mlx.MulScalar(mlx.DivScalar(x, c).Tanh(), c)
	}
	for _, tc := range []struct {
		routes, width  int
		gateCap, upCap float32
	}{{6, 1152, 4, 25}, {6, 2304, 4, 25}, {6, 3072, 4, 25}, {6, 4864, 4, 25}, {136, 1152, 4, 25}, {6, 2304, 0, 0}} {
		gateCap, upCap := tc.gateCap, tc.upCap
		t.Run(fmt.Sprintf("routes%d/width%d/caps%g,%g", tc.routes, tc.width, gateCap, upCap), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				if !mlx.MetalIsAvailable() {
					t.Skip("requires Metal")
				}
				routes, width := tc.routes, tc.width
				inner := patternArray(mlx.DTypeFloat32, []int{routes, 2 * width}, 0, 1.0/19, 397, 15011)
				xmax := patternArray(mlx.DTypeFloat32, []int{routes / stride}, 4, 0.5, 3, 13)
				maxima := patternArray(mlx.DTypeFloat32, []int{16}, 9, 0.5, 5, 13)
				ids := make([]uint32, routes)
				for i := range ids {
					ids[i] = uint32(i*7) % 16
				}
				idArray := mlx.FromValues(ids, routes)
				scores := patternArray(mlx.DTypeFloat32, []int{routes}, 1.2, 0.1, 7, 23)
				denominator := mlx.FromValue(float32(2688))
				values, amax := nvfp4SwiGLUQuantize(inner, xmax, maxima, denominator, idArray, scores, stride,
					gateCap, upCap, maxProduct, mlx.DTypeFloat32)
				if values == nil {
					t.Fatal("kernel did not run")
				}

				scale := mlx.Div(mlx.Mul(mlx.Take(xmax, mlx.FloorDivideScalar(mlx.Arange(0, float64(routes), 1, mlx.DTypeInt32), stride), 0), mlx.Take(maxima, idArray, 0)),
					mlx.MulScalar(denominator, maxProduct)).Reshape(routes, 1)
				pairs := mlx.Mul(inner, scale).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Reshape(routes, width, 2)
				gate := pairs.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 1)).Reshape(routes, width)
				up := pairs.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(1, 2)).Reshape(routes, width)
				activated := mlx.Mul(mlx.Mul(softcap(gate, gateCap), gate.Sigmoid()), softcap(up, upCap))
				activated = mlx.Mul(activated, scores.Reshape(routes, 1)).AsType(mlx.DTypeBFloat16)
				wantValues, wantMax := mlx.QuantizeNVFP4Activation4Over6(activated, maxProduct)

				got, want := values.Floats(), wantValues.AsType(mlx.DTypeFloat32).Floats()
				same := 0
				for i := range got {
					if got[i] == want[i] {
						same++
					}
				}
				// Transcendental functions can move a value across a BF16
				// rounding boundary, which can change its block.
				if same < len(got)*999/1000 {
					t.Errorf("%d of %d quantized values match the graph", same, len(got))
				}
				wantMaxima := wantMax.AsType(mlx.DTypeFloat32).Floats()
				for i, m := range amax.Floats() {
					if w := wantMaxima[i]; math.Abs(float64(m-w)) > math.Abs(float64(w))/128 {
						t.Errorf("route %d maximum %g, want %g", i, m, w)
					}
				}
			})
		})
	}
}
