package inkling2

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRMSNormRoundBF16(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		x := patternArray(mlx.DTypeBFloat16, []int{3, 2304}, 0.2, 0.03, 13, 211)
		w := patternArray(mlx.DTypeFloat32, []int{2304}, 1, 0.01, 5, 37)
		got := rmsNormRoundBF16(x, w, 1e-6).AsType(mlx.DTypeFloat32).Floats()
		want := mlx.RMSNormFn(x.AsType(mlx.DTypeFloat32), w, 1e-6).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Floats()
		pair := rmsNormPairRoundBF16(x, x.AsType(mlx.DTypeFloat32), 1e-6).AsType(mlx.DTypeFloat32).Floats()
		plain := mlx.RMSNormFn(x.AsType(mlx.DTypeFloat32), nil, 1e-6).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Floats()
		for i := range want {
			// The FP32 sum of squares can round the normalizer differently.
			if math.Abs(float64(got[i]-want[i])) > math.Abs(float64(want[i]))/128 {
				t.Fatalf("weighted element %d = %g, want %g", i, got[i], want[i])
			}
		}
		for row := range 3 {
			for i := range 2304 {
				want := plain[row*2304+i]
				for source := range 2 {
					if v := pair[(row*2+source)*2304+i]; math.Abs(float64(v-want)) > math.Abs(float64(want))/128 {
						t.Fatalf("row %d source %d element %d = %g, want %g", row, source, i, v, want)
					}
				}
			}
		}
	})
}
