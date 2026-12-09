package inkling2

// Local probe (not for upstream): ZZ_Q8CMP=1 compares the tensor and SIMD
// 8-bit products' error against the FP32 dequantized product.

import (
	"math/rand/v2"
	"os"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestZZQ8Compare(t *testing.T) {
	if os.Getenv("ZZ_Q8CMP") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		rng := rand.New(rand.NewPCG(5, 7))
		for _, shape := range [][2]int{{520, 2304}, {3072, 2304}, {2304, 3072}} {
			n, k := shape[0], shape[1]
			q, scales, biases := mlx.Quantize(draftTestValues(rng, 0.05, n, k), 64, 8, "affine")
			dense := mlx.Dequantize(q, scales, biases, 64, 8, "affine", nil).AsType(mlx.DTypeFloat32)
			x := draftTestValues(rng, 0.5, 16, k)
			want := x.AsType(mlx.DTypeFloat32).Matmul(dense.Transpose(1, 0))
			tq := tensorShortMatmulQ8(x, q, scales, biases)
			probeNoTensorQ8 = true
			sq := shortMatmulQ8(x, q, scales, biases)
			probeNoTensorQ8 = false
			for _, c := range []struct {
				name string
				got  *mlx.Array
			}{{"tensor", tq}, {"simd", sq}} {
				d := mlx.Sub(c.got.AsType(mlx.DTypeFloat32), want)
				rms := mlx.Div(mlx.Sum(mlx.Mul(d, d).Reshape(-1), 0, false), mlx.Sum(mlx.Mul(want, want).Reshape(-1), 0, false))
				mx := mlx.Div(d.Abs(), mlx.AddScalar(want.Abs(), 1)).Reshape(-1).MaxAxis(0, false)
				mlx.Eval(rms, mx)
				t.Logf("%dx%d %s: rel L2 %.3g max %.3g", n, k, c.name, rms.Float(), mx.Float())
			}
		}
	})
}
