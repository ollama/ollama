package inkling2

// Local probe (not for upstream): draft-shaped 8-bit products.
//   DRAFTMM=1 go test ./mlxrunner/model/inkling2 -run TestDraftMM -v -count=1

import (
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestDraftMM(t *testing.T) {
	if os.Getenv("DRAFTMM") == "" {
		t.Skip("DRAFTMM not set")
	}
	withMLXThread(t, func(t *mlxtest.T) {
		shapes := [][2]int{{576, 2304}, {4096, 2304}, {2048, 2304}, {2304, 4096}, {13824, 2304}, {2304, 6912}}
		for _, sh := range shapes {
			n, k := sh[0], sh[1]
			weight := mlx.Arange(0, float64(n*k/4), 1, mlx.DTypeUint32).Reshape(n, k/4)
			scales := mlx.Zeros(mlx.DTypeBFloat16, n, k/64).Add(mlx.FromValue(float32(0.001)).AsType(mlx.DTypeBFloat16))
			biases := mlx.Zeros(mlx.DTypeBFloat16, n, k/64)
			mlx.Eval(weight, scales, biases)
			bytes := float64(n*k + 2*2*n*k/64)
			for _, rows := range []int{8, 16, 32} {
				x := mlx.Zeros(mlx.DTypeBFloat16, 1, rows, k)
				x2 := mlx.Zeros(mlx.DTypeBFloat16, rows, k)
				mlx.Eval(x, x2)
				run := func(name string, f func() *mlx.Array) {
					var best time.Duration
					for rep := range 5 {
						scope := mlx.NewScope()
						const count = 40
						outs := make([]*mlx.Array, 0, count)
						start := time.Now()
						for range count {
							y := f()
							if y == nil {
								scope.Close()
								return
							}
							outs = append(outs, y)
						}
						mlx.Eval(outs...)
						d := time.Since(start) / count
						scope.Attach(outs...)
						scope.Close()
						if rep == 0 || d < best {
							best = d
						}
					}
					us := float64(best.Nanoseconds()) / 1e3
					t.Logf("N=%5d K=%5d rows=%2d %-8s %7.1f us  %6.0f GB/s", n, k, rows, name, us, bytes/us/1e3)
				}
				run("mlx", func() *mlx.Array {
					return mlx.QuantizedMatmul(x, weight, scales, biases, true, 64, 8, "affine", nil)
				})
				if rows <= shortMatmulRows {
					run("short", func() *mlx.Array { return shortMatmulQ8(x2, weight, scales, biases) })
				}
				if rows == 16 {
					run("mma16", func() *mlx.Array { return q8mmaRaw(x2, 16, weight, scales, biases) })
				}
			}
		}
	})
}
