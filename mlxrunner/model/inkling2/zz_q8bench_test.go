package inkling2

// Local probe (not for upstream): dependent-chain timing of the 8-bit short
// products at the attention projection's shape.
//   Q8BENCH=1 go test ./mlxrunner/model/inkling2 -run TestQ8Bench -v -count=1

import (
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestQ8Bench(t *testing.T) {
	if os.Getenv("Q8BENCH") == "" {
		t.Skip("Q8BENCH not set")
	}
	withMLXThread(t, func(t *mlxtest.T) {
		const n, k = 8576, 2304
		weight := mlx.Arange(0, float64(n*k/4), 1, mlx.DTypeUint32).Reshape(n, k/4)
		scales := mlx.Zeros(mlx.DTypeBFloat16, n, k/64).Add(mlx.FromValue(float32(0.01)).AsType(mlx.DTypeBFloat16))
		biases := mlx.Zeros(mlx.DTypeBFloat16, n, k/64)
		mlx.Eval(weight, scales, biases)
		time1 := func(rows int, launch func(x *mlx.Array) *mlx.Array) time.Duration {
			var best time.Duration
			for rep := range 5 {
				func() {
					scope := mlx.NewScope()
					defer scope.Close()
					x := mlx.Zeros(mlx.DTypeBFloat16, rows, k)
					scope.Attach(x)
					mlx.Eval(x)
					const chain = 48
					start := time.Now()
					for range chain {
						y := launch(x)
						x = y.Slice(mlx.Slice(), mlx.Slice(0, k))
						scope.Attach(y, x)
					}
					mlx.Eval(x)
					if d := time.Since(start) / chain; rep == 0 || d < best {
						best = d
					}
				}()
			}
			return best
		}
		for _, rows := range []int{1, 4, 8} {
			for _, cols := range []int{1, 2, 4} {
				for _, sgs := range []int{2, 4, 8} {
					d := time1(rows, func(x *mlx.Array) *mlx.Array {
						span := sgs * cols
						out, ok := shortMatmulQ8Kernel.ApplyMetal(mlx.KernelLaunch{
							Inputs:      []*mlx.Array{x, weight, scales, biases},
							DTypes:      []mlx.KernelDTypeArg{{Name: "OutT", DType: mlx.DTypeBFloat16}},
							Ints:        []mlx.KernelIntArg{{Name: "Rows", Value: shortRowsCompiled(rows)}, {Name: "Total", Value: rows}, {Name: "Width", Value: k}, {Name: "Columns", Value: cols}},
							Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(rows), n}, DType: mlx.DTypeBFloat16}},
							Grid:        [3]int{(n + span - 1) / span * 32 * sgs, 1, 1},
							ThreadGroup: [3]int{32 * sgs, 1, 1},
						})
						if !ok {
							t.Fatal("launch failed")
						}
						return out[0]
					})
					t.Logf("short_matmul_q8 rows=%d cols=%d simdgroups=%d: %6.1f us", rows, cols, sgs, float64(d.Nanoseconds())/1e3)
				}
			}
		}
	})
}
