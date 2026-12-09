package inkling2

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// Probe (not for upstream): one 16-row short product against two 8-row ones.
func TestZZRows16Bench(t *testing.T) {
	if os.Getenv("ZZ_BENCH") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		for _, shape := range [][2]int{{8600, 2304}, {2304, 3072}, {4096, 2304}} {
			n, k := shape[0], shape[1]
			mlx.Scoped(func() {
				w := patternArray(mlx.DTypeBFloat16, []int{n, k}, 0, 0.02, 7, 97)
				q8 := newQ8Linear(w)
				x := patternArray(mlx.DTypeBFloat16, []int{16, k}, 0.1, 0.03, 11, 89)
				mlx.Eval(w, q8.Weight, q8.Scales, q8.Biases, x)
				run := func(label string, f func() []*mlx.Array) {
					for range 5 {
						mlx.Eval(f()...)
					}
					const iters = 200
					st := time.Now()
					var outs []*mlx.Array
					for range iters {
						outs = append(outs, f()...)
						if len(outs) >= 40 {
							mlx.Eval(outs...)
							outs = nil
						}
					}
					mlx.Eval(outs...)
					fmt.Printf("%dx%d %s: %.1f us\n", n, k, label, float64(time.Since(st).Microseconds())/iters)
				}
				lo, hi := x.Slice(mlx.Slice(0, 8), mlx.Slice()), x.Slice(mlx.Slice(8, 16), mlx.Slice())
				run("q8 2x8", func() []*mlx.Array {
					return []*mlx.Array{shortMatmulQ8(lo, q8.Weight, q8.Scales, q8.Biases), shortMatmulQ8(hi, q8.Weight, q8.Scales, q8.Biases)}
				})
				run("q8 1x16", func() []*mlx.Array {
					return []*mlx.Array{shortMatmulQ8(x, q8.Weight, q8.Scales, q8.Biases)}
				})
				run("q8 1x8", func() []*mlx.Array {
					return []*mlx.Array{shortMatmulQ8(lo, q8.Weight, q8.Scales, q8.Biases)}
				})
				run("bf16 2x8", func() []*mlx.Array { return []*mlx.Array{shortMatmul(lo, w), shortMatmul(hi, w)} })
				run("bf16 1x16", func() []*mlx.Array { return []*mlx.Array{shortMatmul(x, w)} })
			})
		}
	})
}
