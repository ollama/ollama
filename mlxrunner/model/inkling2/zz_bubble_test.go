package inkling2

// Local probe (not for upstream): ZZ_BUBBLE=1 measures the GPU time of a
// chain of dependent tiny dispatches, from command buffer timestamps.

import (
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestZZBubble(t *testing.T) {
	if os.Getenv("ZZ_BUBBLE") == "" {
		t.Skip()
	}
	mlx.CBTraceInstall()
	withMLXThread(t, func(t *mlxtest.T) {
		for _, n := range []int{250, 1000} {
			for _, size := range []int{4096, 1 << 20} {
				for _, independent := range []bool{false, true} {
					mlx.Scoped(func() {
						x := mlx.Zeros(mlx.DTypeFloat32, size)
						mlx.Eval(x)
						for rep := range 3 {
							if rep == 2 && n == 250 && size == 4096 && !independent {
								mlx.DispatchHistStart()
							}
							from := mlx.CBTraceCount()
							var outs []*mlx.Array
							y := x
							for i := range n {
								if independent {
									outs = append(outs, mlx.AddScalar(x, float32(i)))
								} else {
									y = mlx.AddScalar(y, 1)
								}
							}
							if !independent {
								outs = []*mlx.Array{y}
							}
							mlx.Eval(outs...)
							time.Sleep(20 * time.Millisecond)
							to := mlx.CBTraceCount()
							busy := 0.0
							for i := from; i < to; i++ {
								s, e := mlx.CBTraceGet(i)
								busy += e - s
							}
							if rep == 2 && n == 250 && size == 4096 && !independent {
								t.Log(mlx.DispatchHistStop())
							}
							if rep == 2 {
								t.Logf("n=%d size=%d independent=%v: %d buffers, GPU busy %.2f ms, %.2f us/dispatch", n, size, independent, to-from, busy*1e3, busy*1e6/float64(n))
							}
						}
					})
				}
			}
		}
	})
}
