package inkling2

// Local probe (not for upstream): vocabulary top-k cost.
//   TOPKBENCH=1 go test ./mlxrunner/model/inkling2 -run TestTopKBench -v -count=1

import (
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestTopKBench(t *testing.T) {
	if os.Getenv("TOPKBENCH") == "" {
		t.Skip("TOPKBENCH not set")
	}
	withMLXThread(t, func(t *mlxtest.T) {
		for _, rows := range []int{7, 28} {
			x := mlx.Sin(mlx.MulScalar(mlx.Arange(0, float64(rows*201024), 1, mlx.DTypeFloat32), 0.377)).Reshape(1, rows, 201024).AsType(mlx.DTypeBFloat16)
			mlx.Eval(x)
			run := func(name string, f func() *mlx.Array) {
				var best time.Duration
				for rep := range 5 {
					scope := mlx.NewScope()
					const count = 20
					outs := make([]*mlx.Array, 0, count)
					start := time.Now()
					for range count {
						y := f()
						outs = append(outs, y)
						mlx.Eval(y)
					}
					d := time.Since(start) / count
					scope.Attach(outs...)
					scope.Close()
					if rep == 0 || d < best {
						best = d
					}
				}
				t.Logf("rows=%2d %-10s %7.1f us", rows, name, float64(best.Nanoseconds())/1e3)
			}
			run("topk16", func() *mlx.Array { return mlx.TopKIndices(x, 16) })
			run("max", func() *mlx.Array { return x.MaxAxis(-1, true) })
			run("4x7topk", func() *mlx.Array {
				var o []*mlx.Array
				for i := 0; i < rows; i += 7 {
					o = append(o, mlx.TopKIndices(x.Slice(mlx.Slice(), mlx.Slice(i, i+7), mlx.Slice()), 16))
				}
				return mlx.Concatenate(o, 1)
			})
		}
	})
}
