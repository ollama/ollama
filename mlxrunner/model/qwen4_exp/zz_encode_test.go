package qwen4_exp

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var zzManyKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "zz_many", Inputs: []string{"x", "a", "b", "c", "d", "e", "f", "g"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Source: `uint i = thread_position_in_grid.x; y[i] = x[i] + bfloat16_t(float(A) + float(a[0]) + float(b[0]) + float(c[0]) + float(d[0]) + float(e[0]) + float(f[0]) + float(g[0]));`},
})

var zzAddKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "zz_add1", Inputs: []string{"x"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Source: `uint i = thread_position_in_grid.x; y[i] = x[i] + bfloat16_t(1.0f);`},
})

// Host encode cost per node type (ZZ_ENC=1).
func TestZZEncode(t *testing.T) {
	if os.Getenv("ZZ_ENC") == "" {
		t.Skip()
	}
	worker := mlxtest.Worker(t)
	worker.Do(t.Context(), func() error {
		const N = 1000
		run := func(name string, step func(x *mlx.Array) *mlx.Array) {
			var best, bbuild time.Duration
			for it := 0; it < 5; it++ {
				mlx.Scoped(func() {
					x := mlx.Zeros(mlx.DTypeBFloat16, 1, 2048)
					mlx.Eval(x)
					t0 := time.Now()
					y := x
					for i := 0; i < N; i++ {
						y = step(y)
					}
					t1 := time.Now()
					mlx.AsyncEval(y)
					t2 := time.Now()
					mlx.Eval(y)
					if it == 0 || t2.Sub(t1) < best {
						best = t2.Sub(t1)
						bbuild = t1.Sub(t0)
					}
					_ = t0
				})
			}
			fmt.Printf("%-12s build %.2f us, encode %.2f us/node\n", name, bbuild.Seconds()*1e6/N, best.Seconds()*1e6/N)
		}
		w := mlx.Zeros(mlx.DTypeBFloat16, 2048, 2048)
		mlx.Eval(w)
		wt := w.Transpose(1, 0)
		mlx.Eval(wt)
		run("reshape", func(x *mlx.Array) *mlx.Array { return mlx.Reshape(x, 2048, 1).Reshape(1, 2048) })
		run("add", func(x *mlx.Array) *mlx.Array { return mlx.AddScalar(x, 1) })
		run("custom", func(x *mlx.Array) *mlx.Array {
			o, _ := zzAddKernel.ApplyMetal(mlx.KernelLaunch{Inputs: []*mlx.Array{x},
				Outputs: []mlx.KernelOutput{{Name: "y", Shape: []int32{1, 2048}, DType: mlx.DTypeBFloat16}},
				Grid: [3]int{2048, 1, 1}, ThreadGroup: [3]int{256, 1, 1}})
			return o[0]
		})
		ws := make([]*mlx.Array, 7)
		for i := range ws {
			ws[i] = mlx.Zeros(mlx.DTypeBFloat16, 1024, 1024+i)
		}
		mlx.Eval(ws...)
		run("custom8", func(x *mlx.Array) *mlx.Array {
			o, _ := zzManyKernel.ApplyMetal(mlx.KernelLaunch{Inputs: append([]*mlx.Array{x}, ws...),
				Ints:    []mlx.KernelIntArg{{Name: "A", Value: 3}, {Name: "B", Value: 4}, {Name: "C", Value: 5}, {Name: "D", Value: 6}},
				Outputs: []mlx.KernelOutput{{Name: "y", Shape: []int32{1, 2048}, DType: mlx.DTypeBFloat16}},
				Grid:    [3]int{2048, 1, 1}, ThreadGroup: [3]int{256, 1, 1}})
			return o[0]
		})
		run("matmul+T", func(x *mlx.Array) *mlx.Array { return x.Matmul(w.Transpose(1, 0)) })
		run("matmul", func(x *mlx.Array) *mlx.Array { return x.Matmul(wt) })
		return nil
	})
}
