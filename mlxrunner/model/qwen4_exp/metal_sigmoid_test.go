package qwen4_exp

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var mlxSigmoidTestKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_test_sigmoid",
	Inputs:  []string{"x"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: mlxSigmoidMetal, Source: `
uint i = thread_position_in_grid.x;
y[i] = mlx_sigmoid<T>(float(x[i]));
`},
})

// mlx_sigmoid matches MLX's BF16 Sigmoid op on every bf16 value, so a kernel
// that gates with it rounds as the graph path does.
func TestMLXSigmoidMatchesSigmoidOp(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		values := make([]float32, 1<<16)
		for i := range values {
			values[i] = math.Float32frombits(uint32(i) << 16)
		}
		x := mlx.FromValues(values, len(values)).AsType(mlx.DTypeBFloat16)
		out, ok := mlxSigmoidTestKernel.ApplyMetal(mlx.KernelLaunch{
			Inputs:      []*mlx.Array{x},
			DTypes:      []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
			Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(len(values))}, DType: mlx.DTypeBFloat16}},
			Grid:        [3]int{len(values), 1, 1},
			ThreadGroup: [3]int{256, 1, 1},
		})
		if !ok {
			t.Fatal("sigmoid kernel declined")
		}
		got, want := out[0].AsType(mlx.DTypeFloat32), mlx.Sigmoid(x).AsType(mlx.DTypeFloat32)
		mlx.Eval(got, want)
		gv, wv := got.Floats(), want.Floats()
		for i := range wv {
			if gv[i] != wv[i] && !(math.IsNaN(float64(gv[i])) && math.IsNaN(float64(wv[i]))) {
				t.Fatalf("sigmoid(%v) = %v, want %v", values[i], gv[i], wv[i])
			}
		}
	})
}
