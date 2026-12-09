package inkling2

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDAShortConvolutionTapDTypes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("requires CUDA")
		}
		mlx.Scoped(func() {
			state := mlx.FromValues([]float32{2}, 1, 1, 1).AsType(mlx.DTypeBFloat16)
			x := mlx.FromValues([]float32{3}, 1, 1, 1).AsType(mlx.DTypeBFloat16)
			w := mlx.FromValues([]float32{.5, 2}, 2, 1)
			taps := mlx.FromValues([]float32{1, .5}, 1, 1, 2)
			for _, typ := range []mlx.DType{mlx.DTypeBFloat16, mlx.DTypeFloat32} {
				for _, tc := range []struct {
					weight, dynamic *mlx.Array
					want            float32
				}{
					{w.AsType(typ), nil, 10},
					{w.AsType(mlx.DTypeBFloat16), taps.AsType(typ), 12.5},
				} {
					y, next := shortConvolution(state, x, tc.weight, tc.dynamic, 1, 1)
					if y == nil || next == nil {
						t.Fatalf("valid %v taps did not reach the convolution", typ)
					}
					if got := y.AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, []float32{tc.want}) {
						t.Fatalf("%v taps output = %v, want %v", typ, got, tc.want)
					}
					if got := next.AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, []float32{3}) {
						t.Fatalf("%v taps next state = %v, want [3]", typ, got)
					}
				}
			}
		})
	})
}

func TestCUDAExpertSumInputDTypes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("requires CUDA")
		}
		mlx.Scoped(func() {
			input := mlx.FromValues([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 4, 2)
			for _, typ := range []mlx.DType{mlx.DTypeBFloat16, mlx.DTypeFloat32} {
				out := expertSum(input.AsType(typ), nil, nil, nil, nil, nil, 2, 1)
				if out == nil {
					t.Fatalf("valid %v expert rows did not reach the reduction", typ)
				}
				if got := out.AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, []float32{4, 6, 12, 14}) {
					t.Fatalf("%v expert sum = %v, want [4 6 12 14]", typ, got)
				}
			}
		})
	})
}
