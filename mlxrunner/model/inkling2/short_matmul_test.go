package inkling2

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestShortMatmul(t *testing.T) {
	for _, pair := range []struct {
		name          string
		input, weight mlx.DType
	}{
		{"bf16_bf16", mlx.DTypeBFloat16, mlx.DTypeBFloat16},
		{"bf16_f32", mlx.DTypeBFloat16, mlx.DTypeFloat32},
		{"f32_bf16", mlx.DTypeFloat32, mlx.DTypeBFloat16},
		{"f32_f32", mlx.DTypeFloat32, mlx.DTypeFloat32},
	} {
		t.Run(pair.name, func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				if !mlx.MetalIsAvailable() && !mlx.CUDAIsAvailable() {
					t.Skip("requires Metal or CUDA")
				}
				const rows, width, columns = 8, 520, 100
				w := patternArray(pair.weight, []int{columns, width}, 0, 0.01, 7, 97)
				x := patternArray(pair.input, []int{rows, width}, 0.1, 0.02, 11, 89)
				all := shortMatmul(x, w)
				if all == nil {
					t.Fatal("kernel did not run")
				}
				got := all.AsType(mlx.DTypeFloat32).Floats()
				for m := range rows {
					// A one-row product is a matrix-vector product with an FP32 reduction.
					row := x.Slice(mlx.Slice(m, m+1), mlx.Slice())
					alone := shortMatmul(row, w).AsType(mlx.DTypeFloat32).Floats()
					want := row.AsType(mlx.DTypeFloat32).Matmul(w.AsType(mlx.DTypeFloat32).Transpose(1, 0)).Floats()
					for n := range columns {
						if alone[n] != got[m*columns+n] {
							t.Fatalf("row %d column %d depends on the other rows: %g vs %g", m, n, alone[n], got[m*columns+n])
						}
						if math.Abs(float64(alone[n]-want[n])) > 1e-2*math.Abs(float64(want[n]))+1e-4 {
							t.Fatalf("row %d column %d = %g, want %g", m, n, alone[n], want[n])
						}
					}
				}
			})
		})
	}
}

// BenchmarkShortMatmulBanded measures the banded CUDA kernel on the short
// products issued during a decode visit, including narrow message gates.
func BenchmarkShortMatmulBanded(b *testing.B) {
	for _, tc := range []struct{ rows, width, columns int }{
		{1, 4608, 64},
		{7, 4608, 64},
		{8, 4608, 64},
		{7, 64, 4608},
		{7, 2304, 2304},
		{7, 3072, 2304},
	} {
		b.Run(fmt.Sprintf("rows%d-width%d-columns%d", tc.rows, tc.width, tc.columns), func(b *testing.B) {
			benchmarkInklingKernel(b, "requires CUDA", mlx.CUDAIsAvailable, func() func() *mlx.Array {
				x := patternArray(mlx.DTypeBFloat16, []int{tc.rows, tc.width}, 0.1, 0.02, 11, 89)
				w := patternArray(mlx.DTypeBFloat16, []int{tc.columns, tc.width}, 0, 0.01, 7, 97)
				return func() *mlx.Array {
					return shortMatmulBandedApply(x, w, tc.rows, tc.width, tc.columns, mlx.DTypeBFloat16, 0)
				}
			})
		})
	}
}
