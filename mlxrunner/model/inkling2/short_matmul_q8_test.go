package inkling2

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestShortMatmulQ8 checks the 8-bit short and grouped matmuls against the
// FP32 dequantized product, the width stability of a row computed alone, and
// the fused projection + convolution's BF16 product against the plain
// short matmul.
func TestShortMatmulQ8(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		rng := rand.New(rand.NewPCG(11, 13))
		const n, k = 520, 2304
		w := draftTestValues(rng, 0.05, n, k)
		q, scales, biases := mlx.Quantize(w, 64, 8, "affine")
		dense := mlx.Dequantize(q, scales, biases, 64, 8, "affine", nil).AsType(mlx.DTypeFloat32)
		x := draftTestValues(rng, 0.5, 8, k)
		mlx.Eval(q, scales, biases, dense, x)

		got := shortMatmulQ8(x, q, scales, biases)
		if got == nil {
			t.Fatal("kernel declined")
		}
		want := x.AsType(mlx.DTypeFloat32).Matmul(dense.Transpose(1, 0))
		worst := mlx.Div(mlx.Sub(got.AsType(mlx.DTypeFloat32), want).Abs(), mlx.AddScalar(want.Abs(), 1)).Reshape(-1).MaxAxis(0, false)
		one := shortMatmulQ8(x.Slice(mlx.Slice(0, 1), mlx.Slice()), q, scales, biases)
		same := mlx.Sum(one.Equal(got.Slice(mlx.Slice(0, 1), mlx.Slice())).AsType(mlx.DTypeInt32), -1, false)
		mlx.Eval(worst, same)
		if worst.Float() > 1e-2 {
			t.Fatalf("max relative error %g", worst.Float())
		}
		if same.Int() != n {
			t.Fatalf("row 0 alone differs from row 0 of 8 in %d of %d columns", n-int(same.Int()), n)
		}

		// The grouped kernel with one group equals the plain one.
		grouped := groupedShortMatmul(x, 8, k, 0, [2]int{n, n}, q, scales, biases, nil, 0)
		if grouped == nil {
			t.Fatal("grouped kernel declined")
		}
		match := mlx.Sum(mlx.Sum(grouped.Equal(got).AsType(mlx.DTypeInt32), -1, false), -1, false)
		mlx.Eval(match)
		if match.Int() != 8*n {
			t.Fatalf("grouped differs in %d of %d results", 8*n-int(match.Int()), 8*n)
		}
		// The fused projection + convolution writes the same BF16 product.
		const columns = 1024
		qc, sc, bc := mlx.Quantize(draftTestValues(rng, 0.05, columns, k), 64, 8, "affine")
		state := mlx.Zeros(mlx.DTypeBFloat16, 1, 2, columns)
		conv := mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 3, columns), 0.5)
		_, product, _ := projectConv(x, qc, sc, bc, state, conv, nil, 1, mlx.DTypeBFloat16)
		plain := shortMatmulQ8(x, qc, sc, bc)
		if product == nil || plain == nil {
			t.Fatal("projection kernels declined")
		}
		fused := mlx.Sum(mlx.Sum(product.Reshape(8, columns).Equal(plain).AsType(mlx.DTypeInt32), -1, false), -1, false)
		mlx.Eval(fused)
		if fused.Int() != 8*columns {
			t.Fatalf("fused product differs in %d of %d results", 8*columns-int(fused.Int()), 8*columns)
		}
		t.Logf("max relative error vs FP32 dequantized product %.3g", worst.Float())
	})
}
