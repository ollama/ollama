package inkling2

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestTensorMatmulQ8RowsIndependent checks the 8-bit matrix-unit products:
// within rounding of the FP32 dequantized product, every row the same bits
// at every row count up to 16, the grouped product equal to each group's
// plain product, and the fused projection + convolution's BF16 product equal
// to the plain product for a batch of four requests.
func TestTensorMatmulQ8RowsIndependent(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !tensorMatmulAvailable() {
			t.Skip("matrix-unit short products unavailable")
		}
		rng := rand.New(rand.NewPCG(5, 7))
		for _, shape := range [][2]int{{520, 2304}, {3072, 2304}, {2304, 3072}} {
			n, k := shape[0], shape[1]
			q, scales, biases := mlx.Quantize(draftTestValues(rng, 0.05, n, k), 64, 8, "affine")
			dense := mlx.Dequantize(q, scales, biases, 64, 8, "affine", nil).AsType(mlx.DTypeFloat32)
			x := draftTestValues(rng, 0.5, 16, k)
			mlx.Eval(q, scales, biases, dense, x)

			full := tensorShortMatmulQ8(x, q, scales, biases)
			if full == nil {
				t.Fatalf("%dx%d: kernel declined", n, k)
			}
			want := x.AsType(mlx.DTypeFloat32).Matmul(dense.Transpose(1, 0))
			worst := mlx.Div(mlx.Sub(full.AsType(mlx.DTypeFloat32), want).Abs(), mlx.AddScalar(want.Abs(), 1)).Reshape(-1).MaxAxis(0, false)
			mlx.Eval(full, worst)
			if worst.Float() > 1e-2 {
				t.Fatalf("%dx%d: max relative error %g", n, k, worst.Float())
			}
			for rows := 1; rows <= 16; rows++ {
				got := tensorShortMatmulQ8(x.Slice(mlx.Slice(0, rows), mlx.Slice()), q, scales, biases)
				if err := requireExact("rows", got, full.Slice(mlx.Slice(0, rows), mlx.Slice())); err != nil {
					t.Fatalf("%dx%d, %d rows: %v", n, k, rows, err)
				}
			}
			// A row alone, taken from the middle of the block.
			for _, r := range []int{5, 15} {
				got := tensorShortMatmulQ8(x.Slice(mlx.Slice(r, r+1), mlx.Slice()), q, scales, biases)
				if err := requireExact("row alone", got, full.Slice(mlx.Slice(r, r+1), mlx.Slice())); err != nil {
					t.Fatalf("%dx%d, row %d: %v", n, k, r, err)
				}
			}
			t.Logf("%dx%d: max relative error vs FP32 dequantized product %.3g", n, k, worst.Float())
		}

		// Grouped: three groups of rows, each group's columns its plain product.
		const width, rows = 2304, 12
		q, scales, biases := mlx.Quantize(draftTestValues(rng, 0.05, 3000, width), 64, 8, "affine")
		x := draftTestValues(rng, 0.5, rows, 3, width)
		mlx.Eval(q, scales, biases, x)
		ends := [2]int{1000, 2104}
		got := groupedShortMatmulFor(x, rows, 3*width, width, ends, q, scales, biases, nil, 0, true)
		if got == nil {
			t.Fatal("grouped product did not run")
		}
		bounds := []int{0, ends[0], ends[1], 3000}
		for g := range 3 {
			rowsOf := mlx.Contiguous(x.Slice(mlx.Slice(), mlx.Slice(g, g+1), mlx.Slice()).Reshape(rows, width), false)
			at := mlx.Slice(bounds[g], bounds[g+1])
			want := tensorShortMatmulQ8(rowsOf, q.Slice(at, mlx.Slice()), scales.Slice(at, mlx.Slice()), biases.Slice(at, mlx.Slice()))
			if err := requireExact("group", got.Slice(mlx.Slice(), at), want); err != nil {
				t.Fatalf("group %d: %v", g, err)
			}
		}

		// Fused projection + convolution over four requests of four tokens.
		const columns = 1024
		qc, sc, bc := mlx.Quantize(draftTestValues(rng, 0.05, columns, width), 64, 8, "affine")
		xc := draftTestValues(rng, 0.5, 16, width)
		state := draftTestValues(rng, 0.5, 4, 2, columns)
		conv := draftTestValues(rng, 0.5, 3, columns)
		_, product, _ := projectConv(xc, qc, sc, bc, state, conv, nil, 1, mlx.DTypeBFloat16)
		plain := tensorShortMatmulQ8(xc, qc, sc, bc)
		if product == nil || plain == nil {
			t.Fatal("projection kernels declined")
		}
		if err := requireExact("fused product", product.Reshape(16, columns), plain); err != nil {
			t.Fatal(err)
		}
		// Fewer than four requests keep the SIMD kernel.
		_, simd, _ := projectConv(xc.Slice(mlx.Slice(4, 8), mlx.Slice()), qc, sc, bc,
			state.Slice(mlx.Slice(1, 2), mlx.Slice(), mlx.Slice()), conv, nil, 1, mlx.DTypeBFloat16)
		if err := requireExact("lone request", simd.Reshape(4, columns), shortMatmulQ8(xc.Slice(mlx.Slice(4, 8), mlx.Slice()), qc, sc, bc)); err != nil {
			t.Fatal(err)
		}
	})
}
