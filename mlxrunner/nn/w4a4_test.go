package nn

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func newW4A4TestLinear(withInputScale bool) *QuantizedLinear {
	const rows, cols = 128, 64
	values := make([]float32, rows*cols)
	for i := range values {
		values[i] = float32(i%29-14) * 0.017
	}
	weight := mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
	globalScale := mlx.FromValues([]float32{0.5 * mlx.Nvfp4MaxProduct}, 1)
	packed, scales, biases := mlx.QuantizeWithGlobalScale(weight, 16, 4, "nvfp4", globalScale)
	ql := &QuantizedLinear{
		Weight: packed, Scales: scales, QBiases: biases,
		GlobalScale: globalScale, GroupSize: 16, Bits: 4, Mode: "nvfp4",
	}
	if withInputScale {
		ql.InputScale = mlx.FromValues([]float32{6 * mlx.Nvfp4MaxProduct}, 1)
	}
	return ql
}

func newW4A4PerRowTestLinear() *QuantizedLinear {
	const rows, cols = 128, 64
	var weights, scales []*mlx.Array
	globalValues := make([]float32, rows)
	for half, value := range []float32{0.25, 0.75} {
		values := make([]float32, rows/2*cols)
		for i := range values {
			values[i] = float32((half*rows/2*cols+i)%29-14) * 0.017
		}
		weight := mlx.FromValues(values, rows/2, cols).AsType(mlx.DTypeBFloat16)
		globalScale := mlx.FromValues([]float32{value * mlx.Nvfp4MaxProduct}, 1)
		packed, scale, biases := mlx.QuantizeWithGlobalScale(weight, 16, 4, "nvfp4", globalScale)
		if biases != nil {
			panic("unexpected nvfp4 quantization biases")
		}
		weights = append(weights, packed)
		scales = append(scales, scale)
		for i := half * rows / 2; i < (half+1)*rows/2; i++ {
			globalValues[i] = value * mlx.Nvfp4MaxProduct
		}
	}
	return &QuantizedLinear{
		Weight: mlx.Concatenate(weights, 0), Scales: mlx.Concatenate(scales, 0),
		GlobalScale: mlx.FromValues(globalValues, rows),
		InputScale:  mlx.FromValues([]float32{6 * mlx.Nvfp4MaxProduct}, 1),
		GroupSize:   16, Bits: 4, Mode: "nvfp4",
	}
}

func requireW4A4TestBackend(t *mlxtest.T) {
	t.Helper()
	if mlx.MetalIsAvailable() {
		return
	}
	if !mlx.QQMMAccelerated() {
		t.Skip("W4A4 numerics require Metal or CUDA cc >= 10")
	}
}

func newW4A4TestInput(shape ...int) *mlx.Array {
	size := 1
	for _, dim := range shape {
		size *= dim
	}
	values := make([]float32, size)
	cols := shape[len(shape)-1]
	for i := range values {
		values[i] = float32(i%19-9) * 0.03125
		if i%cols == 3 {
			values[i] *= 20
		}
	}
	return mlx.FromValues(values, shape...).AsType(mlx.DTypeBFloat16)
}

func w4a4Reference(ql *QuantizedLinear, x *mlx.Array) *mlx.Array {
	xq, xs, xb := mlx.QuantizeWithGlobalScale(x, ql.GroupSize, ql.Bits, ql.Mode, ql.InputScale)
	xDense := mlx.Dequantize(xq, xs, xb, ql.GroupSize, ql.Bits, ql.Mode, ql.InputScale)
	wDense := mlx.Dequantize(ql.Weight, ql.Scales, ql.QBiases, ql.GroupSize, ql.Bits, ql.Mode, ql.GlobalScale)
	return mlx.Matmul(xDense, mlx.Transpose(wDense, 1, 0))
}

func assertW4A4Close(t *mlxtest.T, label string, got, want *mlx.Array) {
	t.Helper()
	got32, want32 := got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(got32, want32)
	gotValues, wantValues := got32.Floats(), want32.Floats()
	if len(gotValues) != len(wantValues) || len(gotValues) == 0 {
		t.Fatalf("%s: output lengths %d/%d are invalid", label, len(gotValues), len(wantValues))
	}
	for i := range gotValues {
		g, w := float64(gotValues[i]), float64(wantValues[i])
		if math.IsNaN(g) || math.IsInf(g, 0) || math.IsNaN(w) || math.IsInf(w, 0) {
			t.Fatalf("%s[%d]: got/want must be finite, got %v/%v", label, i, g, w)
		}
		delta := math.Abs(g - w)
		if math.IsNaN(delta) || math.IsInf(delta, 0) {
			t.Fatalf("%s[%d]: non-finite delta %v", label, i, delta)
		}
		tolerance := 0.02 + 0.01*math.Abs(w)
		if delta > tolerance {
			t.Fatalf("%s[%d] = %v, want %v (delta %v > %v)", label, i, g, w, delta, tolerance)
		}
	}
}

// assertW4A4Dispatch tells the paths apart by output: the legacy path equals
// QuantizedMatmul exactly, while qqmm quantizes the activations too.
func assertW4A4Dispatch(t *mlxtest.T, ql *QuantizedLinear, x *mlx.Array, wantQQMM bool) {
	t.Helper()
	got := ql.Forward(x).AsType(mlx.DTypeFloat32)
	legacy := mlx.QuantizedMatmul(x, ql.Weight, ql.Scales, ql.QBiases, true, ql.GroupSize, ql.Bits, ql.Mode, ql.GlobalScale).AsType(mlx.DTypeFloat32)
	mlx.Eval(got, legacy)
	if qqmm := !slices.Equal(got.Floats(), legacy.Floats()); qqmm != wantQQMM {
		t.Fatalf("qqmm dispatched = %v, want %v", qqmm, wantQQMM)
	}
}

func TestW4A4Linears(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		marked := newW4A4TestLinear(true)
		layers := struct {
			Projection LinearLayer
			Shared     *QuantizedLinear
			Unmarked   []*QuantizedLinear
		}{Projection: marked, Shared: marked, Unmarked: []*QuantizedLinear{newW4A4TestLinear(false)}}
		if got := W4A4Linears(&layers); got != 1 {
			t.Fatalf("W4A4Linears = %d, want 1", got)
		}
		if got := W4A4Linears(nil); got != 0 {
			t.Fatalf("W4A4Linears(nil) = %d, want 0", got)
		}
	})
}

func TestW4A4AutoDispatchesStoredScale(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		requireW4A4TestBackend(t)
		ql := newW4A4TestLinear(true)
		x := newW4A4TestInput(w4a4MinM, 64)
		assertW4A4Close(t, "auto", ql.Forward(x), w4a4Reference(ql, x))
		assertW4A4Dispatch(t, ql, x, true)
	})
}

func TestW4A4UnmarkedLayerUsesLegacyPath(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		assertW4A4Dispatch(t, newW4A4TestLinear(false), newW4A4TestInput(w4a4MinM, 64), false)
	})
}

func TestW4A4RowBoundary(t *testing.T) {
	for _, tc := range []struct {
		name string
		rows int
		qqmm bool
	}{
		{name: "below", rows: w4a4MinM - 1},
		{name: "minimum", rows: w4a4MinM, qqmm: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				requireW4A4TestBackend(t)
				assertW4A4Dispatch(t, newW4A4TestLinear(true), newW4A4TestInput(tc.rows, 64), tc.qqmm)
			})
		})
	}
}

func TestW4A4UniformPerRowGlobal(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		requireW4A4TestBackend(t)
		base := newW4A4TestLinear(true)
		perRow := *base
		values := make([]float32, base.Weight.Dim(0))
		for i := range values {
			values[i] = 0.5 * mlx.Nvfp4MaxProduct
		}
		perRow.GlobalScale = mlx.FromValues(values, len(values))
		x := newW4A4TestInput(w4a4MinM, 64)
		assertW4A4Close(t, "uniform per-row", perRow.Forward(x), base.Forward(x))
	})
}

func TestW4A4PerRowGlobalMatchesReferenceAndDeferred(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		requireW4A4TestBackend(t)
		ql := newW4A4PerRowTestLinear()
		x := newW4A4TestInput(2, w4a4MinM, 64)
		plain := ql.Forward(x)
		assertW4A4Close(t, "per-row reference", plain, w4a4Reference(ql, x))
		deferred, pending := forwardDeferScale(ql, x)
		if pending != nil {
			t.Fatal("per-row deferred scale was applied twice")
		}
		assertW4A4Close(t, "per-row deferred", deferred, plain)
		gotSwiGLU := SwiGLU(ql, ql, x)
		wantSwiGLU := mlx.SwiGLU(ql.Forward(x), ql.Forward(x))
		assertW4A4Close(t, "per-row SwiGLU", gotSwiGLU, wantSwiGLU)
	})
}

func TestW4A4KNAlignment(t *testing.T) {
	for _, tc := range []struct {
		name string
		n    int
		k    int
		want int
	}{
		{name: "misaligned_k", n: 128, k: 5104},
		{name: "aligned", n: 128, k: 5120, want: 1},
		{name: "small_n", n: 4, k: 2560},
		{name: "misaligned_n", n: 20, k: 2560},
		{name: "unaligned_n", n: 2112, k: 2560, want: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				values := make([]float32, tc.n*tc.k)
				for i := range values {
					values[i] = float32(i%17-8) * 0.01
				}
				weight := mlx.FromValues(values, tc.n, tc.k).AsType(mlx.DTypeBFloat16)
				globalScale := mlx.FromValues([]float32{0.5 * mlx.Nvfp4MaxProduct}, 1)
				packed, scales, _ := mlx.QuantizeWithGlobalScale(weight, 16, 4, "nvfp4", globalScale)
				ql := &QuantizedLinear{
					Weight: packed, Scales: scales, GlobalScale: globalScale,
					InputScale: mlx.FromValues([]float32{6 * mlx.Nvfp4MaxProduct}, 1),
					GroupSize:  16, Bits: 4, Mode: "nvfp4",
				}
				if got := W4A4Linears(ql); got != tc.want {
					t.Fatalf("W4A4Linears = %d, want %d", got, tc.want)
				}
			})
		})
	}
}

// N only has to be a multiple of 8, not of 128; a library change that rejects
// these shapes fails here.
func TestW4A4SmallAndUnalignedNMatchesReference(t *testing.T) {
	for _, n := range []int{8, 24, 2112} {
		t.Run(fmt.Sprintf("N%d", n), func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				if !mlx.QQMMAccelerated() {
					t.Skip("small/unaligned N numerics require CUDA cc >= 10")
				}
				const k = 2560
				values := make([]float32, n*k)
				for i := range values {
					values[i] = float32(i%29-14) * 0.017
				}
				weight := mlx.FromValues(values, n, k).AsType(mlx.DTypeBFloat16)
				globalScale := mlx.FromValues([]float32{0.5 * mlx.Nvfp4MaxProduct}, 1)
				packed, scales, biases := mlx.QuantizeWithGlobalScale(weight, 16, 4, "nvfp4", globalScale)
				ql := &QuantizedLinear{
					Weight: packed, Scales: scales, QBiases: biases,
					GlobalScale: globalScale,
					InputScale:  mlx.FromValues([]float32{6 * mlx.Nvfp4MaxProduct}, 1),
					GroupSize:   16, Bits: 4, Mode: "nvfp4",
				}
				x := newW4A4TestInput(w4a4MinM, k)
				assertW4A4Close(t, fmt.Sprintf("N=%d", n), ql.Forward(x), w4a4Reference(ql, x))
				assertW4A4Dispatch(t, ql, x, true)
			})
		})
	}
}

func TestW4A4BiasAppliedAfterQQMM(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		requireW4A4TestBackend(t)
		ql := newW4A4TestLinear(true)
		biasValues := make([]float32, ql.Weight.Dim(0))
		for i := range biasValues {
			biasValues[i] = float32(i%5-2) / 8
		}
		ql.Bias = mlx.FromValues(biasValues, len(biasValues)).AsType(mlx.DTypeBFloat16)
		x := newW4A4TestInput(w4a4MinM, 64)
		assertW4A4Close(t, "bias", ql.Forward(x), mlx.Add(w4a4Reference(ql, x), ql.Bias))
	})
}
