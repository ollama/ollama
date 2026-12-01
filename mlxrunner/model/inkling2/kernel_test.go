package inkling2

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// withMLXThread runs fn on the shared MLX test thread inside an array scope.
func withMLXThread(t *testing.T, fn func(*mlxtest.T)) {
	t.Helper()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			fn(t)
		})
	})
}

// unavailableKernel has no backend source, so every launch declines. Tests
// swap it in for a kernel var to exercise the stock fallbacks.
func unavailableKernel() *mlx.Kernel {
	return mlx.NewKernel(mlx.KernelSpec{Name: "inkling2_unavailable"})
}

// patternArray builds a deterministic value lattice for kernel parity tests.
func patternArray(dtype mlx.DType, shape []int, bias, scale float32, stride, modulus int) *mlx.Array {
	size := 1
	for _, dim := range shape {
		size *= dim
	}
	values := make([]float32, size)
	center := modulus / 2
	for i := range values {
		values[i] = bias + float32((i*stride)%modulus-center)*scale
	}
	return mlx.FromValues(values, shape...).AsType(dtype)
}

// requireAbsolute compares two arrays within tol after widening to float32.
// NaN never compares close, so a kernel that produces NaN fails.
func requireAbsolute(label string, got, want *mlx.Array, tol float64) error {
	got32, want32 := got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(got32, want32)
	gotValues, wantValues := got32.Floats(), want32.Floats()
	if len(gotValues) != len(wantValues) {
		return fmt.Errorf("%s length = %d, want %d", label, len(gotValues), len(wantValues))
	}
	for i := range wantValues {
		if diff := math.Abs(float64(gotValues[i] - wantValues[i])); !(diff <= tol) {
			return fmt.Errorf("%s[%d] = %v, want %v (differs by %g, tolerance %g)",
				label, i, gotValues[i], wantValues[i], diff, tol)
		}
	}
	return nil
}

// requireRelative compares arrays of the same shape within rel times max|want|,
// reading views in logical order. NaN in either array fails.
func requireRelative(label string, got, want *mlx.Array, rel float64) error {
	if !slices.Equal(got.Dims(), want.Dims()) {
		return fmt.Errorf("%s shape = %v, want %v", label, got.Dims(), want.Dims())
	}
	got, want = mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false), mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false)
	scale := 0.0
	for _, v := range want.Floats() {
		scale = max(scale, math.Abs(float64(v))) // max propagates NaN
	}
	return requireAbsolute(label, got, want, rel*scale)
}

// requireExact compares two arrays bit-for-bit after widening to float32.
func requireExact(label string, got, want *mlx.Array) error {
	got32, want32 := got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(got32, want32)
	gotValues, wantValues := got32.Floats(), want32.Floats()
	if len(gotValues) != len(wantValues) {
		return fmt.Errorf("%s length = %d, want %d", label, len(gotValues), len(wantValues))
	}
	for i := range wantValues {
		if math.Float32bits(gotValues[i]) != math.Float32bits(wantValues[i]) {
			return fmt.Errorf("%s[%d] = %v, want %v", label, i, gotValues[i], wantValues[i])
		}
	}
	return nil
}

func TestRequireRelative(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		nan := float32(math.NaN())
		want := mlx.FromValues([]float32{1, -2, 3, 4}, 2, 2)
		for _, tc := range []struct {
			name string
			got  *mlx.Array
		}{
			{"equal", want},
			{"transposed_view", mlx.FromValues([]float32{1, 3, -2, 4}, 2, 2).Transpose(1, 0)},
			{"within", mlx.FromValues([]float32{1, -2, 3, 4.03}, 2, 2)},
		} {
			if err := requireRelative(tc.name, tc.got, want, 0.01); err != nil {
				t.Errorf("rejected: %v", err)
			}
		}
		for _, tc := range []struct {
			name      string
			got, want *mlx.Array
		}{
			{"nan_got", mlx.FromValues([]float32{1, nan, 3, 4}, 2, 2), want},
			{"nan_want", want, mlx.FromValues([]float32{1, nan, 3, 4}, 2, 2)},
			{"broadcast", mlx.FromValues([]float32{1, -2}, 2), want},
			{"shape", mlx.FromValues([]float32{1, -2, 3, 4}, 4), want},
			{"beyond", mlx.FromValues([]float32{1, -2, 3, 4.05}, 2, 2), want},
		} {
			if requireRelative(tc.name, tc.got, tc.want, 0.01) == nil {
				t.Errorf("%s: accepted", tc.name)
			}
		}
	})
}
