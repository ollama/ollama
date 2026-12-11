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

// patternArray builds a deterministic value lattice for kernel parity tests:
// element i is bias + ((i*stride)%modulus - modulus/2)*scale. It is built on
// the device so large inputs stay cheap under -race; the residues are reduced
// before multiplying so the int32 product fits for moduli up to 46340.
func patternArray(dtype mlx.DType, shape []int, bias, scale float32, stride, modulus int) *mlx.Array {
	size := 1
	for _, dim := range shape {
		size *= dim
	}
	m := mlx.FromValue(modulus)
	lattice := mlx.Arange(0, float64(size), 1, mlx.DTypeInt32).Remainder(m).
		Multiply(mlx.FromValue(stride % modulus)).Remainder(m).
		Subtract(mlx.FromValue(modulus / 2))
	values := lattice.AsType(mlx.DTypeFloat32).Multiply(mlx.FromValue(scale)).Add(mlx.FromValue(bias))
	return values.Reshape(shape...).AsType(dtype)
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
// reading views in logical order. Both arrays must be nonempty and finite.
func requireRelative(label string, got, want *mlx.Array, rel float64) error {
	if !slices.Equal(got.Dims(), want.Dims()) {
		return fmt.Errorf("%s shape = %v, want %v", label, got.Dims(), want.Dims())
	}
	if want.Size() == 0 {
		return fmt.Errorf("%s: cannot compare empty arrays", label)
	}
	got, want = mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false), mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false)
	scale := 0.0
	for _, v := range want.Floats() {
		scale = max(scale, math.Abs(float64(v))) // max propagates NaN
	}
	if math.IsNaN(scale) || math.IsInf(scale, 0) {
		return fmt.Errorf("%s: reference contains nonfinite values", label)
	}
	return requireAbsolute(label, got, want, rel*scale)
}

// requireExact compares two arrays bit-for-bit after widening to float32. The
// device counts mismatched bit patterns so large sweeps stay fast under -race;
// values come back to the host only to report a mismatch.
func requireExact(label string, got, want *mlx.Array) error {
	if got.Size() != want.Size() {
		return fmt.Errorf("%s length = %d, want %d", label, got.Size(), want.Size())
	}
	got32, want32 := got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mismatched := got32.View(mlx.DTypeUint32).BitwiseXor(want32.View(mlx.DTypeUint32)).
		Reshape(-1).AsType(mlx.DTypeBool).AsType(mlx.DTypeInt32).SumAxis(0, false)
	mlx.Eval(mismatched)
	if mismatched.Int() == 0 {
		return nil
	}
	gotValues := mlx.Contiguous(got32, false).Floats()
	wantValues := mlx.Contiguous(want32, false).Floats()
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
		inf := mlx.FromValues([]float32{1, float32(math.Inf(1)), 3, 4}, 2, 2)
		empty := mlx.Zeros(mlx.DTypeFloat32, 0)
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
			{"inf_got", inf, want},
			{"inf_want", want, inf},
			{"empty", empty, empty},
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

func TestRequireExact(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		nan := float32(math.NaN())
		want := mlx.FromValues([]float32{1, -2, nan, 0}, 2, 2)
		for _, tc := range []struct {
			name string
			got  *mlx.Array
		}{
			{"equal", want},
			{"transposed_view", mlx.FromValues([]float32{1, nan, -2, 0}, 2, 2).Transpose(1, 0)},
		} {
			if err := requireExact(tc.name, tc.got, want); err != nil {
				t.Errorf("rejected: %v", err)
			}
		}
		for _, tc := range []struct {
			name string
			got  *mlx.Array
		}{
			{"one_ulp", mlx.FromValues([]float32{math.Nextafter32(1, 2), -2, nan, 0}, 2, 2)},
			{"negative_zero", mlx.FromValues([]float32{1, -2, nan, float32(math.Copysign(0, -1))}, 2, 2)},
			{"length", mlx.FromValues([]float32{1, -2, nan}, 3)},
		} {
			if requireExact(tc.name, tc.got, want) == nil {
				t.Errorf("%s: accepted", tc.name)
			}
		}
	})
}

func TestPatternArrayLattice(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		for _, tc := range []struct{ size, stride, modulus int }{{1000, 7, 97}, {50000, 397, 15011}, {300, 7919, 2003}} {
			got := patternArray(mlx.DTypeFloat32, []int{tc.size}, 0, 1, tc.stride, tc.modulus).Floats()
			for i, v := range got {
				if want := float32((i*tc.stride)%tc.modulus - tc.modulus/2); v != want {
					t.Fatalf("stride %d modulus %d: element %d = %v, want %v", tc.stride, tc.modulus, i, v, want)
				}
			}
		}
	})
}
