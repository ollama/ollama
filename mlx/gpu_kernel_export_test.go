package mlx

import (
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// A kernel with no backend source runs its fallback, which sees every launch
// field the caller set.
func TestKernelRunFallbackReceivesLaunch(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		x := FromValues([]float32{1, 2}, 2)
		launch := KernelLaunch{
			DTypes:      []KernelDTypeArg{{Name: "T", DType: DTypeFloat32}},
			Ints:        []KernelIntArg{{Name: "N", Value: 2}},
			Outputs:     []KernelOutput{{Name: "y", Shape: []int32{2}, DType: DTypeFloat32}},
			Grid:        [3]int{2, 1, 1},
			ThreadGroup: [3]int{2, 1, 1},
			Inputs:      []*Array{x},
			ZeroOutputs: true,
		}
		var seen KernelLaunch
		kernel := NewKernel(KernelSpec{
			Name:    "test_fallback",
			Inputs:  []string{"x"},
			Outputs: []string{"y"},
			Fallback: func(l KernelLaunch) []*Array {
				seen = l
				return []*Array{x}
			},
		})
		if out := kernel.Run(launch); len(out) != 1 || out[0] != x {
			t.Fatalf("Run returned %v, want the fallback's output", out)
		}
		if !reflect.DeepEqual(seen, launch) {
			t.Fatalf("fallback saw %+v, want %+v", seen, launch)
		}
	})
}

// With no backend source and no fallback, ApplyMetal declines and Run panics.
func TestKernelWithoutBackendOrFallback(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		kernel := NewKernel(KernelSpec{Name: "test_no_backend", Inputs: []string{"x"}, Outputs: []string{"y"}})
		launch := KernelLaunch{
			Inputs:      []*Array{FromValues([]float32{1}, 1)},
			Outputs:     []KernelOutput{{Name: "y", Shape: []int32{1}, DType: DTypeFloat32}},
			Grid:        [3]int{1, 1, 1},
			ThreadGroup: [3]int{1, 1, 1},
		}
		if _, ok := kernel.ApplyMetal(launch); ok {
			t.Fatal("ApplyMetal ran a kernel with no Metal source")
		}
		if !panics(func() { kernel.Run(launch) }) {
			t.Fatal("Run returned without a backend or fallback")
		}
	})
}

// Atomic outputs accumulate across threadgroups into zeroed outputs. Each
// launch runs in its own scope so the next output can reuse the last one's
// buffer: without the zero fill the sums would carry over.
func TestKernelAtomicZeroedOutputs(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		spec := KernelSpec{
			Name:    "test_atomic_sum",
			Inputs:  []string{"x"},
			Outputs: []string{"total"},
			Metal: KernelSource{Source: `
atomic_fetch_add_explicit(&total[0], x[thread_position_in_grid.x], memory_order_relaxed);
`},
			AtomicOutputs: true,
		}
		kernel := NewKernel(spec)
		if got := kernel.Spec(); got.Name != spec.Name || !slices.Equal(got.Inputs, spec.Inputs) || !got.AtomicOutputs {
			t.Fatalf("Spec() = %+v, want %+v", got, spec)
		}
		const n = 256
		values := make([]float32, n)
		for i := range values {
			values[i] = 1
		}
		for launch := range 3 {
			Scoped(func() {
				out, ok := kernel.ApplyMetal(KernelLaunch{
					Inputs:      []*Array{FromValues(values, n)},
					Outputs:     []KernelOutput{{Name: "total", Shape: []int32{1}, DType: DTypeFloat32}},
					Grid:        [3]int{n, 1, 1},
					ThreadGroup: [3]int{64, 1, 1},
					ZeroOutputs: true,
				})
				if !ok {
					t.Fatal("kernel did not run")
				}
				if got := out[0].Floats()[0]; got != n {
					t.Fatalf("launch %d total = %v, want %d", launch, got, n)
				}
			})
		}
	})
}
