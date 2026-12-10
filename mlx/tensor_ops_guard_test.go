package mlx

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// A Metal tensor-op kernel builds only when it is first evaluated. One that
// the compiler cannot build must decline instead of panicking the runner,
// disable the other tensor-op kernels, and leave MLX usable.
func TestTensorOpsKernelBuildFailureDeclines(t *testing.T) {
	for _, tc := range []struct {
		name, source string
	}{
		// "Unable to build metal library from source".
		{"library", "y[0] = undeclared_symbol;"},
		// Far more threadgroup memory than any Apple GPU has: "Unable to load
		// kernel" when the pipeline is built.
		{"pipeline", "threadgroup float big[65536]; uint i = thread_position_in_grid.x; big[i] = x[i]; " +
			"threadgroup_barrier(mem_flags::mem_threadgroup); y[i] = big[(i + 1) % 4] + big[60000];"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withMLXThread(t, func(t *mlxthreadtest.T) {
				if !MetalIsAvailable() || !hasMetalTensorOps() {
					t.Skip("requires Metal tensor ops")
				}
				defer tensorOpsFailed.Store(false)

				const header = "#include <metal_tensor>\n"
				const double = "uint i = thread_position_in_grid.x; y[i] = x[i] * 2.0f;"
				x := FromValues([]float32{1, 2, 3, 4}, 4)
				launch := KernelLaunch{
					Inputs:      []*Array{x},
					Outputs:     []KernelOutput{{Name: "y", Shape: []int32{4}, DType: DTypeFloat32}},
					Grid:        [3]int{4, 1, 1},
					ThreadGroup: [3]int{4, 1, 1},
				}
				kernel := func(name, header, source string) *Kernel {
					return NewKernel(KernelSpec{
						Name:    name + "_" + tc.name,
						Inputs:  []string{"x"},
						Outputs: []string{"y"},
						Metal:   KernelSource{Header: header, Source: source},
					})
				}
				want := []float32{2, 4, 6, 8}
				check := func(label string, out *Array) {
					Eval(out)
					if got := out.Floats(); !slices.Equal(got, want) {
						t.Fatalf("%s = %v, want %v", label, got, want)
					}
				}

				out, ok := kernel("test_tensor_ops_builds", header, double).ApplyMetal(launch)
				if !ok {
					t.Fatal("a tensor-op kernel that builds declined")
				}
				check("built tensor-op kernel", out[0])

				if _, ok := kernel("test_tensor_ops_broken", header, tc.source).ApplyMetal(launch); ok {
					t.Fatal("a tensor-op kernel that does not build ran")
				}
				if hasMetalTensorOps() {
					t.Fatal("tensor ops stayed enabled after a build failure")
				}
				if _, ok := kernel("test_tensor_ops_after_failure", header, double).ApplyMetal(launch); ok {
					t.Fatal("a tensor-op kernel ran after tensor ops were disabled")
				}

				check("graph ops after the failure", Add(x, x))
				out, ok = kernel("test_plain_after_failure", "", double).ApplyMetal(launch)
				if !ok {
					t.Fatal("a kernel without tensor ops declined after the failure")
				}
				check("plain kernel after the failure", out[0])
			})
		})
	}
}

// MLX passes an input of fewer than 8 elements in constant memory, which
// builds a different pipeline, so shrinking an input below that size must be
// build-checked again. This kernel builds only when x is in device memory.
func TestTensorOpsBuildCheckFollowsAddressSpace(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() || !hasMetalTensorOps() {
			t.Skip("requires Metal tensor ops")
		}
		defer tensorOpsFailed.Store(false)

		kernel := NewKernel(KernelSpec{
			Name:    "test_tensor_ops_address_space",
			Inputs:  []string{"x"},
			Outputs: []string{"y"},
			Metal: KernelSource{
				Header: "#include <metal_tensor>\n",
				Source: "device const float* p = x; uint i = thread_position_in_grid.x; y[i] = p[i];",
			},
		})
		apply := func(n int) bool {
			x := FromValues(make([]float32, n), n)
			_, ok := kernel.ApplyMetal(KernelLaunch{
				Inputs:      []*Array{x},
				Outputs:     []KernelOutput{{Name: "y", Shape: []int32{int32(n)}, DType: DTypeFloat32}},
				Grid:        [3]int{n, 1, 1},
				ThreadGroup: [3]int{n, 1, 1},
			})
			return ok
		}
		if !apply(8) {
			t.Fatal("8 elements in device memory declined")
		}
		if apply(4) {
			t.Fatal("4 elements in constant memory ran without a build check")
		}
	})
}

func TestTensorOpsBuildKeyAddressSpace(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		key := func(x *Array) string {
			return tensorOpsBuildKey(gpuLaunch{inputs: []*Array{x}})
		}
		scalar := key(FromValue(float32(1)))
		constant := key(FromValues(make([]float32, 7), 7))
		device := key(FromValues(make([]float32, 8), 8))
		if scalar == constant || constant == device || scalar == device {
			t.Fatalf("keys for scalar %q, 7 elements %q and 8 elements %q must differ", scalar, constant, device)
		}
		if other := key(FromValues(make([]float32, 64), 8, 8)); other != device {
			t.Fatalf("two device inputs keyed differently: %q and %q", device, other)
		}
	})
}

func TestUsesMetalTensorOps(t *testing.T) {
	for _, tc := range []struct {
		src  gpuSource
		want bool
	}{
		{gpuSource{header: "#include <metal_tensor>\n"}, true},
		{gpuSource{source: "using namespace mpp::tensor_ops;"}, true},
		{gpuSource{header: "#include <metal_simdgroup>\n", source: "out[0] = 1;"}, false},
	} {
		if got := usesMetalTensorOps(tc.src); got != tc.want {
			t.Errorf("usesMetalTensorOps(%+v) = %t, want %t", tc.src, got, tc.want)
		}
	}
}
