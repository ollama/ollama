package inkling2

// Local probe (not for upstream): ZZ_MMA=1 measures simdgroup_matrix 8x8x8
// multiply-accumulate throughput against scalar FMAs.

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var zzMMARate = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_mma_rate",
	Inputs: []string{"x"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n", Source: `
const uint lane = thread_index_in_simdgroup;
simdgroup_matrix<T, 8, 8> a, b;
a.thread_elements()[0] = T(x[lane]); a.thread_elements()[1] = T(x[lane + 1]);
b.thread_elements()[0] = T(x[lane + 2]); b.thread_elements()[1] = T(x[lane + 3]);
simdgroup_matrix<float, 8, 8> c0(0.0f), c1(0.0f), c2(0.0f), c3(0.0f);
for (int i = 0; i < Iters; ++i) {
    simdgroup_matrix<float, 8, 8> fa = a, fb = b;
    simdgroup_multiply_accumulate(c0, fa, fb, c0);
    simdgroup_multiply_accumulate(c1, fb, fa, c1);
    simdgroup_multiply_accumulate(c2, fa, fa, c2);
    simdgroup_multiply_accumulate(c3, fb, fb, c3);
    a.thread_elements()[0] += T(1e-3);
}
const uint at = threadgroup_position_in_grid.x * 32 + lane;
y[at] = c0.thread_elements()[0] + c1.thread_elements()[1] + c2.thread_elements()[0] + c3.thread_elements()[1];
`},
})

var zzFMARate = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_fma_rate",
	Inputs: []string{"x"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\nusing namespace metal;\n", Source: `
const uint lane = thread_index_in_simdgroup;
float a = x[lane], b = x[lane + 1];
float c[8] = {};
for (int i = 0; i < Iters; ++i) {
    for (int j = 0; j < 16; ++j) c[j] = fma(a, b, c[j]);
    a += 1e-7f;
}
float s = 0; for (int j = 0; j < 8; ++j) s += c[j];
y[threadgroup_position_in_grid.x * 32 + lane] = s;
`},
})

func TestZZMMARate(t *testing.T) {
	if os.Getenv("ZZ_MMA") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		x := mlx.FromValues(make([]float32, 64), 64)
		mlx.Eval(x)
		const groups, iters = 40 * 64, 4096
		run := func(k *mlx.Kernel, dt mlx.DType, mixed int) time.Duration {
			var ds []time.Duration
			for range 7 {
				mlx.Scoped(func() {
					st := time.Now()
					out, ok := k.ApplyMetal(mlx.KernelLaunch{
						Inputs: []*mlx.Array{x},
						DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: dt}},
						Ints:   []mlx.KernelIntArg{{Name: "Iters", Value: iters}, {Name: "MIXED", Value: mixed}},
						Outputs: []mlx.KernelOutput{{Name: "y", Shape: []int32{groups * 32}, DType: mlx.DTypeFloat32}},
						Grid:    [3]int{groups * 32, 1, 1}, ThreadGroup: [3]int{32, 1, 1},
					})
					if !ok {
						t.Fatal("launch")
					}
					mlx.Eval(out...)
					ds = append(ds, time.Since(st))
				})
			}
			slices.Sort(ds)
			return ds[3]
		}
		for _, c := range []struct {
			name  string
			dt    mlx.DType
			mixed int
		}{{"float", mlx.DTypeFloat32, 0}} {
			d := run(zzMMARate, c.dt, c.mixed)
			macs := float64(groups) * iters * 4 * 512
			fmt.Printf("mma %-12s %.2f ms  %.2f TMAC/s\n", c.name, d.Seconds()*1e3, macs/d.Seconds()/1e12)
		}
		d := run(zzFMARate, mlx.DTypeFloat32, 0)
		fmt.Printf("scalar fma       %.2f ms  %.2f TFMA/s\n", d.Seconds()*1e3, float64(groups)*32*iters*8/d.Seconds()/1e12)
	})
}

var zzMPPRate = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_mpp_rate",
	Inputs: []string{"x"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: `#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
`, Source: `
using dims = dextents<int, 2>;
using strides = array<int, 2>;
using namespace mpp::tensor_ops;
threadgroup bfloat left[M * 64 * 4], right[N * 64 * 4];
const uint worker = thread_index_in_threadgroup;
for (uint i = worker; i < M * 64 * 4; i += 32) left[i] = bfloat(x[i % 64]);
for (uint i = worker; i < N * 64 * 4; i += 32) right[i] = bfloat(x[(i + 3) % 64]);
threadgroup_barrier(mem_flags::mem_threadgroup);
using input = tensor<threadgroup bfloat, dims, tensor_inline>;
constexpr matmul2d_descriptor shape(M, N, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> mm;
auto acc = mm.template get_destination_cooperative_tensor<input, input, float>();
for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
for (int it = 0; it < Iters; ++it) {
    const uint o = (it & 3) * 64;
    input a(left + o * M, dims(64, M), strides{1, 64});
    input w(right + o * N, dims(64, N), strides{1, 64});
    mm.run(a, w, acc);
}
float s = 0; for (uint i = 0; i < acc.get_capacity(); ++i) s += acc[i];
y[threadgroup_position_in_grid.x * 32 + worker] = s;
`},
})

func TestZZMPPRate(t *testing.T) {
	if os.Getenv("ZZ_MMA") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		x := mlx.FromValues(make([]float32, 64), 64)
		mlx.Eval(x)
		const groups, iters = 40 * 64, 1024
		k := zzMPPRate
		if os.Getenv("ZZ_MPP_HALF") != "" {
			spec := zzMPPRate.Spec()
			k = mlx.NewKernel(mlx.KernelSpec{Name: "zz_mpp_rate_half", Inputs: spec.Inputs, Outputs: spec.Outputs,
				Metal: mlx.KernelSource{Header: spec.Metal.Header, Source: strings.ReplaceAll(spec.Metal.Source, "bfloat", "half")}})
		}
		for _, mn := range [][2]int{{16, 16}, {16, 32}, {16, 48}, {16, 64}} {
			var ds []time.Duration
			for range 7 {
				mlx.Scoped(func() {
					st := time.Now()
					out, ok := k.ApplyMetal(mlx.KernelLaunch{
						Inputs:  []*mlx.Array{x},
						Ints:    []mlx.KernelIntArg{{Name: "Iters", Value: iters}, {Name: "M", Value: mn[0]}, {Name: "N", Value: mn[1]}},
						Outputs: []mlx.KernelOutput{{Name: "y", Shape: []int32{groups * 32}, DType: mlx.DTypeFloat32}},
						Grid:    [3]int{groups * 32, 1, 1}, ThreadGroup: [3]int{32, 1, 1},
					})
					if !ok {
						t.Fatal("launch")
					}
					mlx.Eval(out...)
					ds = append(ds, time.Since(st))
				})
			}
			slices.Sort(ds)
			d := ds[3]
			macs := float64(groups) * iters * float64(mn[0]*mn[1]*64)
			fmt.Printf("mpp %dx%dx64  %.2f ms  %.2f TMAC/s\n", mn[0], mn[1], d.Seconds()*1e3, macs/d.Seconds()/1e12)
		}
	})
}

var zzVecRate = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_vec_rate",
	Inputs: []string{"x"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\nusing namespace metal;\n", Source: `
const uint lane = thread_index_in_simdgroup;
V a = V(x[lane]), b = V(x[lane + 1]);
V c[16];
for (int j = 0; j < 16; ++j) c[j] = V(x[lane + j]);
for (int i = 0; i < Iters; ++i) {
    for (int j = 0; j < 16; ++j) c[j] = fma(a, b, c[j]);
    a += V(1e-3);
}
V s = V(0); for (int j = 0; j < 16; ++j) s += c[j];
y[threadgroup_position_in_grid.x * 32 + lane] = float(s[0]) + float(s[Lanes - 1]);
`},
})

func TestZZVecRate(t *testing.T) {
	if os.Getenv("ZZ_MMA") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		x := mlx.FromValues(make([]float32, 64), 64)
		mlx.Eval(x)
		const iters = 2048
		for _, c := range []struct {
			name  string
			lanes int
			src   string
		}{{"float2", 2, "float2"}, {"half2", 2, "half2"}, {"half4", 4, "half4"}, {"float4", 4, "float4"}} {
			k := mlx.NewKernel(mlx.KernelSpec{Name: "zz_vec_rate_" + c.name, Inputs: []string{"x"}, Outputs: []string{"y"},
				Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\nusing namespace metal;\ntypedef " + c.src + " V;\n", Source: zzVecRate.Spec().Metal.Source}})
			for _, tg := range []int{32, 256} {
				groups := 40 * 64 * 32 / tg
				var ds []time.Duration
				for range 7 {
					mlx.Scoped(func() {
						st := time.Now()
						out, ok := k.ApplyMetal(mlx.KernelLaunch{
							Inputs:  []*mlx.Array{x},
							Ints:    []mlx.KernelIntArg{{Name: "Iters", Value: iters}, {Name: "Lanes", Value: c.lanes}},
							Outputs: []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(groups * 32)}, DType: mlx.DTypeFloat32}},
							Grid:    [3]int{40 * 64 * 32, 1, 1}, ThreadGroup: [3]int{tg, 1, 1},
						})
						if !ok {
							t.Fatal("launch")
						}
						mlx.Eval(out...)
						ds = append(ds, time.Since(st))
					})
				}
				slices.Sort(ds)
				d := ds[3]
				fmt.Printf("%-7s tg%-4d %.2f ms  %.2f T element-FMA/s\n", c.name, tg, d.Seconds()*1e3, float64(40*64*32)*iters*16*float64(c.lanes)/d.Seconds()/1e12)
			}
		}
	})
}
