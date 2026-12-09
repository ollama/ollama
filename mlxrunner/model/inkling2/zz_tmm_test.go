package inkling2

// Local probe (not for upstream): ZZ_TMM=1 checks whether a tensor-op
// (matrix unit) dense projection gives each row the same bits whatever its
// batch-mates, and times it against the SIMD short matmul in a chain of
// dependent launches.

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

const zzTmmHeader = `
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using dims = dextents<int, 2>;
using strides = array<int, 2>;
`

const zzTmmSource = `
const int rows = x_shape[0];
const uint N = w_shape[0];
const uint sg = simdgroup_index_in_threadgroup;
const uint n0 = (threadgroup_position_in_grid.x * SG + sg) * NS;
if (n0 >= N) return;
constexpr matmul2d_descriptor shape(16, NS, KT, false, true, RELAXED != 0, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> mm;
using xT = tensor<device bfloat, dims, tensor_inline>;
auto acc = mm.template get_destination_cooperative_tensor<xT, xT, float>();
for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
for (uint k = 0; k < Width; k += KT) {
    xT a((device bfloat*)x + k, dims(KT, rows), strides{1, Width});
    xT b((device bfloat*)w + size_t(n0) * Width + k, dims(KT, NS), strides{1, Width});
    mm.run(a, b, acc);
}
tensor<device float, dims, tensor_inline> out(y + n0, dims(NS, rows), strides{1, int(N)});
acc.store(out);
`

// zzTmm2Source: x is a 16-row buffer (rows past Rows are zero); each
// threadgroup computes NS columns with SPLIT simdgroups over K slices,
// summed in slice order.
const zzTmm2Source = `
const uint N = w_shape[0];
const uint s = simdgroup_index_in_threadgroup;
const uint n0 = threadgroup_position_in_grid.x * NS;
const int cols = min(int(NS), int(N) - int(n0));
constexpr matmul2d_descriptor shape(16, NS, KT, false, true, RELAXED != 0, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> mm;
using xT = tensor<device bfloat, dims, tensor_inline>;
auto acc = mm.template get_destination_cooperative_tensor<xT, xT, float>();
for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
constexpr uint slice = Width / SPLIT;
for (uint k = s * slice; k < (s + 1) * slice; k += KT) {
    xT a((device bfloat*)x + k, dims(KT, 16), strides{1, Width});
    xT b((device bfloat*)w + size_t(n0) * Width + k, dims(KT, cols), strides{1, Width});
    mm.run(a, b, acc);
}
threadgroup float part[SPLIT * 16 * NS];
tensor<threadgroup float, dims, tensor_inline> mine(part + s * 16 * NS, dims(NS, 16), strides{1, NS});
acc.store(mine);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = thread_index_in_threadgroup; i < Rows * NS; i += SPLIT * 32) {
    const uint row = i / NS, col = i % NS;
    if (int(col) >= cols) continue;
    float sum = part[i];
    for (uint t = 1; t < SPLIT; ++t) sum += part[t * 16 * NS + i];
    y[row * N + n0 + col] = sum;
}
`

var zzTmm2Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "zz_tmm2", Inputs: []string{"x", "w", "dep"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: zzTmmHeader, Source: zzTmm2Source},
})

// zzTmm2 multiplies the first rows of the 16-row buffer x16.
func zzTmm2(x16, w, dep *mlx.Array, rows, ns, kt, split int) *mlx.Array {
	width, n := x16.Dim(1), w.Dim(0)
	out, ok := zzTmm2Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x16, w, dep},
		Ints: []mlx.KernelIntArg{{Name: "Width", Value: width}, {Name: "NS", Value: ns}, {Name: "KT", Value: kt},
			{Name: "SPLIT", Value: split}, {Name: "RELAXED", Value: 0}, {Name: "Rows", Value: rows}},
		Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(rows), int32(n)}, DType: mlx.DTypeFloat32}},
		Grid:        [3]int{(n + ns - 1) / ns * 32 * split, 1, 1},
		ThreadGroup: [3]int{32 * split, 1, 1},
	})
	if !ok {
		panic("zz_tmm2 launch")
	}
	return out[0]
}

const zzTmm3Source = `
const uint N = w_shape[0];
const uint s = simdgroup_index_in_threadgroup;
const uint cb = s % CB, sp = s / CB;
const uint n0 = (threadgroup_position_in_grid.x * CB + cb) * NS;
const int cols = max(0, min(int(NS), int(N) - int(n0)));
constexpr matmul2d_descriptor shape(16, NS, KT, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> mm;
using xT = tensor<device bfloat, dims, tensor_inline>;
auto acc = mm.template get_destination_cooperative_tensor<xT, xT, float>();
for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
constexpr uint slice = Width / SPLIT;
if (cols > 0) {
    for (uint k = sp * slice; k < (sp + 1) * slice; k += KT) {
        xT a((device bfloat*)x + k, dims(KT, XROWS), strides{1, Width});
        xT b((device bfloat*)w + size_t(n0) * Width + k, dims(KT, cols), strides{1, Width});
        mm.run(a, b, acc);
    }
}
threadgroup float part[SPLIT * CB * 16 * NS];
tensor<threadgroup float, dims, tensor_inline> mine(part + s * 16 * NS, dims(NS, 16), strides{1, NS});
acc.store(mine);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = thread_index_in_threadgroup; i < CB * Rows * NS; i += SPLIT * CB * 32) {
    const uint b = i / (Rows * NS), row = i % (Rows * NS) / NS, col = i % NS;
    const uint n = (threadgroup_position_in_grid.x * CB + b) * NS + col;
    if (n >= N) continue;
    float sum = part[b * 16 * NS + row * NS + col];
    for (uint t = 1; t < SPLIT; ++t) sum += part[(t * CB + b) * 16 * NS + row * NS + col];
    y[row * N + n] = sum;
}
`

var zzTmm3Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "zz_tmm3", Inputs: []string{"x", "w", "dep"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: zzTmmHeader, Source: zzTmm3Source},
})

// zzTmm3 multiplies x's rows; padded says x is a 16-row buffer.
func zzTmm3(x, w, dep *mlx.Array, rows, ns, kt, split, cb int, padded bool) *mlx.Array {
	width, n := x.Dim(1), w.Dim(0)
	xrows := rows
	if padded {
		xrows = 16
	}
	span := cb * ns
	out, ok := zzTmm3Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, w, dep},
		Ints: []mlx.KernelIntArg{{Name: "Width", Value: width}, {Name: "NS", Value: ns}, {Name: "KT", Value: kt},
			{Name: "SPLIT", Value: split}, {Name: "CB", Value: cb}, {Name: "Rows", Value: rows}, {Name: "XROWS", Value: xrows}},
		Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(rows), int32(n)}, DType: mlx.DTypeFloat32}},
		Grid:        [3]int{(n + span - 1) / span * 32 * split * cb, 1, 1},
		ThreadGroup: [3]int{32 * split * cb, 1, 1},
	})
	if !ok {
		panic("zz_tmm3 launch")
	}
	return out[0]
}

var zzTmmKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "zz_tmm", Inputs: []string{"x", "w", "dep"}, Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: zzTmmHeader, Source: zzTmmSource},
})

var zzSMDep = mlx.NewKernel(mlx.KernelSpec{
	Name: "zz_sm_dep", Inputs: []string{"x", "weight", "dep"}, Outputs: []string{"y"},
	Metal: shortMatmulKernel.Spec().Metal,
})

func zzTmm(x, w, dep *mlx.Array, ns, kt, sgs, relaxed int) *mlx.Array {
	rows, width, n := x.Dim(0), x.Dim(1), w.Dim(0)
	span := sgs * ns
	out, ok := zzTmmKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, w, dep},
		Ints: []mlx.KernelIntArg{{Name: "Width", Value: width}, {Name: "NS", Value: ns}, {Name: "KT", Value: kt},
			{Name: "SG", Value: sgs}, {Name: "RELAXED", Value: relaxed}},
		Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(rows), int32(n)}, DType: mlx.DTypeFloat32}},
		Grid:        [3]int{(n + span - 1) / span * 32 * sgs, 1, 1},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		panic("zz_tmm launch")
	}
	return out[0]
}

func zzSM(x, w, dep *mlx.Array, cols int) *mlx.Array {
	rows, width, n := x.Dim(0), x.Dim(1), w.Dim(0)
	const sgs = 8
	span := sgs * cols
	out, ok := zzSMDep.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, w, dep},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: mlx.DTypeFloat32}},
		Ints: []mlx.KernelIntArg{{Name: "Rows", Value: rows}, {Name: "Width", Value: width}, {Name: "Columns", Value: cols},
			{Name: "Staged", Value: 0}, {Name: "CapBits", Value: 0}},
		Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(rows), int32(n)}, DType: mlx.DTypeFloat32}},
		Grid:        [3]int{(n + span - 1) / span * 32 * sgs, 1, 1},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		panic("zz_sm launch")
	}
	return out[0]
}

func TestZZTmm2(t *testing.T) {
	if os.Getenv("ZZ_TMM2") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(5, 6))
		randn := func(shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64())
			}
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}
		const K = 2304
		for _, N := range []int{8600, 2304, 4608, 1152} {
			w := randn(N, K)
			x16 := randn(16, K)
			other := randn(16, K)
			mlx.Eval(w, x16, other)
			pad := func(x *mlx.Array) *mlx.Array {
				if x.Dim(0) == 16 {
					return x
				}
				return mlx.Concatenate([]*mlx.Array{x, mlx.Zeros(mlx.DTypeBFloat16, 16-x.Dim(0), K)}, 0)
			}
			for _, c := range [][3]int{{16, 64, 1}, {16, 64, 2}, {16, 64, 4}, {16, 32, 8}, {32, 64, 4}, {16, 64, 6}, {16, 64, 9}} {
				ns, kt, split := c[0], c[1], c[2]
				ok := true
				mlx.Scoped(func() {
					full := zzTmm2(x16, w, x16, 16, ns, kt, split)
					for _, rows := range []int{1, 3, 8, 9, 16} {
						mixed := mlx.Concatenate([]*mlx.Array{x16.Slice(mlx.Slice(0, rows), mlx.Slice()), other.Slice(mlx.Slice(rows, 16), mlx.Slice())}, 0)
						if rows == 16 {
							mixed = x16
						}
						for _, in := range []*mlx.Array{pad(x16.Slice(mlx.Slice(0, rows), mlx.Slice())), mixed} {
							p := zzTmm2(in, w, x16, rows, ns, kt, split)
							if requireExact("prefix", p, full.Slice(mlx.Slice(0, rows), mlx.Slice())) != nil {
								ok = false
							}
						}
					}
					ref := zzSM(x16, w, x16, 1)
					diff := full.Subtract(ref).Abs().MaxAxis(-1, false).MaxAxis(-1, false)
					mlx.Eval(diff)
					fmt.Printf("N=%d ns=%d kt=%d split=%d row-invariant=%v max|tmm-simd|=%g\n", N, ns, kt, split, ok, diff.Float())
				})
				line := "  "
				for _, rows := range []int{1, 8, 16} {
					x := pad(x16.Slice(mlx.Slice(0, rows), mlx.Slice()))
					xs := x16.Slice(mlx.Slice(0, rows), mlx.Slice())
					mlx.Eval(x, xs)
					chain := func(f func(dep *mlx.Array) *mlx.Array) float64 {
						var ds []time.Duration
						for rep := 0; rep < 7; rep++ {
							mlx.Scoped(func() {
								st := time.Now()
								dep := x
								for range 40 {
									dep = f(dep)
								}
								mlx.Eval(dep)
								ds = append(ds, time.Since(st))
							})
						}
						slices.Sort(ds)
						return ds[3].Seconds() * 1e6 / 40
					}
					tt := chain(func(dep *mlx.Array) *mlx.Array { return zzTmm2(x, w, dep, rows, ns, kt, split) })
					ts := chain(func(dep *mlx.Array) *mlx.Array { return zzSM(xs, w, dep, 1) })
					line += fmt.Sprintf(" rows=%d tmm %.1f simd %.1f |", rows, tt, ts)
				}
				fmt.Println(line)
			}
		}
	})
}

func TestZZTmm3(t *testing.T) {
	if os.Getenv("ZZ_TMM3") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(5, 6))
		randn := func(shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64())
			}
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}
		for _, sh := range [][2]int{{8600, 2304}, {2304, 3072}, {8664, 2304}} {
			N, K := sh[0], sh[1]
			w := randn(N, K)
			x16 := randn(16, K)
			other := randn(16, K)
			mlx.Eval(w, x16, other)
			pad := func(x *mlx.Array) *mlx.Array {
				if x.Dim(0) == 16 {
					return x
				}
				return mlx.Concatenate([]*mlx.Array{x, mlx.Zeros(mlx.DTypeBFloat16, 16-x.Dim(0), K)}, 0)
			}
			for _, c := range [][4]int{{16, 64, 1, 4}, {16, 64, 1, 8}, {16, 64, 2, 4}, {16, 64, 3, 2}, {16, 64, 4, 2}, {16, 64, 4, 1}, {16, 64, 6, 1}, {16, 64, 2, 2}} {
				ns, kt, split, cb := c[0], c[1], c[2], c[3]
				if (K/split)%kt != 0 {
					continue
				}
				ok := true
				mlx.Scoped(func() {
					full := zzTmm3(x16, w, x16, 16, ns, kt, split, cb, true)
					for _, rows := range []int{1, 3, 8, 9, 16} {
						xs := x16.Slice(mlx.Slice(0, rows), mlx.Slice())
						mixed := mlx.Concatenate([]*mlx.Array{xs, other.Slice(mlx.Slice(rows, 16), mlx.Slice())}, 0)
						if rows == 16 {
							mixed = x16
						}
						for _, p := range []*mlx.Array{zzTmm3(pad(xs), w, x16, rows, ns, kt, split, cb, true), zzTmm3(mixed, w, x16, rows, ns, kt, split, cb, true),
							zzTmm3(mlx.Contiguous(xs, false), w, x16, rows, ns, kt, split, cb, false)} {
							if requireExact("prefix", p, full.Slice(mlx.Slice(0, rows), mlx.Slice())) != nil {
								ok = false
							}
						}
					}
				})
				line := fmt.Sprintf("N=%d K=%d ns=%d split=%d cb=%d invariant=%v:", N, K, ns, split, cb, ok)
				for _, rows := range []int{1, 4, 8, 16} {
					xp := pad(x16.Slice(mlx.Slice(0, rows), mlx.Slice()))
					xs := mlx.Contiguous(x16.Slice(mlx.Slice(0, rows), mlx.Slice()), false)
					mlx.Eval(xp, xs)
					chain := func(f func(dep *mlx.Array) *mlx.Array) float64 {
						var ds []time.Duration
						for rep := 0; rep < 7; rep++ {
							mlx.Scoped(func() {
								st := time.Now()
								dep := xs
								for range 40 {
									dep = f(dep)
								}
								mlx.Eval(dep)
								ds = append(ds, time.Since(st))
							})
						}
						slices.Sort(ds)
						return ds[3].Seconds() * 1e6 / 40
					}
					tp := chain(func(dep *mlx.Array) *mlx.Array { return zzTmm3(xp, w, dep, rows, ns, kt, split, cb, true) })
					tu := chain(func(dep *mlx.Array) *mlx.Array { return zzTmm3(xs, w, dep, rows, ns, kt, split, cb, false) })
					ts := chain(func(dep *mlx.Array) *mlx.Array { return zzSM(xs, w, dep, 1) })
					line += fmt.Sprintf(" r%d pad %.1f ext %.1f simd %.1f |", rows, tp, tu, ts)
				}
				fmt.Println(line)
			}
		}
	})
}

func TestZZTmm(t *testing.T) {
	if os.Getenv("ZZ_TMM") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(5, 6))
		randn := func(shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(r.NormFloat64())
			}
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}
		const K = 2304
		for _, N := range []int{8600, 2304} {
			w := randn(N, K)
			x16 := randn(16, K)
			other := randn(16, K)
			mlx.Eval(w, x16, other)
			type cfg struct{ ns, kt, sgs, relaxed int }
			cfgs := []cfg{{16, 64, 4, 0}, {16, 64, 4, 1}, {32, 64, 4, 0}, {16, 128, 4, 0}, {16, 64, 8, 0}, {32, 32, 4, 0}}
			for _, c := range cfgs {
				// Row invariance: rows of a prefix and rows beside other batch-mates.
				ok := true
				mlx.Scoped(func() {
					full := zzTmm(x16, w, x16, c.ns, c.kt, c.sgs, c.relaxed)
					mixed := mlx.Concatenate([]*mlx.Array{x16.Slice(mlx.Slice(0, 1), mlx.Slice()), other.Slice(mlx.Slice(1, 16), mlx.Slice())}, 0)
					m := zzTmm(mixed, w, x16, c.ns, c.kt, c.sgs, c.relaxed)
					if requireExact("mixed", m.Slice(mlx.Slice(0, 1), mlx.Slice()), full.Slice(mlx.Slice(0, 1), mlx.Slice())) != nil {
						ok = false
					}
					for _, rows := range []int{1, 3, 8, 9} {
						p := zzTmm(x16.Slice(mlx.Slice(0, rows), mlx.Slice()), w, x16, c.ns, c.kt, c.sgs, c.relaxed)
						if requireExact("prefix", p, full.Slice(mlx.Slice(0, rows), mlx.Slice())) != nil {
							ok = false
						}
					}
					// Agreement with the FP32 SIMD product, as a sanity check of layout.
					ref := zzSM(x16, w, x16, 1)
					diff := full.Subtract(ref).Abs().MaxAxis(-1, false).MaxAxis(-1, false)
					mlx.Eval(diff)
					fmt.Printf("N=%d cfg=%+v row-invariant=%v max|tmm-simd|=%g\n", N, c, ok, diff.Float())
				})
				for _, rows := range []int{1, 4, 8, 16} {
					x := x16.Slice(mlx.Slice(0, rows), mlx.Slice())
					mlx.Eval(x)
					chain := func(f func(dep *mlx.Array) *mlx.Array) float64 {
						var ds []time.Duration
						for rep := 0; rep < 7; rep++ {
							mlx.Scoped(func() {
								st := time.Now()
								dep := x
								for range 40 {
									dep = f(dep)
								}
								mlx.Eval(dep)
								ds = append(ds, time.Since(st))
							})
						}
						slices.Sort(ds)
						return ds[3].Seconds() * 1e6 / 40
					}
					tt := chain(func(dep *mlx.Array) *mlx.Array { return zzTmm(x, w, dep, c.ns, c.kt, c.sgs, c.relaxed) })
					ts1 := chain(func(dep *mlx.Array) *mlx.Array { return zzSM(x, w, dep, 1) })
					ts4 := chain(func(dep *mlx.Array) *mlx.Array { return zzSM(x, w, dep, 4) })
					gb := float64(N*K*2) / 1e9
					fmt.Printf("   rows=%2d tmm %.1f us (%.0f GB/s)  simd c1 %.1f us  simd c4 %.1f us\n", rows, tt, gb/tt*1e6, ts1, ts4)
				}
			}
		}
	})
}

// TestZZTmmPosition checks that a column's tensor-product sum does not
// depend on its place within its block of 16.
func TestZZTmmPosition(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(7, 8))
		v := make([]float32, 64*2304)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		w := mlx.FromValues(v, 64, 2304).AsType(mlx.DTypeBFloat16)
		xv := make([]float32, 5*2304)
		for i := range xv {
			xv[i] = float32(r.NormFloat64())
		}
		x := mlx.FromValues(xv, 5, 2304).AsType(mlx.DTypeBFloat16)
		full := tensorShortMatmul(x, w, mlx.DTypeFloat32, 0)
		for _, shift := range []int{1, 3, 7, 9, 15} {
			sub := tensorShortMatmul(x, mlx.Contiguous(w.Slice(mlx.Slice(shift, 64), mlx.Slice()), false), mlx.DTypeFloat32, 0)
			if err := requireExact(fmt.Sprintf("shift %d", shift), sub, full.Slice(mlx.Slice(), mlx.Slice(shift, 64))); err != nil {
				t.Fatal(err)
			}
		}
	})
}
