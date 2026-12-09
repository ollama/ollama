package inkling2

// Local probe (not for upstream): ZZ_SGEMM=1 times a per-simdgroup staged
// NVFP4 grouped GEMM (each simdgroup dequantizes its own 32 columns into a
// double-buffered half stage and runs matmul2d on 32 routed rows read from
// device memory) against MLX's gather_qmm at prefill shapes.

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

const zzSGEMMHeader = `
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
inline half zz_e2m1(uint c) {
    constexpr half v[8] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h};
    const half m = v[c & 7u];
    return (c & 8u) ? -m : m;
}
inline float zz_e4m3(uint b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    const float v = e == 0 ? float(m) * 0.001953125f : ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return (b & 128u) ? -v : v;
}
`

const zzSGEMMSource = `
using namespace mpp::tensor_ops;
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
const int expert = tiles[3 * t], begin = tiles[3 * t + 1], end = tiles[3 * t + 2];
if (expert < 0) return;
const uint n0 = (threadgroup_position_in_grid.x * SG + sg) * 32;
threadgroup half2 pairs[256];
for (uint i = thread_index_in_threadgroup; i < 256; i += SG * 32) {
    pairs[i] = half2(zz_e2m1(i & 15u), zz_e2m1(i >> 4));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup half stage_all[SG * 2 * 1024];
threadgroup half* stage = stage_all + sg * 2048;
const device uint4* wcol = (const device uint4*)(weight + (ulong(expert) * N + n0 + lane) * (K / 8));
const device ushort* scol = (const device ushort*)(scales + (ulong(expert) * N + n0 + lane) * (K / 16));
auto a = tensor((device half*)(x + ulong(begin) * K), dextents<int, 2>{K, 32}, array<int, 2>{1, K});
constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<1>> op;
tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + 1024, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
auto a0 = a.template slice<32, 32>(0, 0);
auto b0 = bt0.slice<32, 32>(0, 0), b1 = bt1.slice<32, 32>(0, 0);
auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
const uint steps = K / 32;
uint4 w = wcol[0];
uint sc = scol[0];
for (uint s = 0; s < steps; ++s) {
    threadgroup half4* buf = (threadgroup half4*)(stage + (s & 1) * 1024 + lane * 32);
    const half2 s0 = half2(half(zz_e4m3(sc & 255u))), s1 = half2(half(zz_e4m3(sc >> 8)));
    const uint words[4] = {w.x, w.y, w.z, w.w};
    for (uint q = 0; q < 4; ++q) {
        const half2 scale = q < 2 ? s0 : s1;
        const uint v = words[q];
        const half2 p0 = pairs[v & 255u] * scale, p1 = pairs[(v >> 8) & 255u] * scale;
        const half2 p2 = pairs[(v >> 16) & 255u] * scale, p3 = pairs[v >> 24] * scale;
        buf[2 * q] = half4(p0, p1);
        buf[2 * q + 1] = half4(p2, p3);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1 < steps) {
        w = wcol[s + 1];
        sc = scol[s + 1];
    }
    auto as = a.template slice<32, 32>(s * 32, 0);
    if (s & 1) {
        op.run(as, b1, acc);
    } else {
        op.run(as, b0, acc);
    }
}
for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    const int row = begin + int(index[1]);
    if (row < end) {
        out[ulong(row) * N + n0 + uint(index[0])] = bfloat(float(acc[i]));
    }
}
`

var zzSGEMM = mlx.NewKernel(mlx.KernelSpec{
	Name:    "zz_sgemm",
	Inputs:  []string{"x", "weight", "scales", "tiles"},
	Outputs: []string{"out"},
	Metal:   mlx.KernelSource{Header: zzSGEMMHeader, Source: zzSGEMMSource},
})

func zzSGEMMRun(x, weight, scales, tiles *mlx.Array, routes, sgs int) *mlx.Array {
	k, n := x.Dim(1), weight.Dim(1)
	outs, ok := zzSGEMM.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{x, weight, scales, tiles},
		Ints:        []mlx.KernelIntArg{{Name: "N", Value: n}, {Name: "K", Value: k}, {Name: "SG", Value: sgs}},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(routes), int32(n)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{n / 32 * 32, tiles.Dim(0), 1},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		panic("sgemm")
	}
	return outs[0]
}

func TestZZSGEMM(t *testing.T) {
	if os.Getenv("ZZ_SGEMM") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		rng := rand.New(rand.NewPCG(3, 9))
		const experts, topK = 128, 8
		tokens, _ := strconv.Atoi(os.Getenv("ZZ_TOKENS"))
		if tokens == 0 {
			tokens = 1024
		}
		routes := tokens * topK
		ids := make([]int32, routes)
		for i := range ids {
			ids[i] = int32(rng.IntN(experts))
		}
		slices.Sort(ids)
		idArray := mlx.FromValues(ids, routes)
		for _, shape := range [][2]int{{2304, 2304}, {2304, 1152}} {
			n, k := shape[0], shape[1]
			weight, scales := shortGatherBank(rng, "nvfp4", experts, n, k)
			raw := patternArray(mlx.DTypeBFloat16, []int{routes + 32, k}, 0.1, 0.03, 11, 89)
			values, _ := mlx.QuantizeNVFP4Activation4Over6(raw.Reshape(routes+32, 1, 1, k), nvfp4ActivationDenominator)
			xb := values.AsType(mlx.DTypeBFloat16).Reshape(routes+32, k)
			xPad := xb.AsType(mlx.DTypeFloat16)
			x := xb.Slice(mlx.Slice(0, routes), mlx.Slice())
			mlx.Eval(weight, scales, xPad, x, idArray)
			flops := float64(routes) * float64(n) * float64(k) * 2
			timeIt := func(f func() *mlx.Array) float64 {
				var ds []time.Duration
				for rep := range 12 {
					mlx.Scoped(func() {
						st := time.Now()
						var outs []*mlx.Array
						for range 8 {
							outs = append(outs, f())
						}
						mlx.Eval(outs...)
						if rep > 1 {
							ds = append(ds, time.Since(st))
						}
					})
				}
				slices.Sort(ds)
				return ds[len(ds)/2].Seconds() / 8
			}
			ref := func() *mlx.Array {
				return mlx.GatherQMM(x.Reshape(routes, 1, 1, k), weight, scales, nil, nil, idArray.Reshape(routes, 1), true, 16, 4, "nvfp4", nil, true).Reshape(routes, n)
			}
			tr := timeIt(ref)
			fmt.Printf("N %d K %d: mlx gather_qmm %7.1f us  %5.1f TFLOPS\n", n, k, tr*1e6, flops/tr/1e12)
			want := ref().AsType(mlx.DTypeFloat32)
			mlx.Eval(want)
			tiles := zzTilesFor(idArray, experts, 32)
			mlx.Eval(tiles)
			for _, sgs := range []int{1, 2, 4} {
				run := func() *mlx.Array { return zzSGEMMRun(xPad, weight, scales, tiles, routes, sgs) }
				tp := timeIt(run)
				got := run().AsType(mlx.DTypeFloat32)
				d := got.Subtract(want).Abs().Reshape(-1).MaxAxis(0, false)
				m := want.Abs().Reshape(-1).MaxAxis(0, false)
				mlx.Eval(d, m)
				fmt.Printf("   sgemm sg %d: %7.1f us  %5.1f TFLOPS  maxdiff %g (max %g)\n", sgs, tp*1e6, flops/tp/1e12, d.Float(), m.Float())
			}
		}
	})
}
