package inkling2

// Local probe (not for upstream): ZZ_PGEMM=1 compares a tensor-op grouped
// NVFP4 GEMM against MLX's gather_qmm at prefill shapes.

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

var zzPGEMM = mlx.NewKernel(mlx.KernelSpec{
	Name:    "zz_pgemm",
	Inputs:  []string{"x", "weight", "scales", "tiles"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: `
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
`, Source: `
using dims = dextents<int, 2>;
using strides = array<int, 2>;
using namespace mpp::tensor_ops;
constexpr int SN = BN / 4;
const uint t = threadgroup_position_in_grid.y;
const int expert = tiles[3 * t], begin = tiles[3 * t + 1], end = tiles[3 * t + 2];
if (expert < 0) return;
const uint n0 = threadgroup_position_in_grid.x * BN;
const uint worker = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
constexpr int FWORDS = BM * BN > (BM * BK + BN * BK) / 2 ? BM * BN : (BM * BK + BN * BK) / 2;
threadgroup float fsmem[FWORDS];
threadgroup bfloat* smem = reinterpret_cast<threadgroup bfloat*>(fsmem);
threadgroup bfloat* xs = smem;
threadgroup bfloat* ws = smem + BM * BK;
using tin = tensor<threadgroup bfloat, dims, tensor_inline>;
constexpr matmul2d_descriptor shape(BM, SN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> mm;
auto acc = mm.template get_destination_cooperative_tensor<tin, tin, float>();
for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
const device uint* wbase = weight + (ulong(expert) * N + n0) * (K / 8);
const device uchar* sbase = scales + (ulong(expert) * N + n0) * (K / 16);
for (int k = 0; k < K; k += BK) {
    for (uint i = worker; i < BM * BK / 8; i += 128) {
        const int r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        const int row = begin + r;
        vec<bfloat, 8> v;
        for (int j = 0; j < 8; ++j) v[j] = bfloat(0.0f);
        if (row < end) v = *(const device vec<bfloat, 8>*)(x + ulong(row) * K + k + c);
        *(threadgroup vec<bfloat, 8>*)(xs + r * BK + c) = v;
    }
    for (uint i = worker; i < BN * BK / 16; i += 128) {
        const int n = i / (BK / 16), b = i % (BK / 16);
        const device uint* w = wbase + ulong(n) * (K / 8) + (k + b * 16) / 8;
        const float s = e4m3_value(sbase[ulong(n) * (K / 16) + (k + b * 16) / 16]);
        const uint w0 = w[0], w1 = w[1];
        vec<bfloat, 8> lo, hi;
        for (int j = 0; j < 8; ++j) {
            lo[j] = bfloat(e2m1_value((w0 >> (4 * j)) & 15u) * s);
            hi[j] = bfloat(e2m1_value((w1 >> (4 * j)) & 15u) * s);
        }
        *(threadgroup vec<bfloat, 8>*)(ws + n * BK + b * 16) = lo;
        *(threadgroup vec<bfloat, 8>*)(ws + n * BK + b * 16 + 8) = hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tin a(xs, dims(BK, BM), strides{1, BK});
    tin w(ws + sg * SN * BK, dims(BK, SN), strides{1, BK});
    mm.run(a, w, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
tensor<threadgroup float, dims, tensor_inline> res(fsmem + sg * SN, dims(SN, BM), strides{1, BN});
acc.store(res);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = worker; i < BM * BN / 8; i += 128) {
    const int r = i / (BN / 8), c = (i % (BN / 8)) * 8;
    if (begin + r < end) {
        vec<bfloat, 8> v;
        for (int j = 0; j < 8; ++j) v[j] = bfloat(fsmem[r * BN + c + j]);
        *(device vec<bfloat, 8>*)(out + ulong(begin + r) * N + n0 + c) = v;
    }
}
`},
})

const zzE2M1 = `
inline float e2m1_value(uint c) {
    constexpr float table[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return table[c];
}
inline float e4m3_value(uchar b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    const float v = e == 0 ? float(m) * 0.001953125f : ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return (b & 128u) ? -v : v;
}
`

func init() {
	spec := zzPGEMM.Spec()
	spec.Metal.Header += zzE2M1
	zzPGEMM = mlx.NewKernel(spec)
}

func zzPGEMMRun(x, weight, scales, tiles *mlx.Array, bm, bn, bk int) *mlx.Array {
	routes, k := x.Dim(0), x.Dim(1)
	n := weight.Dim(1)
	outs, ok := zzPGEMM.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, tiles},
		Ints: []mlx.KernelIntArg{{Name: "N", Value: n}, {Name: "K", Value: k},
			{Name: "BM", Value: bm}, {Name: "BN", Value: bn}, {Name: "BK", Value: bk}},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(routes), int32(n)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{128 * n / bn, tiles.Dim(0), 1},
		ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		panic("pgemm")
	}
	return outs[0]
}

func zzTilesFor(ids *mlx.Array, experts, tile int) *mlx.Array {
	routes := ids.Size()
	outs, ok := groupedTilesKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{ids.Reshape(routes).AsType(mlx.DTypeInt32), mlx.Scalar(routes)},
		Ints:        []mlx.KernelIntArg{{Name: "Experts", Value: experts}, {Name: "Threads", Value: 256}, {Name: "Tile", Value: tile}},
		Outputs:     []mlx.KernelOutput{{Name: "tiles", Shape: []int32{int32(routes/tile + experts), 3}, DType: mlx.DTypeInt32}},
		Grid:        [3]int{256, 1, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		panic("tiles")
	}
	return outs[0]
}

func TestZZPGEMM(t *testing.T) {
	if os.Getenv("ZZ_PGEMM") == "" {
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
			ids[i] = int32(min(rng.IntN(experts), rng.IntN(experts), rng.IntN(experts)*2))
		}
		slices.Sort(ids)
		idArray := mlx.FromValues(ids, routes)
		for _, shape := range [][2]int{{2304, 2304}, {2304, 1152}} {
			n, k := shape[0], shape[1]
			weight, scales := shortGatherBank(rng, "nvfp4", experts, n, k)
			raw := patternArray(mlx.DTypeBFloat16, []int{routes, k}, 0.1, 0.03, 11, 89)
			values, _ := mlx.QuantizeNVFP4Activation4Over6(raw.Reshape(routes, 1, 1, k), nvfp4ActivationDenominator)
			x := values.AsType(mlx.DTypeBFloat16).Reshape(routes, k)
			mlx.Eval(weight, scales, x, idArray)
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
			want := ref()
			mlx.Eval(want)
			for _, cfg := range [][3]int{{64, 64, 64}} {
				tiles := zzTilesFor(idArray, experts, cfg[0])
				mlx.Eval(tiles)
				run := func() *mlx.Array { return zzPGEMMRun(x, weight, scales, tiles, cfg[0], cfg[1], cfg[2]) }
				tp := timeIt(run)
				got := run()
				d := got.AsType(mlx.DTypeFloat32).Subtract(want.AsType(mlx.DTypeFloat32)).Abs().Reshape(-1).MaxAxis(0, false)
				mlx.Eval(d)
				fmt.Printf("   pgemm bm %d bn %d bk %d: %7.1f us  %5.1f TFLOPS  maxdiff %g\n", cfg[0], cfg[1], cfg[2], tp*1e6, flops/tp/1e12, d.Float())
			}
		}
	})
}
