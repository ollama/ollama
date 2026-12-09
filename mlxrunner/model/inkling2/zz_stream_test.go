package inkling2

// Local probe (not for upstream): ZZ_STREAM=1 times chained launches that
// only stream an expert block's weight bytes, the floor for the products.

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

// Each threadgroup sums the words of Rows consecutive channel rows of the
// selected experts; dep carries the chain.
var zzStream = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_stream",
	Inputs: []string{"weight", "ids", "dep"}, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\nusing namespace metal;\n", Source: `
const uint e = uint(ids[threadgroup_position_in_grid.y]) + uint(dep[0] > 1e30f);
const uint words = weight_shape[1] * weight_shape[2];
const device uint4* base = (const device uint4*)(weight + ulong(e) * words);
const uint per = words / 4 / threadgroups_per_grid.x;
const uint start = threadgroup_position_in_grid.x * per;
uint acc = 0;
for (uint i = thread_index_in_threadgroup; i < per; i += threads_per_threadgroup.x) {
    uint4 v = base[start + i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
}
acc = simd_xor(acc);
if (thread_index_in_simdgroup == 0) out[threadgroup_position_in_grid.y * threadgroups_per_grid.x + threadgroup_position_in_grid.x] = float(acc & 1);
`},
})

func TestZZStream(t *testing.T) {
	if os.Getenv("ZZ_STREAM") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		gw, _ := shortGatherBank(r, "nvfp4", 128, 2304, 2304)
		dw, _ := shortGatherBank(r, "nvfp4", 128, 2304, 1152)
		mlx.Eval(gw, dw)
		for _, experts := range []int{8, 16, 24, 32, 48} {
			const L = 44
			var idss []*mlx.Array
			for range L {
				p := r.Perm(128)[:experts]
				ids := make([]int32, experts)
				for i := range ids {
					ids[i] = int32(p[i])
				}
				a := mlx.FromValues(ids, experts)
				mlx.Eval(a)
				idss = append(idss, a)
			}
			for _, tgs := range []int{64, 144, 288} {
				for _, threads := range []int{128, 256} {
					launch := func(w, ids, dep *mlx.Array) *mlx.Array {
						out, ok := zzStream.ApplyMetal(mlx.KernelLaunch{
							Inputs:  []*mlx.Array{w, ids, dep},
							Outputs: []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(experts * tgs)}, DType: mlx.DTypeFloat32}},
							Grid:    [3]int{tgs * threads, experts, 1}, ThreadGroup: [3]int{threads, 1, 1},
						})
						if !ok {
							t.Fatal("launch")
						}
						return out[0]
					}
					var ds []time.Duration
					for rep := 0; rep < 11; rep++ {
						mlx.Scoped(func() {
							st := time.Now()
							dep := mlx.FromValues([]float32{0}, 1)
							for _, ids := range idss {
								dep = launch(gw, ids, dep)
								dep = launch(dw, ids, dep)
							}
							mlx.Eval(dep)
							ds = append(ds, time.Since(st))
						})
					}
					slices.Sort(ds)
					us := ds[5].Seconds() * 1e6 / L
					bytes := float64(experts) * 2304 * 2304 * 1.5 / 2
					fmt.Printf("experts=%2d tgs/expert=%3d threads=%3d: %.1f us per gate+down (%.0f GB/s)\n", experts, tgs, threads, us, bytes/us/1e3)
				}
			}
		}
	})
}

// TestZZStreamRaw times one launch over many experts' bytes, and a chain of
// launches of each size, to separate raw bandwidth from per-launch ramp.
func TestZZStreamRaw(t *testing.T) {
	if os.Getenv("ZZ_STREAM") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		gw, _ := shortGatherBank(r, "nvfp4", 128, 2304, 2304)
		mlx.Eval(gw)
		for _, experts := range []int{8, 22, 32, 64, 128} {
			ids := make([]int32, experts)
			for i := range ids {
				ids[i] = int32(i)
			}
			a := mlx.FromValues(ids, experts)
			mlx.Eval(a)
			for _, tgs := range []int{36, 72, 144} {
				for _, threads := range []int{256, 512, 1024} {
					launch := func(dep *mlx.Array) *mlx.Array {
						out, ok := zzStream.ApplyMetal(mlx.KernelLaunch{
							Inputs:  []*mlx.Array{gw, a, dep},
							Outputs: []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(experts * tgs)}, DType: mlx.DTypeFloat32}},
							Grid:    [3]int{tgs * threads, experts, 1}, ThreadGroup: [3]int{threads, 1, 1},
						})
						if !ok {
							t.Fatal("launch")
						}
						return out[0]
					}
					const L = 40
					var ds []time.Duration
					for rep := 0; rep < 9; rep++ {
						mlx.Scoped(func() {
							st := time.Now()
							dep := mlx.FromValues([]float32{0}, 1)
							for range L {
								dep = launch(dep)
							}
							mlx.Eval(dep)
							ds = append(ds, time.Since(st))
						})
					}
					slices.Sort(ds)
					us := ds[4].Seconds() * 1e6 / L
					bytes := float64(experts) * 2304 * 2304 / 2
					fmt.Printf("raw experts=%3d (%5.1f MB) tgs/expert=%3d threads=%4d: %6.1f us/launch (%.0f GB/s)\n", experts, bytes/1e6, tgs, threads, us, bytes/us/1e3)
				}
			}
		}
	})
}

// zzStreamSlice reads a distinct slice of a large buffer per launch.
var zzStreamSlice = mlx.NewKernel(mlx.KernelSpec{
	Name:   "zz_stream_slice",
	Inputs: []string{"buf", "dep"}, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: "#include <metal_stdlib>\nusing namespace metal;\n", Source: `
const ulong base = ulong(Offset) + uint(dep[0] > 1e30f);
const device uint4* p = (const device uint4*)(buf) + base / 4;
const uint per = Words / 4 / threadgroups_per_grid.x;
const uint start = threadgroup_position_in_grid.x * per;
uint acc = 0;
for (uint i = thread_index_in_threadgroup; i < per; i += threads_per_threadgroup.x) {
    uint4 v = p[start + i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
}
acc = simd_xor(acc);
if (thread_index_in_simdgroup == 0) out[threadgroup_position_in_grid.x] = float(acc & 1);
`},
})

// TestZZStreamDRAM chains launches that each read a distinct slice of a
// buffer far larger than the system cache.
func TestZZStreamDRAM(t *testing.T) {
	if os.Getenv("ZZ_STREAM") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		const total = 6 << 30 // bytes
		buf := mlx.Arange(0, float64(total/4), 1, mlx.DTypeUint32)
		mlx.Eval(buf)
		for _, mb := range []int{25, 50, 100, 200, 400} {
			words := mb << 20 / 4
			for _, tgs := range []int{256, 1024, 4096} {
				for _, threads := range []int{256, 1024} {
					n := min(40, total/(mb<<20))
					var ds []time.Duration
					for rep := 0; rep < 7; rep++ {
						mlx.Scoped(func() {
							st := time.Now()
							dep := mlx.FromValues([]float32{0}, 1)
							for i := range n {
								out, ok := zzStreamSlice.ApplyMetal(mlx.KernelLaunch{
									Inputs:  []*mlx.Array{buf, dep},
									Ints:    []mlx.KernelIntArg{{Name: "Offset", Value: i * words}, {Name: "Words", Value: words}},
									Outputs: []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(tgs)}, DType: mlx.DTypeFloat32}},
									Grid:    [3]int{tgs * threads, 1, 1}, ThreadGroup: [3]int{threads, 1, 1},
								})
								if !ok {
									t.Fatal("launch")
								}
								dep = out[0]
							}
							mlx.Eval(dep)
							ds = append(ds, time.Since(st))
						})
					}
					slices.Sort(ds)
					us := ds[3].Seconds() * 1e6 / float64(n)
					fmt.Printf("dram slice=%3d MB launches=%2d tgs=%4d threads=%4d: %7.1f us/launch (%.0f GB/s)\n", mb, n, tgs, threads, us, float64(mb<<20)/us/1e3)
				}
			}
		}
	})
}
