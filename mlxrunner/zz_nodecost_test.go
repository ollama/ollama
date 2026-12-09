package mlxrunner

// Local probe (not for upstream): CPU cost of evaluating graph nodes.
//   NODECOST=1 go test ./mlxrunner -run TestNodeCost -v -count=1

import (
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestNodeCost(t *testing.T) {
	if os.Getenv("NODECOST") == "" {
		t.Skip("NODECOST not set")
	}
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		const n = 2000
		bases := make([]*mlx.Array, 200)
		for i := range bases {
			bases[i] = mlx.Zeros(mlx.DTypeBFloat16, 4, 7, 2304)
		}
		mlx.Eval(bases...)
		run := func(name string, build func(i int) *mlx.Array) {
			var best time.Duration
			for rep := range 6 {
				scope := mlx.NewScope()
				outs := make([]*mlx.Array, n)
				start := time.Now()
				for i := range outs {
					outs[i] = build(i)
					scope.Attach(outs[i])
				}
				built := time.Since(start)
				mlx.Eval(outs...)
				total := time.Since(start)
				if rep == 0 || total < best {
					best = total
				}
				_ = built
				scope.Close()
			}
			t.Logf("%-14s %6.2f us/node (build+eval, best of 6)", name, float64(best.Microseconds())/n)
		}
		run("slice", func(i int) *mlx.Array {
			return bases[i%200].Slice(mlx.Slice(1, 2), mlx.Slice(2, 5), mlx.Slice())
		})
		run("slice2", func(i int) *mlx.Array {
			return bases[i%200].Slice(mlx.Slice(), mlx.Slice(2, 5), mlx.Slice()).Slice(mlx.Slice(1, 2), mlx.Slice(), mlx.Slice())
		})
		run("concat", func(i int) *mlx.Array {
			b := bases[i%200]
			return mlx.Concatenate([]*mlx.Array{b.Slice(mlx.Slice(), mlx.Slice(0, 2), mlx.Slice()), b.Slice(mlx.Slice(), mlx.Slice(3, 4), mlx.Slice())}, 1)
		})
		run("add", func(i int) *mlx.Array {
			b := bases[i%200]
			return b.Add(b)
		})
		run("contig-slice", func(i int) *mlx.Array {
			return mlx.Contiguous(bases[i%200].Slice(mlx.Slice(1, 2), mlx.Slice(2, 5), mlx.Slice()), false)
		})
		k := mlx.NewKernel(mlx.KernelSpec{
			Name:    "zz_nodecost_copy",
			Inputs:  []string{"a", "b"},
			Outputs: []string{"out"},
			Metal: mlx.KernelSource{Source: `
const uint i = thread_position_in_grid.x;
if (i >= Size) return;
out[i] = a[i] + b[i];
`},
		})
		run("kernel", func(i int) *mlx.Array {
			b := bases[i%200]
			out, _ := k.ApplyMetal(mlx.KernelLaunch{
				Inputs:      []*mlx.Array{b, bases[(i+1)%200]},
				Ints:        []mlx.KernelIntArg{{Name: "Size", Value: b.Size()}},
				Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{4, 7, 2304}, DType: b.DType()}},
				Grid:        [3]int{b.Size(), 1, 1},
				ThreadGroup: [3]int{256, 1, 1},
			})
			return out[0]
		})
		run("kernel-view", func(i int) *mlx.Array {
			b := bases[i%200].Slice(mlx.Slice(1, 2), mlx.Slice(), mlx.Slice())
			out, _ := k.ApplyMetal(mlx.KernelLaunch{
				Inputs:      []*mlx.Array{b, b},
				Ints:        []mlx.KernelIntArg{{Name: "Size", Value: b.Size()}},
				Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{1, 7, 2304}, DType: b.DType()}},
				Grid:        [3]int{b.Size(), 1, 1},
				ThreadGroup: [3]int{256, 1, 1},
			})
			return out[0]
		})
		run("sliceupdate", func(i int) *mlx.Array {
			b := mlx.Zeros(mlx.DTypeBFloat16, 1, 8, 64, 128)
			return b.SliceUpdate(mlx.Zeros(mlx.DTypeBFloat16, 1, 8, 1, 128), mlx.Slice(), mlx.Slice(), mlx.Slice(5, 6), mlx.Slice())
		})
		run("zeros", func(i int) *mlx.Array {
			return mlx.Zeros(mlx.DTypeBFloat16, 1, 8, 64, 128)
		})
		// Streaming-read floor: a chain of dependent launches, each reading a
		// weight of the given size once (uint4 loads) and reducing it.
		rd := mlx.NewKernel(mlx.KernelSpec{
			Name:    "zz_stream_read",
			Inputs:  []string{"w", "prev"},
			Outputs: []string{"out"},
			Metal: mlx.KernelSource{Source: `
const uint tid = thread_position_in_grid.x, n = threads_per_grid.x;
const device uint4* p = (const device uint4*)w;
uint4 acc = uint4(prev[0]);
for (uint i = tid; i < Words; i += n) acc ^= p[i];
uint v = acc.x ^ acc.y ^ acc.z ^ acc.w;
v = simd_sum(v);
if (thread_index_in_simdgroup == 0) out[tid / 32] = v;
`},
		})
		// Tiny kernels: a dependent chain vs independent launches.
		for _, dep := range []bool{true, false} {
			var best time.Duration
			for rep := range 5 {
				scope := mlx.NewScope()
				w := mlx.Zeros(mlx.DTypeUint32, 4096)
				first := mlx.Zeros(mlx.DTypeUint32, 64)
				scope.Attach(w, first)
				mlx.Eval(w, first)
				prev := first
				var outs []*mlx.Array
				start := time.Now()
				const chain = 400
				for range chain {
					in := first
					if dep {
						in = prev
					}
					out, _ := rd.ApplyMetal(mlx.KernelLaunch{
						Inputs:      []*mlx.Array{w, in},
						Ints:        []mlx.KernelIntArg{{Name: "Words", Value: 1024}},
						Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{64}, DType: mlx.DTypeUint32}},
						Grid:        [3]int{2048, 1, 1},
						ThreadGroup: [3]int{256, 1, 1},
					})
					prev = out[0]
					scope.Attach(prev)
					outs = append(outs, prev)
				}
				mlx.Eval(outs...)
				d := time.Since(start) / chain
				if rep == 0 || d < best {
					best = d
				}
				scope.Close()
			}
			t.Logf("tiny dependent=%v: %.2f us/launch", dep, float64(best.Nanoseconds())/1e3)
		}
		for _, mb := range []int{21, 8, 1} {
			words := mb << 20 / 16
			w := mlx.Zeros(mlx.DTypeUint32, words*4)
			mlx.Eval(w)
			for _, tgs := range []int{80, 160, 320, 640, 1280} {
				var best time.Duration
				for rep := range 5 {
					scope := mlx.NewScope()
					prev := mlx.Zeros(mlx.DTypeUint32, tgs*256/32)
					scope.Attach(prev)
					mlx.Eval(prev)
					start := time.Now()
					const chain = 48
					for range chain {
						out, _ := rd.ApplyMetal(mlx.KernelLaunch{
							Inputs:      []*mlx.Array{w, prev},
							Ints:        []mlx.KernelIntArg{{Name: "Words", Value: words}},
							Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{int32(tgs * 256 / 32)}, DType: mlx.DTypeUint32}},
							Grid:        [3]int{tgs * 256, 1, 1},
							ThreadGroup: [3]int{256, 1, 1},
						})
						prev = out[0]
						scope.Attach(prev)
					}
					mlx.Eval(prev)
					d := time.Since(start) / chain
					if rep == 0 || d < best {
						best = d
					}
					scope.Close()
				}
				t.Logf("stream %2d MB, %4d TGs: %6.1f us/launch (%.0f GB/s)", mb, tgs, float64(best.Nanoseconds())/1e3, float64(words*16)/best.Seconds()/1e9)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
