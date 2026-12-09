package inkling2

// Local probe (not for upstream): ZZ_READBW=1 measures streaming read
// bandwidth with a plain vector-load kernel, timed over a chain of launches.

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var zzReadKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "zz_read_bw",
	Inputs:  []string{"src", "prev"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
const uint tid = thread_position_in_grid.x;
const uint n = threads_per_grid.x;
const device uint4* p = (const device uint4*)src;
uint4 a0 = uint4(prev[0]), a1 = 0, a2 = 0, a3 = 0;
uint i = tid;
for (; i + 3 * n < uint(Count); i += 4 * n) { a0 ^= p[i]; a1 ^= p[i + n]; a2 ^= p[i + 2 * n]; a3 ^= p[i + 3 * n]; }
for (; i < uint(Count); i += n) { a0 ^= p[i]; }
uint4 acc = a0 ^ a1 ^ a2 ^ a3;
if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = 1;
if (tid == 0) out[1] = prev[0];
`},
})

func TestZZReadBW(t *testing.T) {
	if os.Getenv("ZZ_READBW") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		for _, mb := range []int{4, 16, 64, 256, 1024} {
			words := mb << 20 >> 2
			var srcs []*mlx.Array
			for i := range 4 {
				s := mlx.Zeros(mlx.DTypeUint32, words).Add(uint32Scalar(uint32(i)))
				mlx.Eval(s)
				srcs = append(srcs, s)
			}
			for _, tgs := range []int{640, 1280, 2560, 5120} {
				var ds []time.Duration
				const chain = 20
				for range 7 {
					mlx.Scoped(func() {
						prev := mlx.Zeros(mlx.DTypeUint32, 2)
						mlx.Eval(prev)
						st := time.Now()
						for c := range chain {
							out, _ := zzReadKernel.ApplyMetal(mlx.KernelLaunch{
								Inputs:      []*mlx.Array{srcs[c%4], prev},
								Ints:        []mlx.KernelIntArg{{Name: "Count", Value: words / 4}},
								Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{2}, DType: mlx.DTypeUint32}},
								Grid:        [3]int{tgs * 256, 1, 1},
								ThreadGroup: [3]int{256, 1, 1},
							})
							prev = out[0]
						}
						mlx.Eval(prev)
						ds = append(ds, time.Since(st))
					})
				}
				slices.Sort(ds)
				d := ds[len(ds)/2].Seconds() / chain
				fmt.Printf("%5d MB tgs %5d: %8.1f us/launch  %5.0f GB/s\n", mb, tgs, d*1e6, float64(mb<<20)/d/1e9)
			}
		}
	})
}
