package inkling2

// Local probe (not for upstream): ZZ_EMPTYTG=1 times chains of dependent
// launches whose threadgroups mostly return at once, as the expert kernels'
// non-leader routes do.

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

var zzEmptyKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "zz_empty_tg",
	Inputs:  []string{"prev", "ids"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
const uint y = threadgroup_position_in_grid.y;
if (ids[y] != 0) return;
if (thread_index_in_threadgroup == 0 && threadgroup_position_in_grid.x == 0) out[0] = prev[0] + 1.0f;
`},
})

func TestZZEmptyTG(t *testing.T) {
	if os.Getenv("ZZ_EMPTYTG") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		for _, shape := range [][2]int{{144, 128}, {144, 64}, {144, 48}, {72, 128}, {72, 48}, {144, 1}, {1, 1}} {
			x, y := shape[0], shape[1]
			ids := make([]int32, y)
			for i := 1; i < y; i++ {
				ids[i] = 1
			}
			idArr := mlx.FromValues(ids, y)
			mlx.Eval(idArr)
			var ds []time.Duration
			for rep := 0; rep < 15; rep++ {
				mlx.Scoped(func() {
					prev := mlx.FromValue(float32(0)).Reshape(1)
					mlx.Eval(prev)
					st := time.Now()
					for range 44 {
						out, _ := zzEmptyKernel.ApplyMetal(mlx.KernelLaunch{
							Inputs:      []*mlx.Array{prev, idArr},
							Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{1}, DType: mlx.DTypeFloat32}},
							Grid:        [3]int{x * 128, y, 1},
							ThreadGroup: [3]int{128, 1, 1},
						})
						prev = out[0]
					}
					mlx.Eval(prev)
					ds = append(ds, time.Since(st))
				})
			}
			slices.Sort(ds)
			fmt.Printf("grid %3d x %3d = %5d TGs: 44 dependent launches %.1f us each\n", x, y, x*y, ds[len(ds)/2].Seconds()*1e6/44)
		}
	})
}
