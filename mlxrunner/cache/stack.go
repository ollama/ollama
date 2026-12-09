package cache

import (
	"fmt"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// maxStackRows is the most rows one stacking launch joins.
const maxStackRows = 8

var (
	stackKernelsOnce sync.Once
	stackKernels     [maxStackRows + 1]*mlx.Kernel
)

// stackRows joins arrays of one shape and dtype, each with a leading
// dimension of one, along that dimension: mlx.Concatenate(rows, 0), in one
// launch rather than a copy per row where Metal can run it.
func stackRows(rows []*mlx.Array) *mlx.Array {
	if len(rows) == 1 {
		return rows[0]
	}
	if n := len(rows); n >= 2 && n <= maxStackRows && mlx.MetalIsAvailable() {
		first := rows[0]
		same := first.NumDims() >= 1 && first.Dim(0) == 1
		for _, r := range rows[1:] {
			same = same && r.DType() == first.DType() && slicesEqual(r.Dims(), first.Dims())
		}
		if size := first.Size(); same && size > 0 {
			stackKernelsOnce.Do(buildStackKernels)
			shape := make([]int32, first.NumDims())
			for i, d := range first.Dims() {
				shape[i] = int32(d)
			}
			shape[0] = int32(n)
			out, ok := stackKernels[n].ApplyMetal(mlx.KernelLaunch{
				Inputs:      rows,
				Ints:        []mlx.KernelIntArg{{Name: "Size", Value: size}},
				Outputs:     []mlx.KernelOutput{{Name: "out", Shape: shape, DType: first.DType()}},
				Grid:        [3]int{size, n, 1},
				ThreadGroup: [3]int{min(256, size), 1, 1},
			})
			if ok {
				return out[0]
			}
		}
	}
	return mlx.Concatenate(rows, 0)
}

func slicesEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func buildStackKernels() {
	for n := 2; n <= maxStackRows; n++ {
		inputs := make([]string, n)
		var cases strings.Builder
		for r := range n {
			inputs[r] = fmt.Sprintf("in%d", r)
			fmt.Fprintf(&cases, "case %d: out[size_t(%d) * Size + i] = in%d[i]; break;\n", r, r, r)
		}
		stackKernels[n] = mlx.NewKernel(mlx.KernelSpec{
			Name:    fmt.Sprintf("cache_stack_rows%d", n),
			Inputs:  inputs,
			Outputs: []string{"out"},
			Metal: mlx.KernelSource{Source: `
const uint i = thread_position_in_grid.x, r = thread_position_in_grid.y;
if (i >= Size) return;
switch (r) {
` + cases.String() + `}
`},
		})
	}
}
