package cache

import (
	"fmt"
	"slices"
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
// dimension of one, along that dimension: mlx.Concatenate(rows, 0). Where
// Metal can run it, up to maxStackRows rows join in one launch rather than a
// copy per row.
func stackRows(rows []*mlx.Array) *mlx.Array {
	if len(rows) == 1 {
		return rows[0]
	}
	if out, ok := stackRowsMetal(rows); ok {
		return out
	}
	return mlx.Concatenate(rows, 0)
}

func stackRowsMetal(rows []*mlx.Array) (*mlx.Array, bool) {
	n := len(rows)
	if n < 2 || n > maxStackRows || !mlx.MetalIsAvailable() {
		return nil, false
	}
	first := rows[0]
	dims, dtype, size := first.Dims(), first.DType(), first.Size()
	if len(dims) == 0 || dims[0] != 1 || size == 0 {
		return nil, false
	}
	for _, r := range rows[1:] {
		if r.DType() != dtype || !slices.Equal(r.Dims(), dims) {
			return nil, false
		}
	}
	stackKernelsOnce.Do(buildStackKernels)
	shape := make([]int32, len(dims))
	for i, d := range dims {
		shape[i] = int32(d)
	}
	shape[0] = int32(n)
	out, ok := stackKernels[n].ApplyMetal(mlx.KernelLaunch{
		Inputs:      rows,
		Ints:        []mlx.KernelIntArg{{Name: "Size", Value: size}},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: shape, DType: dtype}},
		Grid:        [3]int{size, n, 1},
		ThreadGroup: [3]int{min(256, size), 1, 1},
	})
	if !ok {
		return nil, false
	}
	return out[0], true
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
