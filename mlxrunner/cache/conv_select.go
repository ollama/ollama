package cache

import (
	"fmt"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// convSelectSlots is how many layers one selection launch serves. Each layer
// binds two strided inputs (four buffers) and one output, the offsets one
// more (host-made, so contiguous and read without strides), and Metal allows
// 31 buffers.
const convSelectSlots = 6

// convSelectNames are each launch slot's argument names.
var convSelectNames = func() (names [convSelectSlots]struct{ tail, width, state string }) {
	for i := range names {
		names[i].tail, names[i].width, names[i].state = fmt.Sprintf("Tail%d", i), fmt.Sprintf("Width%d", i), fmt.Sprintf("state%d", i)
	}
	return names
}()

// convSelectKernels[n] gathers n layers' convolution states after each row's
// accepted inputs: the tail rows of [prior; x] that start at the row's
// offset. Grid z selects the layer. It copies values, so a selected state
// equals the one a split capture would hold.
var convSelectKernels = sync.OnceValue(func() [convSelectSlots + 1]*mlx.Kernel {
	var kernels [convSelectSlots + 1]*mlx.Kernel
	for n := 1; n <= convSelectSlots; n++ {
		inputs := []string{"offsets"}
		var outputs []string
		var b strings.Builder
		b.WriteString(`
uint d = thread_position_in_grid.x;
uint y = thread_position_in_grid.y;
uint slot = thread_position_in_grid.z;
#define CONV_SELECT(prior, x, state, Tail, Width) \
	if (d < Width && y < Rows * Tail) { \
		uint t = y % Tail, r = y / Tail; \
		long p = long(offsets[r]) + long(t); \
		state[(r * Tail + t) * Width + d] = p < Tail ? \
			prior[r * prior##_strides[0] + p * prior##_strides[1] + d * prior##_strides[2]] : \
			x[r * x##_strides[0] + (p - Tail) * x##_strides[1] + d * x##_strides[2]]; \
	}
`)
		for i := range n {
			inputs = append(inputs, fmt.Sprintf("prior%d", i), fmt.Sprintf("x%d", i))
			outputs = append(outputs, fmt.Sprintf("state%d", i))
			fmt.Fprintf(&b, "if (slot == %d) { CONV_SELECT(prior%d, x%d, state%d, Tail%d, Width%d) }\n", i, i, i, i, i, i)
			// Name each binding's strides so the kernel receives them.
			fmt.Fprintf(&b, "// prior%d_strides x%d_strides\n", i, i)
		}
		kernels[n] = mlx.NewKernel(mlx.KernelSpec{
			Name:    fmt.Sprintf("cache_conv_select%d", n),
			Inputs:  inputs,
			Outputs: outputs,
			Strided: true,
			Metal:   mlx.KernelSource{Source: b.String()},
		})
	}
	return kernels
})

// selectConvStates returns, for each layer i, [rows, tail, width] states
// whose row r is taken from [prior[i]; x[i]] at offsets[r], or nil when the
// kernels cannot run.
func selectConvStates(prior, x []*mlx.Array, offsets []int32) []*mlx.Array {
	rows := len(offsets)
	positions := mlx.FromValues(offsets, rows)
	out := make([]*mlx.Array, 0, len(prior))
	for start := 0; start < len(prior); start += convSelectSlots {
		end := min(start+convSelectSlots, len(prior))
		n := end - start
		launch := mlx.KernelLaunch{
			Inputs: []*mlx.Array{positions},
			Ints:   []mlx.KernelIntArg{{Name: "Rows", Value: rows}},
		}
		width, height := 0, 0
		for i := range n {
			p, v := prior[start+i], x[start+i]
			tail, w := p.Dim(1), p.Dim(2)
			launch.Inputs = append(launch.Inputs, p, v)
			name := convSelectNames[i]
			launch.Ints = append(launch.Ints, mlx.KernelIntArg{Name: name.tail, Value: tail}, mlx.KernelIntArg{Name: name.width, Value: w})
			launch.Outputs = append(launch.Outputs, mlx.KernelOutput{Name: name.state, Shape: []int32{int32(rows), int32(tail), int32(w)}, DType: p.DType()})
			width, height = max(width, w), max(height, rows*tail)
		}
		threads := min(256, width)
		launch.Grid = [3]int{(width + threads - 1) / threads * threads, height, n}
		launch.ThreadGroup = [3]int{threads, 1, 1}
		states, ok := convSelectKernels()[n].ApplyMetal(launch)
		if !ok {
			return nil
		}
		out = append(out, states...)
	}
	return out
}

// sliceConvStates is selectConvStates with ordinary slicing, one copy per row
// and layer, for when the kernels cannot run.
func sliceConvStates(prior, x []*mlx.Array, offsets []int32) []*mlx.Array {
	out := make([]*mlx.Array, len(prior))
	for l := range prior {
		window := mlx.Concatenate([]*mlx.Array{prior[l], x[l]}, 1)
		tail := prior[l].Dim(1)
		rows := make([]*mlx.Array, len(offsets))
		for r, offset := range offsets {
			p := int(offset)
			rows[r] = window.Slice(mlx.Slice(r, r+1), mlx.Slice(p, p+tail), mlx.Slice())
		}
		out[l] = mlx.Concatenate(rows, 0)
	}
	return out
}
