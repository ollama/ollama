package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
)

// kernelTailShape is x's shape with its last dimension replaced by last: the
// layout a projection kernel's output takes over its input.
func kernelTailShape(x *mlx.Array, last int) []int32 {
	shape := make([]int32, x.NumDims())
	for i, d := range x.Dims() {
		shape[i] = int32(d)
	}
	shape[len(shape)-1] = int32(last)
	return shape
}
