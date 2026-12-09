package qwen4_exp

import "github.com/ollama/ollama/mlx"

// testPattern builds a deterministic bf16 weight of shape [rows, cols].
func testPattern(rows, cols int, seed float32) *mlx.Array {
	values := make([]float32, rows*cols)
	for i := range values {
		values[i] = float32((int(seed*97)+i*13)%23-11) * .03
	}
	return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
}
