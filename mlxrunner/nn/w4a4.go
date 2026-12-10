package nn

import "github.com/ollama/ollama/mlx"

// Below this many rows, quantizing the activations costs more than FP4 tensor
// cores save.
const w4a4MinM = 128

// W4A4Linears counts the linears reachable from v that run qqmm for batches of
// at least w4a4MinM rows.
func W4A4Linears(v any) int {
	n := 0
	for _, ql := range mlx.Reachable[QuantizedLinear](v) {
		if ql.w4a4() {
			n++
		}
	}
	return n
}
