package qwen3_5

// combinePattern is a deterministic, sign-mixed fixture of n values.
func combinePattern(n, seed int, scale float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32((i*seed+13)%97-48) * scale
	}
	return v
}
