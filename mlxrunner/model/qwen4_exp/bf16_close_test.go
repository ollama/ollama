package qwen4_exp

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// bf16Floats reads got and want as fp32 values, requiring equal lengths.
func bf16Floats(t *mlxtest.T, label string, got, want *mlx.Array) (gv, wv []float32) {
	t.Helper()
	g, w := got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(g, w)
	gv, wv = g.Floats(), w.Floats()
	if len(gv) != len(wv) {
		t.Fatalf("%s length %d, want %d", label, len(gv), len(wv))
	}
	return gv, wv
}

// requireBF16Close checks got against an fp32 reference within a couple of
// bf16 roundings of the reference's magnitude.
func requireBF16Close(t *mlxtest.T, label string, got, want *mlx.Array) {
	t.Helper()
	gv, wv := bf16Floats(t, label, got, want)
	for i := range wv {
		if d := math.Abs(float64(gv[i] - wv[i])); !(d <= math.Abs(float64(wv[i]))/64+2e-3) {
			t.Fatalf("%s[%d] = %v, want %v", label, i, gv[i], wv[i])
		}
	}
}
