package inkling2

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// checkRouterTopKFused runs the fused router launch and the two-launch
// path it replaces (the short matmul plus routeSigmoidTopK) on the same
// inputs, and fails unless the indices and weights match bit for bit.
func checkRouterTopKFused(t *mlxtest.T, name string, x, router, bias *mlx.Array, topK int, scale float32) {
	t.Helper()
	fusedIDs, fusedWeights := routerTopKFused(x, router, bias, topK, scale)
	if fusedIDs == nil {
		t.Fatalf("%s: the fused launch declined", name)
	}
	logits := shortMatmul(x, router)
	if logits == nil {
		t.Fatalf("%s: the short matmul declined", name)
	}
	stockIDs, stockWeights := routeSigmoidTopK(logits, bias, topK, scale)
	if stockIDs == nil {
		t.Fatalf("%s: the selection kernel declined", name)
	}
	got, want := fusedIDs.AsType(mlx.DTypeInt32).Ints(), stockIDs.AsType(mlx.DTypeInt32).Ints()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s: index %d = %d, want %d", name, i, got[i], want[i])
		}
	}
	gotW, wantW := fusedWeights.Floats(), stockWeights.Floats()
	for i := range wantW {
		if gotW[i] != wantW[i] {
			t.Fatalf("%s: weight %d = %v, want %v", name, i, gotW[i], wantW[i])
		}
	}
}

// TestRouterTopKFusedMatchesTwoLaunch covers, through the fused launch,
// the cases TestRouteSigmoidTopK covers for the selection alone: NaN
// logits, heavy ties, underflowed gates and expert counts that are no
// multiple of 32. The router values are built in Go so the cases land
// exactly where the selection kernel changes behavior.
func TestRouterTopKFusedMatchesTwoLaunch(t *testing.T) {
	const width = 256
	lattice := func(i int, bias, step float32, stride, modulus int) float32 {
		center := modulus / 2
		return bias + float32((i*stride)%modulus-center)*step
	}
	rows := func(n int) *mlx.Array {
		values := make([]float32, n*width)
		for i := range values {
			values[i] = lattice(i, 0.5, 0.01, 11, 89)
		}
		return mlx.FromValues(values, n, width).AsType(mlx.DTypeBFloat16)
	}
	for _, tc := range []struct {
		name    string
		n       int
		experts int
		topK    int
		bias    bool
		router  func(expert, column int) float32
		scale   float32
	}{
		{"pattern with bias", 3, 128, 8, true, func(e, c int) float32 {
			return lattice(e*width+c, 0, 0.05, 37, 101)
		}, 2.5},
		{"experts no multiple of 32", 1, 72, 4, false, func(e, c int) float32 {
			return lattice(e*width+c, 0, 0.05, 13, 61)
		}, 1},
		{"eight rows", 8, 256, 6, false, func(e, c int) float32 {
			return lattice(e*width+c, 0, 0.05, 7, 97)
		}, 1},
		{"NaN logits", 2, 128, 8, false, func(e, c int) float32 {
			if e == 3 || e == 5 {
				return float32(math.NaN())
			}
			return lattice(e*width+c, 0, 0.05, 37, 101)
		}, 1},
		{"tied experts", 5, 72, 8, false, func(e, c int) float32 {
			return lattice(c, 0, 0.05, 37, 101) // every expert row identical
		}, 1},
		{"underflowed gates", 2, 128, 8, false, func(e, c int) float32 {
			return -0.8 + lattice(e*width+c, 0, 0.02, 3, 61)
		}, 2},
		{"tied underflowed gates", 2, 16, 8, false, func(e, c int) float32 {
			return -100.0 / width // every logit exactly -100, every gate underflows
		}, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				values := make([]float32, tc.experts*width)
				for e := range tc.experts {
					for c := range width {
						values[e*width+c] = tc.router(e, c)
					}
				}
				router := mlx.FromValues(values, tc.experts, width)
				var bias *mlx.Array
				if tc.bias {
					biasValues := make([]float32, tc.experts)
					for e := range tc.experts {
						biasValues[e] = lattice(e, 0, 0.001, 11, 29)
					}
					bias = mlx.FromValues(biasValues, tc.experts)
				}
				checkRouterTopKFused(t, tc.name, rows(tc.n), router, bias, tc.topK, tc.scale)
			})
		})
	}
}
