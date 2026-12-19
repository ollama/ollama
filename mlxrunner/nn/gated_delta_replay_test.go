package nn

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// sameBits reports whether two float32 arrays hold identical bits, so a
// comparison fails on the smallest difference and never on a NaN.
func sameBits(a, b *mlx.Array) bool {
	x, y := a.Floats(), b.Floats()
	if len(x) != len(y) {
		return false
	}
	for i := range x {
		if math.Float32bits(x[i]) != math.Float32bits(y[i]) {
			return false
		}
	}
	return true
}

// wave fills a tensor with a smooth deterministic pattern, so neighboring
// rows differ enough that a scan over the wrong rows shows.
func wave(shape ...int) *mlx.Array {
	n := 1
	for _, d := range shape {
		n *= d
	}
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32(math.Sin(float64(i) * 0.37))
	}
	return mlx.FromValues(vals, shape...)
}

// TestGatedDeltaReplaySingleRowMatchesMasked pins the single-row replay on
// the masked scan it stands in for: on Qwen3.5's head geometry, with either
// decay mode, every interior boundary must resolve to the same bits. The
// lengths cover a block draft's round and a deeper draft whose forward
// outgrows the fused scan.
func TestGatedDeltaReplaySingleRowMatchesMasked(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const Hk, Dk, Hv, Dv = 16, 128, 32, 128
		for _, L := range []int{9, 13} {
			packed := wave(1, L, 2*Hk*Dk+Hv*Dv).AsType(mlx.DTypeBFloat16)
			ba := wave(1, L, 2*Hv).AsType(mlx.DTypeBFloat16)
			dtBias := wave(Hv).AsType(mlx.DTypeBFloat16)
			aExp := wave(Hv).Multiply(mlx.FromValue(float32(0.25))).Add(mlx.FromValue(float32(0.3)))
			prior := wave(1, Hv, Dv, Dk).Multiply(mlx.FromValue(float32(0.1)))
			for _, precise := range []bool{false, true} {
				r := GatedDeltaReplay{
					Packed: packed, BA: ba, DtBias: dtBias, AExp: aExp, Prior: prior,
					ValidLengths: []int32{int32(L)}, PreciseDecay: precise,
				}
				for n := 1; n < L; n++ {
					got := r.Replay([]int32{int32(n)})
					_, want := r.run(paddingMask(&batch.Batch{SeqQueryLens: []int32{int32(n)}}, int32(L)))
					if !sameBits(got, want) {
						t.Fatalf("length %d, precise=%t, prefix %d: the single-row replay differs from the masked scan", L, precise, n)
					}
				}
			}
		}
	})
}
