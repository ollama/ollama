package nemochonk

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// syntheticBank builds an MXFP4 expert bank of E experts mapping in to out,
// with pseudo-random nibbles and E8M0 scales near 1.
func syntheticBank(experts, in, out int, seed uint32) *expertBank {
	words := make([]uint32, experts*out*in/8)
	for i := range words {
		seed = seed*1664525 + 1013904223
		words[i] = seed
	}
	scales := make([]uint8, experts*out*in/32)
	for i := range scales {
		seed = seed*1664525 + 1013904223
		scales[i] = 122 + uint8(seed>>28)%4
	}
	return &expertBank{
		Weight:    mlx.FromValues(words, experts, out, in/8),
		Scales:    mlx.FromValues(scales, experts, out, in/32),
		GroupSize: 32, Bits: 4, Mode: "mxfp4",
	}
}

// gatherBoth runs a bank's gather over rows token-expert pairs unsorted and
// sorted by expert, returning both outputs in the original row order.
func gatherBoth(bank *expertBank, rows, in, experts int) (unsorted, sorted []float32) {
	xv := make([]float32, rows*in)
	for i := range xv {
		xv[i] = float32(math.Sin(float64(i) * 0.37))
	}
	iv := make([]int32, rows)
	for i := range iv {
		iv[i] = int32((i*7 + i*i) % experts)
	}
	x := mlx.FromValues(xv, rows, 1, 1, in).AsType(mlx.DTypeBFloat16)
	idx := mlx.FromValues(iv, rows, 1)
	want := bank.gather(x, idx, false).AsType(mlx.DTypeFloat32)
	order := mlx.Argsort(mlx.Flatten(idx), 0)
	got := bank.gather(mlx.Take(x, order, 0), mlx.Take(idx, order, 0), true)
	got = mlx.Take(got, mlx.Argsort(order, 0), 0).AsType(mlx.DTypeFloat32)
	mlx.Eval(want, got)
	return want.Floats(), got.Floats()
}

// TestSortedExpertGather compares the sorted MXFP4 gather with the unsorted
// one at the 64-row boundary, for small widths and NemoChonk's W1 and W2.
func TestSortedExpertGather(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const experts = 8
		misaligned := [][2]int{{32, 64}, {64, 32}, {64, 96}, {96, 64}, {768, 800}, {800, 768}}
		aligned := [][2]int{{64, 64}, {128, 256}, {192, 256}}
		nemoChonk := [][2]int{{768, 4096}, {4096, 768}, {1536, 7168}, {7168, 1536}}
		for _, dims := range slices.Concat(misaligned, aligned, nemoChonk) {
			in, out := dims[0], dims[1]
			bank := syntheticBank(experts, in, out, uint32(in*31+out))
			for _, rows := range []int{63, 64, 65} {
				want, got := gatherBoth(bank, rows, in, experts)
				// The sorted kernel accumulates in another order: allow two BF16
				// units in the last place of each output.
				worstULPs, bad := 0.0, 0
				for i := range got {
					if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
						bad++
						continue
					}
					ulp := math.Max(math.Abs(float64(want[i])), 1e-3) / 128
					worstULPs = max(worstULPs, math.Abs(float64(got[i]-want[i]))/ulp)
				}
				label := fmt.Sprintf("%dx%d rows %d", in, out, rows)
				t.Logf("%s: sortable %v, max diff %.2f BF16 ulps, non-finite %d", label, sortableBank(bank), worstULPs, bad)
				if !sortableBank(bank) {
					continue
				}
				if bad > 0 || worstULPs > 2 {
					t.Errorf("%s: sorted gather differs by %.2f BF16 ulps, %d non-finite", label, worstULPs, bad)
				}
			}
		}
	})
}
