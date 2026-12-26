package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// requireRowsMatchAlone checks that every row of an n-row launch equals that
// row's one-row launch, for n from 1 to the rows of x: a verification row
// then matches its decode whatever rows share its tile.
func requireRowsMatchAlone(t *mlxtest.T, label string, x *mlx.Array, product func(x *mlx.Array) *mlx.Array) {
	t.Helper()
	alone := make([]*mlx.Array, x.Dim(0))
	for m := range alone {
		alone[m] = product(x.Slice(mlx.Slice(m, m+1), mlx.Slice()))
		if alone[m] == nil {
			t.Fatalf("%s: one-row launch declined", label)
		}
	}
	for rows := 1; rows <= x.Dim(0); rows++ {
		all := product(x.Slice(mlx.Slice(0, rows), mlx.Slice()))
		if all == nil {
			t.Fatalf("%s: %d-row launch declined", label, rows)
		}
		for m := range rows {
			if err := requireExact(fmt.Sprintf("%s rows=%d row %d", label, rows, m), all.Slice(mlx.Slice(m, m+1), mlx.Slice()), alone[m]); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestShortProductsRowsMatchAlone(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		rng := rand.New(rand.NewPCG(37, 41))
		const width, columns = 2304, 2304
		x := draftTestValues(rng, 1, shortMatmulRows, width)
		mlx.Scoped(func() {
			w := draftTestValues(rng, 0.02, columns, width)
			requireRowsMatchAlone(t, "bf16", x, func(x *mlx.Array) *mlx.Array { return shortMatmul(x, w) })
			// The fused convolution mixes rows; its product must not.
			const taps = 4
			state := draftTestValues(rng, 1, 1, taps-1, columns)
			conv := draftTestValues(rng, 0.5, taps, columns)
			requireRowsMatchAlone(t, "project conv", x, func(x *mlx.Array) *mlx.Array {
				_, product, _ := projectConv(x, w, nil, nil, state, conv, nil, 1, mlx.DTypeBFloat16)
				if product == nil {
					return nil
				}
				return product.Reshape(x.Dim(0), columns)
			})
		})
		mlx.Scoped(func() {
			// Vocabulary-sized products take several columns per SIMD group,
			// and up to vocabularyRows rows.
			w := draftTestValues(rng, 0.02, 40000, width)
			x := draftTestValues(rng, 1, vocabularyRows, width)
			requireRowsMatchAlone(t, "capped vocabulary", x, func(x *mlx.Array) *mlx.Array { return shortMatmulSoftcap(x, w, 30) })
			requireRowsMatchAlone(t, "vocabulary", x, func(x *mlx.Array) *mlx.Array { return shortMatmulSoftcap(x, w, 0) })
		})
		mlx.Scoped(func() {
			q8 := newQ8Linear(draftTestValues(rng, 0.02, columns, 3072))
			x := draftTestValues(rng, 1, shortMatmulRows, 3072)
			requireRowsMatchAlone(t, "q8", x, func(x *mlx.Array) *mlx.Array { return shortMatmulQ8(x, q8.Weight, q8.Scales, q8.Biases) })
		})
		mlx.Scoped(func() {
			// Three groups' rows side by side, as the stacked attention
			// projections read them; one row is [3, width].
			q8 := newQ8Linear(draftTestValues(rng, 0.02, 5120, width))
			w := draftTestValues(rng, 0.02, 5120, width)
			grouped := draftTestValues(rng, 1, shortMatmulRows, 3*width)
			ends := [2]int{3072, 4096}
			for _, tc := range []struct {
				label                string
				weight, scales, bias *mlx.Array
			}{{"grouped bf16", w, nil, nil}, {"grouped q8", q8.Weight, q8.Scales, q8.Biases}} {
				requireRowsMatchAlone(t, tc.label, grouped, func(x *mlx.Array) *mlx.Array {
					rows := x.Dim(0)
					return groupedShortMatmul(x, rows, 3*width, width, ends, tc.weight, tc.scales, tc.bias, nil, 0)
				})
			}
		})
	})
}
