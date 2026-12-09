package inkling2

// Local probe (not for upstream): ZZ_MINV=1 checks whether prefill-shaped
// products give each row the same bits at 1000 rows and inside 2000/4000.

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestZZMInvariance(t *testing.T) {
	if os.Getenv("ZZ_MINV") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		rng := rand.New(rand.NewPCG(1, 2))
		const n = 1000
		cmp := func(name string, f func(m int) *mlx.Array) {
			base := f(n).AsType(mlx.DTypeFloat32)
			mlx.Eval(base)
			b := base.Floats()
			for _, m := range []int{2000, 4000} {
				big := f(m).AsType(mlx.DTypeFloat32)
				mlx.Eval(big)
				g := big.Floats()[:len(b)]
				d := 0
				for i := range b {
					if math.Float32bits(b[i]) != math.Float32bits(g[i]) {
						d++
					}
				}
				fmt.Printf("%-28s M=%d: %d of %d differ\n", name, m, d, len(b))
			}
		}
		const width = 2304
		xAll := patternArray(mlx.DTypeBFloat16, []int{4000, width}, 0.1, 0.03, 11, 89)
		x := func(m int) *mlx.Array { return xAll.Slice(mlx.Slice(0, m), mlx.Slice()) }
		router := patternArray(mlx.DTypeFloat32, []int{128, width}, 0, 0.02, 7, 97)
		cmp("router fp32 matmul", func(m int) *mlx.Array {
			return (&nn.Linear{Weight: router}).Forward(x(m).AsType(mlx.DTypeFloat32))
		})
		for _, out := range []int{6552, 2304, 1024} {
			w := patternArray(mlx.DTypeBFloat16, []int{out, width}, 0, 0.02, 7, 97)
			q8 := newQ8Linear(w)
			cmp(fmt.Sprintf("q8 product %d", out), func(m int) *mlx.Array { return q8.product(x(m).Reshape(1, m, width)) })
			lin := &nn.Linear{Weight: w}
			cmp(fmt.Sprintf("bf16 linear %d", out), func(m int) *mlx.Array { return projectTarget(lin, x(m).Reshape(1, m, width)) })
		}
		// Sorted NVFP4 expert gather over the first M rows' routes.
		ids := make([]int32, 4000*8)
		for i := range ids {
			ids[i] = int32(rng.IntN(128))
		}
		weight, scales := shortGatherBank(rng, "nvfp4", 128, 2304, width)
		values, _ := mlx.QuantizeNVFP4Activation4Over6(xAll.Reshape(4000, 1, 1, width), nvfp4ActivationDenominator)
		xv := values.AsType(mlx.DTypeBFloat16).Reshape(4000, width)
		cmp("nvfp4 gather sorted", func(m int) *mlx.Array {
			sub := slices.Clone(ids[:m*8])
			order := make([]int32, len(sub))
			for i := range order {
				order[i] = int32(i)
			}
			slices.SortStableFunc(order, func(a, b int32) int { return int(sub[a]) - int(sub[b]) })
			sortedIDs := make([]int32, len(sub))
			rows := make([]int32, len(sub))
			for i, o := range order {
				sortedIDs[i] = sub[o]
				rows[i] = o / 8
			}
			xs := mlx.Take(xv, mlx.FromValues(rows, len(rows)), 0)
			y := mlx.GatherQMM(xs.Reshape(len(rows), 1, 1, width), weight, scales, nil, nil, mlx.FromValues(sortedIDs, len(rows), 1), true, 16, 4, "nvfp4", nil, true).Reshape(len(rows), 2304)
			// Back to route order so rows line up.
			inv := make([]int32, len(order))
			for i, o := range order {
				inv[o] = int32(i)
			}
			return mlx.Take(y, mlx.FromValues(inv, len(inv)), 0)
		})
	})
}
