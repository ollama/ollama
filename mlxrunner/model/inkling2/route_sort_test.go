package inkling2

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRouteSortMatchesStableArgsort(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		rng := rand.New(rand.NewPCG(5, 7))
		for _, tc := range []struct{ routes, experts int }{{1, 128}, {33, 128}, {1000, 128}, {8192, 128}, {16384, 128}, {5000, 96}, {3000, 4}} {
			ids := make([]uint32, tc.routes)
			for i := range ids {
				// Skewed IDs so experts repeat within SIMD groups.
				ids[i] = uint32(min(rng.IntN(tc.experts), rng.IntN(tc.experts)))
			}
			want := make([]uint32, tc.routes)
			for i := range want {
				want[i] = uint32(i)
			}
			slices.SortStableFunc(want, func(a, b uint32) int { return int(ids[a]) - int(ids[b]) })
			order, inverse := routeSort(mlx.FromValues(ids, tc.routes), tc.experts)
			mlx.Eval(order, inverse)
			gotOrder, gotInverse := u32s(order), u32s(inverse)
			if !slices.Equal(gotOrder, want) {
				t.Fatalf("routes %d experts %d: order differs from a stable argsort", tc.routes, tc.experts)
			}
			for i, o := range gotOrder {
				if gotInverse[o] != uint32(i) {
					t.Fatalf("routes %d: inverse[%d] = %d, want %d", tc.routes, o, gotInverse[o], i)
				}
			}
			// MLX's argsort agrees.
			mo := mlx.Argsort(mlx.FromValues(ids, tc.routes), 0)
			mlx.Eval(mo)
			if !slices.Equal(u32s(mo), want) {
				t.Logf("routes %d experts %d: mlx argsort is not stable here", tc.routes, tc.experts)
			}
		}
	})
}

func u32s(a *mlx.Array) []uint32 {
	var out []uint32
	for _, v := range a.AsType(mlx.DTypeInt32).Ints() {
		out = append(out, uint32(v))
	}
	return out
}
