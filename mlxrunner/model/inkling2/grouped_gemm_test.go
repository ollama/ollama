package inkling2

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// checkGroupedTiles fails unless the tile table places every route of the
// sorted ids in a 64-row tile of its expert, padding the unused tiles.
func checkGroupedTiles(t *mlxtest.T, ids, tiles *mlx.Array, experts int) {
	t.Helper()
	routes := ids.Ints()
	starts := make([]int, experts+1)
	for e := range experts {
		first := 0
		for first < len(routes) && routes[first] < int32(e) {
			first++
		}
		starts[e] = first
	}
	starts[experts] = len(routes)
	var want []int32
	for e := range experts {
		for row := starts[e]; row < starts[e+1]; row += groupedTile {
			end := min(row+groupedTile, starts[e+1])
			want = append(want, int32(e), int32(row), int32(end))
		}
	}
	got := tiles.Ints()
	if len(got) < len(want) {
		t.Fatalf("tile table holds %d tiles, want at least %d", len(got)/3, len(want)/3)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("tile entry %d = %v, want %v", i/3, got[3*(i/3):3*(i/3)+3], want[3*(i/3):3*(i/3)+3])
		}
	}
	for i := len(want); i < len(got); i += 3 {
		if got[i] != -1 || got[i+1] != 0 || got[i+2] != 0 {
			t.Fatalf("unused tile %d = %v, want -1 padding", i/3, got[i:i+3])
		}
	}
}

// TestGroupedGEMMMatchesGather locks the grouped NVFP4 GEMM and its tile
// table to MLX's sorted gather on M2 tile shapes: the tile table must
// place every sorted route and pad the unused tiles, and the products stay
// within the FP16 tile arithmetic the kernel promises (bit-identical on
// every element here; the bound allows the few BF16 output ulps its tile
// sums can round differently, which the NLL parity runs never moved).
func TestGroupedGEMMMatchesGather(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		rng := rand.New(rand.NewPCG(37, 41))
		mlx.Scoped(func() {
			const experts, channels, width = 16, 128, 256
			// Sorted routes with uneven loads: experts with no routes, partial
			// tiles and more than one tile per expert.
			var ids []int32
			for e := range experts {
				for range (e * 13) % 70 {
					ids = append(ids, int32(e))
				}
			}
			if len(ids) == 0 {
				t.Fatal("no routes were built")
			}
			routes := len(ids)
			weight, scales := shortGatherBank(rng, "nvfp4", experts, channels, width)
			x := patternArray(mlx.DTypeBFloat16, []int{routes, width}, 0.1, 0.03, 11, 89)
			idArray := mlx.FromValues(ids, routes)
			tiles := groupedTiles(idArray, experts)
			if tiles == nil {
				t.Fatal("the tile kernel declined")
			}
			checkGroupedTiles(t, idArray, tiles, experts)
			got := groupedGEMM(x, weight, scales, tiles, mlx.DTypeBFloat16)
			if got == nil {
				t.Fatal("the grouped GEMM declined")
			}
			want := mlx.GatherQMM(x.Reshape(routes, 1, 1, width), weight, scales, nil, nil, idArray.Reshape(routes, 1), true, 16, 4, "nvfp4", nil, true).Reshape(routes, channels)
			if err := requireRelative("grouped_gemm", got, want, 2e-2); err != nil {
				t.Fatal(err)
			}
			same := 0
			g, w := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
			for i := range w {
				if g[i] == w[i] {
					same++
				}
			}
			t.Logf("%d of %d elements are bit-identical to the gather", same, len(w))
			// A bank the column tile cannot split declines to the stock gather.
			if out := groupedGEMM(x, weight.Slice(mlx.Slice(), mlx.Slice(0, 100), mlx.Slice()), scales.Slice(mlx.Slice(), mlx.Slice(0, 100), mlx.Slice()), tiles, mlx.DTypeBFloat16); out != nil {
				t.Fatal("the grouped GEMM ran for a width it cannot tile")
			}
		})
	})
}
