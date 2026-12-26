package qwen3_5

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestMoERouteScatterMatchesSort checks the counting scatter against the
// argsort order it replaces: every route lands in its expert's contiguous
// slot range, the expert's route multiset matches the sort's, the slot map
// is a permutation, and each slot's activation row is the route's own row.
func TestMoERouteScatterMatchesSort(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const rows, topK, experts, hidden = 2048, 8, 256, 128
		ids := make([]int32, rows*topK)
		for i := range ids {
			ids[i] = int32(i*7+i/13) % experts
		}
		xv := make([]float32, rows*hidden)
		for i := range xv {
			xv[i] = float32(i%251) * 0.01
		}
		indices := mlx.FromValues(ids, rows, topK)
		x := mlx.FromValues(xv, rows, hidden).AsType(mlx.DTypeBFloat16)
		mlx.Eval(indices, x)

		xSorted, idsSorted, slots := MoERouteScatter(x, indices, topK, experts)
		if xSorted == nil {
			t.Fatal("scatter declined a supported shape")
		}
		mlx.Eval(xSorted, idsSorted, slots)
		// The rows are bf16, so the expectation reads the input's own
		// rounded values, not the test's fp32 source.
		xF := x.AsType(mlx.DTypeFloat32)
		mlx.Eval(xF)
		xv = xF.Floats()
		gotX := xSorted.AsType(mlx.DTypeFloat32)
		mlx.Eval(gotX)
		xsv := gotX.Floats()
		idsv := idsSorted.Ints()
		slotv := slots.Ints()

		// The reference order: argsort of the flat ids.
		flat := mlx.Flatten(indices)
		order := mlx.Argsort(flat, 0).AsType(mlx.DTypeInt32)
		mlx.Eval(order)
		orderV := order.Ints()
		sortedIdsRef := make([]int32, rows*topK)
		for at := range sortedIdsRef {
			sortedIdsRef[at] = ids[orderV[at]]
		}

		// The scatter's ids must equal the sorted reference ids exactly:
		// within an expert the order comes from atomics, but the ids along
		// the expert's slot range are the same multiset, and equal ids make
		// the ranges equal element for element.
		t.Logf("slots[60:72]=%v ids_sorted[56:72]=%v", slotv[60:72], idsv[56:72])
		if !slices.Equal(idsv, sortedIdsRef) {
			at := 0
			for at < len(idsv) && idsv[at] == sortedIdsRef[at] {
				at++
			}
			t.Fatalf("ids differ at %d: got %v..., want %v... (first 16 got %v want %v)",
				at, idsv[at:at+4], sortedIdsRef[at:at+4], idsv[:16], sortedIdsRef[:16])
		}

		// The slot map is a permutation and each slot's row is the route's.
		seen := make([]bool, rows*topK)
		for route, slot32 := range slotv {
			slot := int(slot32)
			if slot < 0 || slot >= rows*topK || seen[slot] {
				t.Fatalf("route %d maps to bad slot %d", route, slot)
			}
			seen[slot] = true
			row := route / topK
			for d := range hidden {
				if xsv[slot*hidden+d] != xv[row*hidden+d] {
					t.Fatalf("slot %d dim %d = %v, want row %d's %v",
						slot, d, xsv[slot*hidden+d], row, xv[row*hidden+d])
				}
			}
		}
	})
}

// TestMoERouteScatterDeclines checks the shape gate.
func TestMoERouteScatterDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		indices := mlx.FromValues([]int32{0, 1, 2, 3}, 2, 2)
		x := mlx.Zeros(mlx.DTypeBFloat16, 2, 12)
		// Hidden not a multiple of eight.
		if xs, ids, s := MoERouteScatter(x, indices, 2, 4); xs != nil || ids != nil || s != nil {
			t.Fatal("scatter accepted a hidden width that is not a multiple of eight")
		}
	})
}

// TestMoERouteScatterEngagesAtModelWidth pins the launch at the prefill
// chunk's real hidden width: the value walk in TestMoERouteScatterMatchesSort
// checks the rows at a reduced width, so this holds the launch to the width
// the model actually runs.
func TestMoERouteScatterEngagesAtModelWidth(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const rows, topK, experts, hidden = 2048, 8, 256, 2048
		ids := make([]int32, rows*topK)
		for i := range ids {
			ids[i] = int32((i*7 + i/13) % experts)
		}
		indices := mlx.FromValues(ids, rows, topK)
		x := testPattern(rows, hidden, 0.3)
		mlx.Eval(indices, x)
		xSorted, _, slots := MoERouteScatter(x, indices, topK, experts)
		if xSorted == nil {
			t.Fatal("scatter declined the model's prefill width")
		}
		mlx.Eval(slots)
		seen := make([]bool, rows*topK)
		for route, slot32 := range slots.Ints() {
			slot := int(slot32)
			if slot < 0 || slot >= rows*topK || seen[slot] {
				t.Fatalf("route %d maps to bad slot %d", route, slot)
			}
			seen[slot] = true
		}
	})
}
