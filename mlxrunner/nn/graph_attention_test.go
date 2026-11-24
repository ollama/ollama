package nn

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestHistoryAttentionDispatch(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Fatal("attention dispatch requires GPU")
		}
		for _, tc := range []struct {
			length, window   int
			causal, collapse bool
			mode             string
		}{
			{4, 3, true, false, "causal"},
			{4, 3, false, false, "array"},
			{1, 3, true, true, ""},
			{4, 0, true, false, "array"},
		} {
			q, k, v := sdpaInputs(tc.length, 6)
			b := newBatch([]int32{int32(6 - tc.length)}, tc.length, nil)
			calls := 0
			applier := recordingApplier{w: tc.window, l: tc.length, K: 6, calls: &calls, collapse: tc.collapse}
			history := NewKVHistory(k, v, applier)
			mask := AttentionMask{}
			if tc.causal {
				mask = CausalMask()
			}
			d, err := history.ResolveAttentionMask(b, mask)
			if err != nil {
				t.Fatal(err)
			}
			if d.Mode != tc.mode || d.QueryValid != nil {
				t.Fatalf("wrong dispatch mode %q", d.Mode)
			}
			before := calls
			want := ScaledDotProductAttention(b, q, 1, WithKVHistory(history), WithMask(mask))
			if calls != before {
				t.Fatal("ordinary attention did not reuse the same mask decision")
			}
			window := d.Window
			if window == 0 {
				window = mlx.FastSDPANoWindow
			}
			got := mlx.FastScaledDotProductAttention(q, k, v, 1, window, d.Mode, d.Mask)
			mlx.Eval(got, want)
			for i, value := range want.Floats() {
				if got.Floats()[i] != value {
					t.Fatalf("attention value %d differs", i)
				}
			}
			key := dispatchInputs{batch: b, mask: mask, applier: applier, K: 6, dtype: k.DType()}
			memo, ok := b.Memo.Get(key)
			if !ok {
				t.Fatal("missing shared dispatch memo")
			}
			cached := memo.(sdpaDispatch)
			if cached.mode != d.Mode || cached.window != d.Window || cached.arr != d.Mask || cached.queryValid != d.QueryValid {
				t.Fatal("mask resolver differs from ordinary attention")
			}
		}
	})
}
