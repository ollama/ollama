package inkling2

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRelativeAttentionPrefill(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("requires Metal")
		}
		check := func(queries, keys, heads, kvHeads, width, distances, window int) {
			scale := float32(1 / math.Sqrt(float64(width)))
			mlx.Scoped(func() {
				q, k, v, table, sink := relativeAttentionTestInputs(queries+3, keys, heads, kvHeads, width, distances)
				// Crop a tail from strided views to test offsets in all five operands.
				crop := func(x *mlx.Array) *mlx.Array {
					return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(3, queries+3), mlx.Slice())
				}
				q, table, sink = crop(q), crop(table), crop(sink)
				pos := mlx.Arange(float64(keys-queries), float64(keys), 1, mlx.DTypeInt32).Reshape(1, 1, queries, 1)
				distance := pos.Subtract(mlx.Arange(0, float64(keys), 1, mlx.DTypeInt32))
				index := mlx.Clip(distance, mlx.FromValue(0), mlx.FromValue(distances-1))
				relative := mlx.Where(distance.Equal(index), table.TakeAlongAxis(index, -1).AsType(mlx.DTypeFloat32), mlx.FromValue(float32(0)))
				bias := relative.Subtract(sink.AsType(mlx.DTypeFloat32))
				inf := mlx.FromValue(float32(math.Inf(-1)))
				bias = mlx.Where(distance.Less(mlx.FromValue(0)), inf, bias)
				if window > 0 {
					bias = mlx.Where(mlx.FromValue(window-1).Less(distance), inf, bias)
				}
				for _, dtype := range []mlx.DType{mlx.DTypeBFloat16, mlx.DTypeFloat32} {
					query := q.AsType(dtype)
					got := relativePositionAttention(query, k, v, table, sink, window, scale)
					if got == nil || got.DType() != dtype {
						t.Fatalf("prefill did not return dtype %v", dtype)
					}
					want := mlx.FastScaledDotProductAttentionWithSinks(query, k.AsType(dtype), v.AsType(dtype), scale, mlx.FastSDPANoWindow, "", bias.AsType(dtype), mlx.Zeros(dtype, heads))
					if err := requireExact("tiled prefill", mlx.Contiguous(got, false), mlx.Contiguous(want, false)); err != nil {
						t.Fatalf("prefill %d/%d window %d dtype %v: %v", queries, keys, window, dtype, err)
					}
				}
			})
		}
		for _, tc := range []struct{ queries, keys, window int }{
			{9, 9, 0},
			{63, 84, 1024},
			{64, 1031, 1024},
			{65, 68, 0},
			{257, 257, 1024},
			{319, 1542, 0},
			{320, 1543, 0},
			{400, 1400, 1024},
			{400, 1423, 1024},
			{1023, 1120, 1024},
			{1024, 1120, 1024},
			{1089, 2110, 1024},
		} {
			check(tc.queries, tc.keys, 24, 8, 128, 1024, tc.window)
		}
		// Vary the table and the window independently, including a single
		// learned distance, and exercise MHA and GQA with different head widths.
		check(75, 135, 4, 4, 64, 1, 31)
		check(319, 517, 8, 2, 64, 29, 133)
		check(327, 934, 6, 2, 128, 77, 0)
		check(21, 27, 1, 1, 128, 51, 1)
		const scale = 0.125
		q, k, v, table, sink := relativeAttentionTestInputs(9, 32, 24, 8, 128, 1024)
		if relativePositionAttention(q, k, v, table, sink, -1, scale) != nil ||
			relativePositionAttention(q.AsType(mlx.DTypeFloat16), k, v, table, sink, 0, scale) != nil ||
			relativePositionAttention(q, k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 8), mlx.Slice()), v, table, sink, 0, scale) != nil ||
			relativePositionAttention(q, nil, v, table, sink, 0, scale) != nil {
			t.Fatal("unsupported input selected prefill")
		}
		// A verification-width block takes the split pass, not prefill. GPUs
		// without the split kernels, such as Intel or virtual Macs, decline it
		// so the caller keeps the stock graph.
		q, k, v, table, sink = relativeAttentionTestInputs(8, 32, 24, 8, 128, 1024)
		kernel, parts := relativeSplit(8, 32, 3)
		got := relativePositionAttention(q, k, v, table, sink, 0, scale)
		if kernel == nil {
			if got != nil {
				t.Fatal("verification width ran without the split kernels")
			}
			return
		}
		want := relativeAttentionSplitMerge(kernel, parts, q, k, v, table, sink, 0, scale)
		if got == nil || want == nil || requireAbsolute("verification width", got, want, 0) != nil {
			t.Fatal("verification width selected prefill")
		}
	})
}
