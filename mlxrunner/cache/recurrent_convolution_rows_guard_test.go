package cache

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

func TestIndependentConvolutionDeclinesUnsafeRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		first, second := NewRecurrentCache(3, 4, 1, 1, 1), NewRecurrentCache(3, 4, 1, 1, 1)
		defer first.Free()
		defer second.Free()

		const dtype = mlx.DTypeBFloat16
		seed := &batch.Batch{
			InputIDs:   mlx.Zeros(mlx.DTypeInt32, 2, 1),
			SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{1, 1},
		}
		for i, owner := range []*RecurrentCache{first, second} {
			row := seed.Row(i)
			h := owner.Get(row, dtype)
			owner.Put(row, []*mlx.Array{h.ConvState()}, []*mlx.Array{h.DeltaState()})
		}
		layers, err := Batch([][]Cache{{first}, {second}})
		if err != nil {
			t.Fatal(err)
		}
		layer := layers[0]
		step := func() *batch.Batch {
			return &batch.Batch{InputIDs: seed.InputIDs, SeqOffsets: []int32{1, 1}, SeqQueryLens: []int32{1, 1}}
		}
		check := func(label string, b *batch.Batch) {
			t.Helper()
			beforeFirst, beforeSecond := first.convState, second.convState
			called := false
			result := TryConvolutionRows(layer, b, dtype, dtype, func(history []*mlx.Array) (*mlx.Array, []*mlx.Array) {
				called = true
				return nil, nil
			})
			if result != nil || called || first.Offset() != 1 || second.Offset() != 1 ||
				first.convState != beforeFirst || second.convState != beforeSecond {
				t.Fatalf("%s: unsafe input reached the callback or changed a live owner", label)
			}
			t.Logf("recurrent row guard preserved owners for %s", label)
		}

		second.needsCompact = true
		check("restored delta awaiting compaction", step())
		if !second.needsCompact {
			t.Fatal("declined operation cleared the restored owner's compaction flag")
		}
		second.needsCompact = false

		b := step()
		b.Layout = []any{nil}
		check("incomplete layout", b)

		b = step()
		b.Hidden = mlx.Zeros(dtype, 2, 1, 4)
		check("draft conditioning", b)
	})
}
