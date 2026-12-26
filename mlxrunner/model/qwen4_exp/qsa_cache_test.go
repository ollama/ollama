package qwen4_exp

import (
	"fmt"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// qsaTestBlocks is how many runs qsaTestCache's update compresses: 12 tokens
// past an 8-token budget, in runs of 4.
const qsaTestBlocks = 3

func qsaTestCache() (c *qsaIndexCache, update func()) {
	cfg := &Config{
		IndexerBudget: 8, IndexerCompressRatio: 4, IndexerHeadDim: 2, IndexerKVHeads: 1, RopeDim: 2, RMSNormEps: 1e-6,
		RopeParameters: ropeParameters{RopeTheta: 10000, MRoPEInterleaved: true, MRoPESection: []int32{1, 0, 0}},
	}
	indexer := &attentionIndexer{KNorm: nn.NewRMSNorm(mlx.FromValues([]float32{1, .5}, 2), 1e-6)}
	c = newQSAIndexCache(indexer, cfg)

	const tokens = 12
	keys := make([]float32, 2*tokens)
	positions := make([]int32, 3*tokens)
	for i := range tokens {
		keys[2*i], keys[2*i+1] = float32(i%5)*.2, float32(i%3)*.1
		positions[3*i], positions[3*i+1], positions[3*i+2] = int32(i), int32(i), int32(i)
	}
	return c, func() {
		c.Update(&batch.Batch{}, mlx.FromValues(keys, 1, 1, tokens, 2), mlx.FromValues(positions, 1, 1, tokens, 3))
	}
}

// stateHasCompressedSet reports whether State holds the compressed set's
// value history at qsaTestBlocks blocks.
func stateHasCompressedSet(c *qsaIndexCache) bool {
	return slices.ContainsFunc(c.State(), func(a *mlx.Array) bool {
		return slices.Equal(a.Dims(), []int{1, 1, qsaTestBlocks, 1})
	})
}

// TestQSAIndexCacheStateCoversCompressedSet requires State to return the
// compressed set's roots once the history is past the indexer budget. Callers
// evaluate only State, so a compressed set left out of it keeps every update
// it receives as an unevaluated graph.
func TestQSAIndexCacheStateCoversCompressedSet(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c, update := qsaTestCache()
		defer c.Free()
		for cycle := range 3 {
			if !c.Restore(nil, 0) {
				t.Fatalf("cycle %d: rewind to zero failed", cycle)
			}
			update()
			if !stateHasCompressedSet(c) {
				t.Fatalf("cycle %d: State has %d roots and none is the compressed set's %d-block value history", cycle, len(c.State()), qsaTestBlocks)
			}
			mlx.Eval(c.State()...)
		}
	})
}

// TestQSAIndexCacheRebuildsAfterFree requires a freed cache to compress its
// next history from the first run. The prefix cache frees a layer whose rewind
// fails and keeps using it.
func TestQSAIndexCacheRebuildsAfterFree(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c, update := qsaTestCache()
		defer c.Free()
		update()
		mlx.Eval(c.State()...)
		c.Free()
		update()
		if !stateHasCompressedSet(c) {
			t.Fatalf("after Free, State has %d roots and none is the rebuilt %d-block value history", len(c.State()), qsaTestBlocks)
		}
		mlx.Eval(c.State()...)
	})
}

func TestQSAIndexCachePersistentState(t *testing.T) {
	for _, dtype := range []mlx.DType{mlx.DTypeFloat32, mlx.DTypeBFloat16, mlx.DTypeFloat16} {
		for _, length := range []int{7, 12, 15} {
			t.Run(fmt.Sprintf("%v/%d", dtype, length), func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					source, _ := qsaTestCache()
					defer source.Free()
					source.cfg.NumKeyValueHeads, source.cfg.Scale = 1, .7
					restored := newQSAIndexCache(source.indexer, source.cfg)
					defer restored.Free()
					codec, ok := any(restored).(cache.SnapshotCodec)
					if !ok {
						t.Fatal("QSA index cache has no persistence codec")
					}
					keys := mlx.Arange(0, float64(2*(length+4)), 1, mlx.DTypeFloat32).Reshape(1, 1, length+4, 2).AsType(dtype)
					positions := make([]int32, 3*(length+4))
					for i := range length + 4 {
						positions[3*i], positions[3*i+1], positions[3*i+2] = int32(i), int32(i+10), int32(i+20)
					}
					pos := mlx.FromValues(positions, 1, 1, length+4, 3)
					update := func(c *qsaIndexCache, start, end int) {
						c.Update(nil, keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice()), pos.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice()))
					}
					check := func() {
						t.Helper()
						want, got := source.State(), restored.State()
						if source.Offset() != restored.Offset() || source.blocks != restored.blocks || len(want) != len(got) {
							t.Fatal("restored history or compressed block count differs")
						}
						for i := range want {
							if !slices.Equal(want[i].Dims(), got[i].Dims()) || want[i].DType() != got[i].DType() || !slices.Equal(want[i].AsType(mlx.DTypeFloat32).Floats(), got[i].AsType(mlx.DTypeFloat32).Floats()) {
								t.Fatalf("restored state %d differs", i)
							}
						}
						b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1), SeqOffsets: []int32{int32(source.Offset() - 1)}, SeqQueryLens: []int32{1}}
						q := mlx.FromValues([]float32{.2, -.3}, 1, 1, 1, 2)
						main := nn.NewKVHistory(want[0].AsType(mlx.DTypeFloat32), want[0].AsType(mlx.DTypeFloat32), nil)
						a := &fullAttention{Indexer: source.indexer}
						before := a.attend(b, q, q, main, source.View(b), source.cfg)
						after := a.attend(b, q, q, main, restored.View(b), source.cfg)
						if !slices.Equal(before.Floats(), after.Floats()) {
							t.Fatal("restored index changed attention output")
						}
					}
					source.PrepareSnapshots([]int{5, length})
					update(source, 0, length)
					snapshots := source.TakeSnapshots()
					data := make([]cache.SnapshotData, len(snapshots))
					for i, snapshot := range snapshots {
						data[i] = any(source).(cache.SnapshotCodec).SnapshotData(snapshot)
						for j, a := range data[i].Arrays {
							data[i].Arrays[j] = mlx.Contiguous(a, false)
						}
						mlx.Eval(data[i].Arrays...)
						snapshot.Close()
					}
					source.Free()
					if codec.RestoreData(data[1], length) {
						t.Fatal("restored a suffix without its prefix")
					}
					for _, segment := range data {
						if !codec.RestoreData(segment, segment.End) {
							t.Fatal("could not restore consecutive index segments")
						}
					}
					update(source, 0, length)
					check()
					// Overwrite a populated index with a different conversation of
					// the same length: block count alone cannot detect stale keys.
					restored.Free()
					restored.Update(nil, keys.Negative().Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, length), mlx.Slice()), pos.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, length), mlx.Slice()))
					if !codec.RestoreData(any(source).(cache.SnapshotCodec).SnapshotData(nil), length) {
						t.Fatal("could not replace existing index history")
					}
					check()
					if !restored.Restore(nil, 5) {
						t.Fatal("could not rewind before replacing a suffix")
					}
					restored.Update(nil, keys.Negative().Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(5, length), mlx.Slice()), pos.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(5, length), mlx.Slice()))
					if !codec.RestoreData(data[1], length) {
						t.Fatal("could not replace a suffix inside a compressed block")
					}
					check()
					if !codec.RestoreData(data[1], length-1) || !source.Restore(nil, length-1) {
						t.Fatal("could not restore to a partial segment")
					}
					check()
					update(source, length-1, length)
					update(restored, length-1, length)
					for end := length + 1; end <= length+4; end++ {
						update(source, end-1, end)
						update(restored, end-1, end)
						check()
					}
				})
			})
		}
	}
}

func TestQSAIndexCacheRejectsInvalidPersistentState(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c, update := qsaTestCache()
		defer c.Free()
		update()
		data := c.SnapshotData(nil)
		before := c.out.View(nil).K().Floats()
		invalid := []cache.SnapshotData{
			{},
			{Arrays: []*mlx.Array{data.Arrays[0], nil}, End: data.End, SequenceAxis: 2},
			{Arrays: []*mlx.Array{data.Arrays[0], data.Arrays[1].AsType(mlx.DTypeFloat32)}, End: data.End, SequenceAxis: 2},
			{Arrays: []*mlx.Array{data.Arrays[0].AsType(mlx.DTypeInt32), data.Arrays[1]}, End: data.End, SequenceAxis: 2},
			{Arrays: []*mlx.Array{mlx.Zeros(mlx.DTypeFloat32, 1, 1, data.End, 4), data.Arrays[1]}, End: data.End, SequenceAxis: 2},
			{Arrays: data.Arrays, End: data.End, SequenceAxis: -1},
			{Arrays: data.Arrays, End: data.End, SequenceAxis: 2, Cursor: 1},
			{Arrays: data.Arrays, End: data.End - 1, SequenceAxis: 2},
		}
		for i, bad := range invalid {
			if c.RestoreData(bad, bad.End) {
				t.Fatalf("accepted invalid state %d", i)
			}
		}
		if c.RestoreData(data, data.End+1) || c.RestoreData(data, -1) {
			t.Fatal("accepted a target outside the stored history")
		}
		if c.Offset() != data.End || !slices.Equal(before, c.out.View(nil).K().Floats()) {
			t.Fatal("rejected state changed the live cache")
		}
	})
}
