package qwen4_exp

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// qsaTestBlocks is how many runs qsaTestCache's update compresses: 12 tokens
// past an 8-token budget, in runs of 4.
const qsaTestBlocks = 3

func qsaTestCache() (c *qsaIndexCache, update func()) {
	cfg := &Config{
		IndexerBudget: 8, IndexerCompressRatio: 4, IndexerHeadDim: 2, RopeDim: 2, RMSNormEps: 1e-6,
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
