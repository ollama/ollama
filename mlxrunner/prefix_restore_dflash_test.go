package mlxrunner

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestDFlashTailSnapshotRecovery(t *testing.T) {
	const window, promptLen, outputLen = 2048, 2082, 84
	const checkpoint = promptLen - 4
	for _, tc := range []struct {
		name       string
		changeAt   int
		evict      bool
		wantCached int
	}{
		{"matching-checkpoint", promptLen + 67, false, checkpoint},
		{"evicted-checkpoint", promptLen + 67, true, 0},
		{"different-prefix", 0, false, 0},
		{"append-only", -1, false, promptLen + outputLen - 1},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			mlx.Scoped(func() {
				newCache := func() *prefixCache {
					return newPrefixCache([]cache.Cache{
						cache.NewRotatingKVCache(window),
						cache.NewKVCache(),
						cache.NewOrderedWindowKVCacheAppending(window, 32),
					})
				}
				warm := newCache()
				defer warm.close()
				// Sequential synthetic IDs stand in for a shared prompt, a
				// tool call, and the tool result appended on the next turn.
				tokens := make([]int32, promptLen+outputLen+55)
				for i := range tokens {
					tokens[i] = int32(i + 1)
				}
				previous := warm.begin(tokens[:promptLen], nil)
				previous.scheduleGenerationSnapshots()
				for at := 0; at < promptLen-1; {
					end := min(at+prefillChunkSize(), promptLen-1)
					feedTailSnapshotFixture(warm, at, tokens[at:end], false)
					at = end
				}
				previous.attachPrefillSnapshots()
				tail := warm.activePath[len(warm.activePath)-1]
				if tail.endOffset != checkpoint || !hasAllSnapshots(tail, warm.caches) {
					t.Fatalf("expected complete checkpoint at %d, got %d", checkpoint, tail.endOffset)
				}
				for at := promptLen - 1; at < promptLen+outputLen-1; at++ {
					feedTailSnapshotFixture(warm, at, tokens[at:at+1], false)
				}
				previous.outputs = tokens[promptLen : promptLen+outputLen]
				previous.close()
				if tc.evict {
					warm.evictNode(tail)
				}
				next := slices.Clone(tokens)
				if tc.changeAt >= 0 {
					next[tc.changeAt] = 9000
				}
				resumed := warm.begin(next, nil)
				if got := len(next) - len(resumed.remaining); got != tc.wantCached {
					t.Fatalf("reused %d tokens, want %d", got, tc.wantCached)
				}
				for layer, kv := range warm.caches {
					if got := kv.Offset(); got != tc.wantCached {
						t.Fatalf("layer %d offset = %d, want %d", layer, got, tc.wantCached)
					}
				}

				cold := newCache()
				defer cold.close()
				seed := len(next) - 1
				feedTailSnapshotFixture(warm, tc.wantCached, next[tc.wantCached:seed], false)
				feedTailSnapshotFixture(cold, 0, next[:seed], false)
				reused := feedTailSnapshotFixture(warm, seed, next[seed:], true)
				control := feedTailSnapshotFixture(cold, seed, next[seed:], true)
				if len(reused) != len(control) || len(reused) == 0 {
					t.Fatalf("score lengths = %d and %d", len(reused), len(control))
				}
				for i, want := range control {
					delta := math.Abs(float64(reused[i] - want))
					if math.IsNaN(delta) || delta > 1e-5 {
						t.Fatalf("attention score %d: restored %g, cold %g", i, reused[i], want)
					}
				}
			})
		})
	}
}

func feedTailSnapshotFixture(pc *prefixCache, at int, tokens []int32, score bool) []float32 {
	var scores []float32
	mlx.Scoped(func() {
		const width = 16
		rows := make([]float32, len(tokens)*width)
		for i, token := range tokens {
			for j := range width {
				rows[i*width+j] = float32((int(token)*(j+1)+(at+i)*3)%97-48) / 48
			}
		}
		b := &batch.Batch{
			InputIDs:     mlx.FromValues(tokens, 1, len(tokens)),
			SeqOffsets:   []int32{int32(at)},
			SeqQueryLens: []int32{int32(len(tokens))},
		}
		keys := mlx.FromValues(rows, 1, 1, len(tokens), width)
		values := mlx.MulScalar(keys, -0.5)
		for _, kv := range pc.caches {
			history := kv.(cache.Attention).Update(b, keys, values)
			if score {
				query := mlx.MulScalar(keys, .3)
				out := nn.ScaledDotProductAttention(b, query, .25, nn.WithKVHistory(history), nn.WithMask(nn.CausalMask()))
				mlx.Eval(out)
				scores = append(scores, out.Floats()...)
			}
			mlx.Eval(kv.State()...)
		}
	})
	return scores
}
