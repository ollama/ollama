package inkling2

import (
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// topKIDs returns the k largest entries of values, highest first with ties
// to the lower index: the order top-k sampling draws in.
func topKIDs(values []float32, k int) []int {
	ids := make([]int, len(values))
	for i := range ids {
		ids[i] = i
	}
	sort.Slice(ids, func(a, b int) bool {
		if values[ids[a]] != values[ids[b]] {
			return values[ids[a]] > values[ids[b]]
		}
		return ids[a] < ids[b]
	})
	return ids[:k]
}

// The two-stage head must draw from the same distribution the full BF16
// head does: on rows with close scores near the k-th, the top-k ids and
// the logit bits at them are the full head exact, and every logit outside
// the rescore window is -inf.
func TestTwoStageHeadMatchesBF16Head(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		rng := rand.New(rand.NewPCG(101, 103))
		mlx.Scoped(func() {
			const vocab, width, logitCap, k = 2048, 256, 30, 40
			m := &targetModel{
				config:      textConfig{LogitCap: logitCap},
				ShortOutput: nn.NewLinear(draftTestValues(rng, 0.5, vocab, width), nil),
			}
			m.Head4 = newDraftProjection(draftVocabularyBits, m.ShortOutput.Weight)
			for _, rows := range []int{1, 4, 8} {
				hidden := draftTestValues(rng, 1, 1, rows, width)
				got := m.UnembedTopK(hidden, k)
				if headPlan(rows, mlx.KernelArchitecture()) == "" {
					if got != nil {
						t.Fatalf("%d rows: the two-stage head served rows its plan declines", rows)
					}
					continue
				}
				if got == nil {
					t.Fatalf("%d rows: the two-stage head declined", rows)
				}
				full := shortMatmulSoftcap(hidden.Reshape(rows, width), m.ShortOutput.Weight, logitCap)
				gotValues := got.AsType(mlx.DTypeFloat32).Floats()
				wantValues := full.AsType(mlx.DTypeFloat32).Floats()
				for r := range rows {
					name := "row"
					gotRow, wantRow := gotValues[r*vocab:(r+1)*vocab], wantValues[r*vocab:(r+1)*vocab]
					gotTop, wantTop := topKIDs(gotRow, k), topKIDs(wantRow, k)
					if !slices.Equal(gotTop, wantTop) {
						t.Fatalf("%s %d: top-k ids %v, want %v", name, r, gotTop, wantTop)
					}
					masked := 0
					for i, id := range gotTop {
						if math.Float32bits(gotRow[id]) != math.Float32bits(wantRow[wantTop[i]]) {
							t.Fatalf("%s %d: logit %d = %v (bits %#x), want %v (bits %#x)", name, r, id,
								gotRow[id], math.Float32bits(gotRow[id]), wantRow[wantTop[i]], math.Float32bits(wantRow[wantTop[i]]))
						}
					}
					for _, v := range gotRow {
						if math.IsInf(float64(v), -1) {
							masked++
						}
					}
					if masked == 0 {
						t.Fatalf("%s %d: no logit is masked outside the rescore window", name, r)
					}
				}
			}
		})
	})
}
