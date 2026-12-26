package inkling2

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// A draft whose vocabulary width matches the target's two-stage head reads
// that copy without owning it: the runner collects target and draft
// together, and an array collected twice panics at load.
func TestDraftSharedVocabularyCollectedOnce(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("the draft quantizes its weights on Metal only")
		}
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(31, 5))
			const vocab = 1024
			c := draftConfig{
				Width: 256, NumLayers: 2, Heads: 4, KVHeads: 2, HeadDim: 64, FFWidth: 512,
				LocalLayers: []int{0}, Window: 16, RopeTheta: 1e6, Epsilon: 1e-6, Block: 8,
				StateWidth: 64, HeadType: "rnn_hidden", Taps: []int{1, 2},
			}
			target := &targetModel{
				config:    textConfig{HiddenSize: c.Width, VocabSize: vocab, UnpaddedVocab: vocab, NormEps: 1e-6, LogitCap: 30},
				Embed:     nn.NewEmbedding(draftTestValues(rng, 1, vocab, c.Width)),
				EmbedNorm: mlx.AddScalar(draftTestValues(rng, 0.1, c.Width).AsType(mlx.DTypeFloat32), 1),
				Output:    nn.NewLinear(draftTestValues(rng, 0.1, vocab, c.Width), nil),
			}
			target.Head4 = newDraftProjection(draftVocabularyBits, target.Output.Weight)
			d := &draft{config: c, target: target, prefix: "draft."}
			if err := d.loadWeights(draftTestTensors(rng, c, vocab), draftBits, draftVocabularyBits); err != nil {
				t.Fatal(err)
			}
			if d.sharedVocabulary != target.Head4 {
				t.Fatal("the draft did not share the target's 4-bit head")
			}
			seen := make(map[*mlx.Array]bool)
			for _, a := range append(mlx.Collect(target), mlx.Collect(d)...) {
				if seen[a] {
					t.Fatal("an array is collected by both the target and the draft")
				}
				seen[a] = true
			}
		})
	})
}
