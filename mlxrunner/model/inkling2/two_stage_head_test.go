package inkling2

import (
	"fmt"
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

// tiedRows returns random BF16 head rows where every 64th row repeats the one
// before it, so some logits tie exactly.
func tiedRows(rng *rand.Rand, scale float64, vocab, width int) *mlx.Array {
	data := make([]float32, vocab*width)
	for i := range data {
		data[i] = float32(rng.NormFloat64() * scale)
	}
	for r := 64; r < vocab; r += 64 {
		copy(data[r*width:(r+1)*width], data[(r-1)*width:r*width])
	}
	return mlx.FromValues(data, vocab, width).AsType(mlx.DTypeBFloat16)
}

// newTwoStageTestModel returns a target model holding only its heads: weight
// as the BF16 head, and a 4-bit copy of it.
func newTwoStageTestModel(weight *mlx.Array, logitCap float32) *targetModel {
	m := &targetModel{config: textConfig{LogitCap: logitCap}, ShortOutput: nn.NewLinear(weight, nil)}
	m.Head4 = newDraftProjection(draftVocabularyBits, weight)
	return m
}

// requireTwoStageHeadMatches checks m's two-stage head on hidden [requests,
// tokens, width] against Unembed: it serves exactly the rows its plan takes,
// with Unembed's top-k ids, the same logit bits at them, and -inf outside the
// rescore window.
func requireTwoStageHeadMatches(t *mlxtest.T, name string, m *targetModel, hidden *mlx.Array, k int) {
	t.Helper()
	rows := hidden.Dim(0) * hidden.Dim(1)
	got := m.UnembedTopK(hidden, k)
	if headPlan(rows, mlx.KernelArchitecture()) == "" {
		if got != nil {
			t.Fatalf("%s: the two-stage head served rows its plan declines", name)
		}
		return
	}
	if got == nil {
		t.Fatalf("%s: the two-stage head declined", name)
	}
	gotValues := got.AsType(mlx.DTypeFloat32).Floats()
	wantValues := m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
	vocab := m.ShortOutput.Weight.Dim(0)
	for r := range rows {
		gotRow, wantRow := gotValues[r*vocab:(r+1)*vocab], wantValues[r*vocab:(r+1)*vocab]
		gotTop, wantTop := topKIDs(gotRow, k), topKIDs(wantRow, k)
		if !slices.Equal(gotTop, wantTop) {
			t.Fatalf("%s row %d: top-k ids %v, want %v", name, r, gotTop, wantTop)
		}
		for _, id := range gotTop {
			if g, w := gotRow[id], wantRow[id]; math.Float32bits(g) != math.Float32bits(w) {
				t.Fatalf("%s row %d: logit %d = %v (bits %#x), want %v (bits %#x)", name, r, id,
					g, math.Float32bits(g), w, math.Float32bits(w))
			}
		}
		if !slices.ContainsFunc(gotRow, func(v float32) bool { return math.IsInf(float64(v), -1) }) {
			t.Fatalf("%s row %d: no logit is masked outside the rescore window", name, r)
		}
	}
}

// The two-stage head must draw from the same distribution Unembed does: the
// top-k ids and the logit bits at them are Unembed's exactly, and every logit
// outside the rescore window is -inf. Rows come as one or several requests'
// blocks, with and without the softcap, at a small width and at the model's,
// where MLX takes its serving routes (on M5, BF16 activations for 16 padded
// rows and 8-bit activations for 32).
func TestTwoStageHeadMatchesBF16Head(t *testing.T) {
	mlxtest.SkipHeavy(t)
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		rng := rand.New(rand.NewPCG(101, 103))
		const k = 40
		sizes := []struct {
			vocab, width int
			scale        float64
		}{{2048, 256, 0.5}, {16384, 2304, 0.05}}
		shapes := [][2]int{{1, 1}, {1, 4}, {1, 8}, {9, 1}, {2, 8}, {3, 8}, {4, 7}, {batchedRequests, shortTargetRows}}
		for _, size := range sizes {
			weight := tiedRows(rng, size.scale, size.vocab, size.width)
			for _, logitCap := range []float32{30, 0} {
				m := newTwoStageTestModel(weight, logitCap)
				for _, shape := range shapes {
					name := fmt.Sprintf("width %d cap %v %v", size.width, logitCap, shape)
					hidden := draftTestValues(rng, 1, shape[0], shape[1], size.width)
					requireTwoStageHeadMatches(t, name, m, hidden, k)
				}
			}
		}
	})
}

// The two-stage head declines past its bounds: longer blocks take Unembed's
// FP32 head, and larger forwards the BF16 head.
func TestTwoStageHeadBounds(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		rng := rand.New(rand.NewPCG(101, 103))
		const width = 256
		m := newTwoStageTestModel(tiedRows(rng, 0.5, 2048, width), 30)
		for _, shape := range [][2]int{{1, shortTargetRows + 1}, {batchedRequests + 1, shortTargetRows}, {twoStageHeadRows + 1, 1}} {
			if m.UnembedTopK(draftTestValues(rng, 1, shape[0], shape[1], width), 40) != nil {
				t.Fatalf("%v: the two-stage head served past its bounds", shape)
			}
		}
	})
}
