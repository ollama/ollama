package mlxrunner

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// dflashCut is the DFlash2 draft policy's confidence cut: the cumulative
// draft-path probability below which a sparse (block-selector) proposal is cut
// before verification, keeping at least one draft.
const dflashCut = 0.15

// chosenProbs reads each drafted token's probability: the drafter's
// confidence where the proposal is a point mass, else the proposal's.
func chosenProbs(c *draftCandidates) []float32 {
	n := c.tokens.Dim(1)
	probs := c.dist.Probs
	if c.confidence != nil {
		probs = c.confidence
	}
	var q []float32
	mlx.Scoped(func() {
		hit := c.dist.IDs.Equal(c.tokens.Reshape(n, 1)).AsType(mlx.DTypeFloat32)
		chosen := probs.AsType(mlx.DTypeFloat32).Multiply(hit).SumAxis(-1, false)
		mlx.Eval(chosen)
		q = chosen.Floats()
	})
	return q
}

// draftKeep returns how many of c's drafts the confidence cut keeps: all of
// them when c has no sparse proposal distribution to judge.
func draftKeep(c *draftCandidates) int {
	if c.dist.IDs == nil || c.dist.Probs == nil {
		return c.tokens.Dim(1)
	}
	keep, p := 0, 1.0
	for _, v := range chosenProbs(c) {
		p *= float64(v)
		if p < dflashCut && keep >= 1 {
			break
		}
		keep++
	}
	return keep
}

// truncate returns c's first n drafts, or c when it has no more than n.
func (c *draftCandidates) truncate(n int) *draftCandidates {
	if n >= c.tokens.Dim(1) {
		return c
	}
	var out *draftCandidates
	mlx.ScopedArrays(func() []*mlx.Array {
		out = &draftCandidates{
			tokens: c.tokens.Slice(mlx.Slice(), mlx.Slice(0, n)),
			dist: sample.Distribution{
				IDs:   c.dist.IDs.Slice(mlx.Slice(0, n), mlx.Slice()),
				Probs: c.dist.Probs.Slice(mlx.Slice(0, n), mlx.Slice()),
			},
		}
		if c.confidence != nil {
			out.confidence = c.confidence.Slice(mlx.Slice(0, n), mlx.Slice())
		}
		return out.Arrays()
	})
	return out
}

func cutCandidates(c *draftCandidates) *draftCandidates {
	if c == nil {
		return nil
	}
	return c.truncate(draftKeep(c))
}

// cutRounds applies the confidence cut to equal-length rounds that share one
// verification forward. Every round keeps the most drafts any of them keeps,
// so the rounds stay one forward. Rounds without the cut keep them all.
func cutRounds(rounds []draftRound) {
	keep := 0
	for _, r := range rounds {
		if !r.s.fixedDepth || !r.s.spec.confidenceCut {
			return
		}
		keep = max(keep, draftKeep(r.candidates))
	}
	for i := range rounds {
		rounds[i].candidates = rounds[i].candidates.truncate(keep)
	}
}
