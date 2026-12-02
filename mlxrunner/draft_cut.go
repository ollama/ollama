package mlxrunner

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// dflashCut is the DFlash2 draft policy's confidence cut: the cumulative
// draft-path probability below which a sparse (block-selector) proposal is cut
// before verification, keeping at least one draft.
const dflashCut = 0.15

// chosenProbs reads each drafted token's proposal probability.
func chosenProbs(c *draftCandidates) []float32 {
	n := c.tokens.Dim(1)
	var q []float32
	mlx.Scoped(func() {
		hit := c.dist.IDs.Equal(c.tokens.Reshape(n, 1)).AsType(mlx.DTypeFloat32)
		chosen := c.dist.Probs.AsType(mlx.DTypeFloat32).Multiply(hit).SumAxis(-1, false)
		mlx.Eval(chosen)
		q = chosen.Floats()
	})
	return q
}

func cutCandidates(c *draftCandidates) *draftCandidates {
	if c == nil || c.dist.IDs == nil || c.dist.Probs == nil {
		return c
	}
	q := chosenProbs(c)
	keep, p := 0, 1.0
	for _, v := range q {
		p *= float64(v)
		if p < dflashCut && keep >= 1 {
			break
		}
		keep++
	}
	if keep >= len(q) {
		return c
	}
	var out *draftCandidates
	mlx.ScopedArrays(func() []*mlx.Array {
		out = &draftCandidates{
			tokens: c.tokens.Slice(mlx.Slice(), mlx.Slice(0, keep)),
			dist: sample.Distribution{
				IDs:   c.dist.IDs.Slice(mlx.Slice(0, keep), mlx.Slice()),
				Probs: c.dist.Probs.Slice(mlx.Slice(0, keep), mlx.Slice()),
			},
		}
		return out.Arrays()
	})
	return out
}
