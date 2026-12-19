package mlxrunner

import (
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// dflashCut is the DFlash2 draft policy's confidence cut: the cumulative
// draft-path probability below which a sparse (block-selector) proposal is cut
// before verification, keeping at least one draft.
const dflashCut = 0.15

// batchDraftCap caps each round's drafts when several rounds share one
// verification forward. The confidence cut judges each request alone, but
// shared rows read more experts, so a long draft that pays for itself solo
// slows every request in the batch. The cap was chosen by sweeping one to
// seven drafts with Inkling 2 Mini on M5 Ultra, M2 Ultra and M4 Pro, serving
// two to four requests greedily and at temperature 1: three was the best or
// close to it everywhere, while longer caps lost the most on smaller GPUs.
// Packed rounds, which keep each request's own cut, are not capped: the
// sweep did not cover them.
const batchDraftCap = 3

// chosenProbsGraph builds each drafted token's probability without evaluating
// it: the drafter's confidence where the proposal is a point mass, else the
// proposal's.
func chosenProbsGraph(c *draftCandidates) *mlx.Array {
	probs := c.dist.Probs
	if c.confidence != nil {
		probs = c.confidence
	}
	n := c.tokens.Dim(1)
	hit := c.dist.IDs.Equal(c.tokens.Reshape(n, 1)).AsType(mlx.DTypeFloat32)
	return probs.AsType(mlx.DTypeFloat32).Multiply(hit).SumAxis(-1, false)
}

// keepFrom counts the drafted prefix whose cumulative chosen probability
// stays above the cut, always keeping at least one.
func keepFrom(q []float32) int {
	keep, p := 0, 1.0
	for _, v := range q {
		p *= float64(v)
		if p < dflashCut && keep >= 1 {
			break
		}
		keep++
	}
	return keep
}

// draftKeeps returns how many of each candidates' drafts the confidence cut
// keeps: all of them for a candidate with no sparse proposal distribution to
// judge. Every candidate's chosen probabilities evaluate together, so a
// shared-verification round pays one readback sync instead of one per request.
// The per-candidate math is unchanged — the same graphs run, read together.
func draftKeeps(cands []*draftCandidates) []int {
	if len(cands) > 1 {
		logutil.Trace("mlx cut keeps", "rounds", len(cands), "syncs", 1)
	}
	keeps := make([]int, len(cands))
	mlx.Scoped(func() {
		chosen := make([]*mlx.Array, 0, len(cands))
		owners := make([]int, 0, len(cands))
		for i, c := range cands {
			if c.dist.IDs == nil || c.dist.Probs == nil {
				keeps[i] = c.tokens.Dim(1)
				continue
			}
			if c.chosen != nil {
				chosen = append(chosen, c.chosen)
			} else {
				chosen = append(chosen, chosenProbsGraph(c))
			}
			owners = append(owners, i)
		}
		mlx.Eval(chosen...)
		for j, a := range chosen {
			keeps[owners[j]] = keepFrom(a.Floats())
		}
	})
	return keeps
}

// draftKeep returns how many of c's drafts the confidence cut keeps: all of
// them when c has no sparse proposal distribution to judge.
func draftKeep(c *draftCandidates) int {
	return draftKeeps([]*draftCandidates{c})[0]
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

// verifiesPacked reports whether a session's rounds may join a packed
// verification forward, which carries a different row count per request: the
// target's Forward accepts packed batches and the request's rows are
// text-only.
func (s *speculationSession) verifiesPacked() bool {
	return s.spec.packedVerify && len(s.layout) == 0
}

// cutsDrafts reports whether a session's drafts go through the confidence
// cut: the fixed-depth block draft on a target that asked for the cut.
func (s *speculationSession) cutsDrafts() bool {
	return s.fixedDepth && s.spec.confidenceCut
}

// cutRounds applies the confidence cut to the rounds that share one
// verification forward. A packed forward carries a different row count per
// request, so each of its rounds keeps its own cut. Every other forward needs
// equal rows: its rounds keep the most drafts any of them keeps, and keep them
// all when one of them runs without the cut, and at most batchDraftCap.
func cutRounds(rounds []draftRound) {
	ragged := len(rounds) > 1
	for i := range rounds {
		if !rounds[i].s.verifiesPacked() {
			ragged = false
			break
		}
	}
	cands := make([]*draftCandidates, 0, len(rounds))
	owners := make([]int, 0, len(rounds))
	for i, r := range rounds {
		if !r.s.cutsDrafts() {
			if !ragged {
				return
			}
			continue
		}
		cands = append(cands, r.candidates)
		owners = append(owners, i)
	}
	if len(cands) == 0 {
		return
	}
	keeps := draftKeeps(cands)
	widest := 0
	for _, k := range keeps {
		widest = max(widest, k)
	}
	for j, i := range owners {
		keep := widest
		if ragged {
			keep = keeps[j]
		} else if len(rounds) > 1 {
			keep = min(keep, batchDraftCap)
		}
		rounds[i].candidates = rounds[i].candidates.truncate(keep)
	}
}
