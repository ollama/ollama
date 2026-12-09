package mlxrunner

import (
	"os"
	"strconv"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// dflashCut is the DFlash2 draft policy's confidence cut: the cumulative
// draft-path probability below which a sparse (block-selector) proposal is cut
// before verification, keeping at least one draft.
var dflashCut = func() float64 { // PROBE: INK_DFLASH_CUT override
	if v, err := strconv.ParseFloat(os.Getenv("INK_DFLASH_CUT"), 64); err == nil {
		return v
	}
	return 0.15
}()

// batchDraftCap caps each round's drafts when several rounds share one
// verification forward. Shared rows read more experts than one request's
// confidence cut accounts for: on M5 Ultra, three drafts took two requests
// from 168 to 190 tokens/s and four from 210 to 231 over keeping up to seven.
var batchDraftCap = func() int { // PROBE: INK_BATCHCAP override
	if v, err := strconv.Atoi(os.Getenv("INK_BATCHCAP")); err == nil {
		return v
	}
	return 3
}()

// chosenProbs is chosenProbArray read back. PROBE
func chosenProbs(c *draftCandidates) []float32 {
	var q []float32
	mlx.Scoped(func() {
		chosen := chosenProbArray(c)
		mlx.Eval(chosen)
		q = chosen.Floats()
	})
	return q
}

// chosenProbArray gives each drafted token's probability: the drafter's
// confidence where the proposal is a point mass, else the proposal's.
func chosenProbArray(c *draftCandidates) *mlx.Array {
	n := c.tokens.Dim(1)
	probs := c.dist.Probs
	if c.confidence != nil {
		probs = c.confidence
	}
	hit := c.dist.IDs.Equal(c.tokens.Reshape(n, 1)).AsType(mlx.DTypeFloat32)
	return probs.AsType(mlx.DTypeFloat32).Multiply(hit).SumAxis(-1, false)
}

// collisionProbArray gives, for each drafted position, the probability that
// two draws from its proposal agree: the expected proposal probability of the
// token drawn there.
func collisionProbArray(c *draftCandidates) *mlx.Array {
	probs := c.dist.Probs.AsType(mlx.DTypeFloat32)
	return probs.Multiply(probs).SumAxis(-1, false)
}

// draftKeep returns how many of c's drafts the confidence cut keeps: all of
// them when c has no sparse proposal distribution to judge.
//
// A greedy lane's acceptance keeps the target's argmax whatever rows it
// verifies, so its cut reads each drafted token's own probability. A sampled
// lane's cut must not: verifying a draft only when the draft itself was
// likely leaves rejection sampling's proposal off the distribution it was
// drawn from (with q = {a: 0.9, b: 0.1} and the target's p = {a: 0.5, b: 0.5},
// cutting b emits a with probability 0.55). Its cut reads the drafts before a
// position and, at the position, the expected probability of a draw.
func draftKeep(c *draftCandidates, sampled bool) int {
	return draftKeeps([]*draftCandidates{c}, []bool{sampled})[0]
}

// draftKeeps is draftKeep for several proposals, read back in one
// evaluation.
func draftKeeps(cs []*draftCandidates, sampled []bool) []int {
	// For each judged proposal, the chosen tokens' probabilities and what
	// the cut multiplies in at each position: the chosen probability for a
	// greedy lane, the expected probability of a draw for a sampled one.
	chosen, expected := make([][]float32, len(cs)), make([][]float32, len(cs))
	mlx.Scoped(func() {
		var arrays []*mlx.Array
		for _, c := range cs {
			if c.dist.IDs == nil || c.dist.Probs == nil {
				continue
			}
			arrays = append(arrays, chosenProbArray(c), collisionProbArray(c))
		}
		if len(arrays) == 0 {
			return
		}
		mlx.Eval(arrays...)
		for i, c := range cs {
			if c.dist.IDs == nil || c.dist.Probs == nil {
				continue
			}
			chosen[i], arrays = arrays[0].Floats(), arrays[1:]
			expected[i], arrays = arrays[0].Floats(), arrays[1:]
			if !sampled[i] {
				expected[i] = chosen[i]
			}
		}
	})
	keeps := make([]int, len(cs))
	for i, c := range cs {
		if chosen[i] == nil {
			keeps[i] = c.tokens.Dim(1)
			continue
		}
		// The cut keeps a position while the drafts before it and the
		// position's own factor stay likely enough, and keeps at least one.
		prefix := 1.0
		for j := range chosen[i] {
			if prefix*float64(expected[i][j]) < dflashCut && keeps[i] >= 1 {
				break
			}
			keeps[i]++
			prefix *= float64(chosen[i][j])
		}
	}
	return keeps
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

// sampled reports whether s's request samples its tokens. A session without
// a runner is taken as sampled, whose cut holds for greedy lanes too.
func (s *speculationSession) sampled() bool {
	return s.spec.r == nil || !s.spec.r.Sampler.Greedy(s.spec.slotID)
}

func cutCandidates(c *draftCandidates, sampled bool) *draftCandidates {
	if c == nil {
		return nil
	}
	return c.truncate(draftKeep(c, sampled))
}

// cutRounds applies the confidence cut to equal-length rounds that share one
// verification forward. Every round keeps the most drafts any of them keeps,
// up to batchDraftCap, so the rounds stay one forward. Rounds without the cut
// keep them all.
func cutRounds(rounds []draftRound) {
	cs, sampled := make([]*draftCandidates, len(rounds)), make([]bool, len(rounds))
	for i, r := range rounds {
		if !r.s.cuts() {
			return
		}
		cs[i], sampled[i] = r.candidates, r.s.sampled()
	}
	if probeNoCut > 0 && len(rounds) > 1 { // PROBE: fixed batched width, no host sync
		for i := range rounds {
			rounds[i].candidates = rounds[i].candidates.truncate(probeNoCut)
		}
		return
	}
	keep := 0
	for _, k := range draftKeeps(cs, sampled) {
		keep = max(keep, k)
	}
	if len(rounds) > 1 {
		keep = min(keep, batchDraftCap)
	}
	for i := range rounds {
		rounds[i].candidates = rounds[i].candidates.truncate(keep)
	}
}
