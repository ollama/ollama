package mlxrunner

// The DFlash2 confidence cut: cutCandidates keeps the drafted prefix whose
// cumulative proposal probability stays above dflashCut, always keeps at
// least one draft, passes through what it cannot judge, and slices tokens
// and distribution rows together.

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/sample"
)

func TestCutCandidates(t *testing.T) {
	mlxtest.SkipIfUnavailable(t)

	// Each row drafts token t at ids column 0 with proposal probability p
	// and carries a decoy token at column 1.
	decoys := func(tokens []int32) []int32 {
		ids := make([]int32, 0, 2*len(tokens))
		for _, tok := range tokens {
			ids = append(ids, tok, tok+500)
		}
		return ids
	}
	probsFor := func(drafted []float32) []float32 {
		p := make([]float32, 0, 2*len(drafted))
		for _, v := range drafted {
			p = append(p, v, 1-v)
		}
		return p
	}
	newCandidates := func(tokens, ids []int32, drafted []float32) *draftCandidates {
		n := len(tokens)
		return &draftCandidates{
			tokens: mlx.FromValues(tokens, 1, n),
			dist: sample.Distribution{
				IDs:   mlx.FromValues(ids, n, len(ids)/n),
				Probs: mlx.FromValues(probsFor(drafted), n, len(ids)/n),
			},
		}
	}
	checkKeep := func(t *mlxtest.T, c *draftCandidates, want int) {
		t.Helper()
		got := cutCandidates(c)
		if want < 0 {
			if got != c {
				t.Fatalf("cutCandidates returned a new %v, want a passthrough", got)
			}
			return
		}
		if got == c {
			t.Fatalf("cutCandidates passed a chain through, want the first %d kept", want)
		}
		if dims := got.tokens.Dims(); !slices.Equal(dims, []int{1, want}) {
			t.Fatalf("kept tokens %v, want [1, %d]", dims, want)
		}
		if ids := got.dist.IDs.Dims(); !slices.Equal(ids, []int{want, 2}) {
			t.Fatalf("kept distribution rows %v, want [%d, 2]", ids, want)
		}
		if g, w := got.tokens.Ints(), c.tokens.Ints()[:want]; !slices.Equal(g, w) {
			t.Fatalf("kept tokens %v, want prefix %v", g, w)
		}
		if g, w := got.dist.IDs.Ints(), c.dist.IDs.Ints()[:2*want]; !slices.Equal(g, w) {
			t.Fatalf("kept ids %v, want prefix %v", g, w)
		}
		if g, w := got.dist.Probs.Floats(), c.dist.Probs.Floats()[:2*want]; !slices.Equal(g, w) {
			t.Fatalf("kept probs %v, want prefix %v", g, w)
		}
	}

	t.Run("passthrough", func(t *testing.T) {
		mlxtest.Run(t, func(t *mlxtest.T) {
			if got := cutCandidates(nil); got != nil {
				t.Fatal("nil candidates must pass through")
			}
			tokens := []int32{10, 11, 12, 13}
			dense := &draftCandidates{
				tokens: mlx.FromValues(tokens, 1, 4),
				dist:   sample.Distribution{Probs: mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 4, 512), 0.002)},
			}
			if got := cutCandidates(dense); got != dense {
				t.Fatal("a dense draft distribution must pass through")
			}
			noProbs := &draftCandidates{
				tokens: mlx.FromValues(tokens, 1, 4),
				dist:   sample.Distribution{IDs: mlx.FromValues(decoys(tokens), 4, 2)},
			}
			if got := cutCandidates(noProbs); got != noProbs {
				t.Fatal("candidates without proposal probabilities must pass through")
			}
		})
	})

	cases := []struct {
		name     string
		tokens   []int32
		drafted  []float32
		wantKeep int
	}{
		{"confident chain passes through", []int32{10, 11, 12, 13}, []float32{0.9, 0.9, 0.9, 0.9}, -1},
		{"cumulative above the cut passes through", []int32{10, 11}, []float32{0.9, 0.17}, -1},
		{"cut drops the tail past the threshold", []int32{10, 11, 12, 13}, []float32{0.9, 0.9, 0.2, 0.9}, 3},
		{"the first draft always survives", []int32{10, 11, 12}, []float32{0.1, 0.9, 0.9}, 1},
		{"a missing proposal probability keeps one", []int32{10, 11, 12}, []float32{0.9, 0.9, 0.9}, 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				ids := decoys(c.tokens)
				if c.name == "a missing proposal probability keeps one" {
					// The drafted tokens are absent from the proposal
					// support, so every chosen probability reads zero.
					ids = decoys([]int32{60, 61, 62})
				}
				cand := newCandidates(c.tokens, ids, c.drafted)
				if c.name == "confident chain passes through" {
					mlx.Eval(cand.Arrays()...)
					if q := chosenProbs(cand); !slices.Equal(q, c.drafted) {
						t.Fatalf("chosenProbs = %v, want %v", q, c.drafted)
					}
				}
				checkKeep(t, cand, c.wantKeep)
			})
		})
	}

	// A greedy proposal is a point mass; the cut reads the drafter's own
	// confidence and slices it with the proposal.
	t.Run("greedy confidence", func(t *testing.T) {
		mlxtest.Run(t, func(t *mlxtest.T) {
			tokens := []int32{10, 11, 12, 13}
			point := newCandidates(tokens, decoys(tokens), []float32{1, 1, 1, 1})
			checkKeep(t, point, -1)
			greedy := newCandidates(tokens, decoys(tokens), []float32{1, 1, 1, 1})
			greedy.confidence = mlx.FromValues(probsFor([]float32{0.9, 0.9, 0.2, 0.9}), 4, 2)
			checkKeep(t, greedy, 3)
			if dims := cutCandidates(greedy).confidence.Dims(); !slices.Equal(dims, []int{3, 2}) {
				t.Fatalf("kept confidence rows %v, want [3, 2]", dims)
			}
		})
	})

	// Rounds sharing one verification forward keep the longest kept prefix.
	lengths := func(rounds []draftRound) []int {
		var n []int
		for _, r := range rounds {
			n = append(n, r.candidates.tokens.Dim(1))
		}
		return n
	}
	t.Run("shared rounds", func(t *testing.T) {
		mlxtest.Run(t, func(t *mlxtest.T) {
			tokens := []int32{10, 11, 12, 13}
			newRounds := func(cut bool) []draftRound {
				s := &speculationSession{spec: &speculation{confidenceCut: true}, fixedDepth: true}
				other := &speculationSession{spec: &speculation{confidenceCut: cut}, fixedDepth: true}
				return []draftRound{
					{s: s, candidates: newCandidates(tokens, decoys(tokens), []float32{0.1, 0.9, 0.9, 0.9})},
					{s: other, candidates: newCandidates(tokens, decoys(tokens), []float32{0.9, 0.9, 0.2, 0.9})},
				}
			}
			rounds := newRounds(true)
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{3, 3}) {
				t.Fatalf("cut rounds kept %v drafts, want [3 3]", got)
			}
			rounds = newRounds(false)
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{4, 4}) {
				t.Fatalf("a round without the cut kept %v drafts, want [4 4]", got)
			}
			// Confident shared rounds stop at batchDraftCap drafts.
			s := &speculationSession{spec: &speculation{confidenceCut: true}, fixedDepth: true}
			rounds = []draftRound{
				{s: s, candidates: newCandidates(tokens, decoys(tokens), []float32{0.99, 0.99, 0.99, 0.99})},
				{s: s, candidates: newCandidates(tokens, decoys(tokens), []float32{0.99, 0.99, 0.99, 0.99})},
			}
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{batchDraftCap, batchDraftCap}) {
				t.Fatalf("confident shared rounds kept %v drafts, want %d each", got, batchDraftCap)
			}
			// Packed rounds keep their own cut, uncapped.
			packed := &speculationSession{spec: &speculation{confidenceCut: true, packedVerify: true}, fixedDepth: true}
			rounds = []draftRound{
				{s: packed, candidates: newCandidates(tokens, decoys(tokens), []float32{0.99, 0.99, 0.99, 0.99})},
				{s: packed, candidates: newCandidates(tokens, decoys(tokens), []float32{0.99, 0.1, 0.99, 0.99})},
			}
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{4, 1}) {
				t.Fatalf("confident packed rounds kept %v drafts, want [4 1]", got)
			}
		})
	})

	// Rounds that can verify packed keep their own confidence cut, so the
	// shared forward carries each request's own row count.
	t.Run("packed rounds keep their own cut", func(t *testing.T) {
		mlxtest.Run(t, func(t *mlxtest.T) {
			tokens := []int32{10, 11, 12, 13}
			newRounds := func(packed bool) []draftRound {
				s := &speculationSession{spec: &speculation{confidenceCut: true, packedVerify: packed}, fixedDepth: true}
				return []draftRound{
					{s: s, candidates: newCandidates(tokens, decoys(tokens), []float32{0.1, 0.9, 0.9, 0.9})},
					{s: s, candidates: newCandidates(tokens, decoys(tokens), []float32{0.9, 0.9, 0.2, 0.9})},
				}
			}
			rounds := newRounds(true)
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{1, 3}) {
				t.Fatalf("packed rounds kept %v drafts, want each round's own [1 3]", got)
			}
			// A packed round that runs without the cut keeps every draft.
			rounds = newRounds(true)
			rounds[1].s = &speculationSession{spec: &speculation{packedVerify: true}}
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{1, 4}) {
				t.Fatalf("a packed round without the cut kept %v drafts, want [1 4]", got)
			}
			// A target whose forward cannot take packed rows keeps the shared
			// widest cut.
			rounds = newRounds(false)
			cutRounds(rounds)
			if got := lengths(rounds); !slices.Equal(got, []int{3, 3}) {
				t.Fatalf("rounds without packed rows kept %v drafts, want [3 3]", got)
			}
		})
	})

	// The batched keep count reads every round's chosen probabilities in one
	// sync and must judge each candidate exactly as its solo readback would.
	t.Run("batched keeps match solo", func(t *testing.T) {
		mlxtest.Run(t, func(t *mlxtest.T) {
			mixed := []*draftCandidates{
				newCandidates([]int32{10, 11, 12, 13}, decoys([]int32{10, 11, 12, 13}), []float32{0.9, 0.9, 0.2, 0.9}),
				newCandidates([]int32{20, 21}, decoys([]int32{20, 21}), []float32{0.1, 0.9}),
				newCandidates([]int32{30, 31, 32}, decoys([]int32{30, 31, 32}), []float32{0.9, 0.9, 0.9}),
				{tokens: mlx.FromValues([]int32{40, 41}, 1, 2), dist: sample.Distribution{IDs: mlx.FromValues(decoys([]int32{40, 41}), 2, 2)}},
			}
			got := draftKeeps(mixed)
			if !slices.Equal(got, []int{3, 1, 3, 2}) {
				t.Fatalf("draftKeeps = %v, want [3 1 3 2] (a candidate without probs keeps all)", got)
			}
			for i, c := range mixed[:3] {
				if solo := draftKeep(c); solo != got[i] {
					t.Fatalf("candidate %d batched keep %d, solo keep %d", i, got[i], solo)
				}
			}
		})
	})
}

// chosenProbs evaluates chosenProbsGraph for c.
func chosenProbs(c *draftCandidates) []float32 {
	var q []float32
	mlx.Scoped(func() {
		chosen := chosenProbsGraph(c)
		mlx.Eval(chosen)
		q = chosen.Floats()
	})
	return q
}
