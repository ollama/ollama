package mlxrunner

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

// aheadTestDraft is the real DFlash2 draft as the scheduler uses it, without
// ForwardAhead.
type aheadTestDraft interface {
	model.BlockSelector
	dflashBatchModel
	dflashBatchSelector
	dflashVerifiedModel
}

// aheadCountingDraft exposes the real draft's ForwardAhead and counts
// proposals drafted ahead and adopted.
type aheadCountingDraft struct {
	aheadTestDraft
	ahead              dflashAheadModel
	drafted, adoptions int
}

func (d *aheadCountingDraft) ForwardAhead(b *batch.Batch, count *mlx.Array, caches []cache.Layer) (*mlx.Array, []*mlx.Array, []*mlx.Array) {
	hidden, keys, values := d.ahead.ForwardAhead(b, count, caches)
	if hidden != nil {
		d.drafted++
	}
	return hidden, keys, values
}

func (d *aheadCountingDraft) CommitContext(offset, rows int, keys, values []*mlx.Array, caches []cache.Layer) {
	d.adoptions++
	d.ahead.CommitContext(offset, rows, keys, values, caches)
}

// aheadHiddenDraft hides ForwardAhead, so every round drafts after its
// verification, and counts the rounds drafted from every verified row.
type aheadHiddenDraft struct {
	aheadTestDraft
	verified int
}

func (d *aheadHiddenDraft) ForwardVerified(b *batch.Batch, rows int, caches []cache.Layer) *mlx.Array {
	d.verified++
	return d.aheadTestDraft.ForwardVerified(b, rows, caches)
}

func aheadRequest(t *testing.T, r *Runner, prompt string, count int, temperature float32) request {
	t.Helper()
	request := rippleRunnerRequest(t, r, prompt, count)
	request.SamplerOpts.Logprobs, request.SamplerOpts.TopLogprobs = false, 0
	request.SamplerOpts.Temperature = temperature
	if temperature > 0 {
		request.SamplerOpts.TopK = 5
	}
	request.Ctx = t.Context()
	return request
}

func aheadText(t *testing.T, request request, count int) string {
	t.Helper()
	var text strings.Builder
	for response := range request.Responses {
		if response.Error != nil {
			t.Fatal(*response.Error)
		}
		text.WriteString(response.Content)
	}
	if text.Len() != count {
		t.Fatalf("generated %q, want %d tokens", text.String(), count)
	}
	return text.String()
}

func runAheadRequest(t *testing.T, r *Runner, prompt string, count int, temperature float32) string {
	t.Helper()
	request := aheadRequest(t, r, prompt, count, temperature)
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	request.Ctx = ctx
	if err := runRippleScheduledRequest(r, request); err != nil {
		t.Fatal(err)
	}
	return aheadText(t, request, count)
}

// aheadPending reports whether the slot's request holds a proposal drafted
// ahead.
func aheadPending(slot *batchSlot) bool {
	if slot == nil || slot.request == nil || slot.request.spec == nil {
		return false
	}
	d, ok := slot.request.spec.drafter.(*dflashDraftSession)
	return ok && d.ahead != nil
}

// runStaggeredAheadRequests starts one request alone and admits a second once
// the first has generated join tokens, then steps both to completion. pending
// is whether the first held a proposal drafted ahead when the second joined.
func runStaggeredAheadRequests(t *testing.T, r *Runner, join int, temperature float32) (textA, textB string, pending bool) {
	t.Helper()
	const countA, countB = 40, 20
	a := aheadRequest(t, r, "abcdefghi", countA, temperature)
	b := aheadRequest(t, r, "cbacbacba", countB, temperature)
	s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
	joined, done := false, false
	for !done {
		if err := r.onMLX(t.Context(), func() error {
			mlx.Scoped(func() {
				if s.slots[0] == nil {
					s.admitGeneration(a, 0)
				} else if out := s.slots[0].request.output; !joined && out != nil && out.generated >= join {
					pending = aheadPending(s.slots[0])
					s.admitGeneration(b, 1)
					joined = true
				}
				s.step()
				if done = joined && s.slots[0].request == nil && s.slots[1].request == nil; done {
					for _, slot := range s.slots {
						slot.cache.close()
					}
				}
			})
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	return aheadText(t, a, countA), aheadText(t, b, countB), pending
}

// runCancelledAheadRequest cancels a request once it has generated cancelAt
// tokens, steps the runner until it lets go, and reports whether a proposal
// drafted ahead was outstanding at the cancel.
func runCancelledAheadRequest(t *testing.T, r *Runner, prompt string, count, cancelAt int, temperature float32) (pending bool) {
	t.Helper()
	request := aheadRequest(t, r, prompt, count, temperature)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	request.Ctx = ctx
	slot := &batchSlot{cache: r.cache, speculation: r.spec, targets: r.spec.targets}
	s := &batchScheduler{r: r, slots: []*batchSlot{slot}}
	admitted, cancelled := false, false
	for !admitted || slot.request != nil {
		if err := r.onMLX(t.Context(), func() error {
			mlx.Scoped(func() {
				if !admitted {
					s.admitGeneration(request, 0)
					admitted = true
				} else if out := slot.request.output; !cancelled && out != nil && out.generated >= cancelAt {
					pending = aheadPending(slot)
					cancel()
					cancelled = true
				}
				s.step()
			})
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	if !cancelled {
		t.Fatalf("request finished before %d tokens", cancelAt)
	}
	return pending
}

func liveArrays(t *testing.T) (live int) {
	t.Helper()
	mlxtest.Run(t, func(t *mlxtest.T) { live = mlx.LiveArrays() })
	return live
}

// A proposal drafted behind the verification changes nothing the request
// sees: greedy and seeded outputs match drafting after it, budget tails
// included, and the runner holds no more arrays afterwards.
func TestDFlashAheadMatchesDraftingAfter(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	for _, cut := range []bool{false, true} {
		for _, temperature := range []float32{0, 0.9} {
			t.Run(fmt.Sprintf("cut=%v/temperature=%v", cut, temperature), func(t *testing.T) {
				ahead := loadRippleRunner(t, name)
				counter := &aheadCountingDraft{aheadTestDraft: ahead.spec.draft.(aheadTestDraft), ahead: ahead.spec.draft.(dflashAheadModel)}
				ahead.spec.draft, ahead.spec.confidenceCut = counter, cut
				after := loadRippleRunner(t, name)
				hidden := &aheadHiddenDraft{aheadTestDraft: after.spec.draft.(aheadTestDraft)}
				after.spec.draft, after.spec.confidenceCut = hidden, cut

				for _, prompt := range []string{"abcdefghi", "cbacbacba"} {
					for _, count := range []int{3, 12, 40} {
						if got, want := runAheadRequest(t, ahead, prompt, count, temperature), runAheadRequest(t, after, prompt, count, temperature); got != want {
							t.Errorf("prompt %q budget %d: drafted ahead %q, drafted after %q", prompt, count, got, want)
						}
					}
				}
				if counter.drafted == 0 || counter.adoptions != counter.drafted {
					t.Fatalf("drafted ahead %d, adopted %d", counter.drafted, counter.adoptions)
				}
				if hidden.verified == 0 {
					t.Fatal("no round drafted after its verification from every verified row")
				}

				// The first repeats settle the prefix cache's entries.
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				live := liveArrays(t)
				runAheadRequest(t, ahead, "abcdefghi", 40, temperature)
				if got := liveArrays(t); got > live {
					t.Fatalf("live arrays grew from %d to %d after a repeated request", live, got)
				}
			})
		}
	}
}

// Only a fixed-depth round past the request's first, with budget for a full
// next block whatever it accepts, drafts ahead.
func TestAheadDrafts(t *testing.T) {
	for _, tc := range []struct {
		name                      string
		fixed                     bool
		rounds, remaining, drafts int
		want                      int
	}{
		{"fixed", true, 1, 40, 7, 7},
		{"first round", true, 0, 40, 7, 0},
		{"adaptive", false, 1, 40, 7, 0},
		{"budget tail", true, 1, 15, 7, 0},
		{"last full block", true, 1, 16, 7, 7},
	} {
		s := &speculationSession{fixedDepth: tc.fixed, limit: 7}
		s.stats.iterations = tc.rounds
		if got := s.aheadDrafts(tc.remaining, tc.drafts); got != tc.want {
			t.Errorf("%s: aheadDrafts(%d, %d) = %d, want %d", tc.name, tc.remaining, tc.drafts, got, tc.want)
		}
	}
}

// An adaptive block controller never drafts ahead, so its rounds keep
// projecting only the accepted rows.
func TestDFlashAdaptiveDraftsFromAcceptedRows(t *testing.T) {
	r := loadRippleRunner(t, writeRippleDFlash2RunnerModel(t))
	hidden := &aheadHiddenDraft{aheadTestDraft: r.spec.draft.(aheadTestDraft)}
	r.spec.draft = hidden
	r.spec.depth = newBlockDepthController()
	r.spec.depth.drafterLimit = r.spec.drafter.draftLimit()
	for _, temperature := range []float32{0, 0.9} {
		runAheadRequest(t, r, "abcdefghi", 40, temperature)
	}
	if hidden.verified != 0 {
		t.Fatalf("adaptive rounds drafted from every verified row %d times", hidden.verified)
	}
}

// A request that joins a lone one makes the next tick draft both together,
// dropping the block drafted ahead; its draws must not move either seeded
// stream.
func TestDFlashAheadDroppedWhenPeerJoins(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	for _, temperature := range []float32{0, 0.9} {
		t.Run(fmt.Sprintf("temperature=%v", temperature), func(t *testing.T) {
			ahead := loadRippleRunner(t, name)
			counter := &aheadCountingDraft{aheadTestDraft: ahead.spec.draft.(aheadTestDraft), ahead: ahead.spec.draft.(dflashAheadModel)}
			ahead.spec.draft = counter
			after := loadRippleRunner(t, name)
			after.spec.draft = &aheadHiddenDraft{aheadTestDraft: after.spec.draft.(aheadTestDraft)}

			for _, join := range []int{5, 12} {
				drafted, adoptions := counter.drafted, counter.adoptions
				gotA, gotB, pending := runStaggeredAheadRequests(t, ahead, join, temperature)
				if !pending || counter.drafted-drafted <= counter.adoptions-adoptions {
					t.Errorf("join at %d: pending %v, drafted ahead %d, adopted %d: no proposal was dropped at the join",
						join, pending, counter.drafted-drafted, counter.adoptions-adoptions)
				}
				wantA, wantB, _ := runStaggeredAheadRequests(t, after, join, temperature)
				if gotA != wantA || gotB != wantB {
					t.Errorf("join at %d: drafted ahead %q, %q; drafted after %q, %q", join, gotA, gotB, wantA, wantB)
				}
			}
		})
	}
}

// A request cancelled with a proposal outstanding leaves nothing behind: the
// next request on the same runner reuses its cache and matches drafting
// after, and the runner holds no more arrays afterwards.
func TestDFlashAheadCancelledWithProposal(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	for _, temperature := range []float32{0, 0.9} {
		t.Run(fmt.Sprintf("temperature=%v", temperature), func(t *testing.T) {
			ahead := loadRippleRunner(t, name)
			ahead.spec.draft = &aheadCountingDraft{aheadTestDraft: ahead.spec.draft.(aheadTestDraft), ahead: ahead.spec.draft.(dflashAheadModel)}
			after := loadRippleRunner(t, name)
			after.spec.draft = &aheadHiddenDraft{aheadTestDraft: after.spec.draft.(aheadTestDraft)}

			sequence := func(r *Runner) (string, bool) {
				pending := runCancelledAheadRequest(t, r, "abcdefghi", 40, 9, temperature)
				return runAheadRequest(t, r, "abcdefghi", 40, temperature), pending
			}
			got, pending := sequence(ahead)
			if !pending {
				t.Fatal("no proposal was outstanding at the cancel")
			}
			if want, _ := sequence(after); got != want {
				t.Errorf("after a cancel: drafted ahead %q, drafted after %q", got, want)
			}

			sequence(ahead)
			live := liveArrays(t)
			sequence(ahead)
			if got := liveArrays(t); got > live {
				t.Fatalf("live arrays grew from %d to %d after a repeated cancel", live, got)
			}
		})
	}
}
