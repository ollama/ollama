package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

type schedulingModel struct {
	fakeMTPModel
	batches []int
}

func (m *schedulingModel) NewCaches() []cache.Cache { return []cache.Cache{cache.NewKVCache()} }
func (m *schedulingModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	B, L := b.InputIDs.Dim(0), b.InputIDs.Dim(1)
	m.batches = append(m.batches, B)
	m.forwards = append(m.forwards, forwardCall{offset: b.SeqOffsets[0], n: int32(L)})
	m.layouts = append(m.layouts, b.Layout)
	kv := b.InputIDs.AsType(mlx.DTypeFloat32).Reshape(B, 1, L, 1)
	cs[0].(cache.Attention).Update(b, kv, kv)
	ids := b.InputIDs.Ints()
	if m.predict != nil {
		for i, id := range ids {
			ids[i] = m.predict[id]
		}
	}
	out := oneHotLogits(ids).Reshape(B, L, mtpTestVocab)
	return out, out
}

func TestBatchSchedulerLifecycle(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		r.cache = newPrefixCache(m.NewCaches())
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{}, r.cache.caches, nil)
		defer r.cache.close()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		defer func() {
			for _, slot := range s.slots {
				if slot != nil {
					slot.cache.close()
				}
			}
			r.Sampler.Free()
		}()
		request := func(ctx context.Context, id int32, n int) request {
			return request{
				Ctx: ctx, Tokens: []int32{id, id, id}, Responses: make(chan CompletionResponse, 1),
				CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: n}}, SamplerOpts: sample.Options{Temperature: 0, Logprobs: true, TopLogprobs: 2},
			}
		}
		step := func() {
			t.Helper()
			mlx.Scoped(func() {
				s.step()
			})
		}
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		// Keep history available while checking scheduling and prefix reuse.
		a := request(ctx, 1, 20)
		mlx.Scoped(func() { s.admitGeneration(a, s.selectSlot(a)) })
		step()
		step()
		step()
		// A has started streaming before the second request arrives.
		if len(a.Responses) == 0 {
			t.Fatal("first request has not emitted")
		}
		b := request(context.Background(), 2, 4)
		b.Tokens = slices.Repeat([]int32{2}, prefillChunkSize()+3)
		mlx.Scoped(func() { s.admitGeneration(b, s.selectSlot(b)) })
		text := ""
		var final CompletionResponse
		for i := 0; i < 30 && !final.Done; i++ {
			step()
			select {
			case response := <-b.Responses:
				if response.Error != nil {
					t.Fatal(response.Error)
				}
				text += response.Content
				if response.Done {
					final = response
				}
			default:
			}
			// Let A decode while B prefills multiple chunks, then stop reading A.
			if i < 3 && len(a.Responses) > 0 {
				<-a.Responses
			}
		}
		if !final.Done || final.EvalCount != 4 {
			t.Fatalf("second request did not finish: %+v", final)
		}
		if want := strings.Repeat(tok.Decode([]int32{2}), 4); text != want {
			t.Fatalf("second response %q, want %q", text, want)
		}
		batched := false
		for _, n := range m.batches {
			batched = batched || n > 1
		}
		if !batched {
			t.Fatalf("never dispatched a shared forward: %v", m.batches)
		}
		if s.slots[0].request == nil {
			t.Fatal("slow first request unexpectedly finished")
		}
		cancel()
		step()
		// Reuse the cancelled slot for a different conversation; no token history leaks.
		c := request(context.Background(), 3, 2)
		mlx.Scoped(func() { s.admitGeneration(c, s.selectSlot(c)) })
		text = ""
		final = CompletionResponse{}
		for i := 0; i < 20 && !final.Done; i++ {
			step()
			select {
			case response := <-c.Responses:
				text += response.Content
				if response.Done {
					final = response
				}
				if response.Error != nil {
					t.Fatal(response.Error)
				}
			default:
			}
		}
		if !final.Done || text != strings.Repeat(tok.Decode([]int32{3}), 2) {
			t.Fatalf("reused slot response %q: %+v", text, final)
		}
		step()
		// An idle slot still retains ordinary prefix reuse.
		again := request(context.Background(), 2, 1)
		mlx.Scoped(func() { s.admitGeneration(again, s.selectSlot(again)) })
		final = CompletionResponse{}
		for i := 0; i < 20 && !final.Done; i++ {
			step()
			select {
			case response := <-again.Responses:
				if response.Done {
					final = response
				}
			default:
			}
		}
		if !final.Done || final.PromptEvalCachedCount == nil || *final.PromptEvalCachedCount < 2 {
			t.Fatalf("repeat lost cached prompt: %+v", final)
		}
		step()
	})
}

func TestBatchSchedulerGrammarErrorStatus(t *testing.T) {
	badGrammar := api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "invalid structured output grammar"}
	for _, tc := range []struct {
		name string
		err  error
		want api.StatusError
	}{
		{"client error", badGrammar, badGrammar},
		{"wrapped client error", fmt.Errorf("compiling grammar: %w", badGrammar), badGrammar},
		{"internal error", errors.New("grammar engine closed"), api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: "grammar engine closed"}},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			tok := newTestTokenizer(t, []int32{7})
			m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096)}
			defer r.Sampler.Free()
			s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
			compilation := &grammarCompilation{done: make(chan struct{}), err: tc.err}
			close(compilation.done)
			req := request{
				Ctx: context.Background(), Tokens: []int32{1}, Responses: make(chan CompletionResponse, 8), Grammar: compilation,
				CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 2}},
			}
			mlx.Scoped(func() { s.admit(req) })
			defer s.slots[0].cache.close()
			for range 4 {
				mlx.Scoped(func() { s.step() })
			}
			select {
			case response := <-req.Responses:
				if response.Error == nil || *response.Error != tc.want {
					t.Fatalf("completion error = %#v, want %#v", response.Error, tc.want)
				}
			default:
				t.Fatal("grammar failure did not produce a completion error")
			}
			if s.slots[0].request != nil {
				t.Fatal("grammar failure did not release its slot")
			}
		})
	}
}

func TestBatchSchedulerWaitingGrammarDoesNotBlockDecode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		a := request{Ctx: ctx, Tokens: []int32{1}, Responses: make(chan CompletionResponse, 8), Grammar: &grammarCompilation{done: make(chan struct{})}, CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 2}}}
		b := request{Ctx: context.Background(), Tokens: []int32{2}, Responses: make(chan CompletionResponse, 8), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 2}}}
		mlx.Scoped(func() { s.admit(a); s.admit(b) })
		for range 10 {
			mlx.Scoped(func() {
				s.step()
			})
		}
		done := false
		for len(b.Responses) > 0 {
			done = done || (<-b.Responses).Done
		}
		if !done {
			t.Fatal("grammar compilation stalled another request")
		}
		cancel()
		mlx.Scoped(func() { s.step() })
		for _, slot := range s.slots {
			slot.cache.close()
		}
		r.Sampler.Free()
	})
}

func TestBatchSchedulerGrammarWaitPromptTiming(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096)}
		defer r.Sampler.Free()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		compilation := &grammarCompilation{done: make(chan struct{})}
		req := request{
			Ctx: context.Background(), Tokens: []int32{1, 1, 1}, Responses: make(chan CompletionResponse, 8), Grammar: compilation,
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 2}},
		}
		mlx.Scoped(func() { s.admit(req); s.step() })
		defer s.slots[0].cache.close()
		p := s.slots[0].request.prefill
		if p == nil || p.processed != len(req.Tokens)-1 {
			t.Fatal("prompt did not finish while grammar compilation was pending")
		}
		// Simulate a long wait after prefill without sleeping or imposing
		// a tight wall-clock assertion on the test machine.
		p.started = p.started.Add(-time.Hour)
		for range 3 {
			mlx.Scoped(func() { s.step() })
		}
		if len(req.Responses) != 0 {
			t.Fatal("generation started before grammar compilation finished")
		}
		close(compilation.done)
		for range 10 {
			mlx.Scoped(func() { s.step() })
		}
		if s.slots[0].request != nil {
			t.Fatal("request did not finish after grammar compilation")
		}
		var final CompletionResponse
		for response := range req.Responses {
			if response.Error != nil {
				t.Fatal(response.Error)
			}
			if response.Done {
				final = response
			}
		}
		if !final.Done || final.EvalCount != 2 {
			t.Fatalf("request did not finish: %+v", final)
		}
		if final.PromptEvalDuration <= 0 || final.PromptEvalDuration >= time.Minute {
			t.Fatalf("prompt duration includes grammar wait: %v", final.PromptEvalDuration)
		}
	})
}

// This head uses ordinary KV storage so the test checks real snapshot rollback
// and the draft's look-ahead pairing across repeated mode transitions.
type schedulingDraft struct {
	fakeMTPDraft
}

func (d *schedulingDraft) NewCaches() []cache.Cache { return []cache.Cache{cache.NewKVCache()} }
func (d *schedulingDraft) Forward(b *batch.Batch, _, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	B, L := b.InputIDs.Dim(0), b.InputIDs.Dim(1)
	d.batches = append(d.batches, B)
	kv := b.InputIDs.AsType(mlx.DTypeFloat32).Reshape(B, 1, L, 1)
	cs[0].(cache.Attention).Update(b, kv, kv)
	ids := b.InputIDs.Ints()
	for i, id := range ids {
		ids[i] = d.predict[id]
	}
	out := oneHotLogits(ids).Reshape(B, L, mtpTestVocab)
	return out, out
}

func TestBatchSchedulerDraftHandoffs(t *testing.T) {
	for _, tc := range []struct {
		draft  string
		reject bool
	}{{"mtp", false}, {"mtp", true}, {"mtp-cache", false}, {"mtp-cache", true}, {"mtp-cache-batch", false}, {"mtp-cache-batch", true}, {"dflash", false}, {"dflash", true}, {"dflash2", true}, {"dflash2-batch", true}} {
		t.Run(fmt.Sprintf("%s/reject=%t", tc.draft, tc.reject), func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				predict := map[int32]int32{0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
				draftPredict := maps.Clone(predict)
				if tc.reject {
					draftPredict[3] = 1
				}
				tok := newTestTokenizer(t, []int32{7})
				m := &schedulingModel{fakeMTPModel: fakeMTPModel{predict: predict, tok: tok}}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
				r.cache = newPrefixCache(m.NewCaches())
				var draft model.DraftModel = &fakeMTPDraft{predict: draftPredict}
				var batchDraft *batchedSelectedBlockDraft
				var sharedMTP *schedulingDraft
				switch tc.draft {
				case "mtp-cache", "mtp-cache-batch":
					head := &schedulingDraft{fakeMTPDraft: fakeMTPDraft{predict: draftPredict}}
					draft = head
					if tc.draft == "mtp-cache-batch" {
						sharedMTP = head
					}
				case "dflash":
					draft = &fakeBlockDraft{predict: draftPredict, blockSize: 8, maskToken: 7}
				case "dflash2", "dflash2-batch":
					// The selector intentionally proposes wrong tokens to exercise
					// sparse-proposal rejection across the same mode transitions.
					selected := &selectedBlockDraft{&fakeBlockDraft{predict: draftPredict, blockSize: 8, maskToken: 7}}
					draft = selected
					if tc.draft == "dflash2-batch" {
						batchDraft = &batchedSelectedBlockDraft{selectedBlockDraft: selected}
						draft = batchDraft
					}
				}
				_, fixedDepth := draft.(model.BlockSelector)
				r.spec = newSpeculation(r, pipelineSlot, draft, r.cache.caches, nil)
				s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
				defer func() {
					for _, slot := range s.slots {
						if slot != nil {
							if slot.request != nil {
								s.finish(slot, context.Canceled)
							}
							slot.cache.close()
						}
					}
					r.cache.close()
					r.Sampler.Free()
				}()
				newRequest := func(ctx context.Context, seed int32, budget int) request {
					return request{
						Ctx: ctx, Tokens: []int32{0, 0, seed}, Responses: make(chan CompletionResponse, 128),
						CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: budget}},
						SamplerOpts:       sample.Options{Temperature: 0.7, UseSeed: true, Seed: int(seed), RepeatPenalty: 1.1, RepeatLastN: 8},
					}
				}
				step := func() {
					t.Helper()
					mlx.Scoped(func() {
						s.step()
						for _, slot := range s.slots {
							if slot == nil || slot.request == nil {
								continue
							}
							req := slot.request
							if fixedDepth && (!req.spec.fixedDepth || req.spec.limit != dflash2Depth) {
								t.Fatalf("slot %d lost DFlash2 depth: fixed=%t limit=%d", slot.id, req.spec.fixedDepth, req.spec.limit)
							}
							// The scheduler defers a verified round's rollback
							// under the next draft; the committed chain these
							// assertions walk is what remains once it has run.
							req.spec.drainRollback()
							// Every target write follows the request's own token chain,
							// even across speculative rejection, join, leave and cancel.
							want := slices.Clone(req.request.Tokens)
							for len(want) < slot.targets[0].Offset() {
								want = append(want, predict[want[len(want)-1]])
							}
							if state := slot.targets[0].State(); len(state) > 0 {
								for i, token := range state[0].Floats() {
									if int32(token) != want[i] {
										t.Fatalf("slot %d target position %d: got %v, want %d", slot.id, i, token, want[i])
									}
								}
							}
						}
					})
				}
				// Handoffs must restore saved state regardless of host pressure.
				admit := func(req request) {
					mlx.Scoped(func() {
						s.admitGeneration(req, s.selectSlot(req))
						for _, slot := range s.slots {
							if slot != nil && slot.request != nil && !slot.request.spec.fixedDepth {
								if sharedMTP != nil {
									// Seed the initial solo step, while retaining the actual adaptive controller.
									slot.request.spec.limit = 3
								} else {
									pinDraftLimit(slot.request.spec, 3)
								}
							}
						}
						if sharedMTP != nil {
							// Keep the handoff path deterministic: these tests validate state, not the cost predictor.
							c := newDepthController()
							c.cost.observe(0, time.Second)
							c.cost.observe(1, time.Microsecond)
							c.scheduled = 1
							s.drafting.depths = map[draftBatchSize]*depthController{{rows: 2, drafting: 2}: c}
						}
					})
				}
				a := newRequest(context.Background(), 1, 20)
				admit(a)
				first := s.slots[0].request
				step()
				step()
				if first.spec.stats.drafted == 0 {
					t.Fatal("first request did not draft while alone")
				}
				before := first.spec.stats.drafted
				b := newRequest(context.Background(), 4, 60)
				admit(b)
				second := s.slots[1].request
				for range 30 {
					step()
					if first.finished {
						break
					}
				}
				if !first.finished || second.finished || first.spec.stats.drafted <= before {
					t.Fatalf("unexpected overlapping phase: first done=%t second done=%t drafts=%d->%d", first.finished, second.finished, before, first.spec.stats.drafted)
				}
				sharedVerification := false
				for i, rows := range m.batches {
					sharedVerification = sharedVerification || rows == 2 && m.forwards[i].n > 1
				}
				if !sharedVerification {
					t.Fatal("requests never shared a multi-token verification forward")
				}
				if tc.draft == "mtp" && draft.(*fakeMTPDraft).anchorChecks == 0 {
					t.Fatal("cacheless anchor contract was never checked")
				}
				if batchDraft != nil && !slices.Contains(batchDraft.batches, 2) {
					t.Fatalf("overlapping requests never shared a draft forward: batches %v", batchDraft.batches)
				}
				if sharedMTP != nil {
					if !slices.Contains(sharedMTP.batches, 2) {
						t.Fatalf("enabled cached MTP never shared proposals: %v", sharedMTP.batches)
					}
					if tc.reject && first.spec.stats.accepted >= first.spec.stats.drafted {
						t.Fatal("shared MTP rejection was not exercised")
					}
				}
				for range 3 {
					step()
				}
				if second.spec.stats.drafted == 0 {
					t.Fatal("slot one did not resume drafting after slot zero finished")
				}
				before = second.spec.stats.drafted
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				batchesBeforeCancel := 0
				if batchDraft != nil {
					batchesBeforeCancel = len(batchDraft.batches)
				}
				mtpBeforeCancel := 0
				if sharedMTP != nil {
					mtpBeforeCancel = len(sharedMTP.batches)
				}
				c := newRequest(ctx, 6, 30)
				admit(c)
				third := s.slots[0].request
				step()
				step()
				if sharedMTP != nil {
					// The survivor may first settle its parked single-row pipeline.
					for range c.Options.NumPredict {
						if third.finished || slices.Contains(sharedMTP.batches[mtpBeforeCancel:], 2) {
							break
						}
						step()
					}
					if !slices.Contains(sharedMTP.batches[mtpBeforeCancel:], 2) || third.finished {
						t.Fatal("cancelled row did not enter an enabled shared MTP forward")
					}
				}
				if second.spec.stats.drafted <= before {
					t.Fatal("second request stopped drafting while third was active")
				}
				if batchDraft != nil && !slices.Contains(batchDraft.batches[batchesBeforeCancel:], 2) {
					t.Fatalf("cancelled request never shared a draft forward: batches %v", batchDraft.batches[batchesBeforeCancel:])
				}
				cancel()
				for range 70 {
					step()
					if second.finished {
						break
					}
				}
				step() // deliver final responses
				if !second.finished || !third.finished || second.spec.stats.drafted <= before {
					t.Fatal("cancellation did not let the survivor resume and finish")
				}
				for _, req := range []request{a, b} {
					got, final := collectResponses(req.Responses)
					var want strings.Builder
					next := req.Tokens[len(req.Tokens)-1]
					for range req.Options.NumPredict {
						next = predict[next]
						want.WriteString(tok.Decode([]int32{next}))
					}
					if !final.Done || final.EvalCount != req.Options.NumPredict || got != want.String() {
						t.Fatalf("seed %d result %q (%+v), want %q", req.Tokens[2], got, final, want.String())
					}
				}
				// Closing a completed or cancelled request levels its look-ahead
				// draft cache with the target before prefix snapshots are retained.
				for _, slot := range s.slots {
					if len(slot.speculation.draftKV) == 0 {
						continue
					}
					target, draft := slot.targets[0], slot.speculation.draftKV[0]
					if target.Offset() != draft.Offset() {
						t.Fatalf("slot %d target/draft offsets %d/%d", slot.id, target.Offset(), draft.Offset())
					}
					if _, ok := slot.speculation.draft.(model.BlockDraft); ok {
						// The block drafter keeps only this slot's committed target
						// features, with every speculative block rolled back.
						targetTokens := target.State()[0].Floats()
						for i, feature := range draft.State()[0].Floats() {
							if want := predict[int32(targetTokens[i])]; int32(feature) != want {
								t.Fatalf("slot %d draft position %d: got %v want feature %d", slot.id, i, feature, want)
							}
						}
					}
				}
				// Restore the second conversation after both slots have settled.
				again := newRequest(context.Background(), 4, 12)
				admit(again)
				for range 20 {
					step()
				}
				_, final := collectResponses(again.Responses)
				if !final.Done || final.PromptEvalCachedCount == nil || *final.PromptEvalCachedCount < 2 {
					t.Fatalf("restored request lost its prefix: %+v", final)
				}
			})
		})
	}
}

func TestBatchSchedulerCancelledAdmission(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	s := &batchScheduler{slots: make([]*batchSlot, 2)}
	responses := make(chan CompletionResponse, 1)
	s.admit(request{Ctx: ctx, Responses: responses})
	if _, open := <-responses; open || s.slots[0] != nil || s.slots[1] != nil {
		t.Fatal("cancelled request opened a cache or left its response channel open")
	}
}

func TestBatchSchedulerLayouts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096)}
		defer r.Sampler.Free()
		s := &batchScheduler{r: r}
		// Distinct opaque layouts stand for different image position tables. The
		// middle request is text-only; row order changes as clients join and leave.
		layouts := []any{"image-a", nil, "image-b"}
		for i, layout := range layouts {
			cs := m.NewCaches()
			defer cs[0].Free()
			r.Sampler.Add(i, sample.Options{Temperature: 0}, []int32{int32(i + 1)})
			var rowLayout []any
			if layout != nil {
				rowLayout = []any{layout}
			}
			d := r.pipelinedDecoder(i, nil, cs, mlx.FromValues([]int32{int32(i + 1)}, 1, 1), 0, rowLayout, nil)
			defer d.close()
			req := request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 100}}}
			s.slots = append(s.slots, &batchSlot{id: i, targets: cs, request: &batchRequest{decoder: d, output: newGenerationOutput(r, req, &cacheSession{}, 0)}})
		}
		for _, rows := range [][]int{{0, 1, 2}, {2, 0}, {1, 2}, {1}} {
			var ready []*batchSlot
			var want []any
			for _, row := range rows {
				ready = append(ready, s.slots[row])
				want = append(want, layouts[row])
			}
			if err := s.decode(ready, len(s.slots)); err != nil {
				t.Fatal(err)
			}
			got := m.layouts[len(m.layouts)-1]
			if len(rows) == 1 && rows[0] == 1 {
				want = nil
			}
			if !slices.Equal(got, want) {
				t.Fatalf("rows %v layout = %v, want %v", rows, got, want)
			}
		}
	})
}

func TestBatchSchedulerCacheErrorFinishesCohort(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		defer r.Sampler.Free()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		// Both are valid attention caches in isolation, but cannot be combined as
		// one layer. Exercise the scheduler's error delivery and subsequent reuse.
		for i, c := range []cache.Cache{cache.NewKVCache(), cache.NewRotatingKVCache(8)} {
			cs := []cache.Cache{c}
			s.slots[i] = &batchSlot{id: i, targets: cs, cache: newPrefixCache(cs)}
			defer s.slots[i].cache.close()
		}
		requests := make([]request, 2)
		for i := range requests {
			requests[i] = request{Ctx: context.Background(), Tokens: []int32{int32(i + 1)}, Responses: make(chan CompletionResponse, 8), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}}}
			mlx.Scoped(func() { s.admit(requests[i]) })
		}
		for range 8 {
			mlx.Scoped(func() { s.step() })
		}
		for i, req := range requests {
			sawError, closed := false, false
			for !closed {
				select {
				case response, ok := <-req.Responses:
					closed = !ok
					if response.Error != nil {
						sawError = strings.Contains(response.Error.Error(), "incompatible")
					}
				default:
					t.Fatalf("row %d left hanging after cache error", i)
				}
			}
			if !sawError || s.slots[i].request != nil {
				t.Fatalf("row %d did not finish with cache error", i)
			}
		}
		again := request{Ctx: context.Background(), Tokens: []int32{3}, Responses: make(chan CompletionResponse, 8), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 2}}}
		mlx.Scoped(func() { s.admit(again) })
		for range 8 {
			mlx.Scoped(func() { s.step() })
		}
		var final CompletionResponse
		for response := range again.Responses {
			if response.Error != nil {
				t.Fatal(response.Error)
			}
			if response.Done {
				final = response
			}
		}
		if !final.Done || final.EvalCount != 2 {
			t.Fatalf("request after cohort failure: %+v", final)
		}
	})
}

func TestBatchSchedulerShutdownWithBlockedReaders(t *testing.T) {
	worker := mlxtest.Worker(t)
	r := &Runner{parallel: 2, Requests: make(chan queuedRequest), mlxThread: worker}
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		r.Model = &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r.Tokenizer = tok
		r.Sampler = sample.New(4096)
	})
	defer func() {
		_ = worker.Do(context.Background(), func() error { r.Sampler.Free(); return nil })
	}()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- (&batchScheduler{r: r}).run(ctx, ctx.Done()) }()
	responses := []chan CompletionResponse{make(chan CompletionResponse, 1), make(chan CompletionResponse, 1)}
	for i, ch := range responses {
		req := request{Ctx: context.Background(), Tokens: []int32{int32(i + 1)}, Responses: ch, CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1000}}}
		select {
		case r.Requests <- req:
		case <-ctx.Done():
			t.Fatal("scheduler did not accept request", i)
		}
		select {
		case <-ch:
		case <-ctx.Done():
			t.Fatal("request did not begin streaming", i)
		}
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("scheduler exit = %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown stalled with blocked readers")
	}
	for i, ch := range responses {
	drain:
		for {
			select {
			case _, open := <-ch:
				if !open {
					break drain
				}
			default:
				t.Fatal("shutdown left response channel open", i)
			}
		}
	}
}

type recurrentSchedulingModel struct{ fakeMTPModel }

func (m *recurrentSchedulingModel) NewCaches() []cache.Cache {
	return []cache.Cache{cache.NewRecurrentCache(2, 3, 16, 128, 128)}
}

func (m *recurrentSchedulingModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	c := cs[0].(cache.Recurrent)
	h := c.Get(b, mlx.DTypeFloat32)
	boundaries := append(c.SnapshotSplits(b.InputIDs.Dim(1)), b.InputIDs.Dim(1))
	conv, delta := make([]*mlx.Array, len(boundaries)), make([]*mlx.Array, len(boundaries))
	for i, boundary := range boundaries {
		conv[i] = h.ConvState()
		delta[i] = mlx.AddScalar(h.DeltaState(), float32(boundary))
	}
	c.Put(b, conv, delta)
	out := oneHotLogits(b.InputIDs.Ints()).Reshape(b.InputIDs.Dim(0), b.InputIDs.Dim(1), mtpTestVocab)
	// Like a recurrent kernel, producing hidden state evaluates the shared
	// state allocation, but need not evaluate the cache's row copies.
	out = out.Add(mlx.Sum(delta[len(delta)-1].Reshape(-1), 0, false).Multiply(mlx.FromValue(float32(0))))
	return out, out
}

func TestBatchSchedulerMaterializesParkedState(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &recurrentSchedulingModel{fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096)}
		defer r.Sampler.Free()
		s := &batchScheduler{r: r}
		defer func() {
			for _, slot := range s.slots {
				slot.request.decoder.close()
				slot.targets[0].Free()
			}
		}()
		mlx.DefaultStream().Synchronize()
		before := mlx.ActiveMemory()
		mlx.Scoped(func() {
			for id := range 4 {
				cs := m.NewCaches()
				r.Sampler.Add(id, sample.Options{Temperature: 0}, nil)
				d := r.pipelinedDecoder(id, nil, cs, mlx.FromValues([]int32{int32(id + 1)}, 1, 1), 0, nil, nil)
				req := request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 100}}}
				s.slots = append(s.slots, &batchSlot{id: id, targets: cs, request: &batchRequest{decoder: d, output: newGenerationOutput(r, req, &cacheSession{}, 0)}})
			}
			if err := s.decode(s.slots, len(s.slots)); err != nil {
				t.Fatal(err)
			}
		})
		// Leave one reader parked without another forward or explicit State
		// evaluation. Closing peers must not leave their state pinned by it.
		for _, slot := range s.slots[1:] {
			slot.request.decoder.close()
			slot.targets[0].Free()
			r.Sampler.Remove(slot.id)
		}
		s.slots = s.slots[:1]
		mlx.DefaultStream().Synchronize()
		rowBytes := s.slots[0].targets[0].State()[1].NumBytes()
		if held := mlx.ActiveMemory() - before; held >= 2*rowBytes {
			t.Fatalf("parked row retained %d bytes, want one %d-byte state plus small sampling buffers", held, rowBytes)
		}
	})
}

// A shared round that ends its request on a stop string must not propose
// another round for it.
func TestBatchSchedulerStopStringEndsDrafting(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		r.cache = newPrefixCache(m.NewCaches())
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{}, r.cache.caches, nil)
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		// Price plain decode out so every shared tick drafts and the stop lands
		// in a verified round, not on the plain path.
		c := newDepthController()
		c.drafterLimit = 1
		c.cost.observe(0, time.Second)
		c.cost.observe(1, time.Microsecond)
		s.drafting.depths = map[draftBatchSize]*depthController{{rows: 2, drafting: 2}: c}
		defer func() {
			for _, slot := range s.slots {
				if slot.request != nil {
					s.finish(slot, context.Canceled)
				}
				slot.cache.close()
			}
			r.cache.close()
			r.Sampler.Free()
		}()
		var stopped *batchRequest
		mlx.Scoped(func() {
			for i, token := range []int32{1, 2} {
				options := api.Options{NumPredict: 1000}
				if i == 0 {
					// The model repeats its prompt token, so this stops mid-stream.
					options.Stop = []string{strings.Repeat("1", 12)}
				}
				s.admit(request{
					Ctx: context.Background(), Tokens: []int32{token, token}, Responses: make(chan CompletionResponse, 256),
					CompletionRequest: CompletionRequest{Options: options},
					SamplerOpts:       sample.Options{Temperature: 0},
				})
			}
			stopped = s.slots[0].request
		})
		for range 40 {
			mlx.Scoped(func() { s.step() })
			if stopped.finished {
				break
			}
		}
		if !stopped.finished || stopped.output.final.DoneReason != 0 {
			t.Fatal("the stop string did not finish the request")
		}
		if stopped.spec.stats.drafted == 0 {
			t.Fatal("the request finished before sharing a speculative round")
		}
		for _, g := range s.pending {
			if slices.Contains(g.slots, s.slots[0]) {
				t.Fatal("a request finished by a stop string proposed another round")
			}
		}
	})
}

// Cold slots must discover a useful speculative depth while both clients remain
// active, without learning peer costs as single-request costs.
func TestBatchSchedulerLearnsDraftDepth(t *testing.T) {
	for _, tc := range []struct {
		name             string
		logprobs, parked bool
	}{
		{name: "drafting peers"},
		{name: "plain peer", logprobs: true},
		{name: "parked probes", parked: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logprobs := tc.logprobs
			mlxtest.Run(t, func(t *mlxtest.T) {
				tok := newTestTokenizer(t, []int32{7})
				m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
				r.cache = newPrefixCache(m.NewCaches())
				r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{}, r.cache.caches, nil)
				s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
				if tc.parked {
					c := newDepthController()
					c.drafterLimit = 1
					c.cost.observe(0, time.Microsecond)
					c.cost.observe(1, time.Second)
					s.drafting.depths = map[draftBatchSize]*depthController{{rows: 2, drafting: 2}: c}
				}
				defer func() {
					for _, slot := range s.slots {
						if slot.request != nil {
							s.finish(slot, context.Canceled)
						}
						slot.cache.close()
					}
					r.cache.close()
					r.Sampler.Free()
				}()
				mlx.Scoped(func() {
					for i, token := range []int32{1, 2} {
						s.admit(request{
							Ctx: context.Background(), Tokens: []int32{token, token}, Responses: make(chan CompletionResponse, 256),
							CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1000}},
							SamplerOpts:       sample.Options{Temperature: 0, Logprobs: logprobs && i == 0},
						})
					}
				})
				for range 40 {
					mlx.Scoped(func() { s.step() })
				}
				drafting := 2
				if logprobs {
					drafting = 1
				}
				c := s.drafting.depths[draftBatchSize{rows: 2, drafting: drafting}]
				if c == nil || !c.cost.sampled(0) || !c.cost.sampled(1) {
					t.Fatal("concurrent controller did not sample plain and speculative costs")
				}
				if logprobs && c.plainTokens != 1 {
					t.Fatalf("plain tokens per drafting row = %v, want 1", c.plainTokens)
				}
				shared := false
				for i, rows := range m.batches {
					shared = shared || rows == drafting && m.forwards[i].n > 1
				}
				if !shared {
					t.Fatal("cold slots never shared speculative verification")
				}
				if !logprobs && !slices.Contains(r.spec.draft.(*fakeMTPDraft).batches, 2) {
					t.Fatal("concurrent controller never shared MTP proposals")
				}
				for _, slot := range s.slots {
					req := slot.request
					if req == nil || req.finished || req.spec.enabled && req.spec.stats.drafted == 0 {
						t.Fatalf("slot %d did not draft while continuously contending", slot.id)
					}
					if tc.parked && req.spec.stats.drafted < 3 {
						t.Fatalf("slot %d lost parked probes: drafted %d", slot.id, req.spec.stats.drafted)
					}
					if !req.spec.enabled && req.spec.stats.drafted != 0 {
						t.Fatalf("slot %d drafted despite requesting logprobs", slot.id)
					}
					if slot.speculation.depth.cost.ready() || slot.speculation.depth.scheduled != 0 {
						t.Fatalf("slot %d learned peer costs as isolated costs", slot.id)
					}
				}
				// A stalled reader must not contribute an elapsed-time sample for the
				// previous two-row batch, or prevent the other request from progressing.
				a, b := s.slots[0].request, s.slots[1].request
				for len(a.request.Responses) < cap(a.request.Responses) {
					a.request.Responses <- CompletionResponse{}
				}
				a.responses = append(a.responses, CompletionResponse{})
				before := b.output.generated
				costs := maps.Clone(c.cost.ewma)
				for range 6 {
					mlx.Scoped(func() { s.step() })
				}
				if b.output.generated <= before || !maps.Equal(costs, c.cost.ewma) {
					t.Fatal("backpressure stalled the peer or contaminated two-row costs")
				}
				if len(s.slots[1].speculation.depth.cost.ewma) != 0 {
					t.Fatal("only ready request learned contended costs as isolated costs")
				}
			})
		})
	}
}

func TestBatchBlockDepthChoosesForCurrentRequests(t *testing.T) {
	const width = 7
	draft := &dflashDrafter{blockSize: width + 1}
	row := func(enabled bool, accepted int) *batchSlot {
		spec := &speculation{drafter: draft, depth: newBlockDepthController()}
		spec.depth.drafterLimit = width
		session := &speculationSession{spec: spec, depth: spec.depth, enabled: enabled}
		if enabled {
			session.depth = spec.depth.forBlock()
			for range acceptanceMinSamples {
				session.depth.acc.observe(width, accepted)
			}
		}
		return &batchSlot{speculation: spec, request: &batchRequest{spec: session}}
	}
	// One row accepts the entire block. The other rejects its first draft.
	deep, shallow, plain := row(true, width), row(true, 0), row(false, 0)
	var batch batchDrafting
	choose := func(slots ...*batchSlot) *depthController {
		c := batch.begin(slots)
		if c == nil || !c.block {
			t.Fatal("responsive block controller missing from the batch")
		}
		c.cost.observe(0, 10*time.Millisecond)
		for n := 1; n < width; n++ {
			c.cost.observe(n, 60*time.Millisecond)
		}
		c.cost.observe(width, 36*time.Millisecond)
		batch.next(c)
		return c
	}
	// For two drafting rows, full depth produces 9 tokens in 36 ms, against
	// 2 in 10 ms when parked. Adding a plain peer reverses the decision.
	if got := choose(deep, shallow).scheduled; got != width {
		t.Fatalf("two drafting rows chose depth %d, want %d", got, width)
	}
	c := choose(plain, deep, shallow)
	if c.scheduled != 0 {
		t.Fatalf("batch with a plain row chose depth %d, want 0", c.scheduled)
	}
	// The same set retains its pending probe when resuming a parked pipeline.
	c.scheduled = 3
	batch.interrupt()
	if got := batch.begin([]*batchSlot{plain, deep, shallow}); got != c || got.scheduled != 3 {
		t.Fatal("incomplete round lost the pending probe for the same requests")
	}
	// Same number of rows and drafters, different request in the third slot.
	replacement := row(true, width)
	next := batch.begin([]*batchSlot{plain, deep, replacement})
	if next == c || next.cost != c.cost || next.scheduled != width {
		t.Fatal("new cohort must reuse the cost curve and start with a fresh block probe")
	}
	batch.next(next)
	if next.scheduled != width {
		t.Fatalf("two full-acceptance rows and a plain peer chose depth %d, want %d", next.scheduled, width)
	}
}

func TestBatchSchedulerBlockAcceptanceFollowsEachRow(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The test selector always chooses token zero. Each target row repeats
		// its own token, so one request always accepts and one always rejects.
		predict := map[int32]int32{0: 0, 1: 1, 2: 2}
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 3}
		r.cache = newPrefixCache(m.NewCaches())
		selector := &selectedBlockDraft{&fakeBlockDraft{predict: predict, blockSize: 8, maskToken: 7}}
		draft := &batchedAdaptiveBlockDraft{&batchedSelectedBlockDraft{selectedBlockDraft: selector}}
		r.spec = newSpeculation(r, pipelineSlot, draft, r.cache.caches, nil)
		if !r.spec.depth.block || !r.spec.depth.acc.pooled {
			t.Fatal("an adaptive block selector's speculation lacks the pooled block depth controller")
		}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 3)}
		defer func() {
			for _, slot := range s.slots {
				if slot.request != nil {
					s.finish(slot, context.Canceled)
				}
				slot.cache.close()
			}
			r.cache.close()
			r.Sampler.Free()
		}()
		mlx.Scoped(func() {
			for id := range 3 {
				s.admit(request{
					Ctx: context.Background(), Tokens: []int32{int32(id), int32(id)}, Responses: make(chan CompletionResponse, 256),
					CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 256}},
					SamplerOpts:       sample.Options{Temperature: 0, Logprobs: id == 2},
				})
			}
		})
		for range 16 {
			mlx.Scoped(func() { s.step() })
		}
		if !slices.Contains(draft.batches, 2) {
			t.Fatal("adaptive rows never shared a draft forward")
		}
		for i, slot := range s.slots {
			session := slot.request.spec
			if i == 2 {
				if session.stats.drafted != 0 || len(session.depth.acc.seen) != 1 {
					t.Fatal("logprobs row drafted or learned acceptance")
				}
				continue
			}
			a := session.depth.acc
			wantRate := 0.0
			if i == 0 {
				wantRate = 1
			}
			if len(a.seen) < 2 || a.seen[1] == 0 || a.rate[1] != wantRate {
				t.Fatalf("row %d acceptance rates %v, seen %v", i, a.rate, a.seen)
			}
		}

		// Block the rejecting row's output, then let it rejoin. Its evidence
		// stays with the request while the other rows run with their own costs.
		blocked := s.slots[1].request
		responses := blocked.request.Responses
		blocked.request.Responses = make(chan CompletionResponse)
		oldCosts := s.drafting.depths[draftBatchSize{rows: 3, drafting: 2}].cost
		for range 3 {
			mlx.Scoped(func() { s.step() })
		}
		if len(s.drafting.requests) != 2 || slices.Contains(s.drafting.requests, blocked) {
			t.Fatal("blocked request retained by the ready batch")
		}
		seen := blocked.spec.depth.acc.seen[1]
		mlx.Scoped(func() { s.step() })
		if blocked.spec.depth.acc.seen[1] != seen {
			t.Fatal("blocked request learned from another row's verification")
		}
		blocked.request.Responses = responses
		before := len(draft.batches)
		mlx.Scoped(func() { s.step() })
		if !slices.Contains(s.drafting.requests, blocked) || s.drafting.depths[draftBatchSize{rows: 3, drafting: 2}].cost != oldCosts {
			t.Fatal("returning request failed to rejoin the previous batch shape")
		}
		for range 8 {
			if len(draft.batches) > before {
				break
			}
			mlx.Scoped(func() { s.step() })
		}
		if !slices.Contains(draft.batches[before:], 2) {
			t.Fatal("returning request never rejoined a shared draft forward")
		}
	})
}

func TestGenerationReusesBusyPeer(t *testing.T) {
	ctx := t.Context()
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		defer r.Sampler.Free()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		defer func() {
			for _, slot := range s.slots {
				if slot != nil && slot.cache != nil {
					slot.cache.close()
				}
			}
		}()
		makeRequest := func(ctx context.Context, count int) request {
			return request{
				Ctx: ctx, Tokens: slices.Repeat([]int32{1}, 32), Responses: make(chan CompletionResponse, 64),
				CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: count}}, SamplerOpts: sample.Options{Temperature: 0},
			}
		}
		sourceCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		source := makeRequest(sourceCtx, 32)
		s.admitGeneration(source, s.selectSlot(source))
		for range 8 {
			s.step()
			if len(source.Responses) > 0 {
				break
			}
		}
		if len(source.Responses) == 0 {
			t.Fatal("source never started streaming")
		}
		fork := makeRequest(ctx, 2)
		s.admitGeneration(fork, s.selectSlot(fork))
		if got := len(fork.Tokens) - len(s.slots[1].request.session.remaining); got != 28 {
			t.Fatalf("busy-peer reuse %d, want pre-thinking snapshot28", got)
		}
		cancel()
		var final CompletionResponse
		var text string
		for i := 0; i < 16 && !final.Done; i++ {
			s.step()
			for len(fork.Responses) > 0 {
				response := <-fork.Responses
				if response.Error != nil {
					t.Fatal(response.Error)
				}
				text += response.Content
				if response.Done {
					final = response
				}
			}
		}
		if !final.Done || final.EvalCount != 2 || final.PromptEvalCachedCount == nil || *final.PromptEvalCachedCount != 28 {
			t.Fatalf("fork completion: %+v", final)
		}
		if want := tok.Decode([]int32{1, 1}); text != want {
			t.Fatalf("fork output %q, want %q", text, want)
		}
	})
}

func TestBatchSchedulerPublishesMemory(t *testing.T) {
	worker := mlxtest.Worker(t)
	r := &Runner{parallel: 1, Requests: make(chan queuedRequest), mlxThread: worker}
	r.memory.Store(1 << 60) // far from any real reading
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		r.Model = &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r.Tokenizer = tok
		r.Sampler = sample.New(4096)
	})
	defer func() {
		_ = worker.Do(context.Background(), func() error { r.Sampler.Free(); return nil })
	}()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- r.runBatchRequests(ctx, ctx.Done()) }()

	req := request{Ctx: context.Background(), Tokens: []int32{1}, Responses: make(chan CompletionResponse, 8), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 2}}}
	select {
	case r.Requests <- req:
	case <-ctx.Done():
		t.Fatal("scheduler did not accept request")
	}
	for response := range req.Responses {
		if response.Error != nil {
			t.Fatal(response.Error)
		}
	}

	// The worker is serial, so this runs after the round that closed the
	// stream. A read at another moment can differ by a few transient bytes,
	// so compare with slack.
	var now uint64
	if err := worker.Do(ctx, func() error {
		now = uint64(mlx.ActiveMemory() + mlx.CacheMemory())
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	const slack = 4 << 10
	if got := r.memory.Load(); got+slack < now || now+slack < got {
		t.Fatalf("published memory = %d, want about %d", got, now)
	}

	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("scheduler exit = %v", err)
	}
}
