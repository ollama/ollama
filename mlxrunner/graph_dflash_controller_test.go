package mlxrunner

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	"github.com/ollama/ollama/mlxrunner/sample"
	contract "github.com/ollama/ollama/model/graph"
)

// Run the independent numerical gate first. This separately opted-in test uses
// the same four-field fixture schema and the real prefill/scheduler/session.
// The error case exercises scheduler.finish after real output, not HTTP writer
// error propagation (the completion handler is local to Execute).
func TestGraphDFlashController(t *testing.T) {
	a := graphDFlashAdmit(t, "OLLAMA_GRAPH_DFLASH_CONTROLLER")
	graphDFlashRun(t, func(t *mlxtest.T) {
		graphDFlashIdentity(t, a.d)
		loaded := graphDFlashLoad(t, a.fixture.GraphStore, a.graph, true)
		m := loaded.m.(*graphmodel.Model)
		defer func() {
			loaded.close()
			if m.Weights != nil || m.SelfDraft() != nil {
				t.Error("graph close retained weights or published draft capability")
			}
		}()
		draft := &graphDFlashDraftObserver{BlockSelector: loaded.draft}
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), contextLength: m.MaxContextLength(), Sampler: sample.New(m.MaxContextLength())}
		r.cache = newPrefixCache(slices.Concat(loaded.targets, loaded.drafts))
		r.spec = newSpeculation(r, pipelineSlot, draft, loaded.targets, loaded.drafts)
		// Transfer the cache lifetime to the ordinary prefix owner; the loaded
		// object still owns the real graph functions and retained weight scope.
		loaded.targets, loaded.drafts = nil, nil
		defer graphNativeRelease(t, r)
		if _, ok := r.spec.drafter.(*dflashDrafter); !ok || r.spec.depth.block || r.spec.drafter.draftLimit() != 7 || r.cache.draftLookahead != 0 {
			t.Fatal("real controller did not retain fixed-depth DFlash2/unshifted prefix semantics")
		}
		graphDFlashPrefix(t, r, a.d)
		graphDFlashTerminal(t, r)
		observer := &graphDFlashTargetObserver{Model: m, combinedOwners: len(a.d.Caches) + len(a.d.Draft.Caches)}
		r.Model = observer
		graphDFlashScheduler(t, r, draft)
		if observer.calls == 0 || observer.combinedCalls == 0 {
			t.Fatal("lifecycle never forwarded the real target with the combined prefix owner list")
		}
		t.Logf("completed real DFlash2 prefill/prefix/EOS/budget/scheduler gate: target calls=%d combined-owner calls=%d; HTTP sink propagation remains separate", observer.calls, observer.combinedCalls)
	})
}

// Embedding the concrete graph model preserves optional chunk/concurrency and
// snapshot-alignment capabilities. Forward returns the untouched real outputs.
type graphDFlashTargetObserver struct {
	*graphmodel.Model
	calls, combinedCalls, combinedOwners int
}

func (m *graphDFlashTargetObserver) Forward(b *batch.Batch, owners []cache.Layer) (*mlx.Array, *mlx.Array) {
	h, aux := m.Model.Forward(b, owners)
	m.calls++
	if len(owners) == m.combinedOwners {
		m.combinedCalls++
	}
	return h, aux
}

// BlockSelector carries every draft capability used here. Admission rejects
// AdaptiveDraftDepth, so this observer cannot hide an adaptive policy opt-in.
type graphDFlashDraftObserver struct {
	model.BlockSelector
	blocks, contexts, selections int
	widths                       []int
}

func (d *graphDFlashDraftObserver) Forward(b *batch.Batch, targets, drafts []cache.Layer) (*mlx.Array, *mlx.Array) {
	h, aux := d.BlockSelector.Forward(b, targets, drafts)
	if b.InputIDs != nil {
		d.blocks++
		d.widths = append(d.widths, b.InputIDs.Dim(1))
	}
	if b.Hidden != nil {
		d.contexts++
	}
	return h, aux
}

func (d *graphDFlashDraftObserver) Select(h, logits, anchor *mlx.Array, choose func(*mlx.Array, *mlx.Array) (*mlx.Array, *mlx.Array)) (*mlx.Array, *mlx.Array, *mlx.Array) {
	tokens, ids, probs := d.BlockSelector.Select(h, logits, anchor, choose)
	d.selections++
	return tokens, ids, probs
}

func graphDFlashPrefix(t *mlxtest.T, r *Runner, d contract.Descriptor) {
	t.Helper()
	tokens := graphCheckpointTokens(0, 17)
	_, ok := r.Model.(*graphmodel.Model)
	if !ok {
		t.Fatal("prefix helper requires the real concrete graph model")
	}
	// Reuse the existing actual prefill driver and sole snapshot scheduler.
	s, spec, _, _, calls := graphNativePrefill(t, r, tokens, 0)
	if !spec.fixedDepth || spec.limit != 7 || len(calls) == 0 {
		t.Fatal("cold prefix did not use real fixed-depth DFlash2 prefill")
	}
	graphNativeEndPrefill(t, s, spec)
	retained := make([][]*mlx.Array, len(r.cache.caches))
	for i, c := range r.cache.caches {
		retained[i] = c.State()
	}
	s, spec, _, _, calls = graphNativePrefill(t, r, tokens, 16)
	if len(calls) != 0 {
		t.Fatal("exact prefix hit executed another target Forward")
	}
	graphNativeEndPrefill(t, s, spec)
	p := &graphDFlashPair{t: t, d: d}
	for i, c := range r.cache.caches {
		if c.Offset() != 16 {
			t.Fatalf("prefix owner=%d offset=%d", i, c.Offset())
		}
		state := c.State()
		if len(state) != len(retained[i]) || len(state) != 2 {
			t.Fatal("exact prefix hit dropped owner state")
		}
		for j, a := range state {
			p.equal("exact prefix hit retains complete state", retained[i][j], a)
		}
	}
	t.Logf("PASS actual prefill/exact prefix reuse: complete retained-state comparisons=%d", p.comparisons)
}

func graphDFlashTerminal(t *mlxtest.T, r *Runner) {
	t.Helper()
	if len(r.Tokenizer.EOSTokens()) == 0 {
		t.Fatal("fixture has no declared EOS IDs")
	}
	// Deterministic ordinary output seam; no demand that the checkpoint happen
	// to generate every terminator. The actual scheduler runs below separately.
	for _, eos := range r.Tokenizer.EOSTokens() {
		s := &cacheSession{inputs: []int32{1}, remaining: []int32{1}}
		o := newGenerationOutput(r, request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 4}}}, s, 0)
		responses, done := o.consume(draftResults([]int32{eos, 1}))
		final := o.finish()
		if !done || len(responses) != 0 || final.DoneReason != 0 || final.EvalCount != 0 || !slices.Equal(s.outputs, []int32{eos, 1}) {
			t.Fatalf("declared EOS=%d lost stop/accounting semantics", eos)
		}
	}
	s := &cacheSession{inputs: []int32{1}, remaining: []int32{1}}
	o := newGenerationOutput(r, request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}}}, s, 0)
	id := int32(1)
	for r.Tokenizer.IsEOS(id) {
		id++
	}
	_, done := o.consume(draftResults([]int32{id, id}))
	if f := o.finish(); !done || f.DoneReason != 1 || f.EvalCount != 1 || len(s.outputs) != 2 {
		t.Fatal("short-budget output accounting changed")
	}
}

func graphDFlashScheduler(t *mlxtest.T, r *Runner, d *graphDFlashDraftObserver) {
	t.Helper()
	scheduler := newBatchScheduler(r)
	if len(scheduler.slots) != 1 {
		t.Fatal("observer lost serialized-model single-request capability")
	}
	defer func() {
		for _, slot := range scheduler.slots {
			if slot == nil {
				continue
			}
			if slot.request != nil && !slot.request.finished {
				scheduler.finish(slot, context.Canceled)
			}
			if slot.cache != nil {
				pc := r.cache
				r.cache = slot.cache
				graphNativeRelease(t, r)
				r.cache = pc
			}
		}
	}()
	tokens := r.Tokenizer.Encode("Continue the sequence with numbers only: 1, 2, 3,", false)
	if len(tokens) < 3 || len(tokens) > 32 {
		t.Fatalf("bounded lifecycle prompt has %d tokens, want [3,32]", len(tokens))
	}
	for _, mode := range []string{"full-budget", "short-budget", "parked-logprobs", "cancel-after-selector", "error-finish-seam", "prefix-retry"} {
		d.blocks, d.contexts, d.selections = 0, 0, 0
		d.widths = nil
		ctx, cancel := context.WithCancel(context.Background())
		ch := make(chan CompletionResponse, 64)
		req := request{Ctx: ctx, Tokens: tokens, Responses: ch, CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 9}}}
		if mode == "short-budget" {
			req.Options.NumPredict = 3
		}
		if mode == "parked-logprobs" {
			req.Options.NumPredict = 1
			req.SamplerOpts.Logprobs = true
		}
		if mode == "cancel-after-selector" || mode == "error-finish-seam" {
			req.Options.NumPredict = 16
		}
		mlx.Scoped(func() {
			if !scheduler.admit(req) {
				t.Fatal("real scheduler rejected request")
			}
		})
		slot := scheduler.slots[0]
		last := slot.request
		if last == nil || last.spec == nil {
			t.Fatal("ordinary scheduler failed to open DFlash2 session")
		}
		if mode != "parked-logprobs" && (!last.spec.fixedDepth || last.spec.limit != 7) {
			t.Fatal("observer changed ordinary fixed-depth policy")
		}
		if mode == "prefix-retry" && len(tokens)-len(last.session.remaining) != len(tokens)-1 {
			t.Fatal("error retry did not reuse full prompt prefix")
		}
		injected := false
		failure := errors.New("DFlash2 lifecycle output-consumer failure seam")
		for step := 0; step < 64 && slot.request != nil; step++ {
			mlx.Scoped(func() { scheduler.step() })
			if !injected && !last.finished && len(last.responses) > 0 && d.selections > 0 {
				switch mode {
				case "cancel-after-selector":
					cancel()
					injected = true
				case "error-finish-seam":
					// Exercise the real failure finalizer with genuine committed
					// output and a real draft session, not a fake decoder.
					mlx.Scoped(func() { scheduler.finish(slot, failure) })
					injected = true
				}
			}
		}
		cancel()
		if slot.request != nil || !last.finished {
			t.Fatalf("%s failed to terminate in 64 actual scheduler steps", mode)
		}
		var final CompletionResponse
		finals, errorsSeen, logprobs := 0, 0, 0
		for response := range ch {
			if response.Done {
				final = response
				finals++
			}
			if response.Error != nil {
				errorsSeen++
				if mode != "error-finish-seam" || response.Error.ErrorMessage != failure.Error() {
					t.Fatalf("%s unexpected response error: %v", mode, response.Error)
				}
			}
			logprobs += len(response.Logprobs)
		}
		switch mode {
		case "cancel-after-selector":
			if !injected || len(last.session.outputs) == 0 || finals != 0 || errorsSeen != 0 {
				t.Fatal("cancellation did not interrupt actual selector output without a terminal response")
			}
		case "error-finish-seam":
			if !injected || len(last.session.outputs) == 0 || finals != 0 || errorsSeen != 1 {
				t.Fatal("real failure finalizer lost its error or emitted completion")
			}
		default:
			if errorsSeen != 0 || finals != 1 || final.DoneReason != 1 || final.EvalCount != req.Options.NumPredict {
				t.Fatalf("%s missed required bounded output: %+v", mode, final)
			}
		}
		if mode == "parked-logprobs" {
			if d.blocks != 0 || d.selections != 0 || d.contexts == 0 || logprobs == 0 {
				t.Fatalf("parked maintenance blocks=%d selections=%d contexts=%d logprobs=%d", d.blocks, d.selections, d.contexts, logprobs)
			}
		} else if d.blocks == 0 || d.selections != d.blocks {
			t.Fatalf("%s never executed matched real proposals/selector: blocks=%d selections=%d", mode, d.blocks, d.selections)
		}
		for _, width := range d.widths {
			if width < 2 || width > min(8, req.Options.NumPredict) {
				t.Fatalf("%s proposal width=%d exceeds actual budget", mode, width)
			}
		}
		if mode == "short-budget" && (len(d.widths) == 0 || d.widths[0] != 3) {
			t.Fatal("short budget did not reach the shortened Q3 block")
		}
		graphNativeOffsets(t, slot.cache.caches, slot.targets[0].Offset())
		graphContextCheckpointDrained(t, last.session)
		graphCheckpointSnapshotAccounting(t, slot.cache)
		state, ok := last.spec.drafter.(*dflashDraftSession)
		if !ok || state.pendingCount != 0 || state.pending != nil || len(state.pendingFeatures) != 0 || state.blockOutstanding {
			t.Fatal("session close retained DFlash2 features or proposal snapshot")
		}
		t.Logf("PASS controller %s: proposals=%d selectors=%d context forwards=%d outputs=%d resting offset=%d", mode, d.blocks, d.selections, d.contexts, len(last.session.outputs), slot.targets[0].Offset())
	}
}
