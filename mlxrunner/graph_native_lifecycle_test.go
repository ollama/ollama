package mlxrunner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
	contract "github.com/ollama/ollama/model/graph"
)

// TestGraphNativeLifecycle is an opt-in full-checkpoint runner gate, not another
// numerical oracle or controller. The native reference is opened only to check
// the original tensor descriptors; independent native parity has its own gate.
// The model variable's PRESENCE opts in, so an explicitly empty fixture fails.
func TestGraphNativeLifecycle(t *testing.T) {
	if _, enabled := os.LookupEnv("OLLAMA_GRAPH_NATIVE_MODEL"); !enabled {
		t.Skip("set OLLAMA_GRAPH_NATIVE_MODEL and explicit candidate/reference stores to run the V6 lifecycle gate")
	}
	fixture := func(name string) string {
		t.Helper()
		value, present := os.LookupEnv(name)
		if !present || value == "" {
			t.Fatalf("enabled V6 lifecycle gate requires nonempty %s", name)
		}
		return value
	}
	candidateName := fixture("OLLAMA_GRAPH_NATIVE_MODEL")
	referenceName := fixture("OLLAMA_GRAPH_NATIVE_REFERENCE")
	store, referenceStore := fixture("OLLAMA_GRAPH_NATIVE_STORE"), fixture("OLLAMA_GRAPH_NATIVE_REFERENCE_STORE")
	for _, path := range []string{store, referenceStore} {
		info, err := os.Stat(path)
		if !filepath.IsAbs(path) || err != nil || !info.IsDir() {
			t.Fatalf("fixture store must be an existing absolute directory: %q (%v)", path, err)
		}
	}
	t.Setenv("OLLAMA_MODELS", referenceStore)
	reference := graphCheckpointOpen(t, referenceName)
	if _, graph := reference.Manifest.ConfigLayer("graph.json"); graph {
		t.Fatal("reference must retain the original native model manifest")
	}
	t.Setenv("OLLAMA_MODELS", store)
	root := graphCheckpointOpen(t, candidateName)
	d := graphCheckpointDescriptor(t, root, contract.NativeVersion)
	if d.Draft == nil || d.Draft.Method != "mtp" || len(d.Caches) != 40 || len(d.Draft.Caches) != 1 {
		t.Fatal("fixture must be the real 40-layer V6 target with its inline MTP owner")
	}
	if len(reference.Manifest.TensorLayers()) != 1045 || !reflect.DeepEqual(root.Manifest.TensorLayers(), reference.Manifest.TensorLayers()) {
		t.Fatal("candidate must preserve all 1045 original tensor-layer descriptors")
	}
	graphCheckpointRequireNative(t)
	// The shared native test worker can otherwise skip before entering a body.
	run := func(t *testing.T, body func(*mlxtest.T)) {
		t.Helper()
		entered := false
		t.Cleanup(func() {
			if !entered {
				t.Error("enabled V6 lifecycle gate never entered its native body")
			}
		})
		mlxtest.Run(t, func(t *mlxtest.T) {
			entered = true
			if !mlx.GPUIsAvailable() {
				t.Fatal("enabled full-checkpoint lifecycle gate requires the GPU payload")
			}
			mlx.Scoped(func() { body(t) })
		})
	}
	var loaded *Runner
	run(t, func(t *mlxtest.T) { loaded = graphCheckpointLoad(t, root) })
	m, ok := loaded.Model.(*graphmodel.Model)
	if !ok || m.SelfDraft() == nil || loaded.Tokenizer == nil {
		t.Fatal("ordinary constructor/weight loader did not expose graph target, tokenizer and inline draft")
	}
	t.Cleanup(func() {
		run(t, func(t *mlxtest.T) {
			owners, pc := slices.Clone(loaded.cache.caches), loaded.cache
			graphCheckpointClose(loaded)
			if loaded.cache != nil || loaded.weights != nil || m.Weights != nil || pc.root != nil || pc.activePath != nil || pc.pagedOutBytes != 0 {
				t.Fatal("Runner.Close retained model/prefix ownership")
			}
			graphContextCheckpointEmpty(t, owners)
		})
	})
	for _, tc := range []struct {
		name string
		body func(*mlxtest.T, *graphmodel.Model, contract.Descriptor)
	}{
		{"PrefillPrefixReuse", graphNativePrefixLifecycle},
		{"CancelledPrefillRetry", graphNativeCancelledPrefill},
		{"CompleteAndPartialAcceptance", graphNativeAcceptance},
		{"DeclaredEOSAndBudget", graphNativeTerminalOutput},
		{"SchedulerLifecycle", graphNativeSchedulerLifecycle},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run(t, func(t *mlxtest.T) { tc.body(t, m, d) })
		})
	}
}

// Embed the concrete model to preserve optional chunk/concurrency capabilities.
// This observer does not partition owners, replace logits, or alter scheduling.
type graphNativeObserver struct {
	*graphmodel.Model
	before func(*batch.Batch, []cache.Layer)
	after  func(*batch.Batch, []cache.Layer)
}

func (m *graphNativeObserver) Forward(b *batch.Batch, owners []cache.Layer) (*mlx.Array, *mlx.Array) {
	if m.before != nil {
		m.before(b, owners)
	}
	h, aux := m.Model.Forward(b, owners)
	if m.after != nil {
		m.after(b, owners)
	}
	return h, aux
}

// Borrow the already normally loaded model, but give each trajectory concrete,
// independent target/draft owners and the same prefix/speculation wiring as Load.
func graphNativeRunner(t *mlxtest.T, m *graphmodel.Model, d contract.Descriptor, draft bool) *Runner {
	t.Helper()
	targets := m.NewCaches()
	r := &Runner{Model: m, Tokenizer: m.Tokenizer(), contextLength: m.MaxContextLength(), Sampler: sampler.New(m.MaxContextLength())}
	graphCheckpointOwnerTypes(t, d, targets, 10, 0, 30)
	var dm model.DraftModel
	var drafts []cache.Cache
	if draft {
		dm = m.SelfDraft()
		drafts = newDraftCaches(dm)
		graphCheckpointOwnerTypes(t, contract.Descriptor{Caches: d.Draft.Caches}, drafts, 1, 0, 0)
		graphCheckpointIndependent(t, targets, drafts)
	}
	r.cache = newPrefixCache(slices.Concat(targets, drafts))
	r.spec = newSpeculation(r, pipelineSlot, dm, targets, drafts)
	if draft && (r.cache.draftLookahead != 1 || r.spec.drafter.draftLimit() != 0) {
		t.Fatal("inline draft changed prefix pairing or imposed a depth cap")
	}
	return r
}

func graphNativeRelease(t *mlxtest.T, r *Runner) {
	t.Helper()
	pc, owners := r.cache, slices.Clone(r.cache.caches)
	nodes, _ := graphCheckpointSnapshotAccounting(t, pc)
	pc.close()
	r.Sampler.Free()
	if pc.root != nil || pc.activePath != nil || pc.pagedOutBytes != 0 {
		t.Fatal("prefix close retained state/accounting")
	}
	for _, n := range nodes {
		if len(n.snapshots) != 0 {
			t.Fatal("prefix close retained trie snapshots")
		}
	}
	graphContextCheckpointEmpty(t, owners)
	for _, c := range owners {
		if len(c.TakeSnapshots()) != 0 {
			t.Fatal("owner Free retained a capture schedule")
		}
	}
}

func graphNativeBoundary(session *cacheSession, offset int) {
	if offset <= session.cache.minCacheOffset() || offset > len(session.inputs) {
		return
	}
	if i := slices.IndexFunc(session.pendingSnapshots, func(p pendingSnapshot) bool { return p.offset == offset }); i >= 0 {
		session.pendingSnapshots[i].user = true
	} else {
		session.pendingSnapshots = append(session.pendingSnapshots, pendingSnapshot{offset: offset, user: true})
	}
}

func graphNativeOffsets(t *mlxtest.T, owners []cache.Cache, want int) {
	t.Helper()
	for i, c := range owners {
		if c.Offset() != want {
			t.Fatalf("owner %d (%T) offset=%d, want %d", i, c, c.Offset(), want)
		}
	}
}

func graphNativePrefill(t *mlxtest.T, r *Runner, tokens []int32, reuse int) (*cacheSession, *speculationSession, *mlx.Array, int, []forwardCall) {
	t.Helper()
	session := r.cache.begin(tokens, nil)
	if got := len(tokens) - len(session.remaining); got != reuse {
		t.Fatalf("actual prefix reuse=%d, want %d", got, reuse)
	}
	graphNativeBoundary(session, 8)
	spec := r.spec.open(request{}, nil)
	m := r.Model.(*graphmodel.Model)
	var calls []forwardCall
	var draftOffsets []int
	r.Model = &graphNativeObserver{Model: m, before: func(b *batch.Batch, owners []cache.Layer) {
		if len(owners) != len(session.caches) {
			t.Fatal("prefill did not pass the actual combined prefix owner list")
		}
		for i := range owners {
			if owners[i] != session.caches[i] {
				t.Fatal("prefill substituted an owner")
			}
		}
		draftOffsets = nil
		if r.spec != nil {
			for _, c := range r.spec.draftKV {
				draftOffsets = append(draftOffsets, c.Offset())
			}
		}
	}, after: func(b *batch.Batch, _ []cache.Layer) {
		calls = append(calls, forwardCall{b.SeqOffsets[0], b.SeqQueryLens[0]})
		if r.spec != nil {
			graphNativeOffsets(t, r.spec.targets, int(b.SeqOffsets[0]+b.SeqQueryLens[0]))
			for i, c := range r.spec.draftKV {
				if c.Offset() != draftOffsets[i] {
					t.Fatal("target Forward advanced a draft owner")
				}
			}
		}
	}}
	defer func() { r.Model = m }()
	seed, position, _, err := runGraphPrefill(context.Background(), r, session, spec, nil)
	if err != nil || position != len(tokens)-1 || !slices.Equal(seed.Ints(), tokens[len(tokens)-1:]) {
		t.Fatalf("prefill handoff position=%d error=%v", position, err)
	}
	graphNativeOffsets(t, session.caches, position)
	return session, spec, seed, position, calls
}

func graphNativeEndPrefill(t *mlxtest.T, s *cacheSession, spec *speculationSession) {
	spec.close()
	s.close()
	graphContextCheckpointDrained(t, s)
	graphCheckpointSnapshotAccounting(t, s.cache)
}

func graphNativePrefixLifecycle(t *mlxtest.T, m *graphmodel.Model, d contract.Descriptor) {
	// Both shapes of the real prefill caller: target-only and target+draft.
	base := graphCheckpointTokens(0, 17)
	plain := graphNativeRunner(t, m, d, false)
	defer graphNativeRelease(t, plain)
	s, spec, _, _, calls := graphNativePrefill(t, plain, base, 0)
	if !slices.Equal(calls, []forwardCall{{0, 16}}) {
		t.Fatalf("native target-only prefill split at an interior snapshot: %v", calls)
	}
	graphNativeEndPrefill(t, s, spec)

	warm, control := graphNativeRunner(t, m, d, true), graphNativeRunner(t, m, d, true)
	defer graphNativeRelease(t, warm)
	defer graphNativeRelease(t, control)
	graphCheckpointIndependent(t, warm.cache.caches, control.cache.caches)
	owners := slices.Clone(warm.cache.caches)
	for _, r := range []*Runner{warm, control} {
		s, spec, _, _, calls := graphNativePrefill(t, r, base, 0)
		if !slices.Equal(calls, []forwardCall{{0, 16}}) {
			t.Fatalf("combined-owner native prefill split at an interior snapshot: %v", calls)
		}
		graphNativeEndPrefill(t, s, spec)
	}
	s, spec, _, _, calls = graphNativePrefill(t, warm, base, 16)
	if len(calls) != 0 {
		t.Fatal("exact prefix hit executed Forward")
	}
	graphNativeEndPrefill(t, s, spec)
	graphCheckpointCompareOwners(t, "exact hit/cold same-model control", control.cache.caches, warm.cache.caches, 16)

	branch := slices.Clone(base)
	branch[9] += 17 // paired trie keys first diverge at eight, not nine.
	for _, r := range []*Runner{warm, control} {
		s, spec, _, _, calls := graphNativePrefill(t, r, branch, 8)
		if !slices.Equal(calls, []forwardCall{{8, 8}}) {
			t.Fatalf("interior-restore continuation geometry=%v", calls)
		}
		graphNativeEndPrefill(t, s, spec)
	}
	graphCheckpointCompareOwners(t, "matched interior restore/continuation", control.cache.caches, warm.cache.caches, 16)
	for _, r := range []*Runner{warm, control} {
		s, spec, _, _, calls := graphNativePrefill(t, r, base, 16)
		if len(calls) != 0 {
			t.Fatal("retained original branch was not paged back without a forward")
		}
		graphNativeEndPrefill(t, s, spec)
	}
	graphCheckpointCompareOwners(t, "original branch page-in", control.cache.caches, warm.cache.caches, 16)
	if !slices.Equal(owners, warm.cache.caches) {
		t.Fatal("prefix reuse/restore replaced the concrete owners")
	}
	t.Log("target-only/combined prefill, unsplit Q16, exact reuse, interior restore and original-branch page-in checked; same-model lifecycle controls")
}

func graphNativeCancelledPrefill(t *mlxtest.T, m *graphmodel.Model, d contract.Descriptor) {
	r := graphNativeRunner(t, m, d, true)
	defer graphNativeRelease(t, r)
	tokens := graphCheckpointTokens(0, 17)
	s := r.cache.begin(tokens, nil)
	graphNativeBoundary(s, 8)
	graphNativeBoundary(s, 17) // deliberately unreached by prefill, drained on close.
	spec := r.spec.open(request{}, nil)
	p := r.newPrefill(s, spec, nil)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if done, err := p.step(ctx); !done || err != nil || p.position != 16 {
		t.Fatalf("real prefill did not reach the pre-seed cancellation boundary: %v %v", done, err)
	}
	cancel()
	if _, err := p.step(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("prefill cancellation error=%v", err)
	}
	graphNativeOffsets(t, s.caches, 16)
	graphNativeEndPrefill(t, s, spec)
	s, spec, _, _, calls := graphNativePrefill(t, r, tokens, 16)
	if len(calls) != 0 {
		t.Fatal("cancelled prefill lost its reached prefix")
	}
	graphNativeEndPrefill(t, s, spec)
	cold := graphNativeRunner(t, m, d, true)
	defer graphNativeRelease(t, cold)
	s, spec, _, _, _ = graphNativePrefill(t, cold, tokens, 0)
	graphNativeEndPrefill(t, s, spec)
	graphCheckpointCompareOwners(t, "cancel/retry versus matched cold prefill", cold.cache.caches, r.cache.caches, 16)
}

// Calibrate a two-token proposal from REAL target logits at the SAME Q3 geometry
// used by accept. Only the proposal distribution is a deterministic point mass;
// target Forward/head, acceptance, rollback, sampler and MTP maintenance are real.
func graphNativeAcceptance(t *mlxtest.T, m *graphmodel.Model, d contract.Descriptor) {
	for _, partial := range []bool{false, true} {
		mlx.Scoped(func() {
			r, probe := graphNativeRunner(t, m, d, true), graphNativeRunner(t, m, d, true)
			defer graphNativeRelease(t, r)
			defer graphNativeRelease(t, probe)
			tokens := graphCheckpointTokens(0, 17)
			s, spec, seed, position, _ := graphNativePrefill(t, r, tokens, 0)
			ps, pSpec, _, _, _ := graphNativePrefill(t, probe, tokens, 0)
			graphNativeEndPrefill(t, ps, pSpec)
			r.Sampler.Add(pipelineSlot, sampler.Options{}, tokens)
			defer r.Sampler.Remove(pipelineSlot)
			snapshots := make([]cache.Snapshot, len(probe.spec.targets))
			for i, c := range probe.spec.targets {
				snapshots[i] = c.Snapshot(0)
				defer snapshots[i].Close()
			}
			restore := func() {
				for i, c := range probe.spec.targets {
					if !c.Restore(snapshots[i], position) {
						t.Fatal("independent probe restore failed")
					}
				}
			}
			ids := []int32{seed.Int(), 1, 1}
			for row := range 2 {
				restore()
				h, _ := m.Forward(graphCheckpointBatch(position, ids), cache.Layers(probe.spec.targets))
				predictions := m.Unembed(h).Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()
				ids[row+1] = predictions[row]
			}
			if r.Tokenizer.IsEOS(ids[1]) || r.Tokenizer.IsEOS(ids[2]) {
				t.Fatal("acceptance fixture hit EOS before its required complete/partial cut")
			}
			wantAccepted := 2
			if partial {
				ids[2] = (ids[2] + 1) % int32(d.VocabSize)
				wantAccepted = 1
			}
			restore()
			for _, c := range probe.spec.targets {
				c.PrepareSnapshots([]int{position + 1, position + 2})
			}
			h, _ := m.Forward(graphCheckpointBatch(position, ids), cache.Layers(probe.spec.targets))
			predictions := m.Unembed(h).Argmax(-1, false).AsType(mlx.DTypeInt32).Ints()
			if predictions[0] != ids[1] || (predictions[1] == ids[2]) == partial {
				t.Fatal("calibration failed to select the required real-logit acceptance branch")
			}
			wantPosition := position + 1 + wantAccepted
			for _, c := range probe.spec.targets {
				cuts := c.TakeSnapshots()
				if len(cuts) != 2 || cuts[0] == nil || cuts[1] == nil {
					t.Fatal("probe lacks interior native snapshots")
				}
				if partial && !c.Restore(cuts[1], wantPosition) {
					t.Fatal("probe interior restore failed")
				}
				for _, cut := range cuts {
					cut.Close()
				}
			}
			proposal := &draftCandidates{
				tokens: mlx.FromValues(ids[1:], 1, 2),
				dist:   sampler.Distribution{IDs: mlx.FromValues(ids[1:], 2, 1), Probs: mlx.FromValues([]float32{1, 1}, 2, 1)},
			}
			results, accepted, observed, err := spec.accept(&position, sampler.Result{Token: seed}, proposal, nil)
			if err != nil || accepted != wantAccepted || observed != 2 || position != wantPosition {
				t.Fatalf("partial=%t accepted=%d observed=%d position=%d error=%v", partial, accepted, observed, position, err)
			}
			wantIDs := append(slices.Clone(ids[1:1+wantAccepted]), predictions[wantAccepted])
			if !slices.Equal(resultIDs(results), wantIDs) {
				t.Fatalf("real controller returned %v, want %v", resultIDs(results), wantIDs)
			}
			// Before any output consumer: committed owners and real drafter frontier
			// already reflect only the accepted run, and verification captures drained.
			graphCheckpointCompareOwners(t, "accept committed state", probe.spec.targets, r.spec.targets, wantPosition)
			for _, c := range r.spec.targets {
				if len(c.TakeSnapshots()) != 0 {
					t.Fatal("accept returned before draining verification snapshots")
				}
			}
			if spec.drafter.(*mtpDraftSession).frontier != wantPosition {
				t.Fatal("accept returned before reporting its committed run to MTP")
			}
			s.outputs = append(s.outputs, resultIDs(results)...)
			spec.settle(results[len(results)-1].Token)
			graphNativeOffsets(t, s.caches, wantPosition)
			graphNativeEndPrefill(t, s, spec)
			t.Logf("partial=%t: real target/head/sampler accepted=%d; all target states match matched-Q3 snapshot control; draft settled before prefix close", partial, accepted)
		})
	}
}

// EOS is tested deterministically at the existing output seam, not by demanding
// the checkpoint naturally sample each terminator. Accepted-EOS rollback policy
// remains covered by TestAcceptMTPDraftsGreedyEOS / EOSCutLeavesPositionsUnjudged.
func graphNativeTerminalOutput(t *mlxtest.T, m *graphmodel.Model, d contract.Descriptor) {
	r := graphNativeRunner(t, m, d, true)
	defer graphNativeRelease(t, r)
	if len(r.Tokenizer.EOSTokens()) == 0 {
		t.Fatal("fixture declares no EOS ids")
	}
	for _, eos := range r.Tokenizer.EOSTokens() {
		s := &cacheSession{inputs: []int32{1}, remaining: []int32{1}}
		o := newGenerationOutput(r, request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 4}}}, s, 0)
		responses, done := o.consume(draftResults([]int32{eos, 1}))
		final := o.finish()
		if !done || len(responses) != 0 || final.DoneReason != 0 || final.EvalCount != 0 || !slices.Equal(s.outputs, []int32{eos, 1}) {
			t.Fatalf("declared EOS %d was emitted, counted, or lost from produced-token accounting", eos)
		}
	}
	s := &cacheSession{inputs: []int32{1}, remaining: []int32{1}}
	o := newGenerationOutput(r, request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}}}, s, 0)
	id := int32(1)
	for r.Tokenizer.IsEOS(id) {
		id++
	}
	_, done := o.consume(draftResults([]int32{id, id}))
	if final := o.finish(); !done || final.DoneReason != 1 || final.EvalCount != 1 || len(s.outputs) != 2 {
		t.Fatal("budget changed produced-token accounting or counted overshoot")
	}
}

func graphNativeSchedulerLifecycle(t *mlxtest.T, m *graphmodel.Model, d contract.Descriptor) {
	r := graphNativeRunner(t, m, d, true)
	defer graphNativeRelease(t, r)
	scheduler := newBatchScheduler(r)
	if len(scheduler.slots) != 1 {
		t.Fatal("graph concurrency capability did not reach the real scheduler")
	}
	defer func() {
		for _, slot := range scheduler.slots {
			if slot != nil && slot.cache != nil {
				pc := r.cache
				r.cache = slot.cache
				graphNativeRelease(t, r)
				r.cache = pc
			}
		}
	}()
	tokens := r.Tokenizer.Encode("Continue the sequence with numbers only: 1, 2, 3,", false)
	if len(tokens) < 3 {
		t.Fatal("scheduler fixture tokenized to fewer than three tokens")
	}
	var last *batchRequest
	for _, mode := range []string{"budget", "parked-drain", "cancel-before-stream", "error-after-prefill", "retry"} {
		ctx, cancel := context.WithCancel(context.Background())
		ch := make(chan CompletionResponse, 32)
		req := request{Ctx: ctx, Tokens: tokens, Responses: ch, CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 4}}}
		if mode == "cancel-before-stream" {
			req.Options.NumPredict = 8
		}
		if mode == "parked-drain" {
			req.Options.NumPredict = 1
			req.SamplerOpts.Logprobs = true // normal maintain-only MTP path, not a policy replacement.
		}
		if mode == "error-after-prefill" {
			// A completed grammar-compilation error is an existing scheduler seam;
			// it occurs after real prefill and must settle/drain before retry.
			finished := make(chan struct{})
			close(finished)
			req.Grammar = &grammarCompilation{done: finished, err: errors.New("V6 lifecycle injected grammar compilation failure")}
		}
		mlx.Scoped(func() { scheduler.admit(req) })
		slot := scheduler.slots[0]
		last = slot.request
		if last == nil || last.spec == nil {
			t.Fatal("ordinary scheduler did not open its inline-draft request")
		}
		if mode == "retry" && len(tokens)-len(last.session.remaining) != len(tokens)-1 {
			t.Fatal("error retry did not reuse the retained full prompt prefix")
		}

		queued, cancelled := false, false
		for step := 0; step < 64 && slot.request != nil; step++ {
			mlx.Scoped(func() { scheduler.step() })
			if !queued && len(last.responses) > 0 && !last.finished {
				queued = true
				if len(ch) != 0 || len(last.session.outputs) == 0 {
					t.Fatal("scheduler exposed a response before recording produced tokens")
				}
				// A parked decoder may forward one in-flight sample before emission.
				if offset, limit := slot.targets[0].Offset(), len(tokens)+len(last.session.outputs); offset > limit {
					t.Fatalf("target offset=%d exceeds produced prefix plus one in-flight token=%d", offset, limit)
				}
				if mode == "cancel-before-stream" {
					cancel()
					cancelled = true
				}
			}
		}
		cancel()
		if slot.request != nil || !last.finished {
			t.Fatalf("%s did not drain/release the actual scheduler slot within 64 steps", mode)
		}
		var final CompletionResponse
		var gotError bool
		for response := range ch {
			if response.Done {
				final = response
			}
			gotError = gotError || response.Error != nil
		}
		switch mode {
		case "cancel-before-stream":
			if !cancelled || len(last.session.outputs) == 0 || final.Done {
				t.Fatal("cancellation did not interrupt a committed, queued real-model response")
			}
		case "error-after-prefill":
			if !gotError || final.Done || len(last.session.outputs) != 0 {
				t.Fatal("post-prefill error was hidden or emitted generated tokens")
			}
		default:
			if gotError || !final.Done || final.DoneReason != 1 || final.EvalCount != req.Options.NumPredict {
				t.Fatalf("%s did not exercise its requested budget: %+v error=%t", mode, final, gotError)
			}
			if mode == "parked-drain" && len(last.session.outputs) != 2 {
				t.Fatalf("parked final drain recorded %d outputs, want emitted token plus pending sample", len(last.session.outputs))
			}
		}
		graphNativeOffsets(t, slot.cache.caches, slot.targets[0].Offset())
		graphContextCheckpointDrained(t, last.session)
		graphCheckpointSnapshotAccounting(t, slot.cache)
		mtp := last.spec.drafter.(*mtpDraftSession)
		if mtp.pendingCount != 0 || mtp.pending != nil || mtp.frontierHidden != nil || mtp.heldHidden != nil || mtp.heldAuxHidden != nil {
			t.Fatal("scheduler finish retained MTP request buffers")
		}
		t.Logf("scheduler %s: outputs=%d resting offset=%d finished=%t", mode, len(last.session.outputs), slot.targets[0].Offset(), last.finished)
	}
}

var _ model.Model = (*graphNativeObserver)(nil)
