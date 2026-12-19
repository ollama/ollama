package mlxrunner

// Ragged shared verification: concurrent requests with different confidence
// cuts share one packed forward whose rows are the concatenation of their own
// (keep + 1) rows, and each request's accepted tokens and cache state match
// its solo verify exactly.

import (
	"context"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// packedSchedulingModel declares packed rows, so its rounds can share one
// verification forward with a different row count per request.
type packedSchedulingModel struct{ schedulingModel }

func (m *packedSchedulingModel) PackedRows() bool { return true }

// raggedCase scripts one request's verify: its current token and its drafts.
type raggedCase struct {
	current int32
	drafts  []int32
}

// raggedVerifyCases scripts four requests with different draft lengths: a
// full acceptance, an immediate rejection, a single-draft round and another
// full one, so a shared round carries four distinct row counts.
var raggedVerifyCases = []raggedCase{
	{1, []int32{2, 3, 4}},
	{2, []int32{0, 0}},
	{3, []int32{4}},
	{5, []int32{6, 1, 2}},
}

// equalLengthCases scripts the same four acceptances with every request
// keeping three drafts, so a shared round has one row count per request.
var equalLengthCases = []raggedCase{
	{1, []int32{2, 3, 4}},
	{2, []int32{0, 0, 0}},
	{3, []int32{4, 0, 0}},
	{5, []int32{6, 1, 2}},
}

type raggedOutcome struct {
	results                 []int32
	accepted, observed, pos int
	state                   []float32
}

// runRaggedVerify runs the scripted rounds either as one shared acceptDrafts
// call or as one solo call per request, on fresh caches and samplers.
func runRaggedVerify(t *mlxtest.T, m model.Model, tok *tokenizer.Tokenizer, cases []raggedCase, shared bool, opts func(row int) sample.Options) []raggedOutcome {
	t.Helper()
	r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096)}
	defer r.Sampler.Free()
	rounds := make([]draftRound, len(cases))
	pos := make([]int, len(cases))
	for i, tc := range cases {
		cs := m.NewCaches()
		t.Cleanup(func() { cs[0].Free() })
		r.Sampler.Add(i, opts(i), nil)
		rounds[i] = draftRound{
			s: &speculationSession{
				spec:       &speculation{r: r, slotID: i, targets: cs, confidenceCut: true, packedVerify: true},
				drafter:    nopDrafter{},
				fixedDepth: true,
			},
			position: &pos[i],
			current:  sample.Result{Token: mlx.FromValues([]int32{tc.current}, 1)},
			candidates: &draftCandidates{
				tokens: mlx.FromValues(tc.drafts, 1, len(tc.drafts)),
				dist:   r.Sampler.Distribution(i, oneHotLogits(tc.drafts), nil),
			},
		}
	}
	var outcomes []draftOutcome
	if shared {
		outcomes = r.acceptDrafts(rounds, 0)
	} else {
		for _, round := range rounds {
			outcomes = append(outcomes, r.acceptDrafts([]draftRound{round}, 0)...)
		}
	}
	out := make([]raggedOutcome, len(rounds))
	for i, outcome := range outcomes {
		if outcome.err != nil {
			t.Fatalf("row %d: %v", i, outcome.err)
		}
		out[i] = raggedOutcome{
			results: resultIDs(outcome.results), accepted: outcome.accepted,
			observed: outcome.observed, pos: pos[i],
			state: stateFloats(t, rounds[i].s.spec.targets),
		}
		for _, snapshot := range takeAllSnapshots(rounds[i].s.spec.targets) {
			if snapshot != nil {
				snapshot.Close()
				t.Errorf("row %d left a speculative snapshot", i)
			}
		}
	}
	return out
}

func stateFloats(t *mlxtest.T, caches []cache.Cache) []float32 {
	t.Helper()
	var out []float32
	for _, c := range caches {
		for _, state := range c.State() {
			mlx.Eval(state)
			out = append(out, state.Floats()...)
		}
	}
	return out
}

func takeAllSnapshots(caches []cache.Cache) []cache.Snapshot {
	var out []cache.Snapshot
	for _, c := range caches {
		out = append(out, c.TakeSnapshots()...)
	}
	return out
}

// wantRaggedResults is the greedy prediction chain's committed stream per
// case of either table: the accepted drafts, then the residual at a rejection
// or the bonus past a full run.
var wantRaggedResults = [][]int32{
	{2, 3, 4, 5},
	{3},
	{4, 5},
	{6, 1, 2, 3},
}

// greedyRagged samples every ragged verify row greedily.
func greedyRagged(int) sample.Options { return sample.Options{Temperature: 0} }

func compareRaggedOutcomes(t *mlxtest.T, solo, shared []raggedOutcome) {
	t.Helper()
	for i := range solo {
		if !slices.Equal(shared[i].results, solo[i].results) {
			t.Errorf("row %d results %v, want solo %v", i, shared[i].results, solo[i].results)
		}
		if !slices.Equal(shared[i].results, wantRaggedResults[i]) {
			t.Errorf("row %d results %v, want %v", i, shared[i].results, wantRaggedResults[i])
		}
		if shared[i].accepted != solo[i].accepted || shared[i].observed != solo[i].observed || shared[i].pos != solo[i].pos {
			t.Errorf("row %d accepted %d observed %d position %d, want solo %d/%d/%d",
				i, shared[i].accepted, shared[i].observed, shared[i].pos, solo[i].accepted, solo[i].observed, solo[i].pos)
		}
		if !slices.Equal(shared[i].state, solo[i].state) {
			t.Errorf("row %d cache state %v, want solo %v", i, shared[i].state, solo[i].state)
		}
	}
}

// TestAcceptDraftRaggedMatchesSolo shares one packed verification forward
// among four requests whose draft lengths differ. Every request commits the
// same tokens, positions and cache state as its solo verify, and the whole
// round is one forward over the sum of the requests' rows.
func TestAcceptDraftRaggedMatchesSolo(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		soloM := &packedSchedulingModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		sharedM := &packedSchedulingModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		solo := runRaggedVerify(t, soloM, tok, raggedVerifyCases, false, greedyRagged)
		shared := runRaggedVerify(t, sharedM, tok, raggedVerifyCases, true, greedyRagged)
		compareRaggedOutcomes(t, solo, shared)
		if len(sharedM.forwards) != 1 {
			t.Fatalf("shared verify ran %d forwards, want one", len(sharedM.forwards))
		}
		rows := 0
		for _, tc := range raggedVerifyCases {
			rows += len(tc.drafts) + 1
		}
		if int(sharedM.forwards[0].n) != rows || sharedM.forwards[0].offset != 0 {
			t.Fatalf("shared verify forward {%d %d}, want a packed %d-row forward at offset 0",
				sharedM.forwards[0].offset, sharedM.forwards[0].n, rows)
		}
		if sharedM.batches[len(sharedM.batches)-1] != 1 {
			t.Fatalf("shared verify batch width %d, want one packed row", sharedM.batches[len(sharedM.batches)-1])
		}
		if len(soloM.forwards) != len(raggedVerifyCases) {
			t.Fatalf("solo verify ran %d forwards, want %d", len(soloM.forwards), len(raggedVerifyCases))
		}
	})
}

// TestAcceptDraftRaggedEqualLengthsMatchSolo covers rounds that can verify
// packed and keep the same number of drafts: they still share one packed
// forward (concatenated rows, not a rectangular [B, L] batch) so recurrent
// state stays per-request, and commit the tokens, positions and cache state
// of their solo verifies.
func TestAcceptDraftRaggedEqualLengthsMatchSolo(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		soloM := &packedSchedulingModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		sharedM := &packedSchedulingModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		solo := runRaggedVerify(t, soloM, tok, equalLengthCases, false, greedyRagged)
		shared := runRaggedVerify(t, sharedM, tok, equalLengthCases, true, greedyRagged)
		compareRaggedOutcomes(t, solo, shared)
		if len(sharedM.forwards) != 1 {
			t.Fatalf("shared verify ran %d forwards, want one", len(sharedM.forwards))
		}
		rows := 0
		for _, tc := range equalLengthCases {
			rows += len(tc.drafts) + 1
		}
		if int(sharedM.forwards[0].n) != rows || sharedM.forwards[0].offset != 0 {
			t.Fatalf("shared verify forward {%d %d}, want a packed %d-row forward at offset 0",
				sharedM.forwards[0].offset, sharedM.forwards[0].n, rows)
		}
		if sharedM.batches[len(sharedM.batches)-1] != 1 {
			t.Fatalf("shared verify batch width %d, want one packed row", sharedM.batches[len(sharedM.batches)-1])
		}
	})
}

// packedSampledModel is sampledSchedulingModel with packed verification.
type packedSampledModel struct{ sampledSchedulingModel }

func (m *packedSampledModel) PackedRows() bool { return true }

// TestAcceptDraftRaggedPreservesSampling runs the packed verify's sampled
// arm: seeded rejection sampling over a shared ragged forward accepts, rejects
// and draws residuals exactly as each request's solo verify does.
func TestAcceptDraftRaggedPreservesSampling(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		seen := make(map[int]bool)
		for seed := range 4 {
			opts := func(row int) sample.Options {
				return sample.Options{Temperature: 0.8, UseSeed: true, Seed: seed + 37*row}
			}
			soloM := &packedSampledModel{sampledSchedulingModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}}
			sharedM := &packedSampledModel{sampledSchedulingModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}}
			solo := runRaggedVerify(t, soloM, tok, raggedVerifyCases, false, opts)
			shared := runRaggedVerify(t, sharedM, tok, raggedVerifyCases, true, opts)
			if len(sharedM.forwards) != 1 {
				t.Fatalf("seed %d: shared verify ran %d forwards, want one packed forward", seed, len(sharedM.forwards))
			}
			for i := range solo {
				seen[shared[i].accepted] = true
				if !slices.Equal(shared[i].results, solo[i].results) || shared[i].accepted != solo[i].accepted ||
					shared[i].pos != solo[i].pos || !slices.Equal(shared[i].state, solo[i].state) {
					t.Fatalf("seed %d row %d: shared %+v, solo %+v", seed, i, shared[i], solo[i])
				}
			}
		}
		if len(seen) < 2 {
			t.Fatalf("fixture did not exercise distinct acceptance lengths: %v", seen)
		}
	})
}

// packedRecurrentModel mirrors the real linear-attention layer's ragged
// path: each request's conv and delta state advance from its own prior state
// with its own snapshot boundaries. The solo path runs the same recurrence for
// one request.
type packedRecurrentModel struct {
	recurrentSchedulingModel
	// batchRows records each Forward's InputIDs batch dimension so tests can
	// tell a packed shared verify (1) from a rectangular one (B).
	batchRows []int
}

func (m *packedRecurrentModel) PackedRows() bool { return true }

// predictRow one-hots the prediction chain's continuation of ids.
func (m *packedRecurrentModel) predictRow(ids []int32) *mlx.Array {
	for i, id := range ids {
		ids[i] = m.predict[id]
	}
	return oneHotLogits(ids).Reshape(1, len(ids), mtpTestVocab)
}

// advance advances one request's recurrent cache across its snapshot
// boundaries and returns its predicted logits.
func (m *packedRecurrentModel) advance(rec cache.Recurrent, b *batch.Batch, length int) *mlx.Array {
	h := rec.Get(b, mlx.DTypeFloat32)
	boundaries := append(rec.SnapshotSplits(length), length)
	conv, delta := make([]*mlx.Array, len(boundaries)), make([]*mlx.Array, len(boundaries))
	for j, boundary := range boundaries {
		conv[j] = h.ConvState()
		delta[j] = mlx.AddScalar(h.DeltaState(), float32(boundary))
	}
	rec.Put(b, conv, delta)
	// Like a recurrent kernel, producing hidden state evaluates the shared
	// state allocation, but need not evaluate the cache's row copies.
	out := m.predictRow(b.InputIDs.Ints())
	return out.Add(mlx.Sum(delta[len(delta)-1].Reshape(-1), 0, false).Multiply(mlx.FromValue(float32(0))))
}

func (m *packedRecurrentModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	m.batchRows = append(m.batchRows, b.InputIDs.Dim(0))
	if rows, ok := cs[0].(cache.RowCaches); ok && b.Packed() {
		outs := make([]*mlx.Array, len(rows.RowCaches()))
		for i, row := range rows.RowCaches() {
			bi := b.Row(i)
			outs[i] = m.advance(row.(cache.Recurrent), bi, int(b.SeqQueryLens[i]))
		}
		out := mlx.Concatenate(outs, 1)
		return out, out
	}
	out := m.advance(cs[0].(cache.Recurrent), b, b.InputIDs.Dim(1))
	return out, out
}

// TestAcceptDraftRaggedRollbackPerRequest verifies one packed round through
// per-request recurrent caches: each request's snapshot schedule, interior
// boundaries and rollback land on exactly the state and offset its solo
// verify produced, whatever its own accepted count.
func TestAcceptDraftRaggedRollbackPerRequest(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		soloM := &packedRecurrentModel{recurrentSchedulingModel: recurrentSchedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		sharedM := &packedRecurrentModel{recurrentSchedulingModel: recurrentSchedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		solo := runRaggedVerify(t, soloM, tok, raggedVerifyCases, false, greedyRagged)
		shared := runRaggedVerify(t, sharedM, tok, raggedVerifyCases, true, greedyRagged)
		compareRaggedOutcomes(t, solo, shared)
		seen := map[int]bool{}
		for _, out := range shared {
			seen[out.accepted] = true
		}
		if len(seen) < 2 {
			t.Fatalf("fixture did not exercise distinct acceptance lengths: %v", seen)
		}
	})
}

// TestAcceptDraftEqualLengthsRollbackPerRequest is the #20402 shape: several
// requests share one verify with the same draft depth (MTP's common case). The
// packed equal-length forward must still isolate each request's recurrent
// state so rollback matches solo.
func TestAcceptDraftEqualLengthsRollbackPerRequest(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		soloM := &packedRecurrentModel{recurrentSchedulingModel: recurrentSchedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		sharedM := &packedRecurrentModel{recurrentSchedulingModel: recurrentSchedulingModel{fakeMTPModel: fakeMTPModel{tok: tok, predict: predict}}}
		solo := runRaggedVerify(t, soloM, tok, equalLengthCases, false, greedyRagged)
		shared := runRaggedVerify(t, sharedM, tok, equalLengthCases, true, greedyRagged)
		compareRaggedOutcomes(t, solo, shared)
		if len(sharedM.batchRows) == 0 || sharedM.batchRows[len(sharedM.batchRows)-1] != 1 {
			t.Fatalf("equal-length shared verify batch width %v, want one packed row", sharedM.batchRows)
		}
	})
}

// raggedSchedulingModel is a DFlash2 target: a block-selector draft runs at
// its fixed depth with the confidence cut, and its forward takes packed
// batches, so concurrent requests can share one ragged verify.
type raggedSchedulingModel struct {
	schedulingModel
	// packedRows records each forward's sequence count, to tell a packed
	// shared verify (two sequences in one row) from a solo one.
	packedRows []int
}

func (m *raggedSchedulingModel) PackedRows() bool         { return true }
func (m *raggedSchedulingModel) AdaptiveDraftDepth() bool { return false }

func (m *raggedSchedulingModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	m.packedRows = append(m.packedRows, len(b.SeqOffsets))
	return m.schedulingModel.Forward(b, cs)
}

// newRaggedSchedulerTest wires a two-slot scheduler around a DFlash2 target:
// a fixed-depth block-selector draft with the confidence cut, packed-verify
// rows, and a target whose predictions follow target. The draft's block
// predictions follow draftPredict. The returned cleanup finishes every live
// request and frees the runner; defer it inside the mlxtest.Run closure so
// MLX work stays on the worker thread.
func newRaggedSchedulerTest(t *mlxtest.T, target, draftPredict map[int32]int32) (*batchScheduler, *raggedSchedulingModel, func()) {
	t.Helper()
	tok := newTestTokenizer(t, []int32{7})
	m := &raggedSchedulingModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{predict: target, tok: tok}}}
	r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
	r.cache = newPrefixCache(m.NewCaches())
	draft := &selectedBlockDraft{&fakeBlockDraft{predict: draftPredict, blockSize: 8, maskToken: 7}}
	r.spec = newSpeculation(r, pipelineSlot, draft, r.cache.caches, nil)
	if !r.spec.confidenceCut || !r.spec.packedVerify {
		t.Fatalf("speculation wired wrong: confidenceCut=%t packedVerify=%t", r.spec.confidenceCut, r.spec.packedVerify)
	}
	s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
	cleanup := func() {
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
	}
	return s, m, cleanup
}

// raggedSchedulerRequest is one text-only greedy request: a three-token
// prompt ending in seed and the given generation budget.
func raggedSchedulerRequest(seed int32, budget int) request {
	return request{
		Ctx: context.Background(), Tokens: []int32{0, 0, seed}, Responses: make(chan CompletionResponse, 128),
		CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: budget}},
		SamplerOpts:       sample.Options{Temperature: 0},
	}
}

// TestBatchSchedulerRaggedSharedVerify runs two concurrent DFlash2 requests
// whose draft lengths differ and asserts the scheduler files them into one
// packed verification forward, while each request's target cache keeps
// following its own token chain.
func TestBatchSchedulerRaggedSharedVerify(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		s, m, cleanup := newRaggedSchedulerTest(t, predict, predict)
		defer cleanup()
		step := func() {
			t.Helper()
			mlx.Scoped(func() {
				s.step()
				for _, slot := range s.slots {
					if slot == nil || slot.request == nil {
						continue
					}
					req := slot.request
					if !req.spec.fixedDepth || req.spec.limit != dflash2Depth {
						t.Fatalf("slot %d lost DFlash2 depth: fixed=%t limit=%d", slot.id, req.spec.fixedDepth, req.spec.limit)
					}
					// The scheduler defers a verified round's rollback under the
					// next draft; the committed chain these assertions walk is
					// what remains once it has run.
					req.spec.drainRollback()
					// Every target write follows the request's own token chain.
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
		admit := func(req request) {
			mlx.Scoped(func() { s.admitGeneration(req, s.selectSlot(req)) })
		}
		// The short budget caps one request's later drafts below the other's
		// full-depth rounds, so the shared verify carries different row counts.
		a := raggedSchedulerRequest(1, 11)
		admit(a)
		step()
		step()
		if first := s.slots[0].request; first == nil || first.spec.stats.drafted == 0 {
			t.Fatal("first request did not draft while alone")
		}
		b := raggedSchedulerRequest(4, 40)
		admit(b)
		for range 40 {
			step()
			if s.slots[0].request == nil || s.slots[0].request.finished {
				break
			}
		}
		for range 60 {
			if s.slots[1].request == nil || (s.slots[1].request != nil && s.slots[1].request.finished) {
				break
			}
			step()
		}
		packedVerify := false
		for i, rows := range m.batches {
			// A packed verify is a single-row forward covering both requests'
			// rows: one InputIDs row, two sequences, more rows than either
			// request's own round.
			if rows == 1 && m.packedRows[i] == 2 && m.forwards[i].n >= 4 {
				packedVerify = true
			}
		}
		if !packedVerify {
			t.Fatalf("no packed shared verify ran: batches %v sequences %v rows %v", m.batches, m.packedRows, m.forwards)
		}
		for _, slot := range s.slots {
			if slot != nil && slot.request != nil && !slot.request.finished {
				t.Fatalf("slot %d did not finish", slot.id)
			}
		}
	})
}

// TestBatchSchedulerHeldEOSFinishesBeforePlainDecode pins the held-emit
// lifecycle across the tick boundary: a stage-1 verified round whose residual
// token is EOS, with exactly one token of output budget left past it,
// finishes its request at the stage-3 held emit. The next proposal must
// treat the round as terminal, and the plain decode loop must not advance a
// request the held emit already finished.
func TestBatchSchedulerHeldEOSFinishesBeforePlainDecode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Seed 1 emits 2, whose successor is EOS; the draft never matches the
		// target's chain, so the round keeps only the EOS residual.
		target := map[int32]int32{0: 1, 1: 2, 2: 7, 4: 5, 5: 6, 6: 1}
		draftPredict := map[int32]int32{0: 3, 1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3}
		s, _, cleanup := newRaggedSchedulerTest(t, target, draftPredict)
		defer cleanup()
		// Budget 3 leaves exactly one token past the EOS residual, which is
		// what sent the finished request on to the plain decode loop.
		a := raggedSchedulerRequest(1, 3)
		b := raggedSchedulerRequest(4, 40)
		mlx.Scoped(func() {
			s.admitGeneration(a, s.selectSlot(a))
			s.admitGeneration(b, s.selectSlot(b))
		})
		for range 40 {
			mlx.Scoped(func() { s.step() })
			if s.slots[0].request == nil && s.slots[1].request == nil {
				break
			}
		}
		for i, slot := range s.slots {
			if slot == nil || slot.request != nil {
				t.Fatalf("slot %d did not finish", i)
			}
		}
		// The held emit's EOS ends the stream: the first token, the done
		// response, and nothing after it.
		var got []CompletionResponse
		for resp := range a.Responses {
			got = append(got, resp)
		}
		if len(got) != 2 || got[0].Done || !got[1].Done || got[1].DoneReason != 0 {
			t.Fatalf("responses = %+v, want the first token then an EOS done", got)
		}
	})
}
