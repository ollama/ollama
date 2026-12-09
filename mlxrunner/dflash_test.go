package mlxrunner

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

// fakeBlockDraft is a block-diffusion draft: one Draft call ingests context
// feature rows and fills a block's mask positions in parallel. It feeds the
// context rows' hot indices and then the block's token ids to its cache
// (advancing the offset like the real model's single write), records each
// call, and scripts block row i as the i-th successor of the anchor under
// predict.
type fakeBlockDraft struct {
	predict     map[int32]int32
	blockSize   int
	maskToken   int32
	draftCaches []cache.Cache
	calls       []blockCall
}

// blockCall is one recorded Draft call: the absolute slot of the first
// context row, the hot index of each context feature row (nil for a
// block-only call), and the block's token ids (nil for a context-only call).
type blockCall struct {
	offset int32
	ctx    []int32
	block  []int32
}

func (d *fakeBlockDraft) LoadWeights(map[string]*mlx.Array) error { return nil }

func (d *fakeBlockDraft) NewCaches() []cache.Cache {
	if d.draftCaches != nil {
		return d.draftCaches
	}
	return []cache.Cache{cache.NewKVCache()}
}

func (d *fakeBlockDraft) BlockParams() (int, int32) { return d.blockSize, d.maskToken }

func (d *fakeBlockDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	call := blockCall{offset: b.SeqOffsets[0]}

	if b.Hidden != nil {
		mlx.Eval(b.Hidden)
		call.ctx = make([]int32, b.Hidden.Dim(1))
		flat := b.Hidden.Floats()
		for r := range call.ctx {
			call.ctx[r] = -1
			for v := range mtpTestVocab {
				if flat[r*mtpTestVocab+v] != 0 {
					call.ctx[r] = int32(v)
					break
				}
			}
		}
	}
	if b.InputIDs != nil {
		mlx.Eval(b.InputIDs)
		call.block = b.InputIDs.Ints()
	}
	d.calls = append(d.calls, call)

	if rc, ok := draftCaches[0].(*fakeRewindableCache); ok {
		rc.feed(call.ctx)
		rc.feed(call.block)
	} else {
		ids := slices.Concat(call.ctx, call.block)
		kv := mlx.FromValues(ids, 1, 1, len(ids), 1).AsType(mlx.DTypeFloat32)
		draftCaches[0].(cache.Attention).Update(b, kv, kv)
	}

	if call.block == nil {
		return nil, nil
	}
	// Row i predicts the token at its own position: the anchor row restates
	// the anchor, mask row i the i-th successor of the anchor.
	preds := make([]int32, len(call.block))
	preds[0] = call.block[0]
	for i := 1; i < len(preds); i++ {
		preds[i] = d.predict[preds[i-1]]
	}
	h := oneHotLogits(preds)
	return h, h
}

// Unembed is the identity: the fake's hidden already is its one-hot logits.
func (d *fakeBlockDraft) Unembed(x *mlx.Array) *mlx.Array { return x }

var _ model.BlockDraft = (*fakeBlockDraft)(nil)

// newBlockTestSession wires a runner around a fakeBlockDraft and opens one
// request's drafting session, returning the concrete session for
// internal-state assertions.
func newBlockTestSession(t *mlxtest.T, predict map[int32]int32, blockSize int) (*Runner, *fakeBlockDraft, *dflashDraftSession, []cache.Cache) {
	t.Helper()
	r := mtpTestRunner(t, predict, []int32{7}, sampler.Options{})
	caches, _ := newMTPTestCaches(2) // caches[0] target, caches[1] draft context
	draft := &fakeBlockDraft{predict: predict, blockSize: blockSize, maskToken: 6, draftCaches: caches[1:]}
	r.cache.caches = caches
	r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
	return r, draft, r.spec.drafter.open(nil).(*dflashDraftSession), caches
}

// draftTokensOf reads the draft cache's fed token stream.
func draftTokensOf(caches []cache.Cache) []int32 {
	return caches[1].(*fakeRewindableCache).tokens
}

func TestDFlashCommittedBuffersPastFlushCap(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, draft, session, caches := newBlockTestSession(t, nil, 4)

		// One prefill-sized run at the flush cap writes through immediately in a
		// single context-only Draft call.
		n := dflashPendingFlushTokens
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(i % mtpTestVocab)
		}
		session.committed(mlx.FromValues(ids, 1, n), oneHotLogits(ids), 0, nil)
		if got := len(draft.calls); got != 1 {
			t.Fatalf("draft calls after cap-sized run = %d, want 1", got)
		}
		if got := caches[1].Offset(); got != n {
			t.Fatalf("draft cache offset = %d, want %d", got, n)
		}

		// A run below the cap only buffers; settle writes it through, skipping
		// the leading rows the flush already covered.
		tail := []int32{1, 2, 3}
		session.committed(mlx.FromValues(tail, 1, 3), oneHotLogits(tail), n-1, nil)
		if got := len(draft.calls); got != 1 {
			t.Fatalf("draft calls after buffered run = %d, want 1 (buffered)", got)
		}
		session.settle(nil)
		want := blockCall{offset: int32(n), ctx: []int32{2, 3}}
		if got := draft.calls[1]; got.offset != want.offset || !slices.Equal(got.ctx, want.ctx) || got.block != nil {
			t.Fatalf("settle flush = %+v, want %+v", got, want)
		}
		if got := caches[1].Offset(); got != n+2 {
			t.Fatalf("draft cache offset = %d, want %d (level with reports)", got, n+2)
		}
	})
}

func TestDFlashCommittedGapPanics(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, _, session, _ := newBlockTestSession(t, nil, 4)

		session.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
		defer func() {
			if recover() == nil {
				t.Fatalf("committed run past the frontier did not panic")
			}
		}()
		// The frontier is at slot 1; a run starting at 3 leaves slot 1..2 unfed.
		session.committed(mlx.FromValues([]int32{4}, 1, 1), oneHotLogits([]int32{4}), 3, nil)
	})
}

func TestDFlashRestoredPrefixResumes(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := mtpTestRunner(t, nil, []int32{7}, sampler.Options{})
		caches, _ := newMTPTestCaches(2)
		draft := &fakeBlockDraft{blockSize: 4, maskToken: 6, draftCaches: caches[1:]}
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])

		// A restored prefix arrives with the draft caches already written.
		restored := []int32{1, 2, 3, 4, 5}
		caches[1].(*fakeRewindableCache).feed(restored)
		session := r.spec.drafter.open(nil).(*dflashDraftSession)
		if session.ctxOffset != len(restored) {
			t.Fatalf("ctxOffset = %d, want %d (synced to restored offset)", session.ctxOffset, len(restored))
		}

		// The resumed prefill's run overlaps the restore point; only the rows
		// past the frontier are buffered and written.
		run := []int32{2, 3, 0, 1}
		session.committed(mlx.FromValues(run, 1, 4), oneHotLogits(run), 3, nil)
		session.settle(nil)
		want := blockCall{offset: 5, ctx: []int32{0, 1}}
		if got := draft.calls[0]; got.offset != want.offset || !slices.Equal(got.ctx, want.ctx) || got.block != nil {
			t.Fatalf("resume flush = %+v, want %+v", got, want)
		}
		if got, wantTok := draftTokensOf(caches), append(restored, 0, 1); !slices.Equal(got, wantTok) {
			t.Fatalf("draft cache = %v, want %v", got, wantTok)
		}
	})
}

func TestDFlashProposeBounds(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}
		_, draft, session, _ := newBlockTestSession(t, predict, 4)
		current := mlx.FromValues([]int32{1}, 1)

		// Nothing committed yet: no context to draft from.
		if session.propose(current, 4) != nil {
			t.Fatalf("propose with no context did not decline")
		}
		session.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
		if session.propose(current, 0) != nil {
			t.Fatalf("propose with no budget did not decline")
		}

		// The block caps the draft at blockSize-1 mask rows regardless of budget.
		cand := session.propose(current, 10)
		if cand == nil {
			t.Fatalf("propose declined with context and budget")
		}
		mlx.Eval(cand.tokens)
		if got := cand.tokens.Ints(); !slices.Equal(got, []int32{2, 3, 4}) {
			t.Fatalf("draft tokens = %v, want [2 3 4]", got)
		}
		if got, want := draft.calls[0].block, []int32{1, 6, 6, 6}; !slices.Equal(got, want) {
			t.Fatalf("block = %v, want %v (anchor plus blockSize-1 masks)", got, want)
		}
	})
}

func TestDFlashBlockRewoundBeforeContextWrites(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{2: 3, 3: 4, 4: 5}
		_, draft, session, caches := newBlockTestSession(t, predict, 4)

		session.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
		if session.propose(mlx.FromValues([]int32{2}, 1), 3) == nil {
			t.Fatalf("propose declined")
		}
		// The proposal's block sits in the caches until the next write.
		if got, want := draftTokensOf(caches), []int32{1, 2, 6, 6, 6}; !slices.Equal(got, want) {
			t.Fatalf("draft cache after propose = %v, want %v", got, want)
		}

		// The next round's report rewinds the block before appending context, so
		// the accepted tokens' rows land at their true slots.
		run := []int32{2, 3, 4}
		session.committed(mlx.FromValues(run, 1, 3), oneHotLogits(run), 1, nil)
		session.settle(nil)
		if got, want := draftTokensOf(caches), []int32{1, 2, 3, 4}; !slices.Equal(got, want) {
			t.Fatalf("draft cache after settle = %v, want %v (block rewound)", got, want)
		}
		if got := caches[1].Offset(); got != 4 {
			t.Fatalf("draft cache offset = %d, want 4 (level with reports)", got)
		}
		want := blockCall{offset: 1, ctx: []int32{2, 3, 4}}
		if got := draft.calls[1]; got.offset != want.offset || !slices.Equal(got.ctx, want.ctx) || got.block != nil {
			t.Fatalf("context flush = %+v, want %+v", got, want)
		}
	})
}

func TestDFlashCloseDrainsOutstandingBlock(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{2: 3, 3: 4, 4: 5}
		_, _, session, caches := newBlockTestSession(t, predict, 4)

		session.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
		if session.propose(mlx.FromValues([]int32{2}, 1), 3) == nil {
			t.Fatalf("propose declined")
		}
		// A session that ends with a proposal in flight still leaves the caches
		// level: close rewinds the block even with nothing pending to flush.
		session.close()
		if got, want := draftTokensOf(caches), []int32{1}; !slices.Equal(got, want) {
			t.Fatalf("draft cache after close = %v, want %v", got, want)
		}
	})
}

func TestDecodeBlockDraft(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The block draft mirrors the target chain, so one proposal round accepts
		// every draft and the bonus token is the EOS.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		caches, _ := newMTPTestCaches(2)
		draft := &fakeBlockDraft{predict: predict, blockSize: 3, maskToken: 6, draftCaches: caches[1:]}
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)

		req := request{
			Responses:         ch,
			Tokens:            []int32{1},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		if spec == nil || !spec.enabled {
			t.Fatalf("open rejected a block-draft request")
		}
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), 0, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "2345" {
			t.Fatalf("content = %q, want %q", content, "2345")
		}
		if !final.Done || final.DoneReason != 0 {
			t.Fatalf("final = %+v, want Done with EOS reason", final)
		}
		if want := []int32{2, 3, 4, 5, eos}; !slices.Equal(session.outputs, want) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, want)
		}

		// The unprimed drafter parks the first call, so two tokens decode as
		// pipelined plain forwards; the resumed round then validates the current
		// token and blockSize-1 drafts in one fused forward.
		wantForwards := []forwardCall{{offset: 0, n: 1}, {offset: 1, n: 1}, {offset: 2, n: 3}}
		model := r.Model.(*fakeMTPModel)
		if !slices.Equal(model.forwards, wantForwards) {
			t.Fatalf("target forwards = %v, want %v", model.forwards, wantForwards)
		}

		// Ending the parked stretch settles the buffered context through, so the
		// proposal runs block-only; close's flush then writes the accepted rows
		// after rewinding the block.
		wantCalls := []blockCall{
			{offset: 0, ctx: []int32{2, 3}},
			{offset: 2, block: []int32{3, 6, 6}},
			{offset: 2, ctx: []int32{4, 5, 7}},
		}
		if len(draft.calls) != len(wantCalls) {
			t.Fatalf("draft calls = %+v, want %+v", draft.calls, wantCalls)
		}
		for i, want := range wantCalls {
			got := draft.calls[i]
			if got.offset != want.offset || !slices.Equal(got.ctx, want.ctx) || !slices.Equal(got.block, want.block) {
				t.Fatalf("draft call %d = %+v, want %+v", i, got, want)
			}
		}

		// The draft caches end level with the target, holding only context rows.
		if got, want := caches[1].Offset(), caches[0].Offset(); got != want {
			t.Fatalf("draft cache offset = %d, want %d (level with target)", got, want)
		}
		if toks := draftTokensOf(caches); slices.Contains(toks, 6) {
			t.Fatalf("draft cache retains block rows: %v", toks)
		}
	})
}

// This test model's learned score favors token 0 rather than the unary winner.
// The real sampler callback must supply both the choice and its probability.
type selectedBlockDraft struct{ *fakeBlockDraft }

func (d *selectedBlockDraft) Select(_ *mlx.Array, logits *mlx.Array, _ *mlx.Array, choose func(ids, scores *mlx.Array) (tokens, probs *mlx.Array)) (tokens, ids, probs *mlx.Array) {
	n := logits.Dim(1)
	unary := logits.Argmax(-1, false).AsType(mlx.DTypeInt32).Reshape(n, 1)
	ids = unary.Concatenate(1, mlx.Zeros(mlx.DTypeInt32, n, 1))
	scores := mlx.BroadcastTo(mlx.FromValues([]float32{0, 2}, 1, 2), int32(n), 2)
	tokens, probs = choose(ids, scores)
	return tokens.Reshape(1, n), ids.Reshape(1, n, 2), probs.Reshape(1, n, 2)
}

type vocabularyBlockSelector struct{ *selectedBlockDraft }

func (*vocabularyBlockSelector) Select(_ *mlx.Array, logits *mlx.Array, _ *mlx.Array, choose func(*mlx.Array, *mlx.Array) (*mlx.Array, *mlx.Array)) (tokens, ids, probs *mlx.Array) {
	rows, vocab := logits.Dim(1), logits.Dim(2)
	ids = mlx.BroadcastTo(mlx.Arange(0, float64(vocab), 1, mlx.DTypeInt32), int32(rows), int32(vocab))
	tokens, probs = choose(ids, logits.Squeeze(0))
	return tokens.ExpandDims(0), nil, probs.ExpandDims(0)
}

func TestBlockSelectorVocabularyOrderWithTopKTarget(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, draft, session, _ := newBlockTestSession(t, nil, 3)
		defer session.close()
		r.spec.draft = &vocabularyBlockSelector{&selectedBlockDraft{draft}}
		r.Sampler.Remove(pipelineSlot)
		r.Sampler.Add(pipelineSlot, sampler.Options{Temperature: 1, TopK: 2, UseSeed: true, Seed: 42}, nil)

		// After the unused anchor row, the first proposal is uniform and the
		// second assigns more than half its mass to token 3.
		logits := mlx.FromValues([]float32{
			0, 0, 0, 0,
			0, 0, 0, 0,
			0, 0, 0, 2,
		}, 1, 3, 4)
		q := session.selectBlock(logits, mlx.FromValues([]int32{0}, 1), 2).dist
		if q.IDs != nil || !slices.Equal(q.Probs.Dims(), []int{2, 4}) {
			t.Fatalf("proposal IDs %v, shape %v, want dense [2 4]", q.IDs, q.Probs.Dims())
		}
		// Target row 0 splits its mass equally between tokens 0 and 2.
		// Row 1 splits between 1 and 3, so only token 1 has residual mass.
		p := r.Sampler.Distribution(pipelineSlot, mlx.FromValues([]float32{1, 0, 1, 0, 0, 1, 0, 1}, 2, 4), nil)
		residual := p.ResidualAgainst(q)
		query := mlx.FromValues([]int32{2, 0, 1, 1, 3, 2}, 2, 3)
		if got, want := residual.ProbsForIDs(query).Floats(), []float32{.5, .5, 0, 1, 0, 0}; !slices.Equal(got, want) {
			t.Fatalf("residual probabilities = %v, want %v", got, want)
		}
	})
}

type observeProposalRows struct {
	*selectedBlockDraft
	unembed, hidden, logits int
}

func (d *observeProposalRows) Unembed(h *mlx.Array) *mlx.Array {
	d.unembed = h.Dim(1)
	return d.selectedBlockDraft.Unembed(h)
}

func (d *observeProposalRows) Select(hidden, logits, anchor *mlx.Array, choose func(*mlx.Array, *mlx.Array) (*mlx.Array, *mlx.Array)) (*mlx.Array, *mlx.Array, *mlx.Array) {
	d.hidden = hidden.Dim(1)
	d.logits = logits.Dim(1)
	return d.selectedBlockDraft.Select(hidden, logits, anchor, choose)
}

type adaptiveBlockSelector struct{ *observeProposalRows }

func (*adaptiveBlockSelector) AdaptiveDraftDepth() bool { return true }

func TestBlockProposalIgnoresPaddedHidden(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, draft, session, _ := newBlockTestSession(t, nil, 8)
		defer session.close()
		hidden := oneHotLogits([]int32{1, 2, 3, 4, 5})
		current := mlx.FromValues([]int32{1}, 1)
		if got := session.selectBlock(hidden, current, 2).tokens.Ints(); !slices.Equal(got, []int32{2, 3}) {
			t.Fatalf("padded block proposed %v, want [2 3]", got)
		}
		selector := &observeProposalRows{selectedBlockDraft: &selectedBlockDraft{draft}}
		r.spec.draft = selector
		got := session.selectBlock(hidden, current, 2)
		if got.tokens.Dim(1) != 2 || selector.unembed != 2 {
			t.Fatalf("padded selector projected %d rows and proposed %d, want 2 each", selector.unembed, got.tokens.Dim(1))
		}
	})
}

func TestProposalProjectsOnlyConsumedRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		for _, adaptive := range []bool{false, true} {
			for n := range 8 {
				mlx.Scoped(func() {
					r, fake, _, caches := newBlockTestSession(t, map[int32]int32{0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 1}, 8)
					observer := &observeProposalRows{selectedBlockDraft: &selectedBlockDraft{fake}}
					var selector model.BlockSelector = observer
					rows := n
					if adaptive {
						selector = &adaptiveBlockSelector{observer}
						rows = 7
					}
					r.spec = newSpeculation(r, pipelineSlot, selector, caches[:1], caches[1:])
					session := r.spec.drafter.open(nil)
					defer session.close()
					session.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
					got := session.propose(mlx.FromValues([]int32{1}, 1), n)
					if n == 0 {
						if got != nil || len(fake.calls) != 0 {
							t.Fatalf("zero budget produced a proposal or a forward")
						}
						return
					}
					mlx.Eval(got.Arrays()...)
					if len(fake.calls) != 1 || len(fake.calls[0].block) != rows+1 || observer.unembed != n {
						t.Fatalf("adaptive=%v, %d proposals: draft calls %v, projected %d rows, want %d", adaptive, n, fake.calls, observer.unembed, n)
					}
					if observer.hidden != n || observer.logits != n || !slices.Equal(got.tokens.Dims(), []int{1, n}) || got.dist.Probs.Dim(0) != n || got.dist.IDs.Dim(0) != n {
						t.Fatalf("%d proposals: selector rows %d/%d, tokens %v, probabilities %v, IDs %v", n, observer.hidden, observer.logits, got.tokens.Dims(), got.dist.Probs.Dims(), got.dist.IDs.Dims())
					}
				})
			}
		}
	})
}

type batchedSelectedBlockDraft struct {
	*selectedBlockDraft
	batches, headRows []int
}

func (d *batchedSelectedBlockDraft) ForwardBatch(rows []*batch.Batch, caches [][]cache.Cache) *mlx.Array {
	d.batches = append(d.batches, len(rows))
	hidden := make([]*mlx.Array, len(rows))
	for i, row := range rows {
		hidden[i], _ = d.Forward(row, nil, cache.Layers(caches[i]))
	}
	return mlx.Concatenate(hidden, 0)
}

func (d *batchedSelectedBlockDraft) Unembed(hidden *mlx.Array) *mlx.Array {
	d.headRows = append(d.headRows, hidden.Dim(0))
	return hidden
}

type batchedAdaptiveBlockDraft struct{ *batchedSelectedBlockDraft }

func (*batchedAdaptiveBlockDraft) AdaptiveDraftDepth() bool { return true }

type batchedRecurrentBlockDraft struct {
	*batchedAdaptiveBlockDraft
	selections []int
	sparse     bool
}

// A recurrent selector chooses one position at a time. Its next scores depend
// on the previous choice, so sharing a forward must preserve each row's stream.
func (d *batchedRecurrentBlockDraft) Select(_ *mlx.Array, logits, anchor *mlx.Array, choose func(*mlx.Array, *mlx.Array) (*mlx.Array, *mlx.Array)) (tokens, ids, probs *mlx.Array) {
	rows, length, vocab := logits.Dim(0), logits.Dim(1), logits.Dim(2)
	candidates := mlx.BroadcastTo(mlx.Arange(0, float64(vocab), 1, mlx.DTypeInt32), int32(rows), int32(vocab))
	if d.sparse {
		candidates = candidates.Slice(mlx.Slice(), mlx.Slice(1, vocab))
	}
	sequence, distributions := make([]*mlx.Array, length), make([]*mlx.Array, length)
	last := anchor
	for i := range length {
		unary := logits.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice()).Squeeze(1).Argmax(-1, true)
		scores := mlx.MulScalar(candidates.Equal(unary).AsType(mlx.DTypeFloat32), .5)
		scores = scores.Add(mlx.MulScalar(candidates.Equal(last.ExpandDims(-1)).AsType(mlx.DTypeFloat32), .25))
		last, distributions[i] = choose(candidates, scores)
		sequence[i] = last
	}
	if d.sparse {
		ids = mlx.BroadcastTo(candidates.ExpandDims(1), int32(rows), int32(length), int32(candidates.Dim(1)))
	}
	return mlx.Stack(sequence, 1), ids, mlx.Stack(distributions, 1)
}

func (d *batchedRecurrentBlockDraft) SelectBatch(hidden, logits, anchor *mlx.Array, choose func(*mlx.Array, *mlx.Array) (*mlx.Array, *mlx.Array)) (*mlx.Array, *mlx.Array, *mlx.Array) {
	d.selections = append(d.selections, hidden.Dim(0))
	return d.Select(hidden, logits, anchor, choose)
}

func TestDFlashBatchPreservesSamplingAndBudgets(t *testing.T) {
	for _, tc := range []struct {
		name                             string
		adaptive, sharedSelector, sparse bool
	}{
		{"adaptive=false", false, false, false},
		{"adaptive=true", true, false, false},
		{"shared-selector", true, true, false},
		{"shared-sparse-selector", true, true, true},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			var schedulers []*batchScheduler
			var drafts []*batchedSelectedBlockDraft
			var controller *depthController
			if tc.adaptive {
				controller = newBlockDepthController()
				controller.scheduled = 3
			}
			depth := dflash2Depth
			if controller != nil {
				depth = controller.scheduled
			}
			for range 2 {
				draft := &batchedSelectedBlockDraft{selectedBlockDraft: &selectedBlockDraft{fakeBlockDraft: &fakeBlockDraft{
					predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 1}, blockSize: 8, maskToken: 6,
				}}}
				var proposalModel model.DraftModel = draft
				if tc.adaptive {
					proposalModel = &batchedAdaptiveBlockDraft{draft}
				}
				if tc.sharedSelector {
					proposalModel = &batchedRecurrentBlockDraft{batchedAdaptiveBlockDraft: &batchedAdaptiveBlockDraft{draft}, sparse: tc.sparse}
				}
				r := &Runner{Sampler: sampler.New(4096)}
				defer r.Sampler.Free()
				r.spec = newSpeculation(r, 0, proposalModel, nil, nil)
				s := &batchScheduler{r: r}
				// These unused slots differ from the active rows, catching callbacks
				// that confuse a batch index or the lead spec with a sampler slot.
				r.Sampler.Add(0, sampler.Options{Temperature: 2, UseSeed: true, Seed: 91}, nil)
				r.Sampler.Add(1, sampler.Options{Temperature: 2, UseSeed: true, Seed: 92}, nil)
				for i, count := range []int{1, 3, 2} {
					slot := []int{2, 7, 11}[i]
					opts := sampler.Options{Temperature: float32(i), UseSeed: true, Seed: 42 + i, RepeatLastN: 8, PresencePenalty: 2}
					r.Sampler.Add(slot, opts, []int32{int32(i + 1), int32(i + 1)})
					kv := cache.NewKVCache()
					defer kv.Free()
					spec := newSpeculation(r, slot, proposalModel, nil, []cache.Cache{kv}).open(request{SamplerOpts: opts}, nil)
					defer spec.close()
					d := spec.drafter.(*dflashDraftSession)
					ids := make([]int32, count)
					for j := range ids {
						ids[j] = int32(i + 1)
					}
					d.committed(mlx.FromValues(ids, 1, count), oneHotLogits(ids), 0, nil)
					decoder := spec.decoder(mlx.FromValues([]int32{int32(i + 1)}, 1), count, nil)
					defer decoder.scope.Close()
					budget := 100
					if i == 2 {
						budget = depth
					}
					s.slots = append(s.slots, &batchSlot{id: slot, request: &batchRequest{spec: spec, decoder: decoder, output: &generationOutput{limit: budget}}})
				}
				schedulers, drafts = append(schedulers, s), append(drafts, draft)
			}
			serial, together := schedulers[0], schedulers[1]
			for round := range 2 {
				historyScores := make([][]float32, 2)
				for i := range 2 {
					historyScores[i] = together.r.Sampler.SpeculativeScores(together.slots[i].id, mlx.Zeros(mlx.DTypeFloat32, 1, mtpTestVocab), nil).Floats()
				}
				got := together.proposeDFlash(together.slots, controller, draftPrefetch{})
				if len(got) != 2 || got[together.slots[2]] != nil {
					t.Fatalf("round %d proposed %d rows, want only the two full-budget rows", round, len(got))
				}
				for i := range 2 {
					d := serial.slots[i].request.decoder.(*speculativeDecoder)
					want := d.s.drafter.propose(d.current.Token, depth)
					candidate := got[together.slots[i]]
					if !slices.Equal(candidate.tokens.Ints(), want.tokens.Ints()) {
						t.Fatalf("round %d row %d batch proposal differs from isolated sampling", round, i)
					}
					if tc.sharedSelector && !tc.sparse {
						if candidate.dist.IDs != nil || want.dist.IDs != nil {
							t.Fatal("dense selector returned sparse support")
						}
					} else if candidate.dist.IDs == nil || want.dist.IDs == nil || !slices.Equal(candidate.dist.IDs.Ints(), want.dist.IDs.Ints()) {
						t.Fatalf("round %d row %d proposal support differs", round, i)
					}
					probabilities := mlx.Contiguous(candidate.dist.Probs, false).Floats()
					if !slices.Equal(probabilities, mlx.Contiguous(want.dist.Probs, false).Floats()) {
						t.Fatalf("round %d row %d proposal probabilities differ", round, i)
					}
					if (candidate.confidence == nil) != (want.confidence == nil) {
						t.Fatalf("round %d row %d lost selector confidence", round, i)
					}
					if want.confidence != nil {
						actual := mlx.Contiguous(candidate.confidence, false).Floats()
						expected := mlx.Contiguous(want.confidence, false).Floats()
						if !slices.Equal(actual, expected) || draftKeep(candidate, false) != draftKeep(want, false) {
							t.Fatalf("round %d row %d batch confidence or retained draft count differs", round, i)
						}
					}
					for _, p := range probabilities {
						if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) {
							t.Fatalf("round %d row %d has non-finite probability %g", round, i, p)
						}
					}
					for _, s := range []*batchScheduler{serial, together} {
						if scores := s.r.Sampler.SpeculativeScores(s.slots[i].id, mlx.Zeros(mlx.DTypeFloat32, 1, mtpTestVocab), nil).Floats(); !slices.Equal(scores, historyScores[i]) {
							t.Fatalf("round %d row %d proposal modified target history", round, i)
						}
						session := s.slots[i].request.spec.drafter.(*dflashDraftSession)
						// Different accepted lengths become different pending feature counts.
						ids := make([]int32, i+1)
						for j := range ids {
							ids[j] = int32(i + 2)
						}
						session.committed(mlx.FromValues(ids, 1, len(ids)), oneHotLogits(ids), session.ctxOffset, nil)
						s.r.Sampler.Commit(s.slots[i].id, ids)
					}
				}
			}
			if !slices.Equal(drafts[1].batches, []int{2, 2}) || !slices.Equal(drafts[1].headRows, []int{2, 2}) {
				t.Fatalf("draft batches %v head rows %v, want two shared two-row forwards", drafts[1].batches, drafts[1].headRows)
			}
			if tc.sharedSelector {
				if d := together.r.spec.draft.(*batchedRecurrentBlockDraft); !slices.Equal(d.selections, []int{2, 2}) {
					t.Fatalf("shared selector calls %v, want two two-row calls", d.selections)
				}
			}
			for _, call := range drafts[1].calls {
				if call.block != nil && len(call.block) != 8 {
					t.Fatalf("shared forward shortened the trained block to %d rows", len(call.block))
				}
			}
			for i := range 2 {
				a := together.slots[i].request.spec.drafter.(*dflashDraftSession)
				b := serial.slots[i].request.spec.drafter.(*dflashDraftSession)
				a.settle(nil)
				b.settle(nil)
				if a.ctxOffset != b.ctxOffset || !slices.Equal(a.drafter.spec.draftKV[0].State()[0].Floats(), b.drafter.spec.draftKV[0].State()[0].Floats()) {
					t.Fatalf("row %d batch rollback/context differs from isolated drafting", i)
				}
			}
			short := together.slots[2].request.spec.drafter.(*dflashDraftSession)
			if short.ctxOffset != 0 || short.pendingCount != 2 || short.blockOutstanding {
				t.Fatalf("short-budget row was modified: offset %d pending %d outstanding %v", short.ctxOffset, short.pendingCount, short.blockOutstanding)
			}
			together.slots[1].request.output.limit = depth
			if got := together.proposeDFlash(together.slots, controller, draftPrefetch{}); got != nil || len(drafts[1].batches) != 2 {
				t.Fatal("singleton proposal should stay on the ordinary path")
			}
		})
	}
}

func TestBlockSelectorProposalAndRejection(t *testing.T) {
	for _, tc := range []struct {
		slot        int
		temperature float32
	}{{0, 0}, {0, 1}, {1, 0}, {1, 1}} {
		temperature := tc.temperature
		mlxtest.RunSubtest(t, fmt.Sprintf("slot %d/temperature %g", tc.slot, temperature), func(t *mlxtest.T) {
			r, draft, session, caches := newBlockTestSession(t, map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 0: 2}, 4)
			defer session.close()
			r.spec.draft = &selectedBlockDraft{draft}
			r.Sampler.Remove(pipelineSlot)
			// Keep slot zero deliberately different: a selector in slot one
			// must use its own sampling settings, even while slot zero is idle.
			if tc.slot != pipelineSlot {
				r.Sampler.Add(pipelineSlot, sampler.Options{Temperature: 1 - temperature}, nil)
			}
			r.spec.slotID = tc.slot
			r.Sampler.Add(tc.slot, sampler.Options{Temperature: temperature, UseSeed: true, Seed: 42}, nil)
			session.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
			candidates := session.propose(mlx.FromValues([]int32{1}, 1), 3)
			mlx.Eval(candidates.Arrays()...)
			if candidates.dist.IDs == nil || !slices.Equal(candidates.dist.IDs.Ints(), []int32{2, 0, 3, 0, 4, 0}) {
				t.Fatalf("selector support = %v", candidates.dist.IDs)
			}
			want := float32(0)
			if temperature > 0 {
				want = float32(1 / (1 + math.Exp(2)))
			}
			// Broadcast inputs can leave zero-stride output rows; materialize for the host assertion.
			probs := mlx.Contiguous(candidates.dist.Probs, false)
			mlx.Eval(probs)
			for i, q := range probs.Floats() {
				expected := want
				if i%2 == 1 {
					expected = 1 - want
				}
				if math.Abs(float64(q-expected)) > 1e-6 {
					t.Fatalf("proposal probability %d = %g want %g", i, q, expected)
				}
			}
			if temperature == 0 && !slices.Equal(candidates.tokens.Ints(), []int32{0, 0, 0}) {
				t.Fatalf("selected tokens = %v want [0 0 0]", candidates.tokens.Ints())
			}
			// At temperature 1 a dense target verifies the sparse proposal. Token 2
			// is both the only acceptable draft and the residual, so any draw emits it first.
			position := 0
			spec := testSpeculationSession(r, caches[:1])
			spec.spec.slotID = tc.slot
			results, accepted, _, err := spec.accept(&position, sampler.Result{Token: mlx.FromValues([]int32{1}, 1)}, candidates, nil)
			if err != nil {
				t.Fatal(err)
			}
			ids := resultIDs(results)
			if len(ids) == 0 || ids[0] != 2 || (temperature == 0 && (accepted != 0 || len(ids) != 1)) {
				t.Fatalf("accepted %d results %v; want target token 2 first", accepted, ids)
			}
		})
	}
}

// A selector draft opens at the fixed DFlash2 depth and keeps it whatever a
// round accepts, without training the depth controller; a plain block draft
// still takes the controller's depth.
func TestSelectorDraftKeepsFixedDepth(t *testing.T) {
	draft := &fakeBlockDraft{blockSize: 8}
	r := &Runner{}
	r.spec = newSpeculation(r, pipelineSlot, draft, nil, nil)
	req := request{Tokens: []int32{1, 2, 3}}

	plain := r.spec.open(req, nil)
	if plain.fixedDepth || plain.limit != r.spec.depth.scheduled {
		t.Fatalf("block draft: fixedDepth %v limit %d, want the controller's %d", plain.fixedDepth, plain.limit, r.spec.depth.scheduled)
	}
	plain.close()

	r.spec.draft = &selectedBlockDraft{draft}
	s := r.spec.open(req, nil)
	defer s.close()
	if !s.fixedDepth || s.limit != dflash2Depth {
		t.Fatalf("selector draft: fixedDepth %v limit %d, want %d", s.fixedDepth, s.limit, dflash2Depth)
	}
	scheduled := r.spec.depth.scheduled
	for _, accepted := range []int{0, 3, dflash2Depth} {
		s.beginRound()
		s.endRound(dflash2Depth, accepted, dflash2Depth)
		if s.limit != dflash2Depth {
			t.Fatalf("limit %d after accepting %d, want %d", s.limit, accepted, dflash2Depth)
		}
	}
	if slices.ContainsFunc(r.spec.depth.acc.seen, func(n int) bool { return n != 0 }) || r.spec.depth.scheduled != scheduled {
		t.Fatalf("fixed-depth rounds trained the depth controller: seen %v, scheduled %d -> %d", r.spec.depth.acc.seen, scheduled, r.spec.depth.scheduled)
	}
}

// fixedDepthTarget is a target that asks for the fixed-depth DFlash2 policy
// with its confidence cut.
type fixedDepthTarget struct{ *fakeMTPModel }

func (fixedDepthTarget) AdaptiveDraftDepth() bool { return false }

// softTarget samples its prediction about three times in four at temperature
// 1, so sampled rounds' tokens follow the seeded draws.
type softTarget struct{ fixedDepthTarget }

func (softTarget) Unembed(x *mlx.Array) *mlx.Array { return mlx.MulScalar(x, 0.1) }

// chainSelector proposes, at each block row, the draft's own prediction or
// token 0, favoring the prediction, so a sampled round's drafts and cut vary
// with the draws.
type chainSelector struct{ *fakeBlockDraft }

func (d *chainSelector) Select(_ *mlx.Array, logits *mlx.Array, _ *mlx.Array, choose func(ids, scores *mlx.Array) (tokens, probs *mlx.Array)) (tokens, ids, probs *mlx.Array) {
	n := logits.Dim(1)
	unary := logits.Argmax(-1, false).AsType(mlx.DTypeInt32).Reshape(n, 1)
	ids = unary.Concatenate(1, mlx.Zeros(mlx.DTypeInt32, n, 1))
	scores := mlx.BroadcastTo(mlx.FromValues([]float32{2, 0}, 1, 2), int32(n), 2)
	tokens, probs = choose(ids, scores)
	return tokens.Reshape(1, n), ids.Reshape(1, n, 2), probs.Reshape(1, n, 2)
}

// TestDFlashNextRoundDraftMatchesSerialRounds checks that starting each
// round's draft during the previous round's acceptance changes nothing: the
// decoder emits the tokens, and the drafter sees the calls, of rounds that
// draft only after the previous round settled, greedy or seeded. Dropping
// some early drafts unused, as a round shared with peers does, still emits
// the same tokens: their seeded draws are undone.
func TestDFlashNextRoundDraftMatchesSerialRounds(t *testing.T) {
	const budget = 40
	for _, temperature := range []float32{0, 1} {
		mlxtest.RunSubtest(t, fmt.Sprintf("temperature %g", temperature), func(t *mlxtest.T) {
			run := func(serial, drop bool) (tokens []int32, calls []blockCall, prefetched int) {
				// The draft chain diverges from the target's after 3, so
				// rounds both accept and reject.
				target := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 1}
				guess := map[int32]int32{1: 2, 2: 3, 3: 5, 4: 5, 5: 1}
				opts := sampler.Options{Temperature: temperature, UseSeed: true, Seed: 7}
				r := mtpTestRunner(t, target, []int32{7}, opts)
				r.Model = softTarget{fixedDepthTarget{r.Model.(*fakeMTPModel)}}
				caches, _ := newMTPTestCaches(2)
				draft := &fakeBlockDraft{predict: guess, blockSize: 8, maskToken: 6, draftCaches: caches[1:]}
				r.cache.caches = caches
				r.spec = newSpeculation(r, pipelineSlot, &chainSelector{draft}, caches[:1], caches[1:])
				s := r.spec.open(request{Tokens: []int32{1}, SamplerOpts: opts}, nil)
				if !s.fixedDepth || !r.spec.confidenceCut {
					t.Fatal("expected the fixed-depth confidence-cut policy")
				}
				defer s.close()
				// Prime the drafter with the prompt's feature row.
				s.drafter.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
				current := sampler.Result{Token: mlx.FromValues([]int32{1}, 1)}
				remaining := budget
				if serial {
					position := 0
					for remaining > 1 {
						c := cutCandidates(s.drafter.propose(current.Token, min(s.limit, remaining-1)), s.sampled())
						results, _, _, err := s.accept(&position, current, c, nil)
						if err != nil {
							t.Fatal(err)
						}
						tokens = append(tokens, resultIDs(results)...)
						remaining -= len(results)
						current = results[len(results)-1]
						if tokens[len(tokens)-1] == 7 {
							break
						}
					}
					return tokens, draft.calls, 0
				}
				d := s.decoder(current.Token, 0, nil)
				defer d.close()
				for remaining > 1 {
					if d.prefetched.heldProposals != nil {
						prefetched++
						if drop && prefetched%2 == 1 {
							d.dropPrefetch()
						}
					}
					results, err := d.next(remaining)
					if err != nil {
						t.Fatal(err)
					}
					if d.inner != nil {
						t.Fatal("decoder parked")
					}
					tokens = append(tokens, resultIDs(results)...)
					remaining -= len(results)
					if tokens[len(tokens)-1] == 7 {
						break
					}
				}
				return tokens, draft.calls, prefetched
			}
			wantTokens, wantCalls, _ := run(true, false)
			if dropped, _, n := run(false, true); !slices.Equal(dropped, wantTokens) {
				t.Fatalf("with %d early drafts, some dropped: tokens %v, want %v", n, dropped, wantTokens)
			}
			gotTokens, gotCalls, prefetched := run(false, false)
			if !slices.Equal(gotTokens, wantTokens) {
				t.Fatalf("tokens %v, want %v", gotTokens, wantTokens)
			}
			if prefetched == 0 {
				t.Fatal("no round started its draft early")
			}
			if len(gotCalls) != len(wantCalls) {
				t.Fatalf("%d draft calls, want %d", len(gotCalls), len(wantCalls))
			}
			for i := range wantCalls {
				got, want := gotCalls[i], wantCalls[i]
				if got.offset != want.offset || !slices.Equal(got.ctx, want.ctx) || !slices.Equal(got.block, want.block) {
					t.Fatalf("draft call %d = %+v, want %+v", i, got, want)
				}
			}
			t.Logf("%d tokens over %d draft calls, %d rounds drafted early", len(gotTokens), len(gotCalls), prefetched)
		})
	}
}
