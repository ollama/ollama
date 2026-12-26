package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// The MTP fakes make hidden state and logits the same tensor (Forward returns
// one-hot logits, Unembed is the identity), so tests fully script target and
// draft predictions.

const mtpTestVocab = 8

// oneHotLogits builds logits with a large value on each listed token id.
func oneHotLogits(tokens []int32) *mlx.Array {
	data := make([]float32, len(tokens)*mtpTestVocab)
	for i, tok := range tokens {
		data[i*mtpTestVocab+int(tok)] = 30
	}
	return mlx.FromValues(data, 1, len(tokens), mtpTestVocab)
}

// fakeMTPModel is a target whose next-token prediction is a fixed function of
// the input token; Forward also feeds ids to the caches so offsets advance.
type fakeMTPModel struct {
	predict map[int32]int32
	tok     *tokenizer.Tokenizer
	// forwards records each Forward call so tests can assert contiguous writes.
	forwards []forwardCall
	// layouts records each Forward's Batch.Layout so tests can assert the
	// request's layout state reaches every target forward.
	layouts [][]any
}

type forwardCall struct {
	offset int32
	n      int32
}

func (m *fakeMTPModel) Forward(b *batch.Batch, caches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	mlx.Eval(b.InputIDs)
	ids := b.InputIDs.Ints()
	m.forwards = append(m.forwards, forwardCall{offset: b.SeqOffsets[0], n: int32(len(ids))})
	m.layouts = append(m.layouts, b.Layout)
	for i, c := range caches {
		if i >= m.NumLayers() {
			break
		}
		if rc, ok := c.(*fakeRewindableCache); ok {
			rc.feed(ids)
		}
	}

	preds := make([]int32, len(ids))
	for i, id := range ids {
		preds[i] = m.predict[id]
	}
	out := oneHotLogits(preds)
	return out, out
}

func (m *fakeMTPModel) NewCaches() []cache.Cache        { return nil }
func (m *fakeMTPModel) Unembed(x *mlx.Array) *mlx.Array { return x }
func (m *fakeMTPModel) NumLayers() int                  { return 1 }
func (m *fakeMTPModel) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (m *fakeMTPModel) MaxContextLength() int           { return 4096 }
func (m *fakeMTPModel) LoadWeights(map[string]*mlx.Array) error {
	return nil
}

var _ model.Model = (*fakeMTPModel)(nil)

// fakeMTPDraft is a cacheless draft that extends b.InputIDs through predict;
// a map (not a step counter) keeps drafting consistent regardless of batching.
type fakeMTPDraft struct {
	anchorChecks int
	batches      []int

	// layouts records each Forward's Batch.Layout, like fakeMTPModel's.
	layouts [][]any

	predict map[int32]int32
	// calls records each Draft call so tests can assert the position convention.
	calls []draftCall
}

type draftCall struct {
	position int32
	from     int32
}

func (d *fakeMTPDraft) LoadWeights(map[string]*mlx.Array) error { return nil }

func (d *fakeMTPDraft) NewCaches() []cache.Cache { return nil }

// AttendsTargetHistory matches the real cacheless MTP drafts: the anchor
// validation above reads the target's history, so the fake declares it.
func (d *fakeMTPDraft) AttendsTargetHistory() bool { return true }

func (d *fakeMTPDraft) Forward(b *batch.Batch, target, _ []cache.Layer) (hidden, auxHidden *mlx.Array) {
	if len(target) > 0 {
		if attention, ok := target[len(target)-1].(cache.Attention); ok {
			history := attention.View(b)
			rows := history.Rows()
			if rows == nil {
				rows = []*nn.KVHistory{history}
			}
			for i, row := range rows {
				if got, want := int(b.SeqOffsets[i]), row.K().Dim(2)-1; got != want {
					panic(fmt.Sprintf("cacheless MTP anchor %d, target anchor %d", got, want))
				}
				d.anchorChecks++
			}
		}
	}
	d.batches = append(d.batches, b.InputIDs.Dim(0))
	d.layouts = append(d.layouts, b.Layout)
	mlx.Eval(b.InputIDs)
	ids := b.InputIDs.Ints()
	for i, prev := range ids {
		d.calls = append(d.calls, draftCall{position: b.SeqOffsets[i], from: prev})
		ids[i] = d.predict[prev]
	}
	return oneHotLogits(ids).Reshape(b.InputIDs.Dim(0), 1, mtpTestVocab), mlx.Zeros(mlx.DTypeFloat32, b.InputIDs.Dim(0), 1, mtpTestVocab)
}

// Unembed is the identity: the fake's hidden already is its one-hot logits.
func (d *fakeMTPDraft) Unembed(x *mlx.Array) *mlx.Array { return x }

var _ model.DraftModel = (*fakeMTPDraft)(nil)

// fakeKVDraft is a draft head that declares a KV cache: it writes its
// input ids there on every Draft call (advancing the
// offset like a real KV write), and records each call's offset, ids, and
// the identity of every fused hidden row. A target hidden row is one-hot
// (its hot index identifies which position it came from); the head's own
// aux hidden is all-zero and records as -1.
type fakeKVDraft struct {
	predict     map[int32]int32
	draftCaches []cache.Cache
	extends     []extendCall
}

// extendCall is one recorded Forward call: the absolute slot of the first
// entry written, the look-ahead token ids, the hot index of each fused
// hidden row (-1 for the head's own aux hidden), and the Pos of each media
// row the batch carried.
type extendCall struct {
	offset  int32
	ids     []int32
	hiddens []int32
	media   []int
}

func (d *fakeKVDraft) LoadWeights(map[string]*mlx.Array) error { return nil }

func (d *fakeKVDraft) NewCaches() []cache.Cache { return d.draftCaches }

func (d *fakeKVDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	mlx.Eval(b.InputIDs, b.Hidden)
	ids := b.InputIDs.Ints()

	hot := make([]int32, b.Hidden.Dim(1))
	flat := b.Hidden.Floats()
	for r := range hot {
		hot[r] = -1
		for v := range mtpTestVocab {
			if flat[r*mtpTestVocab+v] != 0 {
				hot[r] = int32(v)
				break
			}
		}
	}
	var media []int
	for _, item := range b.Media {
		media = append(media, item.Pos)
	}
	d.extends = append(d.extends, extendCall{offset: b.SeqOffsets[0], ids: ids, hiddens: hot, media: media})

	if rc, ok := draftCaches[0].(*fakeRewindableCache); ok {
		rc.feed(ids)
	}

	preds := make([]int32, len(ids))
	for i, id := range ids {
		preds[i] = d.predict[id]
	}
	return oneHotLogits(preds), mlx.Zeros(mlx.DTypeFloat32, 1, 1, mtpTestVocab)
}

// Unembed is the identity: the fake's hidden already is its one-hot logits.
func (d *fakeKVDraft) Unembed(x *mlx.Array) *mlx.Array { return x }

var _ model.DraftModel = (*fakeKVDraft)(nil)

type fatalTester interface {
	Helper()
	Fatalf(string, ...any)
}

// newTestTokenizer builds a byte-level BPE tokenizer over single-character
// tokens "0".."7" with the given EOS ids, so Decode(id) yields that digit and
// IsEOS reports membership.
func newTestTokenizer(t fatalTester, eos []int32) *tokenizer.Tokenizer {
	t.Helper()
	vocab := make(map[string]int32, mtpTestVocab)
	for i := range mtpTestVocab {
		vocab[fmt.Sprintf("%d", i)] = int32(i)
	}
	return loadTestTokenizer(t, vocab, eos)
}

func loadTestTokenizer(t fatalTester, vocab map[string]int32, eos []int32) *tokenizer.Tokenizer {
	t.Helper()
	model := map[string]any{
		"type":   "BPE",
		"vocab":  vocab,
		"merges": []string{},
	}
	data, err := json.Marshal(map[string]any{"model": model})
	if err != nil {
		t.Fatalf("marshal tokenizer: %v", err)
	}
	genConfig, err := json.Marshal(map[string]any{"eos_token_id": eos})
	if err != nil {
		t.Fatalf("marshal generation config: %v", err)
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(data, &tokenizer.TokenizerConfig{GenerationConfigJSON: genConfig})
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	return tok
}

// mtpTestRunner wires a Runner with the MTP fakes and a real sampler
// registered with opts.
func mtpTestRunner(t *mlxtest.T, predict map[int32]int32, eos []int32, opts sampler.Options) *Runner {
	t.Helper()
	tok := newTestTokenizer(t, eos)
	r := &Runner{
		Model:     &fakeMTPModel{predict: predict, tok: tok},
		Tokenizer: tok,
		Sampler:   sampler.New(4096),
		cache:     &prefixCache{},
	}
	r.Sampler.Add(pipelineSlot, opts, nil)
	t.Cleanup(func() { r.Sampler.Remove(pipelineSlot) })
	return r
}

// collectResponses drains a buffered response channel into the concatenated
// streamed content and the captured terminal response.
func collectResponses(ch chan CompletionResponse) (content string, final CompletionResponse) {
	var b strings.Builder
	for {
		select {
		case resp, ok := <-ch:
			if !ok {
				return b.String(), final
			}
			if resp.Done {
				return b.String(), resp
			}
			b.WriteString(resp.Content)
		default:
			return b.String(), final
		}
	}
}

// resultIDs reads the token id of each result.
func resultIDs(results []sampler.Result) []int32 {
	ids := make([]int32, 0, len(results))
	for _, res := range results {
		ids = append(ids, res.Token.Int())
	}
	return ids
}

func TestAcceptMTPDraftsGreedyAcceptAll(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Target predicts 1->2->3->4 along the accepted chain; the draft proposed
		// exactly that, so every draft token is accepted and the bonus token is the
		// target's prediction after the last accepted token.
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}
		r := mtpTestRunner(t, predict, nil, sampler.Options{})

		caches, _ := newMTPTestCaches(1)
		candidates := scriptedCandidates(r, []int32{2, 3, 4})

		position := caches[0].Offset()

		spec := testSpeculationSession(r, caches)
		current := sampler.Result{Token: mlx.FromValues([]int32{1}, 1)}
		results, accepted, observed, err := spec.accept(&position, current, candidates, nil, 0)
		if err != nil {
			t.Fatalf("accept: %v", err)
		}
		if accepted != 3 || observed != 3 {
			t.Fatalf("accepted = %d, observed = %d, want 3 and 3", accepted, observed)
		}
		// The run is the accepted drafts followed by the bonus token (5).
		if got := resultIDs(results); !slices.Equal(got, []int32{2, 3, 4, 5}) {
			t.Fatalf("results = %v, want [2 3 4 5]", got)
		}
		if position != 4 {
			t.Fatalf("position = %d, want 4 (current + accepted)", position)
		}
		if got := caches[0].Offset(); got != 4 {
			t.Fatalf("cache offset = %d, want 4 (current + all drafts kept)", got)
		}
	})
}

func TestAcceptMTPDraftsGreedyMismatch(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Target predicts 1->2->9 but the draft proposed 2 then 7: the second draft
		// token mismatches, so only the first is accepted and the bonus is the
		// target's own prediction (3) at the rejection point.
		predict := map[int32]int32{1: 2, 2: 3, 7: 0}
		r := mtpTestRunner(t, predict, nil, sampler.Options{})

		caches, _ := newMTPTestCaches(1)
		candidates := scriptedCandidates(r, []int32{2, 7})

		position := caches[0].Offset()

		spec := testSpeculationSession(r, caches)
		current := sampler.Result{Token: mlx.FromValues([]int32{1}, 1)}
		results, accepted, observed, err := spec.accept(&position, current, candidates, nil, 0)
		if err != nil {
			t.Fatalf("accept: %v", err)
		}
		if accepted != 1 || observed != 2 {
			t.Fatalf("accepted = %d, observed = %d, want 1 and 2 (a rejection judges the full round)", accepted, observed)
		}
		// The run is the one accepted draft (2) followed by the target's own
		// prediction at the rejection point (3).
		if got := resultIDs(results); !slices.Equal(got, []int32{2, 3}) {
			t.Fatalf("results = %v, want [2 3]", got)
		}
		if position != 2 {
			t.Fatalf("position = %d, want 2 (current + accepted)", position)
		}
		if got := caches[0].Offset(); got != 2 {
			t.Fatalf("cache offset = %d, want 2 (rolled back to accepted)", got)
		}
	})
}

func TestAcceptMTPDraftsGreedyEOS(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The second accepted draft token is EOS: it is recorded but stops
		// generation and no bonus token is produced. The EOS's own KV is rolled
		// back so the caches rest one token behind the recorded outputs.
		const eos int32 = 6
		predict := map[int32]int32{1: 2, 2: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})

		caches, _ := newMTPTestCaches(1)
		candidates := scriptedCandidates(r, []int32{2, eos})

		position := caches[0].Offset()

		spec := testSpeculationSession(r, caches)
		current := sampler.Result{Token: mlx.FromValues([]int32{1}, 1)}
		results, accepted, observed, err := spec.accept(&position, current, candidates, nil, 0)
		if err != nil {
			t.Fatalf("accept: %v", err)
		}
		if accepted != 2 || observed != 2 {
			t.Fatalf("accepted = %d, observed = %d, want 2 and 2 (token + EOS)", accepted, observed)
		}
		// The EOS ends generation, so the run is exactly the accepted tokens
		// with no bonus appended.
		if got := resultIDs(results); !slices.Equal(got, []int32{2, eos}) {
			t.Fatalf("results = %v, want [2 %d]", got, eos)
		}
		if len(results) != accepted {
			t.Fatalf("results has %d tokens, want exactly the %d accepted with no bonus after EOS", len(results), accepted)
		}
		if position != 2 {
			t.Fatalf("position = %d, want 2 (current + kept draft, EOS dropped)", position)
		}
		if got := caches[0].Offset(); got != 2 {
			t.Fatalf("cache offset = %d, want 2 (one behind the recorded outputs, EOS dropped)", got)
		}
	})
}

func TestRunMTPDecodeGreedy(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The seed token 1 is the last prefill token; its prediction (2) is the
		// first generated token. The decode then walks 2->3->4->EOS. The draft
		// proposes the correct chain so steps are accepted in a single forward.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		// The draft mirrors the target chain, so every drafted token is accepted.
		draft := &fakeMTPDraft{predict: predict}
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)
		position := 1 // one prefill token already processed

		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		d := testDecoder(t, r, req, caches, []int32{1}, position)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "234" {
			t.Fatalf("content = %q, want %q", content, "234")
		}
		if !final.Done {
			t.Fatalf("final response not marked Done")
		}
		if final.DoneReason != 0 {
			t.Fatalf("DoneReason = %d, want 0 (EOS)", final.DoneReason)
		}
		if got := []int32{2, 3, 4, eos}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}

		// The unprimed drafter parks the first call, so the seed token and the
		// stretch's in-flight successor decode as pipelined plain forwards; the
		// resumed round then validates the current token and the 4 drafts in one
		// fused forward at offset 3.
		wantForwards := []forwardCall{{offset: 1, n: 1}, {offset: 2, n: 1}, {offset: 3, n: 5}}
		model := r.Model.(*fakeMTPModel)
		if !slices.Equal(model.forwards, wantForwards) {
			t.Fatalf("target forwards = %v, want %v", model.forwards, wantForwards)
		}

		// Single-position drafting anchors every Draft call in a round at the
		// last committed position (offset 2 — the current token at offset 3 is
		// not yet validated), while the input token advances along the proposed
		// chain.
		wantDraft := []draftCall{{2, 3}, {2, 4}, {2, eos}, {2, 0}}
		if !slices.Equal(draft.calls, wantDraft) {
			t.Fatalf("draft calls = %v, want %v", draft.calls, wantDraft)
		}
	})
}

func TestRunMTPDecodeSampled(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The same chain at temperature 1: because oneHotLogits uses a large gap,
		// the proposal and target distributions are effectively point masses, so the
		// rejection-sampling accept path that the sampled and greedy paths now share
		// accepts the mirrored draft chain deterministically.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{Temperature: 1, Seed: 42, UseSeed: true})
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{predict: predict}, caches, nil)
		session, ch := newMTPTestSession(caches)
		position := 1

		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{Temperature: 1, Seed: 42, UseSeed: true},
		}
		spec := r.spec.open(req, nil)
		if spec == nil || !spec.enabled {
			t.Fatalf("open rejected a sampled request")
		}
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), position, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "234" {
			t.Fatalf("content = %q, want %q", content, "234")
		}
		if final.DoneReason != 0 {
			t.Fatalf("DoneReason = %d, want 0 (EOS)", final.DoneReason)
		}
		if got := []int32{2, 3, 4, eos}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}
	})
}

func TestRunMTPDecodeWarmDrafter(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// A drafter warmed by a prefill report proposes in the very first round:
		// the last prompt token seeds the decode loop and is forwarded fused
		// with the drafts, so generation runs no plain forward at all.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		draft := &fakeMTPDraft{predict: predict}
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)
		position := 1 // one prefill token already processed

		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		pinDraftLimit(spec, 4)
		// The prefill chunk's committed report: token 0 at slot 0 with its
		// hidden row, leaving the drafter ready to propose from slot 1.
		spec.committed(mlx.FromValues([]int32{0}, 1, 1), oneHotLogits([]int32{1}), 0, nil)

		d := spec.decoder(mlx.FromValues([]int32{1}, 1), position, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "234" {
			t.Fatalf("content = %q, want %q", content, "234")
		}
		if final.DoneReason != 0 {
			t.Fatalf("DoneReason = %d, want 0 (EOS)", final.DoneReason)
		}
		if got := []int32{2, 3, 4, eos}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}

		// One fused forward validates the seed token and all 4 proposals
		// together at the seed token's slot.
		wantForwards := []forwardCall{{offset: 1, n: 5}}
		model := r.Model.(*fakeMTPModel)
		if !slices.Equal(model.forwards, wantForwards) {
			t.Fatalf("target forwards = %v, want %v", model.forwards, wantForwards)
		}

		// Warm drafting anchors at the last reported slot (0) and extends the
		// seed token through the proposal chain.
		wantDraft := []draftCall{{0, 1}, {0, 2}, {0, 3}, {0, 4}}
		if !slices.Equal(draft.calls, wantDraft) {
			t.Fatalf("draft calls = %v, want %v", draft.calls, wantDraft)
		}
	})
}

func TestRunMTPDecodeEOSCutLeavesPositionsUnjudged(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// An accepted EOS inside the draft ends the round at a terminator, not a
		// target rejection. The persisted acceptance model records outcomes only
		// up to the EOS: the positions past it lie beyond where the round stopped,
		// and folding them in as rejections would bias the depth controller
		// shallow.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{predict: predict}, caches, nil)
		session, ch := newMTPTestSession(caches)
		position := 1

		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		if spec == nil || !spec.enabled {
			t.Fatalf("want an enabled speculationSession with a depth controller, got %+v", spec)
		}
		// Force a four-token first round so the EOS (third draft) is interior;
		// the controller still records the round's outcomes.
		spec.limit = 4
		spec.committed(mlx.FromValues([]int32{0}, 1, 1), oneHotLogits([]int32{1}), 0, nil)

		d := spec.decoder(mlx.FromValues([]int32{1}, 1), position, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, _ := collectResponses(ch)
		if content != "23" {
			t.Fatalf("content = %q, want %q", content, "23")
		}
		if got := []int32{2, 3, eos}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}

		// The round drafted {2, 3, eos, 0} and the target accepted through the
		// EOS at position 3; the fourth draft was cut, not judged. Positions
		// 1..3 record accepts and position 4 is never grown.
		acc := r.spec.depth.acc
		if len(acc.seen) != 4 {
			t.Fatalf("acceptance model grew to %d positions, want 4 (the cut position stays unjudged)", len(acc.seen))
		}
		for i := 1; i <= 3; i++ {
			if acc.seen[i] != 1 || acc.rate[i] != 1 {
				t.Fatalf("position %d: seen = %d, rate = %v, want 1 and 1", i, acc.seen[i], acc.rate[i])
			}
		}
	})
}

func TestDecodePlain(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The same chain with no speculationSession: decode's pipelined loop runs,
		// dispatching the forward that produces the next token before the
		// current one is emitted.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})

		caches, _ := newMTPTestCaches(1)
		session, ch := newMTPTestSession(caches)
		position := 1

		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		d := testDecoder(t, r, req, caches, []int32{1}, position)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "234" {
			t.Fatalf("content = %q, want %q", content, "234")
		}
		if final.DoneReason != 0 || final.EvalCount != 3 {
			t.Fatalf("final DoneReason = %d, EvalCount = %d, want 0 (EOS) and 3", final.DoneReason, final.EvalCount)
		}
		if got := []int32{2, 3, 4, eos, 0}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}

		// One forward per token: the seed at offset 1, then each sampled token
		// in turn — including the ending EOS, whose forward is already in
		// flight when the token is checked. Every forwarded token is recorded,
		// and the EOS's sampled successor is recorded without being forwarded.
		wantForwards := []forwardCall{{1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}}
		model := r.Model.(*fakeMTPModel)
		if !slices.Equal(model.forwards, wantForwards) {
			t.Fatalf("target forwards = %v, want %v", model.forwards, wantForwards)
		}
	})
}

func TestDecodeCancelledMidStream(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Cancelling while accepted drafts stream must leave the session
		// consistent: every token committed to the caches is recorded in
		// session.outputs, no speculation snapshot schedule is left pending on
		// the shared caches, and every captured snapshot is closed.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: eos}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		caches, tr := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{predict: predict}, caches, nil)
		session := &cacheSession{caches: caches}
		ch := make(chan CompletionResponse) // unbuffered: every send must rendezvous

		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			<-ch // the first streamed token
			cancel()
			// Stop reading: the next send blocks until the emit select sees
			// the cancelled context.
		}()

		position := 0
		req := request{
			Responses:         ch,
			Tokens:            []int32{1},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		d := testDecoder(t, r, req, caches, []int32{1}, position)
		err := driveTestDecoder(ctx, r, req, session, d, 0)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("decode error = %v, want context.Canceled", err)
		}

		// Every committed token is recorded, and the caches never run ahead of
		// the record: the final recorded output is the round's next token,
		// emitted before it is ever forwarded, so the caches rest one short.
		rc := caches[0].(*fakeRewindableCache)
		if want := 1 + len(session.outputs) - 1; rc.Offset() != want {
			t.Fatalf("cache offset = %d, want %d (seed + recorded outputs %v minus the unforwarded final)", rc.Offset(), want, session.outputs)
		}
		if rc.pending.offsets != nil {
			t.Fatalf("speculation snapshot schedule left pending: %v", rc.pending.offsets)
		}
		for i, s := range tr.all {
			if s.closeCount == 0 {
				t.Fatalf("snapshot #%d [%d,%d) leaked: never closed", i, s.from, s.to)
			}
		}
	})
}

func TestLayoutRidesEveryForward(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The request's opaque layout state must reach every forward: parked
		// pipelined dispatches, the fused verification forward, and the draft
		// model's own forwards alike.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{predict: predict}, caches, nil)
		session, ch := newMTPTestSession(caches)

		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, []any{"layout"})
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), 1, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		model := r.Model.(*fakeMTPModel)
		if len(model.layouts) < 3 {
			t.Fatalf("forwards recorded = %d, want parked dispatches and a fused round", len(model.layouts))
		}
		for i, l := range model.layouts {
			if len(l) != 1 || l[0] != "layout" {
				t.Fatalf("forward %d layout = %v", i, l)
			}
		}

		draft := r.spec.draft.(*fakeMTPDraft)
		if len(draft.layouts) == 0 {
			t.Fatal("no draft forwards recorded")
		}
		for i, l := range draft.layouts {
			if len(l) != 1 || l[0] != "layout" {
				t.Fatalf("draft forward %d layout = %v", i, l)
			}
		}
	})
}

// pinDraftLimit fixes an engine's draft length for the whole run: decode
// tests assert engine mechanics at known widths, so they disable adaptive
// depth rather than steer what it learns.
func pinDraftLimit(spec *speculationSession, limit int) {
	spec.enabled = false
	spec.limit = limit
}

// testDecoder builds the decoder the scheduler constructs for
// this request, with the draft length pinned to a fixed width.
func testDecoder(t *mlxtest.T, r *Runner, req request, caches []cache.Cache, seed []int32, position int) decoder {
	if spec := r.spec.open(req, nil); spec != nil {
		if spec.enabled {
			pinDraftLimit(spec, 4)
		}
		return spec.decoder(mlx.FromValues(seed, len(seed)), position, nil)
	}
	return r.pipelinedDecoder(pipelineSlot, nil, caches, mlx.FromValues(seed, 1, len(seed)), position, nil, nil)
}

func TestDecodeKVDraft(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// A draft with its own KV cache mirroring the target chain
		// 1->2->3->4->5->6->EOS.
		// The unprimed drafter parks the first call, whose pipelined tokens pair
		// the prompt token and the first generated token; the first proposal
		// comes from the catch-up's held logits (no draft call), speculative
		// entries are written at advancing slots, and the post-accept rebuild
		// rewrites the committed range from target hiddens.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict, draftCaches: nil}
		caches, _ := newMTPTestCaches(2) // caches[0] target, caches[1] draft KV
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)
		position := 0

		req := request{
			Responses:         ch,
			Tokens:            []int32{1},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		if spec == nil || !spec.enabled || len(spec.spec.targets) != 1 {
			t.Fatalf("speculation engine not built around the draft caches")
		}
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), position, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "23456" {
			t.Fatalf("content = %q, want %q", content, "23456")
		}
		if final.EvalCount != 5 || final.DoneReason != 0 {
			t.Fatalf("EvalCount = %d, DoneReason = %d, want 5 and 0", final.EvalCount, final.DoneReason)
		}
		if got := []int32{2, 3, 4, 5, 6, eos}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}

		// All caches rest together at the trie frontier: the prompt token plus
		// five generated tokens; the EOS's KV is never committed.
		if got := caches[0].Offset(); got != 6 {
			t.Fatalf("target offset = %d, want 6", got)
		}
		if got := caches[1].Offset(); got != 6 {
			t.Fatalf("draft cache offset = %d, want 6 (lockstep with target)", got)
		}

		// Every committed draft slot S fuses look-ahead token x_{S+1} with the
		// target hidden at S (whose hot index equals the look-ahead id on this
		// mirrored chain); speculative steps fuse the head's own projections
		// (-1), seeded by the catch-up flush's held projection. The unprimed
		// drafter parks the first call, so two pipelined tokens precede the
		// round and their pairs flush together at the first proposal, which
		// consumes the catch-up's held logits — the four-token draft makes only
		// three head calls before the rebuild.
		wantExtends := []extendCall{
			{offset: 0, ids: []int32{2, 3}, hiddens: []int32{2, 3}},                 // parked pairs flushed at the first proposal
			{offset: 2, ids: []int32{4}, hiddens: []int32{-1}},                      // speculative step 2 (held projection)
			{offset: 3, ids: []int32{5}, hiddens: []int32{-1}},                      // speculative step 3 (projection)
			{offset: 4, ids: []int32{6}, hiddens: []int32{-1}},                      // speculative step 4 (projection)
			{offset: 2, ids: []int32{4, 5, 6, eos}, hiddens: []int32{4, 5, 6, eos}}, // committed pairs from the validated run + finish
		}
		if !reflect.DeepEqual(draft.extends, wantExtends) {
			t.Fatalf("draft extends = %+v, want %+v", draft.extends, wantExtends)
		}

		// The committed draft KV holds the look-ahead tokens, one per slot.
		if got, want := caches[1].(*fakeRewindableCache).tokens, []int32{2, 3, 4, 5, 6, eos}; !slices.Equal(got, want) {
			t.Fatalf("draft cache = %v, want %v", got, want)
		}
	})
}

func TestDecodeKVDraftFailedRound(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
		r := mtpTestRunner(t, predict, []int32{7}, sampler.Options{})
		target := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: r.Tokenizer, predict: predict}}
		draft := &schedulingDraft{fakeMTPDraft: fakeMTPDraft{predict: predict}}
		targetKV, draftKV := target.NewCaches(), draft.NewCaches()
		r.Model, r.cache = target, newPrefixCache(append(targetKV, draftKV...))
		defer r.cache.close()
		r.spec = newSpeculation(r, pipelineSlot, draft, targetKV, draftKV)

		req := request{
			Tokens:            []int32{1, 2, 3, 4},
			Responses:         make(chan CompletionResponse, 1),
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 8}},
		}
		session := r.cache.begin(req.Tokens, nil)
		spec := r.spec.open(req, nil)
		pinDraftLimit(spec, 3)
		p := r.newPrefill(session, spec, r.openMedia(req))
		if ready, err := p.step(context.Background()); err != nil || !ready {
			t.Fatalf("prefill: ready %t, err %v", ready, err)
		}
		engine, grammar := testDigitGrammar(t, `{"type":"string"}`)
		r.grammarEngine = engine
		d := spec.decoder(p.seed(), p.position, grammar)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err == nil || !strings.Contains(err.Error(), "token mask rejects every vocabulary token") {
			t.Fatalf("expected the digit-only tokenizer to reject the string grammar, got %v", err)
		}
		if !spec.failedVerification || r.cache.root == nil || targetKV[0].Offset() != 0 || draftKV[0].Offset() != 0 {
			t.Fatalf("failed speculation remained available for reuse")
		}
		session = r.cache.begin(req.Tokens, nil)
		if !slices.Equal(session.remaining, req.Tokens) {
			t.Fatal("retry used failed state")
		}
		spec = r.spec.open(req, nil)
		pinDraftLimit(spec, 3)
		p = r.newPrefill(session, spec, r.openMedia(req))
		if ready, err := p.step(context.Background()); err != nil || !ready {
			t.Fatalf("retry prefill %t %v", ready, err)
		}
		r.Sampler.Add(pipelineSlot, sampler.Options{}, nil)
		d = spec.decoder(p.seed(), p.position, nil)
		req.Responses = make(chan CompletionResponse, 20)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("retry: %v", err)
		}
		if len(session.outputs) < 2 || !slices.Equal(session.outputs[:2], []int32{5, 6}) {
			t.Fatalf("retry produced %v", session.outputs)
		}
	})
}

func TestDecodeKVDraftRejectionRebuildsFromTarget(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The draft mispredicts mid-chain: it proposes 6 where the target's own
		// next token is 4, so the round is accepted only up to the rejection and the
		// loop re-proposes from the target's correction. The speculative draft KV
		// written for the rejected proposals is rolled back and rewritten from the
		// validated run's target hiddens, so the committed draft cache holds the
		// target chain with no trace of the rejected tokens.
		const eos int32 = 7
		target := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: eos, eos: 0}
		r := mtpTestRunner(t, target, []int32{eos}, sampler.Options{})
		// The draft mirrors the target except at 3, where it proposes 6 (absent from
		// the target chain); once the target corrects 3->4 the next proposal
		// re-aligns on the shared chain.
		draft := &fakeKVDraft{predict: map[int32]int32{1: 2, 2: 3, 3: 6, 6: 0, 4: 5, 5: eos, eos: 0}, draftCaches: nil}
		caches, _ := newMTPTestCaches(2) // caches[0] target, caches[1] draft KV
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)
		position := 0

		req := request{
			Responses:         ch,
			Tokens:            []int32{1},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), position, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, final := collectResponses(ch)
		if content != "2345" {
			t.Fatalf("content = %q, want %q", content, "2345")
		}
		if final.DoneReason != 0 {
			t.Fatalf("DoneReason = %d, want 0 (EOS)", final.DoneReason)
		}
		if got := []int32{2, 3, 4, 5, eos}; !slices.Equal(session.outputs, got) {
			t.Fatalf("session outputs = %v, want %v", session.outputs, got)
		}

		// The divergent token was drafted into the speculative KV...
		drafted := false
		for _, e := range draft.extends {
			if slices.Contains(e.ids, 6) {
				drafted = true
			}
		}
		if !drafted {
			t.Fatalf("draft never proposed the divergent token 6; extends = %+v", draft.extends)
		}
		// ...but the rejection rolled it back: both caches rest in lockstep at the
		// target chain, and the committed draft KV holds only the validated
		// look-ahead tokens.
		if got := caches[0].Offset(); got != 5 {
			t.Fatalf("target offset = %d, want 5", got)
		}
		if got := caches[1].Offset(); got != 5 {
			t.Fatalf("draft cache offset = %d, want 5 (lockstep with target)", got)
		}
		if got, want := caches[1].(*fakeRewindableCache).tokens, []int32{2, 3, 4, 5, eos}; !slices.Equal(got, want) {
			t.Fatalf("draft cache = %v, want %v (rejected proposals rolled back)", got, want)
		}
	})
}

func TestDecodeMaintainsDraftCacheWithoutDrafting(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// A request that cannot speculate (logprobs) on a model whose draft has
		// its own KV cache still maintains it: the speculationSession permanently parks,
		// so the inner pipelined decoder reports each forwarded token, the pairs
		// wait in the pending list, and one batched extend at close — its final
		// pair completed by the decoder's discarded in-flight sample — leaves the
		// draft level with the target.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: eos, eos: 0}
		opts := sampler.Options{Logprobs: true}
		r := mtpTestRunner(t, predict, []int32{eos}, opts)
		draft := &fakeKVDraft{predict: predict, draftCaches: nil}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)
		position := 0

		req := request{
			Responses:         ch,
			Tokens:            []int32{1},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       opts,
		}
		spec := r.spec.open(req, nil)
		if spec == nil || spec.enabled {
			t.Fatalf("want a permanent-park speculationSession, got %+v", spec)
		}
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), position, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		content, _ := collectResponses(ch)
		if content != "23456" {
			t.Fatalf("content = %q, want %q", content, "23456")
		}

		// The pipelined decoder forwards every emitted token, including the
		// ending EOS, so both caches rest at the full recorded path.
		if got := caches[0].Offset(); got != 7 {
			t.Fatalf("target offset = %d, want 7", got)
		}
		if got := caches[1].Offset(); got != 7 {
			t.Fatalf("draft cache offset = %d, want 7 (lockstep with target)", got)
		}

		// A session that never drafts defers every committed pair: the whole
		// generation arrives in one batched flush at finish, with the EOS slot's
		// pair completed by the in-flight sample (predict[eos] = 0) that decoding
		// discarded.
		wantExtends := []extendCall{
			{offset: 0, ids: []int32{2, 3, 4, 5, 6, eos, 0}, hiddens: []int32{2, 3, 4, 5, 6, eos, 0}},
		}
		if !reflect.DeepEqual(draft.extends, wantExtends) {
			t.Fatalf("draft extends = %+v, want %+v", draft.extends, wantExtends)
		}
		if got, want := caches[1].(*fakeRewindableCache).tokens, []int32{2, 3, 4, 5, 6, eos, 0}; !slices.Equal(got, want) {
			t.Fatalf("draft cache = %v, want %v", got, want)
		}
	})
}

func TestSettleLevelsDraftCacheWithPrefill(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Prefill attaches its scheduled snapshots only at offsets every cache
		// has crossed, so the pipeline settles the drafter with the seed first:
		// the completed frontier pair brings the draft cache level with the
		// target, in one batched extend with the buffered pairs.
		const eos int32 = 7
		predict := map[int32]int32{2: 3, 3: 4, 4: 5}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict, draftCaches: nil}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		req := request{
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		defer spec.close()

		// The prompt's only chunk: tokens 1..4 at slots 0..3 with their hiddens;
		// token 5 is the seed.
		spec.committed(mlx.FromValues([]int32{1, 2, 3, 4}, 1, 4), oneHotLogits([]int32{1, 2, 3, 4}), 0, nil)
		spec.settle(mlx.FromValues([]int32{5}, 1))

		if got := caches[1].Offset(); got != 4 {
			t.Fatalf("draft cache offset after settle = %d, want 4 (level with target)", got)
		}
		wantExtends := []extendCall{
			{offset: 0, ids: []int32{2, 3, 4, 5}, hiddens: []int32{1, 2, 3, 4}},
		}
		if !reflect.DeepEqual(draft.extends, wantExtends) {
			t.Fatalf("draft extends = %+v, want %+v", draft.extends, wantExtends)
		}
	})
}

func TestMTPDiscardSkipsFlush(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{}
		r := mtpTestRunner(t, predict, []int32{7}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])

		d := r.spec.drafter.open(nil).(*mtpDraftSession)
		d.committed(mlx.FromValues([]int32{1, 2, 3, 4}, 1, 4), oneHotLogits([]int32{1, 2, 3, 4}), 0, nil)
		d.discard()

		if len(draft.extends) != 0 || d.pendingCount != 0 {
			t.Fatalf("discard ran the draft model: extends %+v, pending %d", draft.extends, d.pendingCount)
		}
	})
}

func TestFlushMediaHeldUntilEmbedded(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The deferred flush embeds prompt tokens after prefill has released the
		// media features, so the session holds delivered feature rows itself:
		// each flush carries the held rows, a row is dropped once the flush's
		// embed frontier passes its delivered end, and a row a later chunk
		// redelivers is held again.
		predict := map[int32]int32{}
		r := mtpTestRunner(t, predict, []int32{7}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])

		d := r.spec.drafter.open(nil).(*mtpDraftSession)
		item := batch.MediaItem{Pos: 1, Features: mlx.Zeros(mlx.DTypeFloat32, 4, 4)}

		// Chunk [0, 4) delivers the item; the flush embeds through the delivered
		// end, so the row rides that flush and is dropped.
		d.committed(mlx.FromValues([]int32{1, 2, 3, 4}, 1, 4), oneHotLogits([]int32{1, 2, 3, 4}), 0, []batch.MediaItem{item})
		d.flush()
		// A chunk with no delivery flushes without media.
		d.committed(mlx.FromValues([]int32{5, 6}, 1, 2), oneHotLogits([]int32{5, 6}), 4, nil)
		d.flush()
		// A redelivered row (one arrives per chunk it spans) is held and
		// flushed again.
		d.committed(mlx.FromValues([]int32{2, 3}, 1, 2), oneHotLogits([]int32{2, 3}), 6, []batch.MediaItem{item})
		d.flush()
		d.close()

		got := make([][]int, len(draft.extends))
		for i, e := range draft.extends {
			got[i] = e.media
		}
		if want := [][]int{{1}, nil, {1}}; !reflect.DeepEqual(got, want) {
			t.Fatalf("flush media = %v, want %v", got, want)
		}
	})
}

func TestCommittedRunBatchesPastFlushCap(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// A committed run longer than the pending-flush cap still writes the draft
		// caches in a single head forward: the run's completed pairs coalesce into
		// one batched extend at the run's start, rather than splitting at the cap.
		const n = mtpPendingFlushTokens + 8
		predict := map[int32]int32{}
		tokens := make([]int32, n)
		for i := range tokens {
			tokens[i] = int32(i%7 + 1)
			predict[tokens[i]] = int32((i+1)%7 + 1)
		}

		r := mtpTestRunner(t, predict, []int32{0}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict, draftCaches: nil}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		req := request{
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		defer spec.close()

		// One prefill-sized chunk: n tokens at slots 0..n-1 with their hiddens.
		// The run crosses the flush cap, so the write happens inside committed.
		spec.committed(mlx.FromValues(tokens, 1, n), oneHotLogits(tokens), 0, nil)

		if got := len(draft.extends); got != 1 {
			t.Fatalf("draft extends = %d calls, want 1 batched extend", got)
		}
		if got, want := len(draft.extends[0].ids), n-1; got != want {
			t.Fatalf("batched extend ids = %d, want %d (every completed pair)", got, want)
		}
		if got := draft.extends[0].offset; got != 0 {
			t.Fatalf("batched extend offset = %d, want 0", got)
		}
		if got := caches[1].Offset(); got != n-1 {
			t.Fatalf("draft cache offset = %d, want %d (all completed pairs)", got, n-1)
		}
	})
}

func TestRestoredPrefixRewritesBoundaryPair(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// A finished generation levels the draft with the target, its boundary
		// pair naming the never-committed EOS. The next request restores one
		// token below the match (the draft look-ahead), so the re-evaluated
		// boundary token's report rewrites that pair with the token that follows.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict, draftCaches: nil}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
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
		pinDraftLimit(spec, 4)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), 0, nil)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}

		// The leveled rest: the draft's last pair names the EOS.
		if got, want := caches[1].(*fakeRewindableCache).tokens, []int32{2, 3, 4, 5, 6, eos}; !slices.Equal(got, want) {
			t.Fatalf("draft cache = %v, want %v", got, want)
		}

		// The next request matches the six stored tokens and restores at 5, as
		// begin does for the draft look-ahead; its prefill re-evaluates token 6,
		// and the token that follows is 1, not the EOS.
		for _, c := range caches {
			if !c.Restore(nil, 5) {
				t.Fatal("restore to 5 failed")
			}
		}
		spec = r.spec.open(req, nil)
		spec.committed(mlx.FromValues([]int32{6, 1}, 1, 2), oneHotLogits([]int32{eos, 2}), 5, nil)
		spec.close()

		last := draft.extends[len(draft.extends)-1]
		if want := (extendCall{offset: 5, ids: []int32{1}, hiddens: []int32{eos}}); !reflect.DeepEqual(last, want) {
			t.Fatalf("boundary rewrite = %+v, want %+v", last, want)
		}
		if got, want := caches[1].(*fakeRewindableCache).tokens, []int32{2, 3, 4, 5, 6, 1}; !slices.Equal(got, want) {
			t.Fatalf("draft cache = %v, want %v (stale EOS pair rewritten)", got, want)
		}
	})
}

func TestDecodeParkedDraftResume(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Leaving a parked stretch: the inner decoder's in-flight sample is
		// emitted without any new forward, becomes the round's current, and the
		// next call drafts from it — with the draft pairs contiguous across the
		// boundary.
		const eos int32 = 7
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: eos, eos: 0}
		r := mtpTestRunner(t, predict, []int32{eos}, sampler.Options{})
		draft := &fakeKVDraft{predict: predict, draftCaches: nil}
		caches, _ := newMTPTestCaches(2)
		draft.draftCaches = caches[1:]
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		req := request{
			Tokens:            []int32{1},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20}},
			SamplerOpts:       sampler.Options{},
		}
		spec := r.spec.open(req, nil)
		if spec == nil || !spec.enabled {
			t.Fatalf("want a drafting speculationSession, got %+v", spec)
		}
		pinDraftLimit(spec, 0)
		d := spec.decoder(mlx.FromValues([]int32{1}, 1), 0, nil)

		// Two parked calls arrive pipelined, one token each.
		for _, want := range []int32{2, 3} {
			results, err := d.next(20)
			if err != nil {
				t.Fatalf("parked next: %v", err)
			}
			if got := resultIDs(results); !slices.Equal(got, []int32{want}) {
				t.Fatalf("parked results = %v, want [%d]", got, want)
			}
		}

		// The controller picks a positive depth: the next call hands back the
		// in-flight sample without dispatching another forward.
		model := r.Model.(*fakeMTPModel)
		forwards := len(model.forwards)
		spec.limit = 2
		results, err := d.next(20)
		if err != nil {
			t.Fatalf("resume next: %v", err)
		}
		if got := resultIDs(results); !slices.Equal(got, []int32{4}) {
			t.Fatalf("resume results = %v, want [4]", got)
		}
		if len(model.forwards) != forwards {
			t.Fatalf("resume dispatched a forward: %v", model.forwards[forwards:])
		}

		// The following call runs a fused round drafting from the resumed
		// current token.
		results, err = d.next(20)
		if err != nil {
			t.Fatalf("round next: %v", err)
		}
		if got := resultIDs(results); !slices.Equal(got, []int32{5, 6, eos}) {
			t.Fatalf("round results = %v, want [5 6 %d]", got, eos)
		}
		wantForwards := []forwardCall{{0, 1}, {1, 1}, {2, 1}, {3, 3}}
		if !slices.Equal(model.forwards, wantForwards) {
			t.Fatalf("target forwards = %v, want %v", model.forwards, wantForwards)
		}

		// The stretch's reports, the resume pair, and the round's validated run
		// extend the draft cache contiguously: the catch-up flush at the round's
		// propose, its speculative entry, and the rebuild from target hiddens at
		// close.
		d.close()
		spec.close()
		wantExtends := []extendCall{
			{offset: 0, ids: []int32{2, 3, 4}, hiddens: []int32{2, 3, 4}},
			{offset: 3, ids: []int32{5}, hiddens: []int32{-1}},
			{offset: 3, ids: []int32{5, 6, eos}, hiddens: []int32{5, 6, eos}},
		}
		if !reflect.DeepEqual(draft.extends, wantExtends) {
			t.Fatalf("draft extends = %+v, want %+v", draft.extends, wantExtends)
		}
		if got, want := caches[0].Offset(), 6; got != want {
			t.Fatalf("target offset = %d, want %d (EOS never forwarded)", got, want)
		}
		if got, want := caches[1].Offset(), 6; got != want {
			t.Fatalf("draft cache offset = %d, want %d (lockstep with target)", got, want)
		}
	})
}

// newMTPTestCaches returns n rewindable fake caches sharing one snapshot
// tracker, matching the cache.Cache the speculation helpers drive.
func newMTPTestCaches(n int) ([]cache.Cache, *snapshotTracker) {
	tr := &snapshotTracker{}
	caches := make([]cache.Cache, n)
	for i := range caches {
		caches[i] = &fakeRewindableCache{tracker: tr}
	}
	return caches, tr
}

// newMTPTestSession wraps caches in a cacheSession with a buffered response
// channel large enough to hold a short decode run without a reader.
func newMTPTestSession(caches []cache.Cache) (*cacheSession, chan CompletionResponse) {
	ch := make(chan CompletionResponse, 256)
	return &cacheSession{caches: caches}, ch
}

// testSpeculationSession wires a speculation engine around a drafter and caches for
// tests that drive accept directly. A runner without a draft model gets a
// no-op drafter, since the engine requires one.
func testSpeculationSession(r *Runner, caches []cache.Cache) *speculationSession {
	if r.spec != nil {
		return &speculationSession{spec: r.spec, drafter: r.spec.drafter.open(nil)}
	}
	s := &speculation{r: r, targets: caches}
	return &speculationSession{spec: s, drafter: nopDrafter{}}
}

// nopDrafter satisfies draftSession for engine tests that supply candidates
// directly and never propose.
type nopDrafter struct{}

func (nopDrafter) propose(*mlx.Array, int) *draftCandidates              { return nil }
func (nopDrafter) committed(_, _ *mlx.Array, _ int, _ []batch.MediaItem) {}
func (nopDrafter) settle(*mlx.Array)                                     {}
func (nopDrafter) close()                                                {}
func (nopDrafter) discard()                                              {}

// scriptedCandidates builds draft candidates by running the real drafter
// against a fake whose prediction chain, starting from seed token 0, yields
// exactly the requested tokens. Using the real drafter means the proposal
// distributions match what the engine's acceptance expects.
func scriptedCandidates(r *Runner, tokens []int32) *draftCandidates {
	chain := map[int32]int32{}
	prev := int32(0)
	for _, tok := range tokens {
		chain[prev] = tok
		prev = tok
	}
	s := &speculation{r: r, draft: &fakeMTPDraft{predict: chain}}
	d := (&mtpDrafter{spec: s}).open(nil)
	d.committed(mlx.FromValues([]int32{0}, 1, 1), mlx.Zeros(mlx.DTypeFloat32, 1, 1, mtpTestVocab), 0, nil)
	return d.propose(mlx.FromValues([]int32{0}, 1), len(tokens))
}

func TestMTPBatchPreservesSamplingAndPendingWrites(t *testing.T) {
	for _, cached := range []bool{false, true} {
		for _, depth := range []int{1, 3} {
			mlxtest.RunSubtest(t, fmt.Sprintf("cached=%v/depth=%d", cached, depth), func(t *mlxtest.T) {
				var schedulers []*batchScheduler
				var heads []*fakeMTPDraft
				for range 2 {
					f := fakeMTPDraft{predict: map[int32]int32{0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}}
					var draft model.DraftModel = &f
					head := &f
					if cached {
						d := &schedulingDraft{fakeMTPDraft: f}
						draft, head = d, &d.fakeMTPDraft
					}
					r := &Runner{Sampler: sampler.New(4096), cache: &prefixCache{}}
					defer r.Sampler.Free()
					r.spec = newSpeculation(r, 0, draft, nil, nil)
					s := &batchScheduler{r: r}
					for i, count := range []int{4, 6, 9, 3} {
						opts := sampler.Options{Temperature: float32(i * 6), UseSeed: true, Seed: 42 + i, RepeatPenalty: 1.2, RepeatLastN: 8}
						r.Sampler.Add(i, opts, []int32{int32(i + 1)})
						cs := draft.NewCaches()
						for _, c := range cs {
							defer c.Free()
						}
						spec := newSpeculation(r, i, draft, nil, cs).open(request{SamplerOpts: opts}, nil)
						defer spec.close()
						d := spec.drafter.(*mtpDraftSession)
						ids := make([]int32, count)
						for j := range ids {
							ids[j] = int32(i + 1)
						}
						d.committed(mlx.FromValues(ids, 1, count), oneHotLogits(ids), 0, nil)
						current := mlx.FromValues([]int32{int32(i + 1)}, 1)
						d.settle(current)
						decoder := spec.decoder(current, count, nil)
						defer decoder.scope.Close()
						budget := 100
						if i == 3 {
							budget = depth
						}
						s.slots = append(s.slots, &batchSlot{id: i, request: &batchRequest{spec: spec, decoder: decoder, output: &generationOutput{limit: budget}}})
					}
					head.batches = nil
					schedulers, heads = append(schedulers, s), append(heads, head)
				}
				serial, shared := schedulers[0], schedulers[1]
				controller := newDepthController()
				controller.scheduled = depth
				for round := range 2 {
					for _, s := range schedulers {
						for i := range 3 {
							d := s.slots[i].request.spec.drafter.(*mtpDraftSession)
							ids := make([]int32, 1+i/2)
							for j := range ids {
								ids[j] = int32(i + 1)
							}
							d.committed(mlx.FromValues(ids, 1, len(ids)), oneHotLogits(ids), d.frontier, nil)
						}
					}
					beforeCalls := len(heads[1].batches)
					got := shared.proposeMTP(shared.slots, controller)
					if len(got) != 3 || got[shared.slots[3]] != nil {
						t.Fatalf("round%d candidate rows=%d", round, len(got))
					}
					for i := range 3 {
						d := serial.slots[i].request.decoder.(*speculativeDecoder)
						want := d.s.drafter.propose(d.current.Token, depth)
						g := got[shared.slots[i]]
						if !slices.Equal(g.tokens.Ints(), want.tokens.Ints()) {
							t.Fatalf("round%d row%d sampled tokens differ", round, i)
						}
						gp, wp := mlx.Contiguous(g.dist.Probs, false).Floats(), mlx.Contiguous(want.dist.Probs, false).Floats()
						if !slices.Equal(gp, wp) {
							t.Fatalf("round%d row%d probabilities differ", round, i)
						}
						if i == 1 && slices.Max(gp) >= .99 {
							t.Fatal("fixture did not exercise nontrivial sampling")
						}
						if cached {
							a := shared.slots[i].request.spec.drafter.(*mtpDraftSession)
							b := d.s.drafter.(*mtpDraftSession)
							if a.committedDraftOffset != b.committedDraftOffset || a.drafter.spec.draftKV[0].Offset() != b.drafter.spec.draftKV[0].Offset() || !slices.Equal(a.drafter.spec.draftKV[0].State()[0].Floats(), b.drafter.spec.draftKV[0].State()[0].Floats()) {
								t.Fatalf("round%d row%d cache differs", round, i)
							}
						}
					}
					wantCalls := depth
					if cached {
						wantCalls = depth + 1
					} // shared flush lengths1/1 and2, then depth-1 steps
					if len(heads[1].batches)-beforeCalls != wantCalls {
						t.Fatalf("head forwards %v, want%d", heads[1].batches[beforeCalls:], wantCalls)
					}
					if cached && !slices.Contains(heads[1].batches[beforeCalls:], 2) {
						t.Fatal("equal-length flushes not shared")
					}
				}
				// A row whose budget is spent to the draft, counting the results
				// a held round already consumed, stays on the ordinary path.
				shared.slots[1].request.output.limit = depth + 1
				shared.slots[1].request.output.generated = 1
				shared.slots[2].request.output.limit = depth
				before := len(heads[1].batches)
				if shared.proposeMTP(shared.slots, controller) != nil || len(heads[1].batches) != before {
					t.Fatal("a row within a draft of its budget joined a shared proposal")
				}
			})
		}
	}
}

type mtpFlushFeaturesDraft struct{}

func (mtpFlushFeaturesDraft) NewCaches() []cache.Cache                { return []cache.Cache{cache.NewKVCache()} }
func (mtpFlushFeaturesDraft) LoadWeights(map[string]*mlx.Array) error { return nil }
func (mtpFlushFeaturesDraft) Unembed(h *mlx.Array) *mlx.Array         { return h }
func (mtpFlushFeaturesDraft) Forward(b *batch.Batch, _, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	kv := b.InputIDs.AsType(mlx.DTypeFloat32).Reshape(b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
	cs[0].(cache.Attention).Update(b, kv, kv)
	return b.Hidden, b.Hidden
}

func TestMTPBatchFlushChecksBeforeMutating(t *testing.T) {
	for _, invalid := range []string{"target layers", "draft layers", "draft owner", "pending lengths"} {
		mlxtest.RunSubtest(t, invalid, func(t *mlxtest.T) {
			r := &Runner{cache: &prefixCache{}}
			var sessions []*mtpDraftSession
			var owners []*cache.KVCache
			for i := range 2 {
				target, draft := cache.NewKVCache(), cache.NewKVCache()
				value := float32(i + 1)
				kv := mlx.FromValues([]float32{value, value, value}, 1, 1, 3, 1)
				target.Update(nil, kv, kv)
				draft.Update(nil, kv, kv)
				targets, drafts := []cache.Cache{target}, []cache.Cache{draft}
				spec := &speculation{r: r, draft: mtpFlushFeaturesDraft{}, targets: targets, draftKV: drafts}
				d := newMTPDrafter(spec).open(nil).(*mtpDraftSession)
				defer func() {
					spec.targets, spec.draftKV = targets, drafts
					d.close()
					target.Free()
					draft.Free()
				}()
				d.queueCacheWrites(mlx.FromValues([]int32{4, 5}, 1, 2), oneHotLogits([]int32{4, 5}))
				d.captureMedia([]batch.MediaItem{{Pos: 4, Features: mlx.FromValues([]float32{10, 20}, 1, 2)}}, 5)
				// Leave a speculative suffix that a valid flush would rewind.
				suffix := kv.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 1), mlx.Slice())
				draft.Update(nil, suffix, suffix)
				sessions = append(sessions, d)
				owners = append(owners, draft)
			}
			switch invalid {
			case "target layers":
				sessions[1].drafter.spec.targets = nil
			case "draft layers":
				sessions[1].drafter.spec.draftKV = nil
			case "draft owner":
				sessions[1].drafter.spec.draftKV = sessions[0].drafter.spec.draftKV
			case "pending lengths":
				sessions[1].queueCacheWrites(mlx.FromValues([]int32{6}, 1, 1), oneHotLogits([]int32{6}))
			}
			before := make([]mtpDraftSession, len(sessions))
			media := make([]batch.MediaItem, len(sessions))
			for i, d := range sessions {
				before[i], media[i] = *d, d.pendingMedia[4]
			}
			var failure any
			func() {
				defer func() { failure = recover() }()
				flushMTPBatch(sessions)
			}()
			if failure == nil {
				t.Fatal("invalid batch did not fail")
			}
			wantFailure := "cache batch:"
			if invalid == "pending lengths" {
				wantFailure = "mtp: flush rows have different lengths"
			}
			if !strings.Contains(fmt.Sprint(failure), wantFailure) {
				t.Fatalf("unexpected failure: %v", failure)
			}
			for i, d := range sessions {
				if d.pending != before[i].pending || d.pendingCount != before[i].pendingCount ||
					!slices.Equal(d.pendingTokens, before[i].pendingTokens) || !slices.Equal(d.pendingHiddens, before[i].pendingHiddens) {
					t.Errorf("row %d consumed pending pairs", i)
				}
				if d.committedDraftOffset != before[i].committedDraftOffset {
					t.Errorf("row %d advanced committed offset", i)
				}
				if len(d.pendingMedia) != 1 || d.pendingMedia[4].Features != media[i].Features || d.lastDelivered[4] != 5 {
					t.Errorf("row %d consumed pending media", i)
				}
				if owners[i].Offset() != 4 {
					t.Errorf("row %d rewound owner to %d", i, owners[i].Offset())
				}
			}
		})
	}
}

func TestMTPBatchFlushOwnsHeldFeatures(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const rows, width, columns, survivor = 4, 32768, 4, 2
		sessions := make([]*mtpDraftSession, rows)
		mlx.DefaultStream().Synchronize()
		before := mlx.ActiveMemory()
		mlx.Scoped(func() {
			for i := range sessions {
				draft := mtpFlushFeaturesDraft{}
				r := &Runner{cache: &prefixCache{}}
				spec := &speculation{r: r, draft: draft, draftKV: draft.NewCaches()}
				d := newMTPDrafter(spec).open(nil).(*mtpDraftSession)
				sessions[i] = d
				t.Cleanup(d.close)
				t.Cleanup(spec.draftKV[0].Free)
				ids := mlx.Zeros(mlx.DTypeInt32, 1, columns)
				h := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, columns, width), float32(i+1))
				d.committed(ids, h, 0, nil)
				d.queueFrontier(mlx.FromValues([]int32{0}, 1))
			}
			flushMTPBatch(sessions)
		})
		for i, d := range sessions {
			if i != survivor {
				d.close()
				d.drafter.spec.draftKV[0].Free()
			}
		}
		mlx.DefaultStream().Synchronize()
		// Frontier may retain one input run; held hidden and aux each own one row.
		limit := (columns+2)*width*4 + 128*1024
		if held := mlx.ActiveMemory() - before; held > limit {
			t.Fatalf("one session retained%d bytes, allowance%d", held, limit)
		}
		for _, h := range []*mlx.Array{sessions[survivor].heldHidden, sessions[survivor].heldAuxHidden} {
			values := h.Floats()
			if len(values) != width {
				t.Fatalf("held values%d", len(values))
			}
			for _, v := range values {
				if v != survivor+1 {
					t.Fatalf("wrong surviving value%g", v)
				}
			}
		}
	})
}

func TestMTPBatchHeldStateAfterRestoreAndSettle(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := &Runner{Sampler: sampler.New(4096), cache: &prefixCache{}}
		defer r.Sampler.Free()
		draft := &schedulingDraft{fakeMTPDraft: fakeMTPDraft{predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}}}
		var sessions []*mtpDraftSession
		var current []*mlx.Array
		for i, offset := range []int{0, 5, 9} {
			cs := draft.NewCaches()
			for _, c := range cs {
				defer c.Free()
			}
			if offset > 0 {
				b := &batch.Batch{SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(offset)}}
				kv := mlx.Zeros(mlx.DTypeFloat32, 1, 1, offset, 1)
				cs[0].(cache.Attention).Update(b, kv, kv)
			}
			r.Sampler.Add(i, sampler.Options{}, nil)
			spec := newSpeculation(r, i, draft, nil, cs).open(request{}, nil)
			defer spec.close()
			d := spec.drafter.(*mtpDraftSession)
			// A restored prompt re-evaluates its boundary token. This leaves no
			// pending pairs until the following output token arrives.
			d.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), offset, nil)
			if d.pendingCount != 0 || d.heldHidden != nil {
				t.Fatal("fixture already has held output")
			}
			next := mlx.FromValues([]int32{2}, 1)
			if i == 1 {
				d.settle(next)
			}
			sessions = append(sessions, d)
			current = append(current, next)
		}
		for round := range 2 {
			got := proposeMTPBatch(sessions, current, 1)
			for i, d := range sessions {
				if d.heldHidden == nil || d.heldAuxHidden == nil || d.pendingCount != 0 || d.committedDraftOffset != d.frontier {
					t.Fatalf("round %d row %d has incomplete settled state", round, i)
				}
				if got[i] == nil || !slices.Equal(got[i].tokens.Ints(), []int32{3}) {
					t.Fatalf("round %d row %d proposals differ", round, i)
				}
			}
		}
	})
}

type mtpMediaRecord struct {
	seq, pos int
	opaque   any
	values   []float32
}

type mediaMTPDraft struct {
	schedulingDraft
	media   [][]mtpMediaRecord
	layouts [][]any
}

func (d *mediaMTPDraft) Forward(b *batch.Batch, target, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	d.layouts = append(d.layouts, slices.Clone(b.Layout))
	var records []mtpMediaRecord
	for _, item := range b.Media {
		records = append(records, mtpMediaRecord{item.Seq, item.Pos, item.Opaque, item.Features.Floats()})
	}
	d.media = append(d.media, records)
	return d.schedulingDraft.Forward(b, target, cs)
}

func TestMTPBatchFlushKeepsMediaAndLayoutsWithOwner(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		draft := &mediaMTPDraft{schedulingDraft: schedulingDraft{fakeMTPDraft: fakeMTPDraft{predict: map[int32]int32{1: 2, 2: 3, 3: 4}}}}
		r := &Runner{cache: &prefixCache{}}
		layouts := []any{"image-a", nil, "image-b"}
		var sessions []*mtpDraftSession
		for i, n := range []int{4, 6, 8} {
			cs := draft.NewCaches()
			for _, c := range cs {
				defer c.Free()
			}
			d := newMTPDrafter(newSpeculation(r, i, draft, nil, cs)).open([]any{layouts[i]}).(*mtpDraftSession)
			defer d.close()
			ids := make([]int32, n)
			for j := range ids {
				ids[j] = 1
			}
			d.committed(mlx.FromValues(ids, 1, n), oneHotLogits(ids), 0, nil)
			d.settle(mlx.FromValues([]int32{2}, 1))
			sessions = append(sessions, d)
		}
		draft.media = nil
		draft.layouts = nil
		for i, d := range sessions {
			mlx.Scoped(func() {
				var media []batch.MediaItem
				if layouts[i] != nil {
					media = []batch.MediaItem{{Pos: d.frontier + 1, Opaque: layouts[i], Features: mlx.FromValues([]float32{float32(i + 10), float32(i + 20)}, 1, 2)}}
				}
				d.committed(mlx.FromValues([]int32{2, 3}, 1, 2), oneHotLogits([]int32{2, 3}), d.frontier, media)
			})
		}
		flushMTPBatch([]*mtpDraftSession{sessions[2], sessions[0], sessions[1]})
		want := []mtpMediaRecord{{0, 9, "image-b", []float32{12, 22}}, {1, 5, "image-a", []float32{10, 20}}}
		if !reflect.DeepEqual(draft.media, [][]mtpMediaRecord{want}) || !reflect.DeepEqual(draft.layouts, [][]any{{"image-b", "image-a", nil}}) {
			t.Fatalf("remapped metadata: media=%+v layouts=%v", draft.media, draft.layouts)
		}
		for _, d := range sessions {
			if len(d.pendingMedia) != 0 {
				t.Fatal("completed media remained pending")
			}
			d.committed(mlx.FromValues([]int32{3}, 1, 1), oneHotLogits([]int32{3}), d.frontier, nil)
		}
		flushMTPBatch(sessions)
		if len(draft.media) != 2 || len(draft.media[1]) != 0 || !reflect.DeepEqual(draft.layouts[1], layouts) {
			t.Fatalf("subsequent flush retained wrong metadata: media=%+v layouts=%v", draft.media, draft.layouts)
		}
	})
}
