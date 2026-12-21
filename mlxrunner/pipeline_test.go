package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// textOnlyModel satisfies model.Model but not model.MediaModel.
type textOnlyModel struct{}

func (textOnlyModel) LoadWeights(map[string]*mlx.Array) error { return nil }
func (textOnlyModel) NewCaches() []cache.Cache                { return nil }
func (textOnlyModel) Forward(*batch.Batch, []cache.Layer) (*mlx.Array, *mlx.Array) {
	return nil, nil
}
func (textOnlyModel) Unembed(x *mlx.Array) *mlx.Array { return x }
func (textOnlyModel) Tokenizer() *tokenizer.Tokenizer { return nil }
func (textOnlyModel) MaxContextLength() int           { return 0 }

type guardedTextOnlyModel struct{ textOnlyModel }

func (guardedTextOnlyModel) ValidatePromptToken(token int32) error {
	if token == 1 {
		return fmt.Errorf("unsupported prompt token")
	}
	return nil
}

func TestPrepareRejectsUnsupportedPromptToken(t *testing.T) {
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	r := &Runner{Model: guardedTextOnlyModel{}, Tokenizer: tok, contextLength: 4096}
	req := &request{CompletionRequest: CompletionRequest{Prompt: "b"}}
	if err := r.Prepare(req); err == nil || !strings.Contains(err.Error(), "unsupported prompt token") {
		t.Fatalf("Prepare error = %v, want unsupported prompt token", err)
	}
}

func TestPrepareRejectsMediaWithoutSupport(t *testing.T) {
	r := &Runner{Model: textOnlyModel{}}
	req := &request{
		CompletionRequest: CompletionRequest{
			Prompt: "[img-0] what is this?",
			Media:  []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte{1}}},
		},
	}

	err := r.Prepare(req)
	if err == nil {
		t.Fatal("expected error for media on a text-only model")
	}
	if !strings.Contains(err.Error(), "does not support image input") {
		t.Fatalf("unexpected error: %v", err)
	}
}

// stubMediaModel expands every media segment to the same placeholder
// tokens. Expansion token values are deliberately outside the test
// tokenizer's vocabulary: they are spliced, never encoded.
type stubMediaModel struct {
	textOnlyModel
	expansion []int32
	layout    any
}

func (m stubMediaModel) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	prepared := &model.PreparedRequest{Layout: m.layout}
	for s, seg := range segments {
		if seg.Data == nil {
			prepared.Tokens = append(prepared.Tokens, seg.Tokens...)
			continue
		}
		if seg.Kind != string(llm.MediaKindImage) {
			return nil, fmt.Errorf("stub does not support %s input", seg.Kind)
		}
		if len(m.expansion) == 0 {
			continue
		}
		start := len(prepared.Tokens)
		prepared.Tokens = append(prepared.Tokens, m.expansion...)
		prepared.Items = append(prepared.Items, model.PreparedItem{
			Range:     [2]int{start, len(prepared.Tokens)},
			Source:    s,
			MediaData: []float32{float32(len(seg.Data))},
			Dims:      []int{1},
			Opaque:    len(seg.Data),
		})
	}
	return prepared, nil
}

func (stubMediaModel) EncodeMedia(*model.PreparedItem, *mlx.Array) *mlx.Array { return nil }

func mediaTestRunner(t *testing.T) *Runner {
	t.Helper()
	return &Runner{
		Model:         stubMediaModel{expansion: []int32{70, 500, 500, 71}, layout: "L"},
		Tokenizer:     newTestTokenizer(t, []int32{7}),
		contextLength: 4096,
	}
}

func TestPrepareMediaTagTransport(t *testing.T) {
	r := mediaTestRunner(t)
	tok, err := tokenizer.LoadFromBytes([]byte(`{
		"model":{"type":"BPE","vocab":{"a":0,"Ā":1,"[":2,"i":3,"m":4,"g":5,"-":6,"9":7,"]":8,"b":9},"merges":[]}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	r.Tokenizer = tok
	attachment := []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte("img")}}
	literal := "a\x00\x00[\x00img-9][img-9]"
	literalIDs := []int32{0, 1, 1, 2, 1, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7, 8}
	rawPrefix := "a\x00\x00[\x00img-9]"
	for _, tc := range []struct {
		name string
		req  CompletionRequest
		want []int32
	}{
		{
			name: "raw text",
			req:  CompletionRequest{Prompt: literal},
			want: literalIDs,
		},
		{
			name: "raw with attachment",
			req:  CompletionRequest{Prompt: rawPrefix + "[img-0]b", Media: attachment},
			want: append(slices.Clone(literalIDs[:11]), 70, 500, 500, 71, 9),
		},
		{
			name: "rendered with attachment",
			req:  CompletionRequest{Prompt: literal + "[img-9]b", Media: []llm.MediaData{{ID: 9, Kind: llm.MediaKindImage, Data: []byte("img"), TagOffsets: []int{len(literal)}}}},
			want: append(slices.Clone(literalIDs), 70, 500, 500, 71, 9),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &request{CompletionRequest: tc.req}
			if err := r.Prepare(req); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(req.Tokens, tc.want) {
				t.Errorf("got tokens %v, want %v", req.Tokens, tc.want)
			}
			if len(req.MediaItems) != len(tc.req.Media) {
				t.Errorf("got %d media items, want %d", len(req.MediaItems), len(tc.req.Media))
			}
		})
	}
}

func TestPreparePositionedMediaOrder(t *testing.T) {
	r := mediaTestRunner(t)
	const prefix = "0[img-0]"
	const tag0, tag1 = "[img-0]", "[img-1]"
	prompt := prefix + tag1 + tag0 + tag1
	media := []llm.MediaData{
		{ID: 0, Kind: llm.MediaKindImage, Data: []byte{1}, TagOffsets: []int{len(prefix + tag1)}},
		{ID: 1, Kind: llm.MediaKindImage, Data: []byte{2, 3}, TagOffsets: []int{len(prefix), len(prefix + tag1 + tag0)}},
	}
	req := &request{CompletionRequest: CompletionRequest{Prompt: prompt, Media: media}}
	if err := r.Prepare(req); err != nil {
		t.Fatal(err)
	}
	var sizes []int
	for _, item := range req.MediaItems {
		sizes = append(sizes, item.item.Opaque.(int))
	}
	if !slices.Equal(sizes, []int{2, 1, 2}) {
		t.Fatalf("media payload sizes in prompt order = %v, want [2 1 2]", sizes)
	}

	req.Media[0].TagOffsets[0]++
	if err := r.Prepare(req); err == nil {
		t.Fatal("accepted an offset pointing inside a tag")
	}
}

func TestPrepareExpandsMediaTags(t *testing.T) {
	r := mediaTestRunner(t)
	req := &request{
		CompletionRequest: CompletionRequest{
			Prompt: "01[img-0]23",
			Media:  []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte("img")}},
		},
	}
	if err := r.Prepare(req); err != nil {
		t.Fatal(err)
	}

	want := []int32{0, 1, 70, 500, 500, 71, 2, 3}
	if !slices.Equal(req.Tokens, want) {
		t.Fatalf("tokens = %v, want %v", req.Tokens, want)
	}
	if len(req.MediaItems) != 1 {
		t.Fatalf("items = %d, want 1", len(req.MediaItems))
	}
	item := req.MediaItems[0]
	if item.pos != 2 || item.length != 4 {
		t.Fatalf("item at [%d,+%d), want [2,+4)", item.pos, item.length)
	}
	if item.fold&(1<<31) == 0 {
		t.Fatal("item fold missing bit 31")
	}
	if item.item == nil || item.item.Opaque != 3 {
		t.Fatal("prepared item not carried")
	}
	if req.Layout != "L" {
		t.Fatalf("layout = %v, want the model's", req.Layout)
	}

	// The expanded image fills the context. Only a count may succeed.
	r.contextLength = len(want)
	overflow, ok := errors.AsType[*llm.ContextOverflowError](r.Prepare(req))
	if !ok || overflow.PromptTokens != len(want) || overflow.ContextLength != r.contextLength {
		t.Fatalf("expected overflow after media expansion, got %v", overflow)
	}
	req.CountOnly = true
	req.Tokens = nil
	if err := r.Prepare(req); err != nil || !slices.Equal(req.Tokens, want) {
		t.Fatalf("counted tokens = %v, %v", req.Tokens, err)
	}
}

// rawMediaModel returns a fixed PreparedRequest, letting tests exercise the
// runner's validation of model-authored items.
type rawMediaModel struct {
	textOnlyModel
	prepared model.PreparedRequest
}

func (m rawMediaModel) PrepareMedia([]model.Segment) (*model.PreparedRequest, error) {
	p := m.prepared
	return &p, nil
}
func (rawMediaModel) EncodeMedia(*model.PreparedItem, *mlx.Array) *mlx.Array { return nil }

func TestPrepareValidatesAuthoredItems(t *testing.T) {
	media := []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte("img")}}
	item := func(lo, hi, src int) model.PreparedItem {
		return model.PreparedItem{Range: [2]int{lo, hi}, Source: src, Dims: []int{1}}
	}
	// Prompt "0[img-0]1" produces segments 0=text, 1=media, 2=text.
	cases := []struct {
		name  string
		items []model.PreparedItem
		want  string // "" means the items must be accepted
	}{
		{"per-tile items", []model.PreparedItem{item(1, 3, 1), item(3, 4, 1)}, ""},
		{"overlap", []model.PreparedItem{item(1, 3, 1), item(2, 4, 1)}, "invalid range"},
		{"out of bounds", []model.PreparedItem{item(2, 9, 1)}, "invalid range"},
		{"empty range", []model.PreparedItem{item(2, 2, 1)}, "invalid range"},
		{"text source", []model.PreparedItem{item(1, 3, 0)}, "non-media segment"},
	}
	for _, c := range cases {
		r := mediaTestRunner(t)
		r.Model = rawMediaModel{prepared: model.PreparedRequest{Tokens: []int32{0, 5, 5, 5, 1}, Items: c.items}}
		err := r.Prepare(&request{CompletionRequest: CompletionRequest{Prompt: "0[img-0]1", Media: media}})
		if c.want == "" {
			if err != nil {
				t.Fatalf("%s: unexpected error %v", c.name, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%s: err = %v, want %q", c.name, err, c.want)
		}
	}
}

func TestPrepareMediaErrors(t *testing.T) {
	media := []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte("img")}}

	r := mediaTestRunner(t)
	err := r.Prepare(&request{CompletionRequest: CompletionRequest{Prompt: "0[img-3]1", Media: media}})
	if err == nil || !strings.Contains(err.Error(), "invalid image index: 3") {
		t.Fatalf("missing-ID error = %v", err)
	}

	// Unreferenced media is ignored with a warning; the prompt still works.
	req := &request{CompletionRequest: CompletionRequest{Prompt: "01", Media: media}}
	if err := r.Prepare(req); err != nil {
		t.Fatal(err)
	}
	if len(req.MediaItems) != 0 {
		t.Fatalf("items = %d, want 0", len(req.MediaItems))
	}

	// Duplicate references are allowed; each occurrence is its own item with
	// the same fold.
	req = &request{CompletionRequest: CompletionRequest{Prompt: "[img-0]0[img-0]", Media: media}}
	if err := r.Prepare(req); err != nil {
		t.Fatal(err)
	}
	if len(req.MediaItems) != 2 || req.MediaItems[0].fold != req.MediaItems[1].fold {
		t.Fatalf("duplicate items = %+v", req.MediaItems)
	}

	// A zero-length expansion cannot carry identity into the trie keys.
	r.Model = stubMediaModel{}
	err = r.Prepare(&request{CompletionRequest: CompletionRequest{Prompt: "[img-0]", Media: media}})
	if err == nil || !strings.Contains(err.Error(), "no tokens") {
		t.Fatalf("zero-expansion error = %v", err)
	}
}

// driveTestDecoder starts at the post-prefill boundary so decoder fixtures use
// the production scheduler for emission, cancellation and completion.
func driveTestDecoder(ctx context.Context, r *Runner, request request, session *cacheSession, d decoder, promptEval time.Duration) error {
	// The package test timeout catches hangs. A per-request deadline would
	// turn slow shader compilation on CI into a decoding failure.
	request.Ctx = ctx
	if session.cache == nil {
		// Decoder fixtures own their caches directly; prefix retention has
		// separate lifecycle tests that supply a complete prefixCache.
		session.cache = &prefixCache{}
	}
	req := &batchRequest{
		request: request, session: session, decoder: d,
		output: newGenerationOutput(r, request, session, promptEval),
	}
	if spec, ok := d.(*speculativeDecoder); ok {
		req.spec = spec.s
	}
	slot := &batchSlot{request: req, cache: session.cache}
	s := &batchScheduler{r: r, slots: []*batchSlot{slot}}
	var err error
	for slot.request != nil {
		var progressed bool
		mlx.Scoped(func() { progressed = s.step() })
		for _, response := range req.responses {
			if response.Error != nil {
				err = *response.Error
			}
		}
		if !progressed {
			runtime.Gosched()
		}
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return err
}

type stateTrackingCache struct {
	*cache.KVCache
	stateCalls int
}

func (c *stateTrackingCache) State() []*mlx.Array {
	c.stateCalls++
	return c.KVCache.State()
}

func TestPipelinedDecoderEvaluatesCacheState(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
		r := &Runner{
			Model:     m,
			Tokenizer: tok,
			Sampler:   sample.New(4096),
		}
		defer r.Sampler.Free()

		c := &stateTrackingCache{KVCache: cache.NewKVCache()}
		defer c.Free()

		r.Sampler.Add(0, sample.Options{Temperature: 0}, nil)

		var d *pipelinedDecoder
		mlx.Scoped(func() {
			d = r.pipelinedDecoder(
				0, nil, []cache.Cache{c},
				mlx.FromValues([]int32{1}, 1, 1),
				0, nil, nil,
			)
		})
		defer d.close()

		if c.stateCalls == 0 {
			t.Fatal("initial decode did not collect persistent cache state")
		}

		for range 8 {
			before := c.stateCalls
			mlx.Scoped(func() {
				results, err := d.next(1)
				if err != nil {
					t.Fatal(err)
				}
				if len(results) != 1 || results[0].Token.Int() != 1 {
					t.Fatal("unexpected sampled token")
				}
			})
			if c.stateCalls <= before {
				t.Fatal("decode step did not collect persistent cache state")
			}
		}

		mlx.DefaultStream().Synchronize()
	})
}
