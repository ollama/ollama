package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"reflect"
	"strings"
	"sync"
	"testing"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

// segmentTestServer fakes llama-server. Its /tokenize gives each byte of
// text one ID, 1000 + the byte without special tokens and 2000 + the byte
// with them, and passes token IDs in a mixed prompt through, as llama-server
// does.
type segmentTestServer struct {
	mu        sync.Mutex
	texts     int   // /tokenize requests without special tokens
	literals  any   // content of the last request without special tokens
	tokenized []any // content of each /tokenize request with special tokens
	addBOS    []bool
	prompt    any // the last /completion prompt
}

func fakeTokenize(content any, base int) []int {
	var out []int
	add := func(s string) {
		for _, b := range []byte(s) {
			out = append(out, base+int(b))
		}
	}
	switch c := content.(type) {
	case string:
		add(c)
	case []any:
		for _, e := range c {
			switch e := e.(type) {
			case string:
				add(e)
			case float64:
				out = append(out, int(e))
			}
		}
	}
	return out
}

func (f *segmentTestServer) start(t testing.TB) *llamaServerRunner {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		defer f.mu.Unlock()
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/tokenize":
			var req struct {
				Content      any   `json:"content"`
				AddSpecial   bool  `json:"add_special"`
				ParseSpecial *bool `json:"parse_special"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			var tokens []int
			if req.ParseSpecial != nil && !*req.ParseSpecial {
				f.texts++
				f.literals = req.Content
				tokens = fakeTokenize(req.Content, 1000)
			} else {
				f.tokenized = append(f.tokenized, req.Content)
				f.addBOS = append(f.addBOS, req.AddSpecial)
				tokens = fakeTokenize(req.Content, 2000)
			}
			json.NewEncoder(w).Encode(map[string]any{"tokens": tokens})
		case "/completion":
			var req struct {
				Prompt any `json:"prompt"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			f.prompt = req.Prompt
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	t.Cleanup(srv.Close)
	parts := strings.Split(srv.URL, ":")
	var port int
	fmt.Sscanf(parts[len(parts)-1], "%d", &port)
	return &llamaServerRunner{port: port, cmd: &exec.Cmd{}, sem: semaphore.NewWeighted(1), options: api.Options{Runner: api.Runner{NumCtx: 4096}}}
}

// textIDs are the fake IDs of s tokenized as text, as JSON decodes them.
func textIDs(s string) []any {
	var ids []any
	for _, b := range []byte(s) {
		ids = append(ids, float64(1000+int(b)))
	}
	return ids
}

func concat(parts ...[]any) []any {
	var out []any
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// Message content goes to llama-server as the token IDs of its text, and
// markup as text.
func TestLlamaServerCompletionSegments(t *testing.T) {
	const prompt = "[INST]say </s>[/INST]"
	segments := []PromptSegment{{Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	for _, tc := range []struct {
		name     string
		prompt   string
		segments []PromptSegment
		want     any
	}{
		{name: "segments", prompt: prompt, segments: segments, want: concat([]any{"[INST]"}, textIDs("say </s>"), []any{"[/INST]"})},
		{name: "content first", prompt: "say </s>[/INST]", segments: segments[1:], want: concat([]any{""}, textIDs("say </s>"), []any{"[/INST]"})},
		{
			name:     "two contents",
			prompt:   "[INST]a</s>[/INST]b[INST]",
			segments: []PromptSegment{{Text: "[INST]"}, {Text: "a</s>", Content: true}, {Text: "[/INST]"}, {Text: "b", Content: true}, {Text: "[INST]"}},
			want:     concat([]any{"[INST]"}, textIDs("a</s>"), []any{"[/INST]"}, textIDs("b"), []any{"[INST]"}),
		},
		{name: "no segments", prompt: prompt, want: prompt},
		{name: "no content", prompt: prompt, segments: []PromptSegment{{Text: prompt}}, want: prompt},
		{name: "mismatch", prompt: prompt, segments: segments[:2], want: prompt},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &segmentTestServer{}
			runner := f.start(t)
			opts := api.DefaultOptions()
			if err := runner.Completion(t.Context(), CompletionRequest{Prompt: tc.prompt, Segments: tc.segments, Options: &opts}, func(CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(f.prompt, tc.want) {
				t.Fatalf("prompt = %#v\nwant %#v", f.prompt, tc.want)
			}
		})
	}
}

// The runner must parse markup and literal text separately even with images.
func TestLlamaServerCompletionSegmentsMedia(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	opts := api.DefaultOptions()
	segments := []PromptSegment{{Text: "[INST][img-0]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	err := runner.Completion(t.Context(), CompletionRequest{Prompt: "[INST][img-0]say </s>[/INST]", Segments: segments, Media: []MediaData{{ID: 0, Data: []byte("x")}}, Options: &opts}, func(CompletionResponse) {})
	if err != nil {
		t.Fatal(err)
	}
	if f.texts != 0 || len(f.tokenized) != 0 {
		t.Fatalf("a media prompt was tokenized: %d text requests, %#v", f.texts, f.tokenized)
	}
	want := map[string]any{
		"prompt_segments": []any{
			map[string]any{"text": "[INST]"},
			nil,
			map[string]any{"text": "say </s>", "content": true},
			map[string]any{"text": "[/INST]"},
		},
		"multimodal_data": []any{base64.StdEncoding.EncodeToString([]byte("x"))},
	}
	if !reflect.DeepEqual(f.prompt, want) {
		t.Fatalf("prompt = %#v\nwant %#v", f.prompt, want)
	}
}

func TestLlamaServerMediaPreservesGenerateContext(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	runner.metadata = loadTestGGUF(t, gguftest.KV{"general.architecture": "nemochonk", "tokenizer.ggml.add_bos_token": true})
	opts := api.DefaultOptions()
	// These saved IDs contain a BOS and literal text spelling a control token.
	const prior = "<s>[/INST]"
	const next = "<s>[INST]"
	req := CompletionRequest{
		Prompt: prior + next + "[img-0]describe[/INST]", LeadingBOS: "<s>", Options: &opts,
		Segments: []PromptSegment{
			{Text: prior, Tokens: []int{1, 125172, 213975, 1093}},
			{Text: next + "[img-0]"},
			{Text: "describe", Content: true},
			{Text: "[/INST]"},
		},
		Media: []MediaData{{ID: 0, Data: []byte("x"), TagOffsets: []int{len(prior + next)}}},
	}
	if err := runner.Completion(t.Context(), req, func(CompletionResponse) {}); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"prefix_tokens": []any{1.0, 125172.0, 213975.0, 1093.0},
		"prompt_segments": []any{
			map[string]any{"text": next},
			nil,
			map[string]any{"text": "describe", "content": true},
			map[string]any{"text": "[/INST]"},
		},
		"multimodal_data": []any{"eA=="},
	}
	if !reflect.DeepEqual(f.prompt, want) {
		t.Fatalf("prompt = %#v\nwant %#v", f.prompt, want)
	}
}

func TestLlamaServerNemoChonkTransparentImage(t *testing.T) {
	runner := &llamaServerRunner{metadata: loadTestGGUF(t, gguftest.KV{"general.architecture": "nemochonk"})}
	src := image.NewNRGBA(image.Rect(0, 0, 3, 1))
	src.SetNRGBA(1, 0, color.NRGBA{A: 128})
	src.SetNRGBA(2, 0, color.NRGBA{R: 10, G: 20, B: 30, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		t.Fatal(err)
	}
	req := CompletionRequest{Prompt: "[img-0]", Media: []MediaData{NewMediaData(0, buf.Bytes())}}
	prompt, err := runner.multimodalPrompt(req, 0)
	if err != nil {
		t.Fatal(err)
	}
	data, err := base64.StdEncoding.DecodeString(prompt.MultimodalData[0])
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	for x, want := range []color.NRGBA{{255, 255, 255, 255}, {127, 127, 127, 255}, {10, 20, 30, 255}} {
		if got := color.NRGBAModel.Convert(img.At(x, 0)); got != want {
			t.Errorf("pixel %d = %v, want %v", x, got, want)
		}
	}

	runner.metadata = loadTestGGUF(t, gguftest.KV{"general.architecture": "gemma4"})
	prompt, err = runner.multimodalPrompt(req, 0)
	if err != nil {
		t.Fatal(err)
	}
	if prompt.MultimodalData[0] != base64.StdEncoding.EncodeToString(buf.Bytes()) {
		t.Error("changed transparent PNG for a different model")
	}
}

func TestLlamaServerCompletionMediaOffsets(t *testing.T) {
	const (
		literal = "é [img-0] and [img-1]"
		prefix  = "<s>[INST]" + literal + "[/INST][INST]"
		tags    = "[img-1][img-0][img-1]"
	)
	for _, segmented := range []bool{true, false} {
		t.Run(fmt.Sprintf("segmented=%t", segmented), func(t *testing.T) {
			f := &segmentTestServer{}
			runner := f.start(t)
			runner.metadata = loadTestGGUF(t, gguftest.KV{"general.architecture": "nemochonk", "tokenizer.ggml.add_bos_token": true})
			opts := api.DefaultOptions()
			req := CompletionRequest{
				Prompt: prefix + tags + "[/INST]", LeadingBOS: "<s>", Options: &opts, Shift: true,
				Media: []MediaData{
					{ID: 0, Data: []byte("a"), TagOffsets: []int{len(prefix + "[img-1]")}},
					{ID: 1, Data: []byte("b"), TagOffsets: []int{len(prefix), len(prefix + "[img-1][img-0]")}},
				},
			}
			want := map[string]any{"multimodal_data": []any{"Yg==", "YQ==", "Yg=="}}
			if segmented {
				req.Segments = []PromptSegment{
					{Text: "<s>[INST]"}, {Text: literal, Content: true}, {Text: "[/INST][INST]" + tags + "[/INST]"},
				}
				want["prompt_segments"] = []any{
					map[string]any{"text": "[INST]"},
					map[string]any{"text": literal, "content": true},
					map[string]any{"text": "[/INST][INST]"},
					nil, nil, nil,
					map[string]any{"text": "[/INST]"},
				}
			} else {
				want["prompt_string"] = strings.TrimPrefix(prefix, "<s>") + strings.Repeat(runner.llamaServerMediaMarker(), 3) + "[/INST]"
			}
			if err := runner.Completion(t.Context(), req, func(CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(f.prompt, want) {
				t.Fatalf("prompt = %#v\nwant %#v", f.prompt, want)
			}
		})
	}
}

func TestLlamaServerRejectsInvalidMediaOffsets(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	opts := api.DefaultOptions()
	for _, offsets := range [][]int{{-1}, {1}, {99}, {0, 0}} {
		req := CompletionRequest{Prompt: "[img-0]", Options: &opts, Media: []MediaData{{ID: 0, Data: []byte("a"), TagOffsets: offsets}}}
		if err := runner.Completion(t.Context(), req, func(CompletionResponse) {}); err == nil {
			t.Errorf("accepted invalid offsets %v", offsets)
		}
	}
	if f.prompt != nil {
		t.Fatalf("completion was called with %v", f.prompt)
	}
}

// All content is tokenized in one request, however long the history.
func TestLlamaServerCompletionSegmentsOneRequest(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	var segments []PromptSegment
	var prompt strings.Builder
	for i := range 100 {
		for _, s := range []PromptSegment{{Text: "[INST]"}, {Text: fmt.Sprintf("question %d", i), Content: true}, {Text: "[/INST]"}, {Text: fmt.Sprintf("answer %d", i), Content: true}, {Text: "</s>"}} {
			segments = append(segments, s)
			prompt.WriteString(s.Text)
		}
	}
	opts := api.DefaultOptions()
	if err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt.String(), Segments: segments, Options: &opts}, func(CompletionResponse) {}); err != nil {
		t.Fatal(err)
	}
	if f.texts != 1 {
		t.Fatalf("%d text tokenize requests, want 1", f.texts)
	}
	got := f.prompt.([]any)
	if want := concat([]any{"[INST]"}, textIDs("question 0"), []any{"[/INST]"}, textIDs("answer 0"), []any{"</s>", "[INST]"}); !reflect.DeepEqual(got[:len(want)], want) {
		t.Fatalf("prompt starts %#v\nwant %#v", got[:len(want)], want)
	}
	if last := concat(textIDs("answer 99"), []any{"</s>"}); !reflect.DeepEqual(got[len(got)-len(last):], last) {
		t.Fatalf("prompt ends %#v\nwant %#v", got[len(got)-len(last):], last)
	}
}

// A prompt over the context is shifted using the same tokens the completion
// would send, or refused when the request disables shifting.
func TestLlamaServerCompletionSegmentsTruncate(t *testing.T) {
	const prompt = "[INST]say </s>[/INST]"
	segments := []PromptSegment{{Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	mixed := concat([]any{"[INST]"}, textIDs("say </s>"), []any{"[/INST]"})
	// The fake tokenizes the mixed prompt to 6 + 8 + 7 = 21 tokens.
	full := fakeTokenize(mixed, 2000)

	t.Run("shift", func(t *testing.T) {
		f := &segmentTestServer{}
		runner := f.start(t)
		runner.options.NumCtx = 16
		runner.launch.config.ContextShift = true
		opts := api.DefaultOptions()
		opts.NumKeep = 2
		if err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt, Segments: segments, Options: &opts, Truncate: true, Shift: true}, func(CompletionResponse) {}); err != nil {
			t.Fatal(err)
		}
		if len(f.tokenized) != 1 || !reflect.DeepEqual(f.tokenized[0], mixed) || !f.addBOS[0] {
			t.Fatalf("tokenized %#v (add BOS %v)\nwant %#v", f.tokenized, f.addBOS, mixed)
		}
		limit := contextShiftPromptLimit(16, 2)
		var want []any
		for _, id := range append(full[:2:2], full[len(full)-(limit-2):]...) {
			want = append(want, float64(id))
		}
		if !reflect.DeepEqual(f.prompt, want) {
			t.Fatalf("completion prompt = %v\nwant %v", f.prompt, want)
		}
	})

	t.Run("shift false", func(t *testing.T) {
		f := &segmentTestServer{}
		runner := f.start(t)
		runner.options.NumCtx = 16
		runner.launch.config.ContextShift = true
		opts := api.DefaultOptions()
		err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt, Segments: segments, Options: &opts, Truncate: true, Shift: false}, func(CompletionResponse) {})
		if err == nil || !strings.Contains(err.Error(), promptTooLongMessage) {
			t.Fatalf("Completion error = %v, want the prompt-too-long error", err)
		}
		if len(f.tokenized) != 1 || !reflect.DeepEqual(f.tokenized[0], mixed) {
			t.Fatalf("tokenized %#v\nwant %#v", f.tokenized, mixed)
		}
		if f.prompt != nil {
			t.Fatalf("completion was called with %v", f.prompt)
		}
	})
}

// TokenizeSegments counts the tokens a completion of the prompt would use.
func TestTokenizeSegments(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	segments := []PromptSegment{{Text: "<s>[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	got, err := runner.TokenizeSegments(t.Context(), "<s>[INST]say </s>[/INST]", segments)
	if err != nil {
		t.Fatal(err)
	}
	mixed := concat([]any{"<s>[INST]"}, textIDs("say </s>"), []any{"[/INST]"})
	if want := fakeTokenize(mixed, 2000); !reflect.DeepEqual(got, want) {
		t.Fatalf("TokenizeSegments = %v, want %v", got, want)
	}
	// The prompt's own "<s>" is the BOS.
	if len(f.addBOS) != 1 || f.addBOS[0] {
		t.Fatalf("add BOS = %v, want [false]", f.addBOS)
	}
}

// During image budgeting the flat text reads "as", but the two sides of
// the image must reach the tokenizer as separate strings.
func TestTokenizeSegmentsInlineImageBoundary(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	runner.special = newSpecialTokens([]string{"[INST]", "[/INST]"})
	segments := []PromptSegment{
		{Text: "[INST]"},
		{Text: "a", Content: true},
		{Tokens: []int{}},
		{Text: "s", Content: true},
		{Text: "[/INST]"},
	}
	if _, err := runner.TokenizeSegments(t.Context(), "[INST]as[/INST]", segments); err != nil {
		t.Fatal(err)
	}
	want := []any{"a", float64(textSeparator), "s"}
	if f.texts != 1 || !reflect.DeepEqual(f.literals, want) {
		t.Fatalf("got %d text requests, last = %v, want one containing %v", f.texts, f.literals, want)
	}
}

// The leading BOS that llama-server adds itself comes off the first segment.
func TestSegmentedPromptSkipsBOS(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	got, err := runner.segmentedPrompt(t.Context(), "<s>[INST]hi", []PromptSegment{{Text: "<s>[INST]"}, {Text: "hi", Content: true}}, len("<s>"))
	if err != nil {
		t.Fatal(err)
	}
	want := []any{"[INST]", 1000 + int('h'), 1000 + int('i')}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("segmentedPrompt = %#v, want %#v", got, want)
	}
}

// BenchmarkSegmentedPrompt measures building the mixed prompt for 100 turns
// against a local fake llama-server.
func BenchmarkSegmentedPrompt(b *testing.B) {
	f := &segmentTestServer{}
	runner := f.start(b)
	var segments []PromptSegment
	var prompt strings.Builder
	for i := range 100 {
		for _, s := range []PromptSegment{{Text: "[INST]"}, {Text: fmt.Sprintf("question %d", i), Content: true}, {Text: "[/INST]"}, {Text: fmt.Sprintf("answer %d", i), Content: true}, {Text: "</s>"}} {
			segments = append(segments, s)
			prompt.WriteString(s.Text)
		}
	}
	for b.Loop() {
		if _, err := runner.segmentedPrompt(b.Context(), prompt.String(), segments, 0); err != nil {
			b.Fatal(err)
		}
	}
}

// The special tokens are those llama.cpp parses as special: typed unknown,
// control or user-defined, or named by a special token ID.
func TestReadSpecialTokens(t *testing.T) {
	path, _ := writeTestGGUF(t, gguftest.KV{
		"general.architecture":         "llama",
		"tokenizer.ggml.tokens":        []string{"<unk>", "<s>", "</s>", "[INST]", "<tool>", "hi", "<|eot|>", "a"},
		"tokenizer.ggml.token_type":    []int32{2, 3, 3, 3, 4, 1, 1, 6},
		"tokenizer.ggml.eot_token_id":  uint32(6),
		"tokenizer.ggml.bos_token_id":  uint32(1),
		"tokenizer.ggml.mask_token_id": uint32(99),
	}, nil)
	special, err := readSpecialTokens(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"<unk>", "<s>", "</s>", "[INST]", "<tool>", "<|eot|>"} {
		if _, ok := special.texts[text]; !ok {
			t.Errorf("%q is not special", text)
		}
	}
	for _, text := range []string{"hi", "a"} {
		if _, ok := special.texts[text]; ok {
			t.Errorf("%q is special", text)
		}
	}
}

func TestSpecialTokensOverlapContent(t *testing.T) {
	special := newSpecialTokens([]string{"[INST]", "[/INST]", "</s>"})
	for _, tc := range []struct {
		name     string
		segments []PromptSegment
		want     bool
	}{
		{"plain text", []PromptSegment{{Text: "[INST]"}, {Text: "hi there", Content: true}, {Text: "[/INST]"}}, false},
		{"spelled", []PromptSegment{{Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}, true},
		{"across an edge", []PromptSegment{{Text: "[INST]"}, {Text: "a [/IN", Content: true}, {Text: "ST]"}}, true},
		{"markup only", []PromptSegment{{Text: "[INST]</s>[/INST]"}}, false},
	} {
		if got := special.overlapsContent(tc.segments); got != tc.want {
			t.Errorf("%s: overlapsContent = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// Message text that spells no special token goes to llama-server as the
// flat prompt, with no tokenize request.
func TestLlamaServerCompletionSkipsPlainContent(t *testing.T) {
	segments := []PromptSegment{{Text: "[INST]"}, {Text: "hi there", Content: true}, {Text: "[/INST]"}}
	for _, tc := range []struct {
		name     string
		segments []PromptSegment
		want     any
	}{
		{"plain text", segments, "[INST]hi there[/INST]"},
		{"spelled", []PromptSegment{{Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}, concat([]any{"[INST]"}, textIDs("say </s>"), []any{"[/INST]"})},
		// Given token IDs, such as a generate context, go as they are.
		{"given tokens", append([]PromptSegment{{Text: "[INST]x[/INST]", Tokens: []int{5, 6, 7}}}, segments...), concat([]any{"", 5.0, 6.0, 7.0, "[INST]"}, textIDs("hi there"), []any{"[/INST]"})},
		{"given tokens only", []PromptSegment{{Text: "[INST]x[/INST]", Tokens: []int{5, 6, 7}}, {Text: "[INST]"}}, []any{"", 5.0, 6.0, 7.0, "[INST]"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &segmentTestServer{}
			runner := f.start(t)
			runner.special = newSpecialTokens([]string{"[INST]", "[/INST]", "</s>"})
			var prompt strings.Builder
			for _, s := range tc.segments {
				prompt.WriteString(s.Text)
			}
			opts := api.DefaultOptions()
			if err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt.String(), Segments: tc.segments, Options: &opts}, func(CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(f.prompt, tc.want) {
				t.Fatalf("prompt = %#v\nwant %#v", f.prompt, tc.want)
			}
			if _, plain := tc.want.(string); plain && f.texts != 0 {
				t.Fatalf("%d tokenize requests for plain text", f.texts)
			}
		})
	}
}

// A generate context sent back holds the BOS that llama-server would add
// itself, whatever its IDs: they are sent as they are, with no BOS added, and
// message text after them is still tokenized as text.
func TestLlamaServerCompletionContextWithBOS(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tokens []int
		want   any
	}{
		{"bos", []int{1, 5, 6}, concat([]any{1.0, 5.0, 6.0, "[INST]"}, textIDs("say </s>"), []any{"[/INST]"})},
		// "<s>" as ordinary tokens, or a model without a BOS ID.
		{"text bos", []int{60, 115, 62, 5, 6}, concat([]any{60.0, 115.0, 62.0, 5.0, 6.0, "[INST]"}, textIDs("say </s>"), []any{"[/INST]"})},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &segmentTestServer{}
			runner := f.start(t)
			runner.metadata = loadTestGGUF(t, gguftest.KV{
				"general.architecture":         "llama",
				"tokenizer.ggml.add_bos_token": true,
			})
			segments := []PromptSegment{{Text: "<s>priorok", Tokens: tc.tokens}, {Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
			opts := api.DefaultOptions()
			req := CompletionRequest{Prompt: "<s>priorok[INST]say </s>[/INST]", Segments: segments, LeadingBOS: "<s>", Options: &opts}
			if err := runner.Completion(t.Context(), req, func(CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(f.prompt, tc.want) {
				t.Fatalf("prompt = %#v\nwant %#v", f.prompt, tc.want)
			}
		})
	}
}
