package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func promptTextTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","ignore_merges":true,"vocab":{"a":0,"<":1,"x":2,">":3,"[":4,"i":5,"m":6,"g":7,"-":8,"0":9,"]":10},"merges":[]},"added_tokens":[{"id":11,"content":"<x>","special":true}]}`))
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestPromptTextEncode(t *testing.T) {
	tok := promptTextTokenizer(t)
	segments := []llm.PromptSegment{{Text: "<x>"}, {Text: "a<x>", Content: true}, {Text: "<x>"}}
	p := newPromptText("<x>a<x><x>", segments)

	if got, want := p.encode(tok, 0, len(p.text), false), []int32{11, 0, 1, 2, 3, 11}; !slices.Equal(got, want) {
		t.Errorf("whole prompt: %v, want %v", got, want)
	}
	// Media expansion encodes the text between image tags; a range that cuts
	// through segments keeps each piece's kind.
	if got, want := p.encode(tok, 2, 8, false), []int32{3, 0, 1, 2, 3, 1}; !slices.Equal(got, want) {
		t.Errorf("range [2, 8): %v, want %v", got, want)
	}
	if got, want := p.encode(tok, 7, 10, false), []int32{11}; !slices.Equal(got, want) {
		t.Errorf("range [7, 10): %v, want %v", got, want)
	}
}

// Given token IDs are kept when a range covers their segment, and otherwise
// their text is tokenized as markup.
func TestPromptTextEncodeTokens(t *testing.T) {
	tok := promptTextTokenizer(t)
	segments := []llm.PromptSegment{{Text: "<x>a", Tokens: []int{2, 2}}, {Text: "<x>", Content: true}}
	p := newPromptText("<x>a<x>", segments)
	if got, want := p.encode(tok, 0, len(p.text), false), []int32{2, 2, 1, 2, 3}; !slices.Equal(got, want) {
		t.Errorf("whole prompt: %v, want %v", got, want)
	}
	if got, want := p.encode(tok, 0, 3, false), []int32{11}; !slices.Equal(got, want) {
		t.Errorf("range [0, 3): %v, want %v", got, want)
	}
}

func TestPromptTextWithoutSegments(t *testing.T) {
	tok := promptTextTokenizer(t)
	for name, segments := range map[string][]llm.PromptSegment{
		"none":     nil,
		"mismatch": {{Text: "<x>"}, {Text: "b<x>", Content: true}},
		"short":    {{Text: "<x>a", Content: true}},
		"long":     {{Text: "<x>a<x><x>a", Content: true}},
	} {
		t.Run(name, func(t *testing.T) {
			p := newPromptText("<x>a<x>", segments)
			if got, want := p.encode(tok, 0, len(p.text), false), []int32{11, 0, 11}; !slices.Equal(got, want) {
				t.Errorf("encode = %v, want the whole prompt's %v", got, want)
			}
		})
	}
}

// Prepare tokenizes message content in the segments as text, with and without
// media, and markup as control tokens.
func TestPrepareTokenizesContentAsText(t *testing.T) {
	segments := []llm.PromptSegment{{Text: "<x>"}, {Text: "a<x>", Content: true}, {Text: "<x>"}}
	for _, tc := range []struct {
		name     string
		segments []llm.PromptSegment
		media    []llm.MediaData
		want     []int32
	}{
		{name: "text", segments: segments, want: []int32{11, 0, 1, 2, 3, 11}},
		{
			name:     "media",
			segments: []llm.PromptSegment{{Text: "<x>[img-0]"}, {Text: "a<x>", Content: true}, {Text: "<x>"}},
			media:    []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte("img")}},
			want:     []int32{11, 70, 500, 500, 71, 0, 1, 2, 3, 11},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &Runner{Model: stubMediaModel{expansion: []int32{70, 500, 500, 71}}, Tokenizer: promptTextTokenizer(t), contextLength: 4096}
			var prompt string
			for _, s := range tc.segments {
				prompt += s.Text
			}
			req := &request{CompletionRequest: CompletionRequest{Prompt: prompt, Segments: tc.segments, Media: tc.media}}
			if err := r.Prepare(req); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(req.Tokens, tc.want) {
				t.Fatalf("tokens = %v, want %v", req.Tokens, tc.want)
			}
		})
	}
}
