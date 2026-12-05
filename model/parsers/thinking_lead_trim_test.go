package parsers

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

// Tokenizers usually emit the whitespace that follows </think> as its own
// token, so the parser sees the newlines in a later chunk. The leading
// whitespace of the answer has to be trimmed either way, otherwise the
// content depends on how the stream happened to be split.
func TestThinkingCloseTagTrimAcrossChunks(t *testing.T) {
	tests := []struct {
		name  string
		parse func() (content, thinking string)
	}{
		{
			name: "deepseek3_whitespace_in_next_chunk",
			parse: func() (string, string) {
				p := &DeepSeek3Parser{hasThinkingSupport: true}
				p.Init([]api.Tool{}, nil, &api.ThinkValue{Value: true})
				return feed(t, p.Add, []string{"Let me think.", "</think>", "\n\n", "The answer is 42."})
			},
		},
		{
			name: "deepseek3_whitespace_alone_then_more_chunks",
			parse: func() (string, string) {
				p := &DeepSeek3Parser{hasThinkingSupport: true}
				p.Init([]api.Tool{}, nil, &api.ThinkValue{Value: true})
				return feed(t, p.Add, []string{"Let me think.</think>", "\n", "\n", "The answer is 42."})
			},
		},
		{
			name: "deepseek3_whitespace_in_third_chunk",
			parse: func() (string, string) {
				p := &DeepSeek3Parser{hasThinkingSupport: true}
				p.Init([]api.Tool{}, nil, &api.ThinkValue{Value: true})
				return feed(t, p.Add, []string{"Let me think.</think>", "", "\n\n", "The answer is 42."})
			},
		},
		{
			name: "cogito_whitespace_in_next_chunk",
			parse: func() (string, string) {
				p := &CogitoParser{}
				p.Init(nil, nil, &api.ThinkValue{Value: true})
				return feed(t, p.Add, []string{"Let me think.</think>", "\n\n", "The answer is 42."})
			},
		},
		{
			name: "cogito_whitespace_alone_then_more_chunks",
			parse: func() (string, string) {
				p := &CogitoParser{}
				p.Init(nil, nil, &api.ThinkValue{Value: true})
				return feed(t, p.Add, []string{"Let me think.</think>", "\n", "\n", "The answer is 42."})
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			content, thinking := tt.parse()

			if diff := cmp.Diff("The answer is 42.", content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}

			if diff := cmp.Diff("Let me think.", thinking); diff != "" {
				t.Errorf("Thinking mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// feed runs every chunk through add and joins the returned content and
// thinking, the same way the server accumulates a streamed response.
func feed(t *testing.T, add func(string, bool) (string, string, []api.ToolCall, error), chunks []string) (string, string) {
	t.Helper()

	var content, thinking string
	for i, chunk := range chunks {
		c, th, _, err := add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatalf("Add(%q) error = %v", chunk, err)
		}
		content += c
		thinking += th
	}

	return content, thinking
}
