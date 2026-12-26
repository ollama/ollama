package server

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
)

func TestGemma4ToolCallGrammar(t *testing.T) {
	p := parsers.ParserForName("gemma4")
	think := &api.ThinkValue{Value: true}
	last := &api.Message{Role: "tool", Content: "ok"}
	const prompt = "<tool_response|><|channel>thought\n"
	p.Init(nil, last, think)
	if g, prefix := grammarForCompletion(p, nil, prompt, true); g != "" || prefix != "" {
		t.Fatal("got a grammar without tools")
	}

	p.Init(api.Tools{{Type: "function", Function: api.ToolFunction{Name: "next"}}}, last, think)
	if g, prefix := grammarForCompletion(p, []byte(`"json"`), prompt, true); g != "" || prefix != "" {
		t.Fatal("tool grammar overrides an explicit format")
	}
	// Truncation dropped the assistant turn that the tool result belonged to.
	// The rendered prompt starts a new turn without an open thought.
	if g, prefix := grammarForCompletion(p, nil, "<|turn>model\n", true); g == "" || prefix != "" {
		t.Fatal("expected a tool grammar without a prefix after truncation")
	}
	text, thought, calls, err := p.Add("<|tool_call>call:next{}<tool_call|>", true)
	if err != nil || text != "" || thought != "" || len(calls) != 1 || calls[0].Function.Name != "next" {
		t.Fatalf("text %q, thought %q, calls %v, error %v", text, thought, calls, err)
	}
}

func TestResolveGemma4Renderer(t *testing.T) {
	tests := []struct {
		name  string
		model *Model
		want  string
	}{
		{
			name:  "nil model falls back to legacy alias",
			model: nil,
			want:  gemma4RendererLegacy,
		},
		{
			name: "explicit small passes through",
			model: &Model{
				Config: testConfigWithRenderer(gemma4RendererSmall),
			},
			want: gemma4RendererSmall,
		},
		{
			name: "explicit large passes through",
			model: &Model{
				Config: testConfigWithRenderer(gemma4RendererLarge),
			},
			want: gemma4RendererLarge,
		},
		{
			name: "legacy e4b tag resolves small",
			model: &Model{
				Name:      "gemma4:e4b",
				ShortName: "gemma4:e4b",
				Config:    testConfigWithRenderer(gemma4RendererLegacy),
			},
			want: gemma4RendererSmall,
		},
		{
			name: "legacy 31b tag resolves large",
			model: &Model{
				Name:      "gemma4:31b-cloud",
				ShortName: "gemma4:31b-cloud",
				Config:    testConfigWithRenderer(gemma4RendererLegacy),
			},
			want: gemma4RendererLarge,
		},
		{
			name: "legacy 12b tag resolves large",
			model: &Model{
				Name:      "gemma-4-12b-it",
				ShortName: "gemma-4-12b-it",
				Config:    testConfigWithRenderer(gemma4RendererLegacy),
			},
			want: gemma4RendererLarge,
		},
		{
			name: "legacy model type resolves small",
			model: &Model{
				Config: testConfigWithRendererAndType(gemma4RendererLegacy, "4.3B"),
			},
			want: gemma4RendererSmall,
		},
		{
			name: "legacy model type resolves large",
			model: &Model{
				Config: testConfigWithRendererAndType(gemma4RendererLegacy, "25.2B"),
			},
			want: gemma4RendererLarge,
		},
		{
			name: "legacy 12b model type resolves large",
			model: &Model{
				Config: testConfigWithRendererAndType(gemma4RendererLegacy, "12B"),
			},
			want: gemma4RendererLarge,
		},
		{
			name: "legacy unknown defaults small",
			model: &Model{
				Config: testConfigWithRenderer(gemma4RendererLegacy),
			},
			want: gemma4RendererSmall,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveGemma4Renderer(tt.model); got != tt.want {
				t.Fatalf("resolveGemma4Renderer() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestPreservedTokensForCompletion(t *testing.T) {
	got := preservedTokensForCompletion(parsers.ParserForName("gemma4"))
	want := []string{
		"<|channel>",
		"<channel|>",
		"<|tool_call>",
		"<tool_call|>",
		"<|tool_response>",
		`<|"|>`,
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("preserved tokens mismatch (-want +got):\n%s", diff)
	}
}
