package server

import (
	"encoding/json"
	"net/http"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/types/model"
)

func TestGemma4Grammar(t *testing.T) {
	p := parsers.ParserForName("gemma4")
	p.Init(nil, nil, nil)
	if grammarForCompletion(p, nil) != "" {
		t.Fatal("got a grammar without tools")
	}
	p.Init(api.Tools{{Type: "function", Function: api.ToolFunction{Name: "next"}}}, nil, nil)
	if grammarForCompletion(p, []byte(`"json"`)) != "" {
		t.Fatal("tool grammar overrides an explicit format")
	}
}

func TestChatSendsGemma4Grammar(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	mock := mockRunner{CompletionResponse: llm.CompletionResponse{Content: "ok", Done: true}}
	s := newServerWithMockRunner(t, &mock)
	createSafetensorsTestModel(t, "gemma", model.ConfigV2{
		ModelFormat: "safetensors", Renderer: gemma4RendererSmall, Parser: "gemma4", Capabilities: []string{"completion", "tools", "thinking"},
	}, nil)

	for _, tools := range []api.Tools{nil, {{Type: "function", Function: api.ToolFunction{Name: "next"}}}} {
		w := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model: "gemma",
			Messages: []api.Message{
				{Role: "user", Content: "Go on."},
				{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "next"}}}},
				{Role: "tool", Content: "ok"},
			},
			Tools:  tools,
			Think:  &api.ThinkValue{Value: true},
			Stream: new(false),
		})
		if w.Code != http.StatusOK {
			t.Fatalf("status %d: %s", w.Code, w.Body)
		}
		got := mock.CompletionRequest
		if (got.Grammar != "") != (len(tools) > 0) {
			t.Errorf("%d tools: sent grammar %q", len(tools), got.Grammar)
		}
	}
}

func TestChatKeepsGemma4StructuredOutput(t *testing.T) {
	const answer = `{"tag":"x<channel|>y","text":"call:next{}<tool_call|>"}`
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	mock := mockRunner{CompletionResponse: llm.CompletionResponse{Content: answer, Done: true}}
	s := newServerWithMockRunner(t, &mock)
	createSafetensorsTestModel(t, "gemma", model.ConfigV2{
		ModelFormat: "safetensors", Renderer: gemma4RendererSmall, Parser: "gemma4", Capabilities: []string{"completion", "tools", "thinking"},
	}, nil)

	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "gemma",
		Messages: []api.Message{{Role: "user", Content: "Go on."}},
		Tools:    api.Tools{{Type: "function", Function: api.ToolFunction{Name: "next"}}},
		Format:   []byte(`"json"`),
		Stream:   new(false),
	})
	var resp api.ChatResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil || w.Code != http.StatusOK {
		t.Fatalf("status %d, error %v: %s", w.Code, err, w.Body)
	}
	if resp.Message.Content != answer || len(resp.Message.ToolCalls) > 0 {
		t.Errorf("content %q, calls %v", resp.Message.Content, resp.Message.ToolCalls)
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
			name: "legacy 11.9B model type with size-free name resolves large",
			model: &Model{
				Name:      "my-gemma",
				ShortName: "my-gemma",
				Config:    testConfigWithRendererAndType(gemma4RendererLegacy, "11.9B"),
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
