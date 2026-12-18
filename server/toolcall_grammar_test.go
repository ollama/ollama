package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/types/model"
)

func TestPrepareChatToolGrammar(t *testing.T) {
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
	for _, tt := range []struct {
		name, renderer, parser, modelFormat, format string
		want                                        bool
	}{
		{"Qwen", "qwen3.5", "qwen3.5", "safetensors", "", true},
		{"Qwen3.8", "qwen3.8", "qwen3.5", "safetensors", "", true},
		{"MiMo", "mimo-v2.6", "qwen3.5", "safetensors", "", true},
		{"LFM3 Omni", "lfm3-omni", "lfm3-omni", "safetensors", "", true},
		{"Gemma small", gemma4RendererSmall, "gemma4", "safetensors", "", true},
		{"Gemma large", gemma4RendererLarge, "gemma4", "safetensors", "", true},
		{"Nemotron Bolt", "gemma4-nemotron", "gemma4", "gguf", "", true},
		{"other layout", "inkling2", "inkling2", "safetensors", "", false},
		{"incompatible parser", "qwen3.5", "qwen3-vl-instruct", "safetensors", "", false},
		{"GGUF rendered XML", "qwen3.8", "qwen3.5", "gguf", "", true},
		{"GGUF rendered Gemma", gemma4RendererSmall, "gemma4", "gguf", "", true},
		{"GGUF native chat", "", "", "gguf", "", false},
		{"GGUF explicit format", gemma4RendererSmall, "gemma4", "gguf", `"json"`, false},
		{"structured output", "qwen3.5", "qwen3.5", "safetensors", `"json"`, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := &Model{Config: model.ConfigV2{ModelFormat: tt.modelFormat, Renderer: tt.renderer, Parser: tt.parser}}
			parser := parsers.ParserForName(tt.parser)
			if parser != nil {
				parser.Init(tools, nil, nil)
			}
			got := prepareChatToolGrammar(m, parser, tools, api.ChatRequest{Format: json.RawMessage(tt.format)}, "")
			if (got != "") != tt.want {
				t.Fatalf("grammar = %+v, want a grammar: %t", got, tt.want)
			}
			if got := prepareChatToolGrammar(m, parser, nil, api.ChatRequest{}, ""); got != "" {
				t.Fatalf("no-tool request received grammar %+v", got)
			}
		})
	}
}

func TestToolCallGrammarIndependentOfCatalog(t *testing.T) {
	for _, layout := range []string{gemma4RendererSmall, "mimo-v2.6"} {
		t.Run(layout, func(t *testing.T) {
			parserName := "qwen3.5"
			if layout == gemma4RendererSmall {
				parserName = "gemma4"
			}
			m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: layout, Parser: parserName}}
			parser := parsers.ParserForName(parserName)
			first := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
			var second api.Tools
			if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"second","parameters":{"type":"object","properties":{"display name":{"type":"string"}},"required":["display name"]}}}]`), &second); err != nil {
				t.Fatal(err)
			}
			parser.Init(first, nil, nil)
			want := prepareChatToolGrammar(m, parser, first, api.ChatRequest{}, "")
			parser.Init(second, nil, nil)
			if got := prepareChatToolGrammar(m, parser, second, api.ChatRequest{}, ""); want == "" || got != want {
				t.Fatal("tool catalog changed the format grammar")
			}
		})
	}
}

func TestToolCallGrammarUsesRenderedThinkingStart(t *testing.T) {
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: gemma4RendererSmall, Parser: "gemma4"}}
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
	parser := parsers.ParserForName("gemma4")
	parser.Init(tools, &api.Message{Role: "tool"}, &api.ThinkValue{Value: true})
	if grammar := prepareChatToolGrammar(m, parser, tools, api.ChatRequest{}, "<|turn>model\n"); grammar != "" {
		t.Fatal("orphaned tool history enabled an incompatible grammar")
	}
	if grammar := prepareChatToolGrammar(m, parser, tools, api.ChatRequest{}, "<|channel>thought\n"); !strings.HasPrefix(grammar, "root ::= thoughtText") {
		t.Fatal("open thought did not select the thinking grammar")
	}
}

func TestChatToolGrammarTransport(t *testing.T) {
	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "lookup_fixture"}}}
	for _, tt := range []struct {
		name, renderer, parser, grammarPrefix, format string
		native, mlx                                   bool
	}{
		{name: "Gemma small", renderer: gemma4RendererSmall, parser: "gemma4", grammarPrefix: `"<|tool_call>call:"`},
		{name: "Gemma large", renderer: gemma4RendererLarge, parser: "gemma4", grammarPrefix: `"<|tool_call>call:"`},
		{name: "Nemotron Bolt", renderer: "gemma4-nemotron", parser: "gemma4", grammarPrefix: `"<|tool_call>call:"`},
		{name: "Gemma no thinking", renderer: gemma4RendererSmall, parser: "gemma4-no-thinking", grammarPrefix: `"<|tool_call>call:"`},
		{name: "Qwen 3.5", renderer: "qwen3.5", parser: "qwen3.5", grammarPrefix: `"<tool_call>" space "<function="`},
		{name: "Qwen 3.8", renderer: "qwen3.8", parser: "qwen3.5", grammarPrefix: `"<tool_call>" space "<function="`},
		{name: "LFM3 Omni", renderer: "lfm3-omni", parser: "lfm3-omni", grammarPrefix: `"<tool_call>" space "<function="`},
		{name: "MiMo compact XML", renderer: "mimo-v2.6", parser: "qwen3.5", grammarPrefix: `"<tool_call>" space "<function="`},
		{name: "MLX Gemma", renderer: gemma4RendererSmall, parser: "gemma4", mlx: true, grammarPrefix: `"<|tool_call>call:"`},
		{name: "MLX XML", renderer: "qwen3.5", parser: "qwen3.5", mlx: true, grammarPrefix: `"<tool_call>" space "<function="`},
		{name: "MLX explicit format", renderer: "qwen3.5", parser: "qwen3.5", mlx: true, format: `{"type":"object"}`},
		{name: "explicit format", renderer: "qwen3.5", parser: "qwen3.5", format: `{"type":"object"}`},
		{name: "unregistered rendered chat", renderer: "qwen4", parser: "qwen4"},
		{name: "native chat", native: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			mock := &mockRunner{
				CompletionResponse: llm.CompletionResponse{Content: "READY", Done: true},
				ChatResponse:       llm.ChatResponse{Message: api.Message{Content: "READY"}, Done: true},
			}
			s := newServerWithMockRunner(t, mock)
			cfg := model.ConfigV2{Renderer: tt.renderer, Parser: tt.parser, Capabilities: []string{"completion", "tools"}}
			if tt.mlx {
				cfg.ModelFormat = "safetensors"
				createSafetensorsTestModel(t, "transport-model", cfg, nil)
			} else {
				cfg.ModelFormat = manifest.FormatGGUF
				writeShowManifestVariant(t, "transport-model", manifest.RunnerGGML, manifest.FormatGGUF, cfg,
					map[string]any{"general.architecture": "llama", "tokenizer.chat_template": "{{ messages }}"})
			}
			w := createRequest(t, s.ChatHandler, api.ChatRequest{
				Model: "transport-model", Stream: new(false), Tools: tools, Format: json.RawMessage(tt.format),
				Messages: []api.Message{{Role: "user", Content: "Look up a fixture."}},
			})
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d: %s", w.Code, w.Body.String())
			}
			got := mock.CompletionRequest
			if tt.native {
				if len(mock.ChatRequest.Tools) != len(tools) || got.Prompt != "" {
					t.Fatal("native chat did not receive the original tools")
				}
				return
			}
			if got.Prompt == "" || string(got.Format) != tt.format {
				t.Fatalf("unexpected rendered completion request: %+v", got)
			}
			if want := tt.grammarPrefix != ""; (got.Grammar != "") != want {
				t.Fatalf("completion grammar present = %t, want %t", got.Grammar != "", want)
			}
			if tt.grammarPrefix != "" &&
				(!strings.Contains(got.Grammar, tt.grammarPrefix) || strings.Contains(got.Grammar, "lookup_fixture")) {
				t.Errorf("unexpected completion grammar %q", got.Grammar)
			}
		})
	}
}
