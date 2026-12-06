package server

import (
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/types/model"
)

func TestChatToolCallTrace(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_TOOL_STRICT_LEVEL", "")
	createSafetensorsTestModel(t, "trace-model", model.ConfigV2{
		ModelFormat: "safetensors", Renderer: "qwen3.5", Parser: "qwen3.5",
		Capabilities: []string{"completion", "tools"},
	}, nil)
	server := newServerWithMockRunner(t, &mockRunner{CompletionResponse: llm.CompletionResponse{
		Content: "<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
		Done:    true, DoneReason: llm.DoneReasonStop, ConstrainedToolCalls: true,
	}})
	gin.SetMode(gin.TestMode)
	router := gin.New()
	router.POST("/v1/responses", middleware.ResponsesMiddleware(lookupThinking), server.ChatHandler)
	const body = `{"model":"trace-model","input":"private-prompt-marker","think":false,"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string","enum":["Paris","schema-marker"]}},"required":["city"]}}]}`
	for _, debug := range []string{"0", "1", "2"} {
		t.Run("OLLAMA_DEBUG="+debug, func(t *testing.T) {
			t.Setenv("OLLAMA_DEBUG", debug)
			out, err := os.CreateTemp(t.TempDir(), "trace")
			if err != nil {
				t.Fatal(err)
			}
			defer out.Close()
			previous := slog.Default()
			slog.SetDefault(logutil.NewLogger(out, envconfig.LogLevel()))
			t.Cleanup(func() { slog.SetDefault(previous) })

			response := httptest.NewRecorder()
			request := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
			request.Header.Set("User-Agent", "agent-fixture/1")
			router.ServeHTTP(response, request)
			if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), "function_call") {
				t.Fatalf("response = %d %s", response.Code, response.Body)
			}
			data, err := os.ReadFile(out.Name())
			if err != nil {
				t.Fatal(err)
			}
			log := string(data)
			if strings.Contains(log, "private-prompt-marker") {
				t.Fatal("chat prompt appeared in the log")
			}
			if debug != "2" {
				if strings.Contains(log, "schema-marker") || strings.Contains(log, "<parameter=city>") {
					t.Fatal("tool schema or generated call appeared without trace logging")
				}
				return
			}
			for _, want := range []string{"schema-marker", "route=/v1/responses", "user_agent=agent-fixture/1", "think=false", "last_role=user", "constrained=true", "done_reason=stop", "<parameter=city>"} {
				if !strings.Contains(log, want) {
					t.Errorf("trace is missing %q", want)
				}
			}
			_, fields, _ := strings.Cut(log, "tool_request=")
			id, _, _ := strings.Cut(fields, " ")
			if id == "" || strings.Count(log, "tool_request="+id) < 4 {
				t.Error("request, decoding, and parser records lack a shared ID")
			}
		})
	}
}

func TestPrepareChatToolGrammar(t *testing.T) {
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
	for _, tt := range []struct {
		name, renderer, parser, modelFormat, override, format, want string
		status                                                      int
	}{
		{"default Qwen", "qwen3.5", "qwen3.5", "safetensors", "", "", "", 0},
		{"default Qwen3.8", "qwen3.8", "qwen3.5", "safetensors", "", "", "", 0},
		{"default MiMo", "mimo-v2.6", "qwen3.5", "safetensors", "", "", "", 0},
		{"default LFM3 Omni", "lfm3-omni", "lfm3-omni", "safetensors", "", "", "", 0},
		{"default Gemma small", gemma4RendererSmall, "gemma4", "safetensors", "", "", "", 0},
		{"default Gemma large", gemma4RendererLarge, "gemma4", "safetensors", "", "", "", 0},
		{"explicit parameter", "qwen3.5", "qwen3.5", "safetensors", " PARAMETER ", "", "parameter", 0},
		{"other layout", "inkling2", "inkling2", "safetensors", "", "", "off", 0},
		{"explicit parameter with other layout", "inkling2", "inkling2", "safetensors", "parameter", "", "off", http.StatusBadRequest},
		{"incompatible parser", "qwen3.5", "qwen3-vl-instruct", "safetensors", "", "", "off", 0},
		{"GGUF", "qwen3.5", "qwen3.5", "gguf", "parameter", "", "off", 0},
		{"structured output", "qwen3.5", "qwen3.5", "safetensors", "parameter", `"json"`, "off", 0},
		{"off override", "qwen3.5", "qwen3.5", "safetensors", "off", "", "off", 0},
		{"function override", "qwen3.5", "qwen3.5", "safetensors", "function", "", "function", 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_TOOL_STRICT_LEVEL", tt.override)
			m := &Model{Config: model.ConfigV2{ModelFormat: tt.modelFormat, Renderer: tt.renderer, Parser: tt.parser}}
			parser := parsers.ParserForName(tt.parser)
			got, err := prepareChatToolGrammar(m, parser, tools, api.ChatRequest{Format: json.RawMessage(tt.format)})
			if tt.status != 0 {
				if got != nil || err == nil || err.StatusCode != tt.status {
					t.Fatalf("grammar = %+v, error = %v, want status %d", got, err, tt.status)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			if tt.want == "off" {
				if got != nil {
					t.Fatalf("expected no tool grammar, got %+v", got)
				}
			} else if got == nil || got.Level != tt.want {
				t.Fatalf("grammar = %+v, want configured level %q", got, tt.want)
			}
			if got, err := prepareChatToolGrammar(m, parser, nil, api.ChatRequest{}); got != nil || err != nil {
				t.Fatalf("no-tool request received grammar %+v and error %v", got, err)
			}
		})
	}
}

func TestPrepareChatToolGrammarUnrepresentableSchema(t *testing.T) {
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"display name":{"type":"string"}},"required":["display name"]}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: gemma4RendererSmall, Parser: "gemma4"}}
	parser := parsers.ParserForName("gemma4")
	for _, level := range []string{"", "parameter", "function"} {
		t.Run(level, func(t *testing.T) {
			t.Setenv("OLLAMA_TOOL_STRICT_LEVEL", level)
			grammar, err := prepareChatToolGrammar(m, parser, tools, api.ChatRequest{})
			switch level {
			case "parameter":
				if grammar != nil || err == nil || err.StatusCode != http.StatusBadRequest {
					t.Fatalf("explicit parameter grammar = %+v, error = %v", grammar, err)
				}
			case "function":
				if err != nil || grammar == nil || grammar.Level != "function" {
					t.Fatalf("function grammar = %+v, error = %v", grammar, err)
				}
			default:
				if grammar != nil || err != nil {
					t.Fatalf("automatic grammar = %+v, error = %v", grammar, err)
				}
			}
		})
	}
}
