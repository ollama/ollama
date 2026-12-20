package server

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

// phi4MiniTemplate is the published phi4-mini template (blob
// sha256:813f53fdc6e58d35bb1c3853c93266380e9ca918a993e8eab193e8ede5d3a603).
// Its tool call history omits the closing brace for each call and the comma
// between consecutive calls.
const phi4MiniTemplate = `{{- if or .System .Tools }}<|system|>{{ if .System }}{{ .System }}{{ end }}
{{- if .Tools }}{{ if not .System }}You are a helpful assistant with some tools.{{ end }}<|tool|>{{ .Tools }}<|/tool|><|end|>
{{- end }}
{{- end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if ne .Role "system" }}<|{{ .Role }}|>{{ .Content }}
{{- if .ToolCalls }}<|tool_call|>[{{ range .ToolCalls }}{"name":"{{ .Function.Name }}","arguments":{{ .Function.Arguments }}{{ end }}]<|/tool_call|>
{{- end }}
{{- if not $last }}<|end|>
{{- end }}
{{- if and (ne .Role "assistant") $last }}<|end|><|assistant|>{{ end }}
{{- end }}
{{- end }}`

const phi4MiniPublishedTemplateDigest = "sha256:813f53fdc6e58d35bb1c3853c93266380e9ca918a993e8eab193e8ede5d3a603"

func TestPhi4MiniToolCallHistoryRendersValidJSON(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	if got := fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(phi4MiniTemplate))); got != phi4MiniPublishedTemplateDigest {
		t.Fatalf("test fixture digest = %s, want %s", got, phi4MiniPublishedTemplateDigest)
	}

	s := newServerWithMockRunner(t, &mockRunner{})
	createMinimalGGUFModel(t, s, "phi4-mini", nil, phi4MiniTemplate, nil)

	arguments := func(city string) api.ToolCallFunctionArguments {
		args := api.NewToolCallFunctionArguments()
		args.Set("city", city)
		return args
	}

	tests := []struct {
		name  string
		calls []api.ToolCall
		want  string
	}{
		{
			name: "single tool call",
			calls: []api.ToolCall{{
				Function: api.ToolCallFunction{Name: "get_weather", Arguments: arguments("Tokyo")},
			}},
			want: `[{"name":"get_weather","arguments":{"city":"Tokyo"}}]`,
		},
		{
			name: "multiple tool calls",
			calls: []api.ToolCall{
				{Function: api.ToolCallFunction{Name: "get_weather", Arguments: arguments("Tokyo")}},
				{Function: api.ToolCallFunction{Name: "get_weather", Arguments: arguments("Osaka")}},
			},
			want: `[{"name":"get_weather","arguments":{"city":"Tokyo"}},{"name":"get_weather","arguments":{"city":"Osaka"}}]`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := createRequest(t, s.ChatHandler, api.ChatRequest{
				Model:           "phi4-mini",
				Stream:          &stream,
				DebugRenderOnly: true,
				Messages: []api.Message{
					{Role: "user", Content: "What is the weather in Tokyo?"},
					{Role: "assistant", ToolCalls: tt.calls},
					{Role: "tool", Content: `{"temp_c": 18, "condition": "sunny"}`},
				},
				Tools: []api.Tool{{
					Type: "function",
					Function: api.ToolFunction{
						Name:        "get_weather",
						Description: "Get current weather for a city",
					},
				}},
			})
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d: %s", w.Code, http.StatusOK, w.Body.String())
			}

			var resp api.ChatResponse
			if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
				t.Fatal(err)
			}
			if resp.DebugInfo == nil {
				t.Fatal("missing debug info")
			}

			rendered := resp.DebugInfo.RenderedTemplate
			const open, close = "<|tool_call|>", "<|/tool_call|>"
			start := strings.Index(rendered, open)
			end := strings.Index(rendered, close)
			if start < 0 || end < 0 || end < start {
				t.Fatalf("tool call block not found in rendered template:\n%s", rendered)
			}
			got := rendered[start+len(open) : end]
			if got != tt.want {
				t.Errorf("tool call JSON = %s, want %s", got, tt.want)
			}

			var calls []struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			}
			if err := json.Unmarshal([]byte(got), &calls); err != nil {
				t.Fatalf("tool call history is not valid JSON: %v\ngot: %s", err, got)
			}
			if len(calls) != len(tt.calls) {
				t.Fatalf("parsed %d tool calls, want %d", len(calls), len(tt.calls))
			}
		})
	}
}
