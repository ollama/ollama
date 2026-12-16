package renderers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestMarshalJSONDoesNotEscapeHTML(t *testing.T) {
	tests := []struct {
		name  string
		input any
		want  string
	}{
		{"html characters", map[string]any{"cmd": "cd src && make > out.log < in"}, `{"cmd":"cd src && make > out.log < in"}`},
		{"line separators", "a\u2028b\u2029c", "\"a\u2028b\u2029c\""},
		{"literal escape text", `\u003c`, `"\\u003c"`},
		{"escaped backslash before html", `\<`, `"\\<"`},
		{"other escapes kept", "q\"\n\x01", `"q\"\n\u0001"`},
		{"nested ordered map", testPropsMap(map[string]api.ToolProperty{"a": {Description: "x < y & z"}}), `{"a":{"description":"x < y & z"}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := marshalJSON(tt.input)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tt.want {
				t.Errorf("marshalJSON() = %s, want %s", got, tt.want)
			}
		})
	}

	got, err := marshalWithSpaces(map[string]any{"cmd": "a && b"})
	if err != nil {
		t.Fatal(err)
	}
	if want := `{"cmd": "a && b"}`; string(got) != want {
		t.Errorf("marshalWithSpaces() = %s, want %s", got, want)
	}
}

// Chat templates render JSON with tojson, which writes <, > and & as is. The
// prompt must not contain encoding/json's HTML escapes instead: they differ
// from what the model was trained on, and a tool call the model wrote as
// "a && b" no longer matches its cached tokens once history is re-rendered.
func TestRenderersDoNotHTMLEscapeJSON(t *testing.T) {
	tool := api.Tool{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "shell",
			Description: "Run <cmd> & return stdout -> text",
			Parameters: api.ToolFunctionParameters{
				Type: "object",
				Properties: testPropsMap(map[string]api.ToolProperty{
					"cmd":  {Type: api.PropertyType{"string"}, Description: "e.g. a && b"},
					"tags": {Type: api.PropertyType{"array"}, Items: map[string]any{"type": "string"}},
				}),
			},
		},
	}
	args := api.NewToolCallFunctionArguments()
	args.Set("cmd", "cd src && make > out.log")
	args.Set("tags", []any{"<a>"})
	msgs := []api.Message{
		{Role: "user", Content: "build it"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "shell", Arguments: args}}}},
		{Role: "tool", Content: "ok"},
	}

	for _, name := range []string{"qwen3.5", "qwen3-vl-instruct", "qwen3-vl-thinking", "qwen3-coder", "glm-4.7", "glm-ocr", "deepseek3.1", "olmo3", "laguna", "cohere"} {
		t.Run(name, func(t *testing.T) {
			got, err := RenderWithRenderer(name, msgs, []api.Tool{tool}, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, escape := range []string{`\u003c`, `\u003e`, `\u0026`} {
				if strings.Contains(got, escape) {
					t.Errorf("prompt contains %s:\n%s", escape, got)
				}
			}
		})
	}
}
