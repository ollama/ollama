package renderers

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestToolNumbersInPrompt(t *testing.T) {
	tool := api.Tool{Type: "function", Function: api.ToolFunction{Name: "lookup"}}
	tool.Function.Parameters.Type = "object"
	tool.Function.Parameters.Properties = propsMap(`{"start":{"type":"number","maximum":2.00000000000000001}}`)
	call := api.ToolCall{Function: api.ToolCallFunction{
		Name:      "lookup",
		Arguments: args(`{"start":1.99999999999999999,"items":[9007199254740993.0,1e-400,1e400]}`),
	}}
	messages := []api.Message{{Role: "user", Content: "Look up."}, {Role: "assistant", ToolCalls: []api.ToolCall{call}}}
	for _, r := range []Renderer{
		&RippleRenderer{}, &FlintRenderer{}, &GlimmerRenderer{}, &GLM47Renderer{}, &glm53Renderer{},
		&inkling2Renderer{}, &mimoRenderer{}, &NemoChonkRenderer{}, &qwen4Renderer{},
	} {
		got, err := r.Render(messages, []api.Tool{tool}, nil)
		if err != nil {
			t.Errorf("%T: %v", r, err)
			continue
		}
		for _, want := range []string{"2.00000000000000001", "1.99999999999999999", "9007199254740993.0", "1e-400", "1e400"} {
			if !strings.Contains(got, want) {
				t.Errorf("%T lost %s", r, want)
			}
		}
	}
}

func TestNemotronRawToolNumbers(t *testing.T) {
	raw := json.RawMessage(`{"id":9007199254740993,"start":1.99999999999999999}`)
	got := (&Nemotron3NanoRenderer{}).formatArgValue(raw)
	if want := `{"id": 9007199254740993, "start": 1.99999999999999999}`; got != want {
		t.Errorf("got %s, want %s", got, want)
	}
}

// These renderers use different tool-call syntax, but each must retain the
// distinction between JSON integers and decimals in a decoded API request.
func TestDecodedToolArgumentNumbersAcrossRenderers(t *testing.T) {
	const request = `{"role":"assistant","tool_calls":[{"function":{"name":"calculate","arguments":{"count":1,"ratio":1.0,"large":9007199254740993,"edited":{"id":9007199254740993}}}}]}`
	var message api.Message
	if err := json.Unmarshal([]byte(request), &message); err != nil {
		t.Fatal(err)
	}
	// This edit used to be mistaken for rounding and undone during rendering.
	edited, _ := message.ToolCalls[0].Function.Arguments.Get("edited")
	edited.(map[string]any)["id"] = float64(9007199254740992)

	for _, tc := range []struct {
		name     string
		renderer Renderer
		want     []string
	}{
		{"Flint", &FlintRenderer{}, []string{
			"<arg_key>count</arg_key><arg_value>1</arg_value>",
			"<arg_key>ratio</arg_key><arg_value>1.0</arg_value>",
			"<arg_key>large</arg_key><arg_value>9007199254740993</arg_value>",
		}},
		{"Laguna", &LagunaV8Renderer{}, []string{
			"<arg_key>count</arg_key><arg_value>1</arg_value>",
			"<arg_key>ratio</arg_key><arg_value>1.0</arg_value>",
			"<arg_key>large</arg_key><arg_value>9007199254740993</arg_value>",
		}},
		{"Qwen3.8", newQwen38Renderer(), []string{
			"<parameter=count>\n1\n</parameter>",
			"<parameter=ratio>\n1.0\n</parameter>",
			"<parameter=large>\n9007199254740993\n</parameter>",
		}},
		{"Glimmer", &GlimmerRenderer{}, []string{
			"<atem:parameter name=\"count\">1</atem:parameter>",
			"<atem:parameter name=\"ratio\">1.0</atem:parameter>",
			"<atem:parameter name=\"large\">9007199254740993</atem:parameter>",
		}},
		{"Gemma4", &Gemma4Renderer{}, []string{
			"count:1", "ratio:1.0", "large:9007199254740993",
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.renderer.Render([]api.Message{{Role: "user", Content: "Calculate."}, message}, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, want := range append(tc.want, "9007199254740992") {
				if !strings.Contains(got, want) {
					t.Errorf("rendered tool call lacks %q: %q", want, got)
				}
			}
		})
	}
}
