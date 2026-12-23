package renderers

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// Publisher revision e1a4fc2f5a3efc1f167d4146ce521a2ecf64c48a, SHA-256
// ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3.
const glimmer15Template = "testdata/glimmer15_chat_template.jinja"

func TestGlimmer15Reasoning(t *testing.T) {
	const name = "glimmer-1.5"
	if LeadingBOSForRenderer(name) != glimmerRefBOS {
		t.Fatal("missing Glimmer 1.5 renderer or BOS")
	}
	for _, tc := range []struct {
		value    any
		strength string
	}{
		{nil, "512"}, {true, "512"}, {false, "512"}, {"low", "8"}, {"medium", "32"}, {"high", "256"}, {"xhigh", "512"},
	} {
		var think *api.ThinkValue
		if tc.value != nil {
			think = &api.ThinkValue{Value: tc.value}
		}
		think = ResolveThinking(think, ThinkingForRenderer(name))
		prompt, err := RenderWithRenderer(name, []api.Message{{Role: "user", Content: "Hello"}}, nil, think)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(prompt, "Reasoning strength: "+tc.strength+".") {
			t.Errorf("think=%v: %q", tc.value, prompt)
		}
	}
}

func TestGlimmer15UnpositionedImageTags(t *testing.T) {
	// String-only consumers don't have TagOffsets. Only the attached image
	// may produce a transport marker, even if other messages mention it.
	r := GlimmerRenderer{useImgTags: true, v15: true}
	messages := []api.Message{
		{Role: "user", Content: "explain [img-file]", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "checking [img-0] [img-1]", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "inspect"}}}},
		{Role: "tool", ToolName: "inspect", Content: "result [img-0]"},
	}
	prompt, err := r.Render(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(prompt, "[img-0] explain [img-file]") || strings.Count(prompt, "[img-0]") != 1 || strings.Contains(prompt, "[img-1]") {
		t.Fatalf("unexpected markers: %q", prompt)
	}
	messages[0].Images = nil
	text, err := r.Render(messages, nil, nil)
	if err != nil || !strings.Contains(text, messages[1].Content) || !strings.Contains(text, messages[2].Content) {
		t.Fatalf("text-only replay changed: %q, %v", text, err)
	}
}

func TestGlimmer15ToolParameters(t *testing.T) {
	const empty = `{"type": "object", "properties": {}, "additionalProperties": false}`
	for _, tc := range []struct{ name, fields, want string }{
		{"omitted", ``, empty},
		{"empty", `, "parameters": {}`, empty},
		{"explicit object", `, "parameters": {"type":"object","properties":{}}`, empty},
		{"type only", `, "parameters": {"type":"object"}`, `{"type": "object", "additionalProperties": false}`},
		{"explicit additional", `, "parameters": {"additionalProperties":true}`, `{"additionalProperties": true}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := json.RawMessage(`[{"type":"function","function":{"name":"ping"` + tc.fields + `}}]`)
			var tools []api.Tool
			if err := json.Unmarshal(raw, &tools); err != nil {
				t.Fatal(err)
			}
			msgs := []api.Message{{Role: "user", Content: "ping"}}
			r := GlimmerRenderer{v15: true, currentDate: glimmerRefCurrentDate}
			got, err := r.Render(msgs, tools, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(got, `"parameters": `+tc.want+`}`) {
				t.Errorf("expected parameters %s in %q", tc.want, got)
			}
			if os.Getenv("VERIFY_JINJA2") != "" {
				// The typed API marshals absent fields as zero values. Give Jinja the original request.
				want := renderGlimmerTemplate(t, glimmer15Template, "reasoning_effort", glimmerMessagesForJinja(msgs), raw, nil)
				if got != want {
					t.Errorf("got %q\nwant %q", got, want)
				}
			}
		})
	}
}

func TestGlimmer15MatchesJinja2(t *testing.T) {
	if os.Getenv("VERIFY_JINJA2") == "" {
		t.Skip("set VERIFY_JINJA2=1 for publisher comparisons")
	}
	weather := glimmerReferenceWeatherTool()
	other := glimmerReferenceWeatherTool()
	other.Function.Name = "geo.lookup"
	other.Function.Description = "Look up <image> \"cities\" <|eot|>"
	other.Function.Parameters.Extra = map[string]any{"additionalProperties": true}
	args := api.NewToolCallFunctionArguments()
	args.Set("city", "San <|eom|> Francisco")
	args.Set("a&\"b", []any{1, true, "<video>"})
	args.Set("optional", nil)
	args.Set("flag", false)
	args.Set("number", 42)
	args.Set("nested", map[string]any{"ok": true})
	call := api.ToolCall{ID: "id1", Function: api.ToolCallFunction{Name: "get_weather", Arguments: args}}
	second := api.ToolCall{ID: "id2", Function: api.ToolCallFunction{Name: "geo.lookup", Arguments: api.NewToolCallFunctionArguments()}}
	user := api.Message{Role: "user", Content: "Hello <|eot|> <image><video> <|"}
	assistant := api.Message{Role: "assistant", Thinking: "Check <|x|>", Content: "Looking up.", ToolCalls: []api.ToolCall{call, second}}
	for _, tc := range []struct {
		name     string
		messages []api.Message
		tools    []api.Tool
		effort   string
	}{
		{"default", []api.Message{user}, nil, ""},
		{"custom", []api.Message{{Role: "system", Content: "Help <|eot|>"}, user, {Role: "assistant", Thinking: "done", Content: "Hello"}, {Role: "system", Content: "More"}, user}, nil, "low"},
		{"override", []api.Message{{Role: "developer", Content: "Reasoning effort: 32."}, user}, nil, "high"},
		{"images", []api.Message{{Role: "system", Images: []api.ImageData{{1}}}, {Role: "user", Images: []api.ImageData{{2}, {3}}, Content: "Describe <image>"}}, nil, "medium"},
		{"tools", []api.Message{user}, []api.Tool{weather, other}, "xhigh"},
		{"parallel results", []api.Message{user, assistant, {Role: "tool", ToolCallID: "id1", Content: "sun <|eom|>"}, {Role: "tool", ToolName: "geo.lookup", Content: "map", Images: []api.ImageData{{4}}}}, []api.Tool{weather, other}, "low"},
		{"adjacent calls", []api.Message{user, {Role: "assistant", ToolCalls: []api.ToolCall{call}}, {Role: "assistant", ToolCalls: []api.ToolCall{second}}, {Role: "tool", ToolName: "a\n&\"b", Content: "data"}}, []api.Tool{weather}, "high"},
		{"thinking only", []api.Message{{Role: "system"}, user, {Role: "assistant", Thinking: "working"}}, nil, ""},
		{"empty answer", []api.Message{user, {Role: "assistant"}, user}, nil, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var effort any
			var think *api.ThinkValue
			if tc.effort != "" {
				effort = tc.effort
				think = &api.ThinkValue{Value: tc.effort}
			}
			want := renderGlimmerTemplate(t, glimmer15Template, "reasoning_effort", glimmerMessagesForJinja(tc.messages), tc.tools, effort)
			r, ok := rendererForName("glimmer-1.5").(*GlimmerRenderer)
			if !ok {
				t.Fatal("Glimmer 1.5 renderer missing")
			}
			r.currentDate = glimmerRefCurrentDate
			got, err := r.Render(tc.messages, tc.tools, think)
			if err != nil {
				t.Fatal(err)
			}
			if got != want {
				t.Fatalf("got %q\nwant %q", got, want)
			}
		})
	}
}
