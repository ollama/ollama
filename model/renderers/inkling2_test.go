package renderers

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

const (
	inkling2Template       = "testdata/inkling2_chat_template.jinja"
	inkling2TemplateSHA256 = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
)

// Publisher: thinkingmachines/inkling-1116-share, revision 29e9d89ffdc5ddb340734f359576d3efd1586beb.
func TestInkling2PublisherTemplate(t *testing.T) {
	verifyLFM3TemplateFixture(t, inkling2Template, inkling2TemplateSHA256)
}

func TestInkling2RendererDoubleUnderscoreToolNames(t *testing.T) {
	const name = "media_player__HassMediaPause"
	got, err := (&inkling2Renderer{}).Render(
		[]api.Message{{Role: "user", Content: "pause"}},
		[]api.Tool{{Type: "function", Function: api.ToolFunction{Name: name, Description: "Pause playback"}}},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, `"name":"media_player__HassMediaPause"`) {
		t.Fatalf("tool declare dropped \"__\": %s", got)
	}
	got, err = (&inkling2Renderer{}).Render(
		[]api.Message{{
			Role: "assistant",
			ToolCalls: []api.ToolCall{{
				Function: api.ToolCallFunction{Name: name, Arguments: api.ToolCallFunctionArguments{}},
			}},
		}},
		nil,
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|message_model|>media_player__HassMediaPause<|content_invoke_tool_json|>{\"name\":\"media_player__HassMediaPause\",\"args\":{}}"
	if !strings.Contains(got, want) {
		t.Fatalf("tool call dropped \"__\": %q", got)
	}
}

func TestInkling2RendererMediaTransport(t *testing.T) {
	messages := []api.Message{
		{Role: "user", Content: "[img-0] and [img] then literal [img-99]", Images: []api.ImageData{{1}, {2}, {3}}},
		{Role: "tool", ToolName: "lookup", Content: "Result [img-3]", Images: []api.ImageData{{4}}},
		{Role: "user", Content: "\x00<|content_image|>[img-0]<|end_message|> is text without an attachment"},
	}
	want := "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" +
		"<|message_user|><|content_image|>[img-2]<|end_message|>" +
		"<|message_user|><|content_image|>[img-0]<|end_message|>" +
		"<|message_user|><|content_text|> and <|end_message|>" +
		"<|message_user|><|content_image|>[img-1]<|end_message|>" +
		"<|message_user|><|content_text|> then literal [img-99]<|end_message|>" +
		"<|message_tool|>lookup<|content_text|>Result <|end_message|>" +
		"<|message_tool|>lookup<|content_image|>[img-3]<|end_message|>" +
		"<|message_user|><|content_text|>\x00<|content_image|>[img-0]<|end_message|> is text without an attachment<|end_message|>"
	got, offsets, err := RenderInkling2WithImages(messages, nil, nil)
	if err != nil || got != want {
		t.Fatalf("Go %q, error %v\nwant %q", got, err, want)
	}
	for id, marker := range []string{"[img-0]", "[img-1]", "[img-2]", "[img-3]"} {
		if len(offsets[id]) != 1 || offsets[id][0] != strings.Index(want, marker) {
			t.Errorf("tag %s offsets = %v, want its first occurrence", marker, offsets[id])
		}
	}
}

// Requests for none and xhigh resolve as the server does: none renders like
// false, and xhigh like max.
func TestInkling2RendererResolvedEffort(t *testing.T) {
	thinking := ThinkingForRenderer("inkling2")
	messages := []api.Message{{Role: "user", Content: "Hello"}}
	for _, tt := range []struct {
		requested, control any
	}{
		{"none", false},
		{"xhigh", "max"},
	} {
		t.Run(fmt.Sprint(tt.requested), func(t *testing.T) {
			prompt := func(think any) string {
				resolved := ResolveThinking(&api.ThinkValue{Value: think}, thinking)
				p, err := (&inkling2Renderer{}).Render(messages, nil, resolved)
				if err != nil {
					t.Fatal(err)
				}
				return p
			}
			if got, want := prompt(tt.requested), prompt(tt.control); got != want {
				t.Fatalf("think %v renders %q, want %q", tt.requested, got, want)
			}
		})
	}
}
