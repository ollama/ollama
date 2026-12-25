package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestNemoChonkParser(t *testing.T) {
	p := ParserForName("nemochonk")
	if p == nil || !p.HasToolSupport() || !p.HasThinkingSupport() {
		t.Fatal("nemochonk parser must support tools and thinking")
	}
	tools := []api.Tool{{Function: api.ToolFunction{Name: "get_weather"}}}
	p.Init(tools, nil, &api.ThinkValue{Value: "high"})

	var content, thinking string
	var calls []api.ToolCall
	// The model opens its own reasoning block; tags arrive split across chunks.
	for _, chunk := range []string{"[THI", "NK]Need the", " weather.[/TH", "INK]Let me check.", "[TOOL_CALLS]get_weather[AR", `GS]{"city": "Pa`, `ris"}`} {
		c, th, tc, err := p.Add(chunk, false)
		if err != nil {
			t.Fatal(err)
		}
		content += c
		thinking += th
		calls = append(calls, tc...)
	}
	if thinking != "Need the weather." {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "Let me check." {
		t.Errorf("content = %q", content)
	}
	if len(calls) != 1 || calls[0].Function.Name != "get_weather" {
		t.Fatalf("calls = %+v", calls)
	}
	if city, _ := calls[0].Function.Arguments.Get("city"); city != "Paris" {
		t.Errorf("city = %v", city)
	}
}

func TestNemoChonkParserAnswerWithoutReasoning(t *testing.T) {
	p := ParserForName("nemochonk")
	p.Init(nil, nil, nil)
	content, thinking, _, err := p.Add("Just an answer.", true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Just an answer." || thinking != "" {
		t.Errorf("content %q thinking %q", content, thinking)
	}
}

// Without tools, tool-call markup is text, whole or split.
func TestNemoChonkParserToolSyntaxWithoutTools(t *testing.T) {
	for _, text := range []string{"The tag is [TOOL_CALLS].", "Example: [TOOL_CALLS]weather[ARGS]{}"} {
		for split := range len(text) + 1 {
			p := ParserForName("nemochonk")
			p.Init(nil, nil, nil)
			first, _, calls1, err := p.Add(text[:split], false)
			if err != nil {
				t.Fatalf("%q split at %d: %v", text, split, err)
			}
			rest, _, calls2, err := p.Add(text[split:], true)
			if err != nil {
				t.Fatalf("%q split at %d: %v", text, split, err)
			}
			if got := first + rest; got != text || len(calls1)+len(calls2) != 0 {
				t.Errorf("%q split at %d: content %q, calls %v", text, split, got, append(calls1, calls2...))
			}
		}
	}
}

func nemoChonkParse(t *testing.T, chunks []string, setup func(Parser)) (string, string, []api.ToolCall) {
	t.Helper()
	p := ParserForName("nemochonk")
	p.Init([]api.Tool{{Function: api.ToolFunction{Name: "get_weather"}}}, nil, nil)
	if setup != nil {
		setup(p)
	}
	var content, thinking string
	var calls []api.ToolCall
	for i, chunk := range chunks {
		c, th, tc, err := p.Add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatal(err)
		}
		content += c
		thinking += th
		calls = append(calls, tc...)
	}
	return content, thinking, calls
}

func TestNemoChonkParserChunking(t *testing.T) {
	const out = "[THINK]plan[/THINK]checking[TOOL_CALLS]get_weather[ARGS]{}"
	for _, chunks := range [][]string{
		{out},
		{"[THINK]plan[/THINK]checking", "[TOOL_CALLS]get_weather[ARGS]{}"},
		strings.Split(out, ""),
	} {
		content, thinking, calls := nemoChonkParse(t, chunks, nil)
		if thinking != "plan" || content != "checking" || len(calls) != 1 || calls[0].Function.Name != "get_weather" {
			t.Errorf("%d chunks: content %q thinking %q calls %+v", len(chunks), content, thinking, calls)
		}
	}
}

func TestNemoChonkParserStructuredOutput(t *testing.T) {
	structured := func(p Parser) {
		p.(interface {
			StructuredOutputFrames(string) *model.StructuredOutputFrames
		}).StructuredOutputFrames("")
	}
	for _, body := range []string{`{"text":"[THINK]"}`, `{"text":"[TOOL_CALLS]x[ARGS]{}"}`, `{"text":"a [/THINK] b"}`} {
		for _, chunks := range [][]string{
			{"[THINK]reason[/THINK]" + body},
			strings.Split("[THINK]reason[/THINK]"+body, ""),
			{body},
		} {
			content, thinking, calls := nemoChonkParse(t, chunks, structured)
			wantThinking := ""
			if len(chunks) > 1 || strings.HasPrefix(chunks[0], "[THINK]") {
				wantThinking = "reason"
			}
			if content != body || thinking != wantThinking || len(calls) != 0 {
				t.Errorf("%q in %d chunks: content %q thinking %q calls %+v", body, len(chunks), content, thinking, calls)
			}
		}
	}
}

func TestNemoChonkParserWhitespaceAfterReasoning(t *testing.T) {
	for _, c := range []struct{ out, content string }{
		{"[THINK]plan[/THINK]\n\n  answer", "answer"},
		{"[THINK]plan[/THINK]\n\n- a\n  - b\n\n    code", "- a\n  - b\n\n    code"},
	} {
		for i := range len(c.out) + 1 {
			content, thinking, _ := nemoChonkParse(t, []string{c.out[:i], c.out[i:]}, nil)
			if content != c.content || thinking != "plan" {
				t.Errorf("split at %d: content %q thinking %q", i, content, thinking)
			}
		}
	}
}

func TestNemoChonkParserTruncatedToolCall(t *testing.T) {
	for _, out := range []string{"[TOOL_CALLS]get_weather", `[TOOL_CALLS]get_weather[ARGS]{"city": "Par`} {
		p := ParserForName("nemochonk")
		p.Init([]api.Tool{{Function: api.ToolFunction{Name: "get_weather"}}}, nil, nil)
		if _, _, calls, err := p.Add(out, true); err == nil || len(calls) != 0 {
			t.Errorf("%q: calls %v err %v", out, calls, err)
		}
	}
}
