package parsers

// Qwen4 answers into the prompt's open think block, closes it with the think
// close tag, and emits XML tool calls, so its body parser is the qwen3.5 one.
// These cases pin the exact body shape: no newline inside the think block and a
// tool call that abuts the content.

import (
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

const (
	qwen4TestThinkOpen  = "<" + "think" + ">"
	qwen4TestThinkClose = "<" + "/" + "think" + ">"
)

func qwen4TestTools() []api.Tool {
	return []api.Tool{
		tool("get_weather", map[string]api.ToolProperty{
			"city": {Type: api.PropertyType{"string"}},
		}),
		tool("set_uv_threshold", map[string]api.ToolProperty{
			"index": {Type: api.PropertyType{"integer"}},
		}),
	}
}

func TestQwen4ParserReferenceContinuationAtEverySplit(t *testing.T) {
	const continuation = "Need weather and UV for Montréal." +
		"</think>" +
		"I'll check both." +
		"<tool_call>\n<function=get_weather>\n<parameter=city>\nMontréal\n</parameter>\n</function>\n</tool_call>" +
		"<tool_call>\n<function=set_uv_threshold>\n<parameter=index>\n5\n</parameter>\n</function>\n</tool_call>"

	tools := qwen4TestTools()
	assertResult := func(t *testing.T, chunks []string) {
		t.Helper()
		var content, thinking strings.Builder
		var calls []api.ToolCall

		parser := ParserForName("qwen4")
		if parser == nil {
			t.Fatal("qwen4 parser is not registered")
		}
		parser.Init(tools, nil, &api.ThinkValue{Value: "high"})
		for i, chunk := range chunks {
			chunkContent, chunkThinking, chunkCalls, err := parser.Add(chunk, i == len(chunks)-1)
			if err != nil {
				t.Fatalf("chunk %d parse failed: %v", i, err)
			}
			content.WriteString(chunkContent)
			thinking.WriteString(chunkThinking)
			calls = append(calls, chunkCalls...)
		}

		if got, want := thinking.String(), "Need weather and UV for Montréal."; got != want {
			t.Fatalf("thinking = %q, want %q", got, want)
		}
		if got, want := content.String(), "I'll check both."; got != want {
			t.Fatalf("content = %q, want %q", got, want)
		}
		if len(calls) != 2 {
			t.Fatalf("tool calls = %d, want 2", len(calls))
		}
		if got, want := calls[0].Function.Name, "get_weather"; got != want {
			t.Fatalf("first tool name = %q, want %q", got, want)
		}
		if got, ok := calls[0].Function.Arguments.Get("city"); !ok || got != "Montréal" {
			t.Fatalf("city argument = %#v, %v; want %q, true", got, ok, "Montréal")
		}
		if got, want := calls[1].Function.Name, "set_uv_threshold"; got != want {
			t.Fatalf("second tool name = %q, want %q", got, want)
		}
		if got, ok := calls[1].Function.Arguments.Get("index"); !ok || got != 5 {
			t.Fatalf("index argument = %#v, %v; want 5, true", got, ok)
		}
	}

	for split := range len(continuation) + 1 {
		if !utf8.ValidString(continuation[:split]) || !utf8.ValidString(continuation[split:]) {
			continue
		}
		t.Run("split_"+strconv.Itoa(split), func(t *testing.T) {
			assertResult(t, []string{continuation[:split], continuation[split:]})
		})
	}

	var runeChunks []string
	for _, r := range continuation {
		runeChunks = append(runeChunks, string(r))
	}
	t.Run("one_rune_per_chunk", func(t *testing.T) {
		assertResult(t, runeChunks)
	})
}

func TestQwen4ParserThinkingOff(t *testing.T) {
	const continuation = "Answer directly." +
		"<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"

	parser := ParserForName("qwen4")
	parser.Init(qwen4TestTools(), nil, &api.ThinkValue{Value: false})
	content, thinking, calls, err := parser.Add(continuation, true)
	if err != nil {
		t.Fatal(err)
	}
	if thinking != "" {
		t.Fatalf("thinking = %q, want empty", thinking)
	}
	if want := "Answer directly."; content != want {
		t.Fatalf("content = %q, want %q", content, want)
	}
	if len(calls) != 1 {
		t.Fatalf("tool calls = %d, want 1", len(calls))
	}
	if got, ok := calls[0].Function.Arguments.Get("city"); !ok || got != "Paris" {
		t.Fatalf("city argument = %#v, %v; want %q, true", got, ok, "Paris")
	}
}

func TestQwen4ParserMalformedAndControlLikeContent(t *testing.T) {
	tests := []struct {
		name         string
		continuation string
		wantContent  string
		wantThinking string
	}{
		{
			name:         "ordinary control-like text",
			continuation: "Plan" + "</think>" + "ordinary <tool_calling> marker.",
			wantContent:  "ordinary <tool_calling> marker.",
			wantThinking: "Plan",
		},
		{
			name:         "truncated tool call",
			continuation: "Plan" + "</think>" + "Before<tool_call><function=get_weather>",
			wantContent:  "Before<tool_call><function=get_weather>",
			wantThinking: "Plan",
		},
		{
			// The prompt already opened thinking; a repeated open still parses.
			name:         "repeated think open",
			continuation: " " + qwen4TestThinkOpen + "Plan" + qwen4TestThinkClose + "Answer",
			wantContent:  "Answer",
			wantThinking: "Plan",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser := ParserForName("qwen4")
			parser.Init(nil, nil, &api.ThinkValue{Value: true})
			content, thinking, calls, err := parser.Add(tt.continuation, true)
			if err != nil {
				t.Fatal(err)
			}
			if content != tt.wantContent || thinking != tt.wantThinking || len(calls) != 0 {
				t.Fatalf("parsed content=%q thinking=%q calls=%d; want content=%q thinking=%q calls=0",
					content, thinking, len(calls), tt.wantContent, tt.wantThinking)
			}
		})
	}
}

func TestQwen4ParserCapabilities(t *testing.T) {
	parser := ParserForName("qwen4")
	if !parser.HasToolSupport() || !parser.HasThinkingSupport() {
		t.Fatal("qwen4 parser must support tools and thinking")
	}
	parser.Init(nil, nil, &api.ThinkValue{Value: true})
	if got := parser.ThinkingClose(); len(got) != 1 || got[0] != "</"+"think"+">" {
		t.Fatalf("ThinkingClose() = %v", got)
	}
}

func TestQwen4ParserQuotedThinkCloseMidReasoning(t *testing.T) {
	// #20440: while reasoning, the model can write out its own end-of-thinking
	// marker as an example. A close tag quoted inside inline code is text, not
	// the end of thinking, and must not leak into content.
	const quotedExample = "`" + qwen4TestThinkOpen + qwen4TestThinkClose + "`"
	const continuation = "The user asks about my markers. Qwen models use " + quotedExample +
		" to wrap reasoning. Anyway, moving on." + qwen4TestThinkClose + "Final answer."

	assertResult := func(t *testing.T, chunks []string) {
		t.Helper()
		var content, thinking strings.Builder
		parser := ParserForName("qwen4")
		if parser == nil {
			t.Fatal("qwen4 parser is not registered")
		}
		parser.Init(nil, nil, &api.ThinkValue{Value: true})
		for i, chunk := range chunks {
			chunkContent, chunkThinking, _, err := parser.Add(chunk, i == len(chunks)-1)
			if err != nil {
				t.Fatalf("chunk %d parse failed: %v", i, err)
			}
			content.WriteString(chunkContent)
			thinking.WriteString(chunkThinking)
		}

		wantThinking := "The user asks about my markers. Qwen models use " + quotedExample +
			" to wrap reasoning. Anyway, moving on."
		if got := thinking.String(); got != wantThinking {
			t.Fatalf("thinking = %q, want %q", got, wantThinking)
		}
		if got := content.String(); got != "Final answer." {
			t.Fatalf("content = %q, want %q", got, "Final answer.")
		}
	}

	assertResult(t, []string{continuation})

	// A chunk boundary inside the quoted close tag must not change the result.
	mid := len("The user asks about my markers. Qwen models use `" + qwen4TestThinkOpen + "</")
	assertResult(t, []string{continuation[:mid], continuation[mid:]})

	var runeChunks []string
	for _, r := range continuation {
		runeChunks = append(runeChunks, string(r))
	}
	assertResult(t, runeChunks)
}

func TestQwen4ParserQuotedThinkCloseInsideFencedCode(t *testing.T) {
	// A close tag inside a fenced code block is an example too; the fence's
	// backticks must not swallow the real close tag afterwards.
	const continuation = "Here is the shape I recall:\n```\n" + qwen4TestThinkOpen +
		"\nreasoning\n" + qwen4TestThinkClose + "\n```\nThat is the marker." +
		qwen4TestThinkClose + "Answer."

	parser := ParserForName("qwen4")
	if parser == nil {
		t.Fatal("qwen4 parser is not registered")
	}
	parser.Init(nil, nil, &api.ThinkValue{Value: true})
	content, thinking, _, err := parser.Add(continuation, true)
	if err != nil {
		t.Fatal(err)
	}

	wantThinking := "Here is the shape I recall:\n```\n" + qwen4TestThinkOpen +
		"\nreasoning\n" + qwen4TestThinkClose + "\n```\nThat is the marker."
	if thinking != wantThinking {
		t.Fatalf("thinking = %q, want %q", thinking, wantThinking)
	}
	if content != "Answer." {
		t.Fatalf("content = %q, want %q", content, "Answer.")
	}
}
