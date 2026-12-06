package parsers

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func BenchmarkQwenStreamScaling(b *testing.B) {
	const fragment = "Synthetic Unicode: Привет мир. abcdef0123456789"
	const padding = " \t \t \t \t \t \t \t \t "
	for _, mode := range []string{"text", "thinking", "tool", "whitespace", "thinking-whitespace"} {
		for _, size := range []int{1024, 2048, 4096} {
			b.Run(fmt.Sprintf("%s/%d", mode, size), func(b *testing.B) {
				expected := strings.Repeat(fragment, size)
				withPadding := mode == "whitespace" || mode == "thinking-whitespace"
				withThinking := mode == "thinking" || mode == "thinking-whitespace"
				if mode == "whitespace" {
					expected = strings.Repeat(padding, size) + "OK"
				} else if mode == "thinking-whitespace" {
					expected = strings.Repeat(padding, size) + "Reason"
				}
				for b.Loop() {
					parser := ParserForName("qwen4")
					parser.Init(qwen4TestTools(), nil, &api.ThinkValue{Value: withThinking})
					var content, thinking strings.Builder
					var calls []api.ToolCall
					add := func(chunk string, done bool) {
						gotContent, gotThinking, gotCalls, err := parser.Add(chunk, done)
						if err != nil {
							b.Fatal(err)
						}
						content.WriteString(gotContent)
						thinking.WriteString(gotThinking)
						calls = append(calls, gotCalls...)
					}
					switch mode {
					case "tool":
						add("<tool_call>\n<function=get_weather>\n<parameter=city>\n", false)
					}
					for i := 0; i < size; i++ {
						if withPadding {
							add(padding, false)
						} else {
							add(fragment, false)
						}
					}
					switch mode {
					case "tool":
						add("\n</parameter>\n</function>\n</tool_call>", true)
						if len(calls) != 1 {
							b.Fatalf("expected one tool call, got %d", len(calls))
						}
						got, ok := calls[0].Function.Arguments.Get("city")
						if !ok || got != expected {
							b.Fatal("tool argument changed")
						}
					case "thinking", "thinking-whitespace":
						if mode == "thinking-whitespace" {
							add("Reason", false)
						}
						add("</think>OK", true)
						if thinking.String() != expected || content.String() != "OK" {
							b.Fatal("thinking or content changed")
						}
					default:
						if mode == "whitespace" {
							add("OK", true)
						} else {
							add("", true)
						}
						if content.String() != expected {
							b.Fatal("content changed")
						}
					}
				}
			})
		}
	}
}

func TestQwenStreamScalingBoundaries(t *testing.T) {
	const padding = " \t \u00a0 "
	const toolPrefix = "<tool_call>\n<function=get_weather>\n<parameter=city>\n"
	const toolSuffix = "\n</parameter>\n</function>\n"
	expected := strings.Repeat("Montréal ", 4096) + "final"
	parser := ParserForName("qwen4")
	parser.Init(qwen4TestTools(), nil, &api.ThinkValue{Value: true})
	var content, thinking strings.Builder
	var calls []api.ToolCall
	add := func(chunk string, done bool) {
		t.Helper()
		gotContent, gotThinking, gotCalls, err := parser.Add(chunk, done)
		if err != nil {
			t.Fatal(err)
		}
		content.WriteString(gotContent)
		thinking.WriteString(gotThinking)
		calls = append(calls, gotCalls...)
	}
	add("Reason", false)
	for range 1024 {
		add(padding, false)
	}
	add("</th", false)
	add("ink>Answer", false)
	for range 1024 {
		add(padding, false)
	}
	add(toolPrefix[:5], false)
	add(toolPrefix[5:], false)
	for range 4096 {
		add("Montréal ", false)
	}
	add("final"+toolSuffix, false)
	for _, r := range "</tool_call>" {
		add(string(r), false)
	}
	add("After", true)
	if thinking.String() != "Reason" ||
		content.String() != "AnswerAfter" || len(calls) != 1 || calls[0].Function.Name != "get_weather" {
		t.Fatalf("thinking bytes=%d, visible content=%q, tool calls=%d", thinking.Len(), content.String(), len(calls))
	}
	if got, ok := calls[0].Function.Arguments.Get("city"); !ok || got != expected {
		t.Fatal("tool argument changed across the split delimiter")
	}
}
