package parsers

import (
	"fmt"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestJSONToolDelimiterInArgument(t *testing.T) {
	tests := []struct {
		parser      string
		open        string
		body        string
		close       string
		thinking    string
		thinkingEnd string
	}{
		{
			parser: "qwen3-vl-instruct",
			open:   "<tool_call>",
			body:   `{"name":%q,"arguments":{"text":%s}}`,
			close:  "</tool_call>",
		},
		{
			parser:      "qwen3-vl-thinking",
			open:        "<tool_call>",
			body:        `{"name":%q,"arguments":{"text":%s}}`,
			close:       "</tool_call>",
			thinking:    "Plan.",
			thinkingEnd: "</think>",
		},
		{
			parser: "cohere",
			open:   "<|START_ACTION|>",
			body:   `[{"tool_call_id":"0","tool_name":%q,"parameters":{"text":%s}}]`,
			close:  "<|END_ACTION|>",
		},
	}
	for _, tt := range tests {
		t.Run(tt.parser, func(t *testing.T) {
			wantValue := `before "雪" ` + tt.close + ` after \` + tt.close + `\`
			first := tt.open + fmt.Sprintf(tt.body, "say", strconv.Quote(wantValue)) + tt.close
			second := tt.open + fmt.Sprintf(tt.body, "echo", strconv.Quote("second")) + tt.close
			input := tt.thinking + tt.thinkingEnd + first + second + "Tail."
			check := func(chunks []string) error {
				p := ParserForName(tt.parser)
				p.Init(nil, nil, &api.ThinkValue{Value: tt.thinking != ""})
				var content, thinking strings.Builder
				var calls []api.ToolCall
				for i, chunk := range chunks {
					c, th, parsed, err := p.Add(chunk, i == len(chunks)-1)
					if err != nil {
						return err
					}
					content.WriteString(c)
					thinking.WriteString(th)
					calls = append(calls, parsed...)
				}
				if content.String() != "Tail." || thinking.String() != tt.thinking || len(calls) != 2 {
					return fmt.Errorf("content=%q thinking=%q calls=%d", content.String(), thinking.String(), len(calls))
				}
				for i, wantName := range []string{"say", "echo"} {
					call := calls[i].Function
					got, _ := call.Arguments.Get("text")
					wantText := []string{wantValue, "second"}[i]
					if call.Index != i || call.Name != wantName || got != wantText {
						return fmt.Errorf("call %d has name %q, index %d, text %#v, want %q, %d, %q",
							i, call.Name, call.Index, got, wantName, i, wantText)
					}
				}
				return nil
			}
			for split := 0; split <= len(input); split++ {
				if err := check([]string{input[:split], input[split:]}); err != nil {
					t.Fatalf("split at byte %d: %v", split, err)
				}
			}
			chunks := make([]string, len(input)+1)
			for i := range len(input) {
				chunks[i] = input[i : i+1]
			}
			if err := check(chunks); err != nil {
				t.Fatalf("one byte at a time: %v", err)
			}
		})
	}
}

func TestUnbalancedQuoteAtToolEOF(t *testing.T) {
	t.Run("qwen3-vl", func(t *testing.T) {
		for _, tail := range []string{"Tail.", `A 3/4" bolt.`} {
			p := ParserForName("qwen3-vl-instruct")
			p.Init(nil, nil, nil)
			if _, _, calls, err := p.Add(`<tool_call>{"name":"say","arguments":{"text":"a"b"}}</tool_call>`+tail, false); err != nil || len(calls) != 0 {
				t.Fatalf("before EOF, tail %q: calls=%v error=%v", tail, calls, err)
			}
			if _, _, calls, err := p.Add("", true); err == nil || len(calls) != 0 {
				t.Fatalf("at EOF, tail %q: calls=%v error=%v", tail, calls, err)
			}
		}
	})

	const malformed = `[{"tool_call_id":"0","tool_name":"say","parameters":{"text":"a"b"}}]<|END_ACTION|>`
	for _, tt := range []struct {
		name   string
		tail   string
		next   string
		done   bool
		nCalls int
	}{
		{"cohere at EOF", "Tail.", "", true, 0},
		{"cohere at EOF with later quote", `A 3/4" bolt.`, "", true, 0},
		{"cohere before a valid action", `A 3/4" bolt.`, `<|START_ACTION|>[{"tool_call_id":"1","tool_name":"next","parameters":{}}]<|END_ACTION|>`, false, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := ParserForName("cohere")
			p.Init(nil, nil, &api.ThinkValue{Value: false})
			if _, _, calls, err := p.Add("<|START_ACTION|>", false); err != nil || len(calls) != 0 {
				t.Fatalf("opening block: calls=%v error=%v", calls, err)
			}
			content, _, calls, err := p.Add(malformed+"<|START_TEXT|>"+tt.tail+"<|END_TEXT|>"+tt.next, tt.done)
			if err != nil || len(calls) != tt.nCalls || content != tt.tail {
				t.Fatalf("content=%q calls=%v error=%v", content, calls, err)
			}
			if len(calls) == 1 && calls[0].Function.Name != "next" {
				t.Fatalf("call=%+v, want next", calls[0])
			}
		})
	}
	t.Run("cohere preserves complete objects in a malformed array", func(t *testing.T) {
		p := ParserForName("cohere")
		p.Init(nil, nil, &api.ThinkValue{Value: false})
		if _, _, calls, err := p.Add("<|START_ACTION|>", false); err != nil || len(calls) != 0 {
			t.Fatalf("opening block: calls=%v error=%v", calls, err)
		}
		const want = "literal ]<|END_ACTION|><|START_TEXT|> markup"
		input := `[{"tool_call_id":"0","tool_name":"say","parameters":{"text":` + strconv.Quote(want) +
			`}}{"tool_call_id":"1","tool_name":"next","parameters":{}}]<|END_ACTION|>`
		content, _, calls, err := p.Add(input, true)
		if err != nil || len(calls) != 2 || content != "" {
			t.Fatalf("content=%q calls=%v error=%v", content, calls, err)
		}
		if text, _ := calls[0].Function.Arguments.Get("text"); text != want || calls[1].Function.Name != "next" {
			t.Fatalf("first text=%#v, second call=%+v", text, calls[1])
		}
	})
}
