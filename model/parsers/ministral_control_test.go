package parsers

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestMinistralToolArgumentsWithRawControls(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  string
	}{
		{"tab", "{\"text\":\"before\tafter\"}", "before\tafter"},
		{"line break", "{\"text\":\"a\nb\rc\"}", "a\nb\rc"},
		{"escaped quotes and tab", "{\"text\":\"say \\\"hi\\\"\tend\"}", "say \"hi\"\tend"},
		{"escaped backslash and tab", "{\"text\":\"path\\\\\tend\"}", "path\\\tend"},
		{"unicode and tab", "{\"text\":\"日本\t語\"}", "日本\t語"},
		{"nul", "{\"text\":\"a\x00b\"}", "a\x00b"},
		{"existing escapes", `{"text":"escaped\\t and \"quote\""}`, `escaped\t and "quote"`},
		{"outside whitespace", "{\n\t\"text\":\"ok\"\n}", "ok"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			input := "[TOOL_CALLS]edit[ARGS]" + tt.input
			for split := 0; split <= len(input); split++ {
				t.Run(fmt.Sprint(split), func(t *testing.T) {
					p := &MinistralParser{}
					p.Init([]api.Tool{{Function: api.ToolFunction{Name: "edit"}}}, nil, nil)
					_, _, first, err := p.Add(input[:split], false)
					if err != nil {
						t.Fatal(err)
					}
					_, _, second, err := p.Add(input[split:], true)
					if err != nil {
						t.Fatal(err)
					}
					calls := append(first, second...)
					if len(calls) != 1 {
						t.Fatalf("got %d tool calls, want 1", len(calls))
					}
					got, ok := calls[0].Function.Arguments.Get("text")
					if !ok || got != tt.want {
						t.Fatalf("got text %q, want %q", got, tt.want)
					}
				})
			}
		})
	}
}

func TestMinistralToolArgumentsStillRejectInvalidJSON(t *testing.T) {
	for _, input := range []string{"{\"text\":1\x01}", "{\"text\":\"bad\\\tvalue\"}", "{\"text\":\"bad\\q\tvalue\"}"} {
		p := &MinistralParser{}
		p.Init([]api.Tool{{Function: api.ToolFunction{Name: "edit"}}}, nil, nil)
		if _, _, _, err := p.Add("[TOOL_CALLS]edit[ARGS]"+input, true); err == nil {
			t.Fatalf("accepted invalid JSON %q", input)
		}
	}
}
