package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwenToolArgumentLineEndings(t *testing.T) {
	const function = "preview"
	const parameter = "text"
	tools := []api.Tool{tool(function, map[string]api.ToolProperty{
		parameter: {Type: api.PropertyType{"string"}},
	})}
	lastMessage := &api.Message{Role: "assistant", Content: "Preview:"}
	tests := []struct {
		name string
		raw  string
		want string
	}{
		{"lf", "first\nsecond", "first\nsecond"},
		{"cr", "first\rsecond", "first\rsecond"},
		{"crlf", "first\r\nsecond", "first\r\nsecond"},
		{"mixed", "first\rsecond\r\nthird\nfourth", "first\rsecond\r\nthird\nfourth"},
		{"lf framing", "\nfirst\n", "first"},
		{"cr framing", "\rfirst\r", "first"},
		{"crlf framing", "\r\nfirst\r\n", "first"},
		{"one framing line", "\r\n\r\nfirst\r\n\r\n", "\r\nfirst\r\n"},
		{"escaped text", "保留\tA &amp; <draft> café", "保留\tA &amp; <draft> café"},
	}
	for _, name := range []string{"qwen3-coder", "qwen3.5"} {
		t.Run(name, func(t *testing.T) {
			for _, tc := range tests {
				t.Run(tc.name, func(t *testing.T) {
					input := "<tool_call><function=" + function + "><parameter=" + parameter + ">" +
						tc.raw + "</parameter></function></tool_call>"
					for _, stream := range []struct {
						name string
						size int
					}{{"whole", len(input)}, {"bytewise", 1}} {
						t.Run(stream.name, func(t *testing.T) {
							parser := ParserForName(name)
							parser.Init(tools, lastMessage, nil)

							var calls []api.ToolCall
							for start := 0; start < len(input); start += stream.size {
								end := min(start+stream.size, len(input))
								_, _, next, err := parser.Add(input[start:end], end == len(input))
								if err != nil {
									t.Fatal(err)
								}
								calls = append(calls, next...)
							}
							if len(calls) != 1 || calls[0].Function.Name != function {
								t.Fatalf("expected one %s call, got %#v", function, calls)
							}
							got, ok := calls[0].Function.Arguments.Get(parameter)
							if !ok || got != tc.want {
								t.Errorf("argument %s = %q, want %q", parameter, got, tc.want)
							}
						})
					}
				})
			}
		})
	}
}
