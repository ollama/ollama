package parsers

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwen35ParserKeepsCompleteToolExampleInThinking(t *testing.T) {
	const example = "Example: <tool_call><function=example_label></function></tool_call>"
	const input = example + "</think><tool_call><function=record_label></function></tool_call>"
	tools := []api.Tool{
		{Function: api.ToolFunction{Name: "example_label"}},
		{Function: api.ToolFunction{Name: "record_label"}},
	}

	for cut := 0; cut <= len(input); cut++ {
		for _, emptyDone := range []bool{false, true} {
			t.Run(fmt.Sprintf("cut%d_empty%t", cut, emptyDone), func(t *testing.T) {
				parser := ParserForName("qwen3.5")
				parser.Init(tools, nil, &api.ThinkValue{Value: true})

				chunks := []string{input[:cut], input[cut:]}
				if emptyDone {
					chunks = append(chunks, "")
				}
				var content, thinking strings.Builder
				var calls []api.ToolCall
				for i, chunk := range chunks {
					c, th, parsed, err := parser.Add(chunk, i == len(chunks)-1)
					if err != nil {
						t.Fatal(err)
					}
					content.WriteString(c)
					thinking.WriteString(th)
					calls = append(calls, parsed...)
				}
				if thinking.String() != example || content.Len() != 0 {
					t.Fatalf("want the complete example in thinking and empty content, got thinking %q and content %q", thinking.String(), content.String())
				}
				if len(calls) != 1 || calls[0].Function.Name != "record_label" {
					t.Fatalf("want one record_label call, got %+v", calls)
				}
			})
		}
	}
}
