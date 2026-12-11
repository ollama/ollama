package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

// Whitespace between </tool_call> and the following content is dropped no matter
// how the stream is split into chunks.
func TestWhitespaceAfterToolCallAcrossChunks(t *testing.T) {
	const (
		jsonCall = "\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n"
		xmlCall  = "\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n"
	)

	for _, tt := range []struct {
		parser string
		call   string
	}{
		{"qwen3", jsonCall},
		{"qwen3-coder", xmlCall},
		{"qwen3.5", xmlCall},
		{"nemotron-3-nano", xmlCall},
	} {
		open, close := "<tool_call>", "</tool_call>"
		for name, chunks := range map[string][]string{
			"one chunk":        {open + tt.call + close + "\n\nDone."},
			"split whitespace": {open, tt.call, close, "\n", "\n", "Done."},
			"second call":      {open, tt.call, close, "\n", open, tt.call, close, "\n\n", "Done."},
		} {
			t.Run(tt.parser+"/"+name, func(t *testing.T) {
				p := ParserForName(tt.parser)
				p.Init(nil, nil, &api.ThinkValue{Value: false})

				var content string
				var calls int
				for i, chunk := range chunks {
					c, _, tc, err := p.Add(chunk, i == len(chunks)-1)
					if err != nil {
						t.Fatal(err)
					}
					content += c
					calls += len(tc)
				}

				wantCalls := 1
				if name == "second call" {
					wantCalls = 2
				}
				if content != "Done." || calls != wantCalls {
					t.Fatalf("content = %q, calls = %d; want %q, %d", content, calls, "Done.", wantCalls)
				}
			})
		}
	}
}
