package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func BenchmarkStreamedToolJSON(b *testing.B) {
	const chunk = "abcdefgh"
	text := strings.Repeat(chunk, 8192)
	tools := []api.Tool{{Function: api.ToolFunction{Name: "write"}}}
	for _, tt := range []struct{ parser, prefix, suffix string }{
		{"inkling2", inklingModel + "write" + inklingTool + `{"name":"write","args":{"text":"`, `"}}` + inklingEnd},
		{"nemochonk", `[TOOL_CALLS]write[ARGS]{"text":"`, `"}`},
		{"ministral", `[TOOL_CALLS]write[ARGS]{"text":"`, `"}`},
	} {
		b.Run(tt.parser, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(text)))
			for b.Loop() {
				p := ParserForName(tt.parser)
				p.Init(tools, nil, nil)
				if _, _, _, err := p.Add(tt.prefix, false); err != nil {
					b.Fatal(err)
				}
				for range len(text) / len(chunk) {
					if _, _, _, err := p.Add(chunk, false); err != nil {
						b.Fatal(err)
					}
				}
				_, _, calls, err := p.Add(tt.suffix, false)
				if err != nil || len(calls) != 1 {
					b.Fatalf("got %d calls, error %v", len(calls), err)
				}
				if got, _ := calls[0].Function.Arguments.Get("text"); got != text {
					b.Fatal("streamed tool argument changed")
				}
			}
		})
	}
}

// Split escapes and UTF-8 sequences, then start another call in the same stream.
func TestStreamedToolJSON(t *testing.T) {
	const call = `[TOOL_CALLS]write[ARGS]{"text":"say \"}\" to 世界","items":[{},[]]}`
	for _, name := range []string{"ministral", "nemochonk"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init([]api.Tool{{Function: api.ToolFunction{Name: "write"}}}, nil, nil)
			for i := range 2 {
				for j := range len(call) {
					_, _, calls, err := p.Add(call[j:j+1], false)
					if err != nil {
						t.Fatal(err)
					}
					if j < len(call)-1 && len(calls) == 0 {
						continue
					}
					if j != len(call)-1 || len(calls) != 1 || calls[0].Function.Index != i {
						t.Fatalf("unexpected calls at byte %d: %v", j, calls)
					}
					if got, _ := calls[0].Function.Arguments.Get("text"); got != `say "}" to 世界` {
						t.Fatalf("unexpected text: %v", got)
					}
				}
			}
		})
	}
}
