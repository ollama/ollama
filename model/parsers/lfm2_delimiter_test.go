package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestLFM2ToolDelimiterInQuotedArgument(t *testing.T) {
	// LFM2 decodes Python escape sequences in quoted arguments, so \", \\, \' are unescaped.
	const firstText = `escaped \" before <|tool_call_end|> after\\`
	const secondRaw = `single \'<literal>\' and <|tool_call_end|>`
	const firstDecoded = `escaped " before <|tool_call_end|> after\`
	const secondDecoded = `single '<literal>' and <|tool_call_end|>`
	const first = `[say(text="` + firstText + `")]` + lfm2ToolCallEndTag
	const second = `[say(text='` + secondRaw + `')]` + lfm2ToolCallEndTag
	check := func(t *testing.T, chunks []string) {
		t.Helper()
		p := ParserForName("lfm2")
		p.Init(nil, nil, nil)
		var content string
		var calls []api.ToolCall
		for i, chunk := range chunks {
			got, thought, parsed, err := p.Add(chunk, i == len(chunks)-1)
			if err != nil || thought != "" {
				t.Fatalf("chunk %d: thinking=%q error=%v", i, thought, err)
			}
			content += got
			calls = append(calls, parsed...)
		}
		if content != "Lead.Tail." || len(calls) != 2 {
			t.Fatalf("content=%q calls=%v", content, calls)
		}
		for i, want := range []string{firstDecoded, secondDecoded} {
			call := calls[i].Function
			if got, _ := call.Arguments.Get("text"); got != want || call.Name != "say" || call.Index != i {
				t.Fatalf("call %d: name=%q index=%d text=%#v, want say(%q)", i, call.Name, call.Index, got, want)
			}
		}
	}
	t.Run("adjacent calls", func(t *testing.T) {
		check(t, []string{"Lead." + lfm2ToolCallStartTag + first + lfm2ToolCallStartTag + second + "Tail."})
	})
	t.Run("split arguments and closing tags", func(t *testing.T) {
		chunks := []string{"Lead."}
		for _, call := range []string{first, second} {
			chunks = append(chunks, lfm2ToolCallStartTag)
			for i := range len(call) {
				chunks = append(chunks, call[i:i+1])
			}
		}
		check(t, append(chunks, "Tail."))
	})
}
