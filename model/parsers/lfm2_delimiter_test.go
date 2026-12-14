package parsers

import (
	"strconv"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestLFM2ToolDelimiterInQuotedArgument(t *testing.T) {
	// LFM2 returns the existing raw escape spelling in quoted arguments.
	const firstText = `escaped \" before <|tool_call_end|> after\\`
	const secondRaw = `single \'<literal>\' and <|tool_call_end|>`
	const first = lfm2ToolCallStartTag + `[say(text="` + firstText + `")]` + lfm2ToolCallEndTag
	const second = lfm2ToolCallStartTag + `[say(text='` + secondRaw + `')]` + lfm2ToolCallEndTag
	const input = "Lead." + first + second + "Tail."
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
		for i, want := range []string{firstText, secondRaw} {
			call := calls[i].Function
			if got, _ := call.Arguments.Get("text"); got != want || call.Name != "say" || call.Index != i {
				t.Fatalf("call %d: name=%q index=%d text=%#v, want say(%q)", i, call.Name, call.Index, got, want)
			}
		}
	}
	for split := 0; split <= len(input); split++ {
		t.Run(strconv.Itoa(split), func(t *testing.T) { check(t, []string{input[:split], input[split:]}) })
	}
	chunks := make([]string, len(input)+1)
	for i := range len(input) {
		chunks[i] = input[i : i+1]
	}
	t.Run("byte-by-byte", func(t *testing.T) { check(t, chunks) })
}

func TestLFM2PartialToolOpenerAtEOF(t *testing.T) {
	p := ParserForName("lfm2")
	p.Init(nil, nil, nil)
	before, _, _, err := p.Add("Lead.<|tool_call_", false)
	if err != nil || before != "Lead." {
		t.Fatalf("before=%q error=%v", before, err)
	}
	after, _, calls, err := p.Add("", true)
	if err != nil || after != "<|tool_call_" || len(calls) != 0 {
		t.Fatalf("after=%q calls=%v error=%v", after, calls, err)
	}
}
