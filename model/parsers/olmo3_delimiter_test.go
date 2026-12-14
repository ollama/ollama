package parsers

import (
	"strconv"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestOlmo3ToolDelimiterInQuotedArgument(t *testing.T) {
	const input = "Lead." + olmo3FuncCallsOpenTag +
		`say(text="escaped \" quote before </function_calls> after\\")` + "\n" +
		`say(text='escaped \' quote before </function_calls>')` +
		olmo3FuncCallsCloseTag + "Tail."
	check := func(t *testing.T, chunks []string) {
		t.Helper()
		p := ParserForName("olmo3")
		p.Init(nil, nil, nil)
		var content string
		var calls []api.ToolCall
		// Finish with the empty completion event used by the runner.
		chunks = append(chunks, "")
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
		for i, want := range []string{`escaped " quote before </function_calls> after\`, `escaped ' quote before </function_calls>`} {
			call := calls[i].Function
			if got, _ := call.Arguments.Get("text"); got != want || call.Name != "say" || call.Index != i {
				t.Fatalf("call %d: name=%q index=%d text=%#v, want say(%q)", i, call.Name, call.Index, got, want)
			}
		}
	}
	for split := 0; split <= len(input); split++ {
		t.Run(strconv.Itoa(split), func(t *testing.T) { check(t, []string{input[:split], input[split:]}) })
	}
	chunks := make([]string, len(input))
	for i := range len(input) {
		chunks[i] = input[i : i+1]
	}
	t.Run("byte-by-byte", func(t *testing.T) { check(t, chunks) })
}

func TestOlmo3BareApostropheDoesNotOpenQuote(t *testing.T) {
	p := ParserForName("olmo3")
	p.Init(nil, nil, nil)
	content, _, calls, err := p.Add(`<function_calls>say(text=it's)</function_calls>Tail.`, false)
	if err != nil || content != "Tail." || len(calls) != 1 {
		t.Fatalf("content=%q calls=%v error=%v", content, calls, err)
	}
	if got, _ := calls[0].Function.Arguments.Get("text"); got != "it's" {
		t.Fatalf("text=%#v, want it's", got)
	}
}

func TestOlmo3UnfinishedQuoteDoesNotEmitPartialCall(t *testing.T) {
	p := ParserForName("olmo3")
	p.Init(nil, nil, nil)
	for i, input := range []string{`<function_calls>say(text="before )</function_calls> after`, ""} {
		content, _, calls, err := p.Add(input, i == 1)
		if err != nil || content != "" || len(calls) != 0 {
			t.Fatalf("chunk %d: content=%q calls=%v error=%v", i, content, calls, err)
		}
	}
}
