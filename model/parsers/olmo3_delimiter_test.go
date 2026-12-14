package parsers

import (
	"reflect"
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
	for _, want := range []string{"it's", "Note: 'quoted", "smile ('"} {
		p := ParserForName("olmo3")
		p.Init(nil, nil, nil)
		content, _, calls, err := p.Add("<function_calls>say(text="+want+")</function_calls>Tail.", false)
		if err != nil || content != "Tail." || len(calls) != 1 {
			t.Fatalf("text=%q content=%q calls=%v error=%v", want, content, calls, err)
		}
		if got, _ := calls[0].Function.Arguments.Get("text"); got != want {
			t.Fatalf("text=%#v, want %q", got, want)
		}
	}
}

func TestOlmo3NestedToolDelimiterInQuotedArgument(t *testing.T) {
	const want = "literal </function_calls> inside collection"
	const input = `<function_calls>say(data={"items": ["` + want + `"]})</function_calls>Tail.`
	for split := 0; split <= len(input); split++ {
		p := ParserForName("olmo3")
		p.Init(nil, nil, nil)
		before, _, calls, err := p.Add(input[:split], false)
		if err != nil {
			t.Fatalf("split %d: %v", split, err)
		}
		after, _, more, err := p.Add(input[split:], false)
		calls = append(calls, more...)
		if err != nil || before+after != "Tail." || len(calls) != 1 {
			t.Fatalf("split %d: content=%q calls=%v error=%v", split, before+after, calls, err)
		}
		got, _ := calls[0].Function.Arguments.Get("data")
		if !reflect.DeepEqual(got, map[string]any{"items": []any{want}}) {
			t.Fatalf("split %d: data=%#v", split, got)
		}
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

func TestOlmo3BareExpressionBeforeQuotedArgument(t *testing.T) {
	p := ParserForName("olmo3")
	p.Init(nil, nil, nil)
	const input = `<function_calls>say(expr=max(a), msg="use f(x=') here")</function_calls>Tail.`
	content, _, calls, err := p.Add(input, false)
	if err != nil || len(calls) != 1 || content != "Tail." {
		t.Fatalf("content=%q calls=%v error=%v", content, calls, err)
	}
	args := calls[0].Function.Arguments
	if expr, _ := args.Get("expr"); expr != "max(a)" {
		t.Fatalf("expr=%#v", expr)
	}
	if msg, _ := args.Get("msg"); msg != "use f(x=') here" {
		t.Fatalf("msg=%#v", msg)
	}
}

func TestOlmo3QuotesInsideBareExpressions(t *testing.T) {
	tests := []struct {
		input string
		want  any
	}{
		{`say(expr=f("), a="))`, `f("), a=")`},
		{`say(expr=[f("), ")])`, []any{`f("), ")`}},
		{`say(expr=a "b, c=" d)`, `a "b, c=" d`},
		{`say(expr=[a "b, " c])`, []any{`a "b, " c`}},
	}
	for _, tt := range tests {
		input := olmo3FuncCallsOpenTag + tt.input + olmo3FuncCallsCloseTag + "Tail."
		p := ParserForName("olmo3")
		p.Init(nil, nil, nil)
		var content string
		var calls []api.ToolCall
		for i := range len(input) {
			text, _, parsed, err := p.Add(input[i:i+1], false)
			if err != nil {
				t.Fatalf("%s: %v", tt.input, err)
			}
			content += text
			calls = append(calls, parsed...)
		}
		if len(calls) != 1 || content != "Tail." {
			t.Fatalf("%s: content=%q calls=%v", tt.input, content, calls)
		}
		if got, _ := calls[0].Function.Arguments.Get("expr"); !reflect.DeepEqual(got, tt.want) {
			t.Fatalf("%s: expr=%#v, want %#v", tt.input, got, tt.want)
		}
	}
}

func TestOlmo3BareQuoteBeforeAnotherCall(t *testing.T) {
	const input = `<function_calls>say(text=it's)` + "\n" +
		`say(text='a, b="c')</function_calls>Tail.`
	p := ParserForName("olmo3")
	p.Init(nil, nil, nil)
	var content string
	var calls []api.ToolCall
	for i := range len(input) {
		text, _, parsed, err := p.Add(input[i:i+1], false)
		if err != nil {
			t.Fatal(err)
		}
		content += text
		calls = append(calls, parsed...)
	}
	if len(calls) != 2 || content != "Tail." {
		t.Fatalf("content=%q calls=%v", content, calls)
	}
	for i, want := range []string{"it's", `a, b="c`} {
		if text, _ := calls[i].Function.Arguments.Get("text"); text != want {
			t.Fatalf("call %d: text=%#v, want %q", i, text, want)
		}
	}
}
