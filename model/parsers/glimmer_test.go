package parsers

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func glimmerTestTool(name string, properties map[string]api.ToolProperty) api.Tool {
	return api.Tool{Type: "function", Function: api.ToolFunction{
		Name: name,
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: testPropsMap(properties),
		},
	}}
}

func glimmerTestATEM(name, parameters string) string {
	return `<atem:function_calls>
<atem:invoke name="` + name + `">
` + parameters + `</atem:invoke>
</atem:function_calls>`
}

func TestGlimmerParserFinalAnswer(t *testing.T) {
	p := &GlimmerParser{}
	p.Init(nil, nil, nil)
	content, thinking, calls, err := p.Add(` to=user<|message|>Hello`, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Hello" || thinking != "" || len(calls) != 0 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
}

func TestGlimmerParserSelfRecipientIsThinking(t *testing.T) {
	p := &GlimmerParser{}
	p.Init(nil, nil, nil)
	content, thinking, calls, err := p.Add(` to=self<|message|>Check the facts.`, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "" || thinking != "Check the facts." || len(calls) != 0 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
}

func TestGlimmerParserSuppressesThinking(t *testing.T) {
	p := &GlimmerParser{}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	content, thinking, calls, err := p.Add(
		` to=self<|message|>Check the facts.<|eom|><|start|>assistant to=user<|message|>Answer<|eot|>`,
		true,
	)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Answer" || thinking != "" || len(calls) != 0 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
}

func TestGlimmerParserStreamingATEMAtEveryBoundary(t *testing.T) {
	tool := glimmerTestTool("get_weather", map[string]api.ToolProperty{
		"city": {Type: api.PropertyType{"string"}},
	})
	input := ` to=get_weather<|message|>` + glimmerTestATEM(
		"get_weather",
		`<atem:parameter name="city">SF</atem:parameter>
`,
	) + `<|eot|>`

	for split := 0; split <= len(input); split++ {
		p := &GlimmerParser{}
		p.Init([]api.Tool{tool}, nil, nil)

		var content, thinking string
		var calls []api.ToolCall
		for i, chunk := range []string{input[:split], input[split:]} {
			gotContent, gotThinking, gotCalls, err := p.Add(chunk, i == 1)
			if err != nil {
				t.Fatalf("split %d: %v", split, err)
			}
			content += gotContent
			thinking += gotThinking
			calls = append(calls, gotCalls...)
		}

		if content != "" || thinking != "" || len(calls) != 1 {
			t.Fatalf("split %d: content=%q thinking=%q calls=%v", split, content, thinking, calls)
		}
		if calls[0].Function.Name != "get_weather" || calls[0].Function.Index != 0 {
			t.Fatalf("split %d: unexpected call: %#v", split, calls[0])
		}
		if city, ok := calls[0].Function.Arguments.Get("city"); !ok || city != "SF" {
			t.Fatalf("split %d: city = %#v, %v; want SF", split, city, ok)
		}
	}
}

func TestGlimmerParserATEMValueTypesAndWhitespace(t *testing.T) {
	tool := glimmerTestTool("tools.run", map[string]api.ToolProperty{
		"text":    {Type: api.PropertyType{"string"}},
		"count":   {Type: api.PropertyType{"integer"}},
		"enabled": {Type: api.PropertyType{"boolean"}},
		"items":   {Type: api.PropertyType{"array"}},
		"config":  {Type: api.PropertyType{"object"}},
		"choice": {AnyOf: []api.ToolProperty{
			{Type: api.PropertyType{"null"}},
			{Type: api.PropertyType{"string"}},
		}},
	})
	input := ` to=tools.run<|message|>` + glimmerTestATEM(
		"tools.run",
		`<atem:parameter name="text"> keep  spaces </atem:parameter>
<atem:parameter name="count">3</atem:parameter>
<atem:parameter name="enabled">true</atem:parameter>
<atem:parameter name="items">["one", "two"]</atem:parameter>
<atem:parameter name="config">{"mode":"fast"}</atem:parameter>
<atem:parameter name="choice">null</atem:parameter>
`,
	)

	p := &GlimmerParser{}
	p.Init([]api.Tool{tool}, nil, nil)
	content, thinking, calls, err := p.Add(input, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "" || thinking != "" || len(calls) != 1 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}

	want := map[string]any{
		"text":    " keep  spaces ",
		"count":   3,
		"enabled": true,
		"items":   []any{"one", "two"},
		"config":  map[string]any{"mode": "fast"},
		"choice":  nil,
	}
	for name, expected := range want {
		got, ok := calls[0].Function.Arguments.Get(name)
		if !ok || !reflect.DeepEqual(got, expected) {
			t.Errorf("%s = %#v, %v; want %#v", name, got, ok, expected)
		}
	}
}

func glimmerCheckATEMCall(t *testing.T, p Parser, tools []api.Tool, input, name string, want map[string]any) {
	t.Helper()
	for _, size := range []int{len(input), 1} {
		p.Init(tools, nil, nil)
		var calls []api.ToolCall
		for i := 0; i < len(input); i += size {
			content, thinking, got, err := p.Add(input[i:i+size], i+size == len(input))
			if err != nil || content != "" || thinking != "" {
				t.Fatalf("chunk size %d: content=%q thinking=%q err=%v", size, content, thinking, err)
			}
			calls = append(calls, got...)
		}
		if len(calls) != 1 || calls[0].Function.Name != name {
			t.Fatalf("chunk size %d: calls=%v, want one call to %q", size, calls, name)
		}
		if got := calls[0].Function.Arguments.ToMap(); !reflect.DeepEqual(got, want) {
			t.Errorf("chunk size %d: got %#v, want %#v", size, got, want)
		}
	}
}

func TestGlimmerParserDeclaredNestedNumbers(t *testing.T) {
	tool := glimmerTestTool("lookup", map[string]api.ToolProperty{
		"config": {Type: api.PropertyType{"object"}},
		"items":  {AnyOf: []api.ToolProperty{{Type: api.PropertyType{"array"}}, {Type: api.PropertyType{"string"}}}},
		"text":   {Type: api.PropertyType{"string"}},
		"bad":    {Type: api.PropertyType{"object"}},
		"huge":   {Type: api.PropertyType{"object"}},
	})
	input := " to=lookup" + glimmerMessageTag + glimmerTestATEM("lookup", `<atem:parameter name="config"> {"ids":[9007199254740993]} </atem:parameter>
<atem:parameter name="items">[{"id":9007199254740993},1e300]</atem:parameter>
<atem:parameter name="text">[9007199254740993]</atem:parameter>
<atem:parameter name="bad">{"id":1}]</atem:parameter>
<atem:parameter name="huge">{"limit":1e400}</atem:parameter>`)
	id := json.Number("9007199254740993")
	glimmerCheckATEMCall(t, &GlimmerParser{}, []api.Tool{tool}, input, "lookup", map[string]any{
		"config": map[string]any{"ids": []any{id}},
		"items":  []any{map[string]any{"id": id}, json.Number("1e300")},
		"text":   "[9007199254740993]",
		"bad":    `{"id":1}]`,
		"huge":   `{"limit":1e400}`,
	})
}

func TestGlimmerParserDeclaredNumbers(t *testing.T) {
	for _, tc := range []struct {
		value string
		types api.PropertyType
		want  string
	}{
		{"9007199254740993", api.PropertyType{"number"}, "9007199254740993"},
		{"18446744073709551615", api.PropertyType{"number"}, "18446744073709551615"},
		{"-1e20", api.PropertyType{"number"}, "-1e20"},
		{"0.12345678901234567891", api.PropertyType{"number"}, "0.12345678901234567891"},
		{"5.0", api.PropertyType{"number"}, "5.0"},
		{"9007199254740993", api.PropertyType{"string", "number"}, "9007199254740993"},
		{"9007199254740993.5", api.PropertyType{"integer", "number"}, "9007199254740993.5"},
		{"42", api.PropertyType{"integer"}, "42"},
		{"9007199254740993", api.PropertyType{"string"}, `"9007199254740993"`},
		// These aren't numbers in JSON, or don't fit in a float64.
		{".5", api.PropertyType{"number"}, "0.5"},
		{"+7", api.PropertyType{"number"}, "7"},
		{"1e400", api.PropertyType{"number"}, `"1e400"`},
		{"NaN", api.PropertyType{"number"}, `"NaN"`},
		{"-Infinity", api.PropertyType{"number"}, `"-Infinity"`},
		{"true", api.PropertyType{"boolean", "number"}, "true"},
		{"null", api.PropertyType{"number"}, "null"},
		{"many", api.PropertyType{"number"}, `"many"`},
	} {
		tool := glimmerTestTool("lookup", map[string]api.ToolProperty{"n": {Type: tc.types}})
		p := &GlimmerParser{}
		p.Init([]api.Tool{tool}, nil, nil)
		_, _, calls, err := p.Add(" to=lookup"+glimmerMessageTag+glimmerTestATEM("lookup", `<atem:parameter name="n">`+tc.value+glimmerATEMParamClose), true)
		if err != nil || len(calls) != 1 {
			t.Fatalf("%s: calls=%v err=%v", tc.value, calls, err)
		}
		got, err := json.Marshal(calls[0].Function.Arguments)
		if want := `{"n":` + tc.want + `}`; err != nil || string(got) != want {
			t.Errorf("%s as %v = %s, want %s (err=%v)", tc.value, tc.types, got, want, err)
		}
		if err := json.Unmarshal(got, new(api.ToolCallFunctionArguments)); err != nil {
			t.Errorf("arguments %s: %v", got, err)
		}
	}
}

func TestGlimmerParserATEMAttributeNames(t *testing.T) {
	tool := glimmerTestTool("read&write", map[string]api.ToolProperty{
		`a&"'<>`:  {Type: api.PropertyType{"integer"}},
		"a&amp;b": {Type: api.PropertyType{"boolean"}},
	})
	legacy := glimmerTestTool("read&amp;write", map[string]api.ToolProperty{
		"a&b":     {Type: api.PropertyType{"integer"}},
		"a&amp;b": {Type: api.PropertyType{"string"}},
	})
	for _, tc := range []struct {
		name, recipient, invoke string
		tool                    api.Tool
		params                  string
		want                    map[string]any
	}{
		{
			name: "escaped", recipient: "read&write", invoke: "read&amp;write", tool: tool,
			params: `<atem:parameter name="a&amp;&quot;&#39;&lt;&gt;">42</atem:parameter>
<atem:parameter name="a&amp;amp;b">true</atem:parameter>`,
			want: map[string]any{`a&"'<>`: 42, "a&amp;b": true},
		},
		{
			name: "fallback", recipient: "user", invoke: "read&amp;write", tool: tool,
			params: `<atem:parameter name="a&amp;amp;b">false</atem:parameter>`,
			want:   map[string]any{"a&amp;b": false},
		},
		{
			name: "legacy", recipient: "read&amp;write", invoke: "read&amp;write", tool: legacy,
			params: `<atem:parameter name="a&amp;b">42</atem:parameter>
<atem:parameter name="a&b">7</atem:parameter>`,
			want: map[string]any{"a&amp;b": "42", "a&b": 7},
		},
		{
			name: "untyped", recipient: "lookup", invoke: "lookup",
			tool:   api.Tool{Function: api.ToolFunction{Name: "lookup"}},
			params: `<atem:parameter name="a&amp;b&apos;&#65;">&amp;&lt;&#39;</atem:parameter>`,
			want:   map[string]any{"a&b&apos;&#65;": "&amp;&lt;&#39;"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := " to=" + tc.recipient + glimmerMessageTag + glimmerTestATEM(tc.invoke, tc.params) + glimmerEndTurnTag
			glimmerCheckATEMCall(t, ParserForName("glimmer"), []api.Tool{tc.tool}, input, tc.tool.Function.Name, tc.want)
		})
	}
}

func TestGlimmerParserAmbiguousAttributes(t *testing.T) {
	// Identical ATEM attributes mean different names in the two renderers.
	// Both spellings can be declared, or neither, so lookup alone cannot tell.
	props := map[string]api.ToolProperty{
		"a&b":     {Type: api.PropertyType{"integer"}},
		"a&amp;b": {Type: api.PropertyType{"string"}},
	}
	tools := []api.Tool{glimmerTestTool("read&write", props), glimmerTestTool("read&amp;write", props)}
	body := glimmerTestATEM("read&amp;write", `<atem:parameter name="a&amp;b">42</atem:parameter>
<atem:parameter name="x&amp;y">literal</atem:parameter>`)
	for _, tc := range []struct {
		renderer, recipient string
		want                map[string]any
	}{
		{"glimmer", "read&amp;write", map[string]any{"a&amp;b": "42", "x&amp;y": "literal"}},
		{"glimmer-1.5", "read&write", map[string]any{"a&b": 42, "x&y": "literal"}},
	} {
		t.Run(tc.renderer, func(t *testing.T) {
			input := " to=" + tc.recipient + glimmerMessageTag + body
			glimmerCheckATEMCall(t, ParserForRenderer("glimmer", tc.renderer), tools, input, tc.recipient, tc.want)
		})
	}
}

func TestGlimmerParserATEMValueMayContainControlTokenText(t *testing.T) {
	tool := glimmerTestTool("echo", map[string]api.ToolProperty{
		"text": {Type: api.PropertyType{"string"}},
	})
	value := `literal <|eot|> and <|start|>assistant to=user<|message|> text`
	input := ` to=echo<|message|>` + glimmerTestATEM(
		"echo",
		`<atem:parameter name="text">`+value+`</atem:parameter>
`,
	) + `<|eot|>`

	p := &GlimmerParser{}
	p.Init([]api.Tool{tool}, nil, nil)
	content, thinking, calls, err := p.Add(input, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "" || thinking != "" || len(calls) != 1 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
	if got, ok := calls[0].Function.Arguments.Get("text"); !ok || got != value {
		t.Fatalf("text = %#v, %v; want %q", got, ok, value)
	}
}

func TestGlimmerParserMultipleMessagesAndIndices(t *testing.T) {
	first := glimmerTestTool("first", map[string]api.ToolProperty{
		"x": {Type: api.PropertyType{"integer"}},
	})
	second := glimmerTestTool("second", nil)
	input := " to=self<|message|>Think<|eom|>" +
		"<|start|>assistant to=first<|message|>" +
		glimmerTestATEM("first", `<atem:parameter name="x">1</atem:parameter>
`) + "<|eom|>" +
		"<|start|>assistant to=second<|message|>" +
		glimmerTestATEM("second", "") + "<|eot|>"

	for split := 0; split <= len(input); split++ {
		p := &GlimmerParser{}
		p.Init([]api.Tool{first, second}, nil, nil)

		var content, thinking string
		var calls []api.ToolCall
		for i, chunk := range []string{input[:split], input[split:]} {
			gotContent, gotThinking, gotCalls, err := p.Add(chunk, i == 1)
			if err != nil {
				t.Fatalf("split %d: %v", split, err)
			}
			content += gotContent
			thinking += gotThinking
			calls = append(calls, gotCalls...)
		}
		if content != "" || thinking != "Think" || len(calls) != 2 {
			t.Fatalf("split %d: content=%q thinking=%q calls=%v", split, content, thinking, calls)
		}
		if calls[0].Function.Name != "first" || calls[0].Function.Index != 0 {
			t.Fatalf("split %d: first call = %#v", split, calls[0])
		}
		if calls[1].Function.Name != "second" || calls[1].Function.Index != 1 {
			t.Fatalf("split %d: second call = %#v", split, calls[1])
		}
	}
}

// TestGlimmerParserStrayMessageTagInInvokeName covers the observed stress
// failure where the model fumbles a <|message|> boundary token into the
// invoke name (`name="read<|message|>">`), echoing the header form
// `to=read<|message|>`. The call must parse as the intended tool.
func TestGlimmerParserStrayMessageTagInInvokeName(t *testing.T) {
	tool := glimmerTestTool("read", map[string]api.ToolProperty{
		"path": {Type: api.PropertyType{"string"}},
	})
	input := ` to=read<|message|>` + glimmerTestATEM(
		"read<|message|>",
		`<atem:parameter name="path">go.mod</atem:parameter>
`,
	) + `<|eot|>`

	p := &GlimmerParser{}
	p.Init([]api.Tool{tool}, nil, nil)
	content, thinking, calls, err := p.Add(input, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "" || thinking != "" || len(calls) != 1 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
	if calls[0].Function.Name != "read" {
		t.Fatalf("call name = %q, want %q", calls[0].Function.Name, "read")
	}
	if got, ok := calls[0].Function.Arguments.Get("path"); !ok || got != "go.mod" {
		t.Fatalf("path = %#v, %v; want %q", got, ok, "go.mod")
	}
}

// TestGlimmerParserMessageTagReplacesInvokeTerminator covers the fleet-observed
// stress failure where the model emits a <|message|> boundary token in place
// of the `">` terminator of the invoke name (`name="read<|message|><atem:parameter ...`).
// The name must recover as the text before the tag and parameter parsing must
// resume at the parameter element.
func TestGlimmerParserMessageTagReplacesInvokeTerminator(t *testing.T) {
	tool := glimmerTestTool("read", map[string]api.ToolProperty{
		"path": {Type: api.PropertyType{"string"}},
	})

	for name, invoke := range map[string]string{
		"terminator replaced": `read<|message|><atem:parameter name="path">go.mod</atem:parameter>
`,
		"tag mid-name": `re<|message|>ad"><atem:parameter name="path">go.mod</atem:parameter>
`,
		"repeated tags": `read<|message|><|message|>"><atem:parameter name="path">go.mod</atem:parameter>
`,
	} {
		t.Run(name, func(t *testing.T) {
			input := ` to=read<|message|><atem:function_calls>
<atem:invoke name="` + invoke + `</atem:invoke>
</atem:function_calls><|eot|>`

			p := &GlimmerParser{}
			p.Init([]api.Tool{tool}, nil, nil)
			content, thinking, calls, err := p.Add(input, true)
			if err != nil {
				t.Fatal(err)
			}
			if content != "" || thinking != "" || len(calls) != 1 {
				t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
			}
			if calls[0].Function.Name != "read" {
				t.Fatalf("call name = %q, want %q", calls[0].Function.Name, "read")
			}
			if got, ok := calls[0].Function.Arguments.Get("path"); !ok || got != "go.mod" {
				t.Fatalf("path = %#v, %v; want %q", got, ok, "go.mod")
			}
		})
	}
}

// TestGlimmerParserMessageTagInParamValueUntouched pins the non-recovery side:
// a literal <|message|> inside a parameter value sits after the name
// terminator and must be preserved verbatim, not treated as a fumble.
func TestGlimmerParserMessageTagInParamValueUntouched(t *testing.T) {
	tool := glimmerTestTool("echo", map[string]api.ToolProperty{
		"text": {Type: api.PropertyType{"string"}},
	})
	value := `keep <|message|> literal`
	input := ` to=echo<|message|>` + glimmerTestATEM(
		"echo",
		`<atem:parameter name="text">`+value+`</atem:parameter>
`,
	) + `<|eot|>`

	p := &GlimmerParser{}
	p.Init([]api.Tool{tool}, nil, nil)
	_, _, calls, err := p.Add(input, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 1 {
		t.Fatalf("calls = %v, want 1", calls)
	}
	if got, ok := calls[0].Function.Arguments.Get("text"); !ok || got != value {
		t.Fatalf("text = %#v, %v; want %q", got, ok, value)
	}
}

// TestGlimmerParserNamespacedSelfReference covers the observed stress failure
// where the model addresses an undotted tool through its own derived
// namespace (`read.read` for a tool declared as `read`) — the chat template
// advertises recipients "<ns>.*" with ns = first dot-component of each
// declared name, so this form is in-protocol and must resolve.
func TestGlimmerParserNamespacedSelfReference(t *testing.T) {
	tool := glimmerTestTool("read", map[string]api.ToolProperty{
		"path": {Type: api.PropertyType{"string"}},
	})
	params := `<atem:parameter name="path">go.mod</atem:parameter>
`
	for _, tc := range []struct{ recipient, invoke string }{
		{"read", "read.read"},
		{"read.read", "read.read"},
		{"read.read", "read"},
	} {
		p := &GlimmerParser{}
		p.Init([]api.Tool{tool}, nil, nil)
		input := ` to=` + tc.recipient + `<|message|>` + glimmerTestATEM(tc.invoke, params) + `<|eot|>`
		content, thinking, calls, err := p.Add(input, true)
		if err != nil {
			t.Fatalf("recipient=%q invoke=%q: %v", tc.recipient, tc.invoke, err)
		}
		if content != "" || thinking != "" || len(calls) != 1 {
			t.Fatalf("recipient=%q invoke=%q: content=%q thinking=%q calls=%v", tc.recipient, tc.invoke, content, thinking, calls)
		}
		if calls[0].Function.Name != "read" {
			t.Fatalf("recipient=%q invoke=%q: call name = %q, want %q", tc.recipient, tc.invoke, calls[0].Function.Name, "read")
		}
	}
}

// TestGlimmerParserNamespaceResolutionStaysStrict pins the limits of namespace
// resolution: undeclared namespaces do not resolve, and dotted declared names
// match exactly.
func TestGlimmerParserNamespaceResolutionStaysStrict(t *testing.T) {
	read := glimmerTestTool("read", nil)
	repoRead := glimmerTestTool("repo.read", nil)
	tools := map[string]api.Tool{"read": read, "repo.read": repoRead}

	for _, tc := range []struct {
		name, want string
		ok         bool
	}{
		{"read", "read", true},
		{"read.read", "read", true},
		{"repo.read", "repo.read", true},
		{"functions.read", "functions.read", false},
		{"write.write", "write.write", false},
		// double-prefix through the declared name's own namespace still
		// resolves: ns "repo" + declared "repo.read"
		{"repo.repo.read", "repo.read", true},
	} {
		got, ok := glimmerResolveToolName(tools, tc.name)
		if got != tc.want || ok != tc.ok {
			t.Errorf("glimmerResolveToolName(%q) = %q, %v; want %q, %v", tc.name, got, ok, tc.want, tc.ok)
		}
	}
}

func TestGlimmerParserCommentaryTool(t *testing.T) {
	tool := glimmerTestTool("commentary", map[string]api.ToolProperty{
		"count": {Type: api.PropertyType{"integer"}},
	})
	header := " to=commentary" + glimmerMessageTag
	update := header + "Checking."
	input := update + glimmerEndMessageTag + glimmerAssistantHeaderPrefix + header + "\n" +
		glimmerTestATEM("commentary", `<atem:parameter name="count">3</atem:parameter>`) + glimmerEndTurnTag
	for _, size := range []int{len(input), 1} {
		p := ParserForName("glimmer")
		p.Init([]api.Tool{tool}, nil, nil)
		var content string
		var calls []api.ToolCall
		for i := 0; i < len(input); i += size {
			text, thinking, got, err := p.Add(input[i:i+size], i+size == len(input))
			if err != nil || thinking != "" {
				t.Errorf("chunk size %d: thinking=%q err=%v", size, thinking, err)
				break
			}
			content += text
			calls = append(calls, got...)
			if i+size == len(update) && content != "Checking." {
				t.Errorf("before message end: got %q, want streamed update", content)
			}
		}
		if content != "Checking." || len(calls) != 1 || calls[0].Function.Name != "commentary" || calls[0].Function.Index != 0 {
			t.Errorf("chunk size %d: content=%q calls=%v", size, content, calls)
		} else if count, _ := calls[0].Function.Arguments.Get("count"); count != 3 {
			t.Errorf("chunk size %d: count=%#v, want 3", size, count)
		}
	}
}

func TestGlimmerParserCommentarySpacing(t *testing.T) {
	const update = " to=commentary" + glimmerMessageTag
	const answer = glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag
	const working = update + "Working." + glimmerEndMessageTag
	tool := glimmerAssistantHeaderPrefix + " to=lookup" + glimmerMessageTag + glimmerTestATEM("lookup", "")
	for _, tc := range []struct {
		name, input, want string
		calls             int
	}{
		{"answer", working + answer + "Done", "Working.\n\nDone", 0},
		{"empty update", update + " \t" + glimmerEndMessageTag + answer + "Done", "Done", 0},
		{"empty answer", working + answer, "Working.", 0},
		{"answer padding", working + answer + "Done \n", "Working.\n\nDone", 0},
		{"standalone answer", answer + "  Done \n", "  Done \n", 0},
		{"multiple updates", working + glimmerAssistantHeaderPrefix + update + "Still working." + glimmerEndMessageTag + answer + "Done", "Working.\n\nStill working.\n\nDone", 0},
		{"padding", update + "  In progress. \n\n" + glimmerEndMessageTag + answer + "\n\nDone", "In progress.\n\nDone", 0},
		{"indented answer", working + answer + " \n\n    a\n    b", "Working.\n\n    a\n    b", 0},
		{"indented markup", working + answer + "\n  " + glimmerATEMCallsOpen + "\n", "Working.\n\n  " + glimmerATEMCallsOpen + "\n", 0},
		{"tool only", working + tool, "Working.", 1},
		{"tool then answer", working + tool + glimmerEndMessageTag + answer + "Done", "Working.\n\nDone", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, renderer := range []string{"glimmer", "glimmer-1.5"} {
				p := ParserForRenderer("glimmer", renderer)
				input := tc.input + glimmerEndTurnTag
				for _, step := range []int{1, 4, len(input)} {
					p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
					var content strings.Builder
					var calls int
					for i := 0; i < len(input); i += step {
						end := min(i+step, len(input))
						text, thinking, got, err := p.Add(input[i:end], end == len(input))
						if err != nil || thinking != "" {
							t.Fatalf("%s step %d: thinking=%q err=%v", renderer, step, thinking, err)
						}
						content.WriteString(text)
						calls += len(got)
					}
					if content.String() != tc.want || calls != tc.calls {
						t.Errorf("%s step %d: content=%q calls=%d; want %q and %d", renderer, step, content.String(), calls, tc.want, tc.calls)
					}
				}
			}
		})
	}
}

// TestGlimmerParserMessageBoundaries replays constructed messages, not model
// generations. Some inputs deliberately omit the end-of-message marker or
// cut a call short. The same content, thinking, calls and errors must result
// from a single chunk, every two-chunk split and byte-at-a-time delivery.
func TestGlimmerParserMessageBoundaries(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("lookup", nil), glimmerTestTool("commentary", nil)}
	header := " to=commentary" + glimmerMessageTag
	padded := header + "\u00a0"
	mismatch := padded + glimmerTestATEM("lookup", "") + glimmerEndTurnTag
	quoted := glimmerATEMCallsOpen + " is the wrapper."
	invocation := glimmerATEMCallsOpen + "\n" + `<atem:invoke name="lookup"> is the opening sequence.`
	lookupHeader := glimmerAssistantHeaderPrefix + " to=lookup" + glimmerMessageTag
	lookup := lookupHeader + glimmerTestATEM("lookup", "") + glimmerEndTurnTag
	quotedHeader := glimmerTestATEM("example", `<atem:parameter name="text">`+lookupHeader+`</atem:parameter>`)
	quotedCall := glimmerTestATEM("example", `<atem:parameter name="text">`+lookupHeader+
		glimmerATEMCallsOpen+`<atem:invoke name="lookup"><atem:parameter name="text">quoted</atem:parameter>`)
	openExample := strings.TrimSuffix(quotedHeader, glimmerATEMCallsClose)
	truncated := glimmerATEMCallsOpen + `<atem:invoke name="example"><atem:parameter name="text">quoted</atem:parameter>`
	update := glimmerATEMCallsOpen + `<atem:invoke name="commentary"><atem:parameter name="text">quoted</atem:parameter>`
	example := update + " is an example."
	answer := glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag + "Done" + glimmerEndTurnTag
	real := lookupHeader + glimmerTestATEM("lookup", `<atem:parameter name="text">real</atem:parameter>`) + glimmerEndTurnTag
	open := glimmerATEMCallsOpen + `<atem:invoke name="lookup"><atem:parameter name="text">before`
	user := glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag
	quote := "Example: " + glimmerTestATEM("lookup", `<atem:parameter name="text">after</atem:parameter>`)
	unlistedOpen := glimmerATEMCallsOpen + `<atem:invoke name="other">`
	quotedOpen := user + glimmerATEMCallsOpen + glimmerATEMInvokeOpen
	quotedExample := quotedOpen + `lookup"> is the opening sequence.`
	literalHeader := "first " + glimmerATEMParamClose + " then " + user + " here"
	invalidHeader := "first " + glimmerATEMParamClose + " then " + glimmerEndMessageTag + glimmerAssistantHeaderPrefix + " is literal"
	implicit := " to=self" + glimmerMessageTag + "plan" + glimmerAssistantHeaderPrefix + header + "Checking."
	bash := glimmerAssistantHeaderPrefix + " to=Bash" + glimmerMessageTag
	plan := " to=self<|message|>plan"
	partial := bash + glimmerATEMCallsOpen + `<atem:invoke name="Bash"><atem:parameter name="command">echo hi`
	alias := glimmerAssistantHeaderPrefix + " to=lookup.lookup" + glimmerMessageTag
	unlisted := bash + glimmerTestATEM("Bash", "")
	glob := glimmerAssistantHeaderPrefix + " to=Glob" + glimmerMessageTag + glimmerTestATEM("Glob", "")
	literalCall := bash + glimmerTestATEM("Bash", `<atem:parameter name="command">a `+glimmerEndMessageTag+` b</atem:parameter>`)
	more := glimmerAssistantHeaderPrefix + " to=self" + glimmerMessageTag + " and more"
	aliasCall := alias + glimmerTestATEM("lookup.lookup", "")
	unfinished := unlisted + glimmerAssistantHeaderPrefix + " to=Re"
	cutOff := glimmerATEMCallsOpen + `<atem:invoke name="lookup"><atem:parameter name="text">abc`
	quotedReal := "like " + glimmerEndMessageTag + strings.TrimSuffix(real, glimmerEndTurnTag) + " here"
	for _, tc := range []struct {
		name, renderer    string
		tools             []api.Tool
		input             string
		content, thinking string
		calls             []string
		callText          string
		wantErr           string
	}{
		{
			name: "legacy malformed", renderer: "glimmer", tools: tools,
			input:   header + `{"oops":true}` + glimmerEndTurnTag,
			wantErr: "missing ATEM function_calls wrapper",
		},
		{
			name: "padded mismatch", renderer: "glimmer-1.5", tools: tools,
			input: mismatch, wantErr: "does not match",
		},
		{
			name: "padded mismatch without hint", tools: tools,
			input: mismatch, wantErr: "does not match",
		},
		{
			name: "padded legacy mismatch", renderer: "glimmer", tools: tools,
			input: mismatch, wantErr: "does not match",
		},
		{
			name: "padded match", renderer: "glimmer-1.5", tools: tools,
			input: padded + glimmerTestATEM("commentary", "") + glimmerEndTurnTag,
			calls: []string{"commentary"},
		},
		{
			name: "wrapper before prose", renderer: "glimmer-1.5", tools: tools[:1],
			input:   header + quoted + glimmerEndMessageTag + lookup,
			content: quoted, calls: []string{"lookup"},
		},
		{
			name: "wrapper before prose with commentary tool", renderer: "glimmer-1.5", tools: tools,
			input:   header + quoted + glimmerEndMessageTag + lookup,
			content: quoted, calls: []string{"lookup"},
		},
		{
			name: "comparison in update", renderer: "glimmer-1.5", tools: tools[:1],
			input:   header + "<1 minute left.\n\n" + glimmerEndMessageTag + answer,
			content: "<1 minute left.\n\nDone",
		},
		{
			name: "comparison without tools", renderer: "glimmer-1.5",
			input:   header + "  <1 minute left.\n\n" + glimmerEndMessageTag + answer,
			content: "<1 minute left.\n\nDone",
		},
		{
			name: "quoted opener without tools", renderer: "glimmer-1.5",
			input:   header + "  " + glimmerATEMCallsOpen + "\n" + glimmerEndMessageTag + answer,
			content: glimmerATEMCallsOpen + "\n\n\nDone",
		},
		{
			name: "truncated example at end of turn", renderer: "glimmer-1.5", tools: tools[:1],
			input: header + update + glimmerEndTurnTag, content: update,
		},
		{
			name: "example with prose before call", renderer: "glimmer-1.5", tools: tools[:1],
			input:   header + example + glimmerEndMessageTag + real,
			content: example, calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "example with prose before call with commentary tool", renderer: "glimmer-1.5", tools: tools,
			input:   header + example + glimmerEndMessageTag + real,
			content: example, calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "example with prose before implicit call", renderer: "glimmer-1.5", tools: tools,
			input: header + example + real, content: example, calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "example with prose before answer", renderer: "glimmer-1.5", tools: tools,
			input: header + example + glimmerEndMessageTag + answer, content: example + "\n\nDone",
		},
		{
			name: "unlisted invoke before implicit call", renderer: "glimmer", tools: tools,
			input:   " to=other" + glimmerMessageTag + unlistedOpen + real,
			content: unlistedOpen, calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "unlisted invoke before explicit call", renderer: "glimmer-1.5", tools: tools,
			input:   " to=other" + glimmerMessageTag + unlistedOpen + glimmerEndMessageTag + real,
			content: unlistedOpen, calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "literal header and invoke prefix", renderer: "glimmer", tools: tools,
			input: lookupHeader + glimmerTestATEM("lookup", `<atem:parameter name="text">`+quotedOpen+glimmerATEMParamClose) + glimmerEndTurnTag,
			calls: []string{"lookup"}, callText: quotedOpen,
		},
		{
			name: "literal header and invoke example", renderer: "glimmer", tools: tools,
			input: lookupHeader + glimmerTestATEM("lookup", `<atem:parameter name="text">`+quotedExample+glimmerATEMParamClose) + glimmerEndTurnTag,
			calls: []string{"lookup"}, callText: quotedExample,
		},
		{
			name: "truncated tool before implicit call", renderer: "glimmer", tools: tools,
			input:   lookupHeader + open + real,
			wantErr: "missing ATEM function_calls wrapper",
		},
		{
			name: "truncated tool before quoted call", renderer: "glimmer-1.5", tools: tools,
			input:   lookupHeader + open + glimmerEndMessageTag + user + quote + glimmerEndTurnTag,
			wantErr: "missing ATEM function_calls wrapper",
		},
		{
			name: "truncated missing recipient before quoted call", renderer: "glimmer-1.5", tools: tools,
			input:   glimmerMessageTag + open + glimmerEndMessageTag + user + quote + glimmerEndTurnTag,
			content: open + "\n\n" + quote,
		},
		{
			name: "truncated missing recipient before padded quoted call", renderer: "glimmer-1.5", tools: tools,
			input:   glimmerMessageTag + open + glimmerEndTurnTag + "\n\u2002" + user + quote + glimmerEndTurnTag,
			content: open + "\n\n" + quote,
		},
		{
			name: "literal parameter close then user header", renderer: "glimmer-1.5", tools: tools,
			input: header + glimmerTestATEM("commentary", `<atem:parameter name="text">`+literalHeader+glimmerATEMParamClose) + glimmerEndTurnTag,
			calls: []string{"commentary"}, callText: literalHeader,
		},
		{
			name: "literal parameter close then invalid header", renderer: "glimmer-1.5", tools: tools,
			input: header + glimmerTestATEM("commentary", `<atem:parameter name="text">`+invalidHeader+glimmerATEMParamClose) + glimmerEndTurnTag,
			calls: []string{"commentary"}, callText: invalidHeader,
		},
		{
			name: "example with prose before implicit answer", renderer: "glimmer-1.5", tools: tools,
			input: header + example + answer, content: example + "\n\nDone",
		},
		{
			name: "example before padded real call", renderer: "glimmer-1.5", tools: tools,
			input:   header + example + glimmerEndMessageTag + "\n\u2002" + real,
			content: example, calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "truncated commentary example before parameterized call", renderer: "glimmer-1.5", tools: tools[:1],
			input: header + truncated + glimmerEndMessageTag + lookupHeader +
				glimmerTestATEM("lookup", `<atem:parameter name="text">real</atem:parameter>`) + glimmerEndTurnTag,
			content: truncated, calls: []string{"lookup"},
		},
		{
			name: "quoted invocation before call", renderer: "glimmer-1.5", tools: tools[:1],
			input:   padded + invocation + glimmerEndMessageTag + lookup,
			content: "\u00a0" + invocation, calls: []string{"lookup"},
		},
		{
			name: "control tokens in commentary tool argument", renderer: "glimmer-1.5", tools: tools,
			input: header + glimmerTestATEM("commentary", `<atem:parameter name="text">`+
				glimmerEndMessageTag+glimmerAssistantHeaderPrefix+" to=lookup"+glimmerMessageTag+`</atem:parameter>`) + glimmerEndTurnTag,
			calls: []string{"commentary"},
		},
		{
			name: "truncated argument cannot start another call", renderer: "glimmer-1.5", tools: tools,
			input: header + glimmerATEMCallsOpen + `<atem:invoke name="commentary"><atem:parameter name="text">` +
				glimmerEndMessageTag + lookup,
			wantErr: "unterminated ATEM parameter",
		},
		{
			name: "quoted invocation with commentary tool", renderer: "glimmer-1.5", tools: tools,
			input:   padded + invocation + glimmerEndMessageTag + lookup,
			content: "\u00a0" + invocation, calls: []string{"lookup"},
		},
		{
			name: "quoted invocation before implicit call", tools: tools,
			input:   header + invocation + lookup,
			content: invocation, calls: []string{"lookup"},
		},
		{
			name: "quoted invocation alone", renderer: "glimmer-1.5", tools: tools[:1],
			input:   header + invocation + glimmerEndMessageTag,
			content: invocation,
		},
		{
			name: "complete example is not a call", renderer: "glimmer-1.5", tools: tools[:1],
			input:   header + glimmerTestATEM("lookup", "") + glimmerEndMessageTag + lookup,
			content: glimmerTestATEM("lookup", ""), calls: []string{"lookup"},
		},
		{
			name: "literal header in example parameter", renderer: "glimmer-1.5", tools: tools[:1],
			input:   padded + quotedHeader + glimmerEndMessageTag + lookup,
			content: "\u00a0" + quotedHeader, calls: []string{"lookup"},
		},
		{
			name: "literal call opener in example parameter without hint", tools: tools[:1],
			input:   header + quotedCall + glimmerEndMessageTag + lookup,
			content: quotedCall, calls: []string{"lookup"},
		},
		{
			name: "implicit call after example parameter before wrapper close", renderer: "glimmer-1.5", tools: tools[:1],
			input:   header + openExample + lookup,
			content: openExample, calls: []string{"lookup"},
		},
		{
			name: "wrapper before padded invoke", renderer: "glimmer-1.5", tools: tools,
			input:   header + strings.Replace(glimmerTestATEM("lookup", ""), "\n", "\u00a0", 1) + glimmerEndTurnTag,
			wantErr: "does not match",
		},
		{
			name: "implicit commentary", renderer: "glimmer-1.5", tools: tools[:1],
			input:   implicit + glimmerEndMessageTag + lookup,
			content: "Checking.", thinking: "plan", calls: []string{"lookup"},
		},
		{
			name:    "implicit commentary without hint",
			input:   implicit + glimmerEndTurnTag,
			content: "Checking.", thinking: "plan",
		},
		// Ollama recovers complete calls and answers even when the model
		// skips EOM. Muse can leave these in reasoning or return ATEM text.
		{
			name:     "implicit user answer",
			input:    plan + glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag + "Done" + glimmerEndTurnTag,
			thinking: "plan", content: "Done",
		},
		{
			name: "implicit qualified tool", tools: tools,
			input:    plan + aliasCall + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"lookup"},
		},
		{
			name: "implicit qualified tool after unlisted call", tools: tools,
			input:    plan + unlisted + alias + glimmerTestATEM("lookup", "") + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"Bash", "lookup"},
		},
		{
			name: "quoted qualified tool stays in thinking", tools: tools,
			input:    plan + aliasCall + " is an example" + glimmerEndTurnTag,
			thinking: "plan" + aliasCall + " is an example",
		},
		{
			name: "qualified recipient with mismatched invocation", tools: tools,
			input:    plan + alias + glimmerTestATEM("Bash", "") + glimmerEndTurnTag,
			thinking: "plan" + alias + glimmerTestATEM("Bash", ""),
		},
		{
			name: "implicit tool at EOF", tools: tools,
			input:    plan + unlisted,
			thinking: "plan", calls: []string{"Bash"},
		},
		{
			name: "no EOM between declared tools", tools: tools,
			input: lookupHeader + glimmerTestATEM("lookup", "") + lookup,
			calls: []string{"lookup", "lookup"},
		},
		{
			name: "unlisted tool after thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + bash + glimmerTestATEM("Bash", "") + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"Bash"},
		},
		{
			name: "literal invoke close after thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + bash + glimmerTestATEM("Bash", `<atem:parameter name="command">echo '</atem:invoke>'</atem:parameter>`) + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"Bash"},
		},
		{
			name: "recipient differs from the tool after thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + strings.Replace(bash, "Bash", "tool", 1) + glimmerTestATEM("Bash", "") + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"Bash"},
		},
		{
			name: "quoted call stays in thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + glimmerEndMessageTag + answer,
			thinking: "plan" + unlisted, content: "Done",
		},
		{
			name: "quoted call with a literal terminator", renderer: "glimmer-1.5", tools: tools,
			input:    plan + literalCall + glimmerEndMessageTag + more + glimmerEndMessageTag + answer,
			thinking: "plan" + literalCall + " and more", content: "Done",
		},
		{
			name: "quoted call with a literal terminator before text", renderer: "glimmer-1.5", tools: tools,
			input:    plan + literalCall + " is an example" + glimmerEndMessageTag + answer,
			thinking: "plan" + literalCall + " is an example", content: "Done",
		},
		{
			name: "terminator quoted in thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + glimmerEndMessageTag + " ends a message" + glimmerEndMessageTag + more + glimmerEndMessageTag + answer,
			thinking: "plan and more", content: "Done",
		},
		{
			name: "leftover text before a short header", renderer: "glimmer-1.5", tools: tools,
			input:   user[len(glimmerAssistantHeaderPrefix):] + "Use " + glimmerEndMessageTag + " here" + glimmerEndMessageTag + " to=self" + glimmerMessageTag + "plan",
			content: "Use ", thinking: "plan",
		},
		{
			name:    "two terminators at the end",
			input:   answer[len(glimmerAssistantHeaderPrefix):] + "\n" + glimmerEndMessageTag,
			content: "Done",
		},
		{
			name: "separate calls after thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + glimmerEndMessageTag + "\n\u2002" + glob + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"Bash", "Glob"},
		},
		{
			name: "separate calls after thinking then an answer", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + unlisted + glimmerEndMessageTag + glob + glimmerEndMessageTag + answer,
			thinking: "plan", calls: []string{"Bash", "Bash", "Glob"}, content: "Done",
		},
		{
			name: "call after thinking then a declared tool", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + glimmerEndMessageTag + lookup,
			thinking: "plan", calls: []string{"Bash", "lookup"},
		},
		{
			name: "call after thinking with only a terminator left", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + glimmerEndMessageTag,
			thinking: "plan", calls: []string{"Bash"},
		},
		{
			name: "calls in a row after thinking", renderer: "glimmer-1.5", tools: tools,
			input:    plan + bash + glimmerTestATEM("Bash", "") + bash + glimmerTestATEM("Bash", "") + lookup,
			thinking: "plan", calls: []string{"Bash", "Bash", "lookup"},
		},
		{
			name: "call before an implicit answer", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + answer,
			thinking: "plan", calls: []string{"Bash"}, content: "Done",
		},
		{
			name: "call before an implicit answer with no recipient", renderer: "glimmer-1.5", tools: tools,
			input:    plan + unlisted + glimmerAssistantHeaderPrefix + glimmerMessageTag + "Done" + glimmerEndTurnTag,
			thinking: "plan", calls: []string{"Bash"}, content: "Done",
		},
		{
			name: "namespaced recipient calling another tool", renderer: "glimmer-1.5", tools: tools,
			input:    plan + strings.Replace(bash, "Bash", "lookup.lookup", 1) + glimmerTestATEM("Bash", "") + glimmerEndTurnTag,
			thinking: "plan" + strings.Replace(bash, "Bash", "lookup.lookup", 1) + glimmerTestATEM("Bash", ""),
		},
		{
			name: "cut-off call to a declared tool before another call", renderer: "glimmer-1.5", tools: tools,
			input:   " to=tool<|message|>" + cutOff + glimmerEndMessageTag + lookup,
			content: cutOff, calls: []string{"lookup"},
		},
		{
			name: "call quoted in an argument", renderer: "glimmer-1.5", tools: tools,
			input: " to=tool<|message|>" + glimmerTestATEM("Write", `<atem:parameter name="text">`+lookupHeader+glimmerTestATEM("lookup", "")+`</atem:parameter>`) + glimmerEndTurnTag,
			calls: []string{"Write"},
		},
		{
			name: "call with a parameter quoted in a declared tool's argument", renderer: "glimmer-1.5", tools: tools,
			input: lookupHeader + glimmerTestATEM("lookup", `<atem:parameter name="text">`+quotedReal+`</atem:parameter>`) + glimmerEndTurnTag,
			calls: []string{"lookup"}, callText: quotedReal,
		},
		{
			name: "blank lines between tags", renderer: "glimmer-1.5", tools: tools,
			input: strings.ReplaceAll(real, ">\n", ">\n\n  "), calls: []string{"lookup"}, callText: "real",
		},
		{
			name: "answer quoted in a declared tool's argument", renderer: "glimmer-1.5", tools: tools,
			input: " to=tool<|message|>" + glimmerTestATEM("lookup", `<atem:parameter name="text">x<|eom|><|start|>assistant to=user<|message|>y</atem:parameter>`) + glimmerEndTurnTag,
			calls: []string{"lookup"},
		},
		{
			name: "partial header does not expose thinking", renderer: "glimmer-1.5", tools: tools,
			input: plan + unfinished, thinking: "plan" + unfinished,
		},
		// Bash is not declared here. Its incomplete invocation cannot end
		// thinking, but the complete lookup that follows can. A declared
		// tool is parsed strictly: a truncated wrapper is an error instead.
		// In neither case may lookup's arguments become part of Bash's.
		{
			name: "truncated call cannot borrow the next call's closing tags", renderer: "glimmer-1.5", tools: tools,
			input:    plan + partial + lookupHeader + glimmerTestATEM("lookup", `<atem:parameter name="text">abc</atem:parameter>`) + glimmerEndTurnTag,
			thinking: "plan" + partial, calls: []string{"lookup"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			check := func(chunks ...string) {
				t.Helper()
				p := ParserForRenderer("glimmer", tc.renderer)
				p.Init(tc.tools, nil, nil)
				var content, thinking string
				var calls []string
				var err error
				for i, chunk := range chunks {
					text, think, got, e := p.Add(chunk, i == len(chunks)-1)
					content += text
					thinking += think
					for _, call := range got {
						if tc.callText != "" {
							if text, _ := call.Function.Arguments.Get("text"); text != tc.callText || call.Function.Index != 0 {
								t.Fatalf("chunks %q: got call %#v, want text=%q at index 0", chunks, call, tc.callText)
							}
						}
						calls = append(calls, call.Function.Name)
					}
					if e != nil {
						err = e
						break
					}
				}
				if content != tc.content || thinking != tc.thinking || !reflect.DeepEqual(calls, tc.calls) {
					t.Fatalf("chunks %q: content=%q thinking=%q calls=%v err=%v", chunks, content, thinking, calls, err)
				}
				if tc.wantErr != "" {
					if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
						t.Fatalf("chunks %q: err=%v, want %q", chunks, err, tc.wantErr)
					}
				} else if err != nil {
					t.Fatalf("chunks %q: %v", chunks, err)
				}
			}
			check(tc.input)
			for i := 0; i <= len(tc.input); i++ {
				check(tc.input[:i], tc.input[i:])
			}
			chunks := make([]string, len(tc.input))
			for i := range chunks {
				chunks[i] = tc.input[i : i+1]
			}
			check(chunks...)
		})
	}
}

func TestGlimmerParserRejectsMismatchedATEMInvoke(t *testing.T) {
	tools := []api.Tool{
		glimmerTestTool("get_weather", nil),
		glimmerTestTool("commentary", nil),
		glimmerTestTool("read&write", nil),
		glimmerTestTool("read&amp;write", nil),
	}
	for _, tc := range []struct{ recipient, invoke string }{
		{"get_weather", "read_file"},
		{"commentary", "get_weather"},
		{"read&write", "read&amp;write"},
		{"read&amp;write", "read&write"},
	} {
		p := &GlimmerParser{}
		p.Init(tools, nil, nil)
		_, _, calls, err := p.Add(" to="+tc.recipient+glimmerMessageTag+glimmerTestATEM(tc.invoke, ""), true)
		if err == nil || !strings.Contains(err.Error(), "does not match") || len(calls) != 0 {
			t.Errorf("recipient=%q invoke=%q: calls=%v error=%v, want recipient mismatch", tc.recipient, tc.invoke, calls, err)
		}
	}
}

func TestGlimmerParserRejectsMalformedATEM(t *testing.T) {
	tool := glimmerTestTool("get_weather", nil)
	p := &GlimmerParser{}
	p.Init([]api.Tool{tool}, nil, nil)
	_, _, _, err := p.Add(` to=get_weather<|message|>{"city":"SF"}`, true)
	if err == nil || !strings.Contains(err.Error(), "function_calls wrapper") {
		t.Fatalf("error = %v, want missing wrapper", err)
	}
}

// TestGlimmerParserFumbledRecipientToolCallFallback covers the observed failure
// mode where the model emits a well-formed ATEM block for a declared tool but
// fumbles the recipient header — omitting it, addressing the namespace or the
// user, or naming the wrapper element. The block must come back as the tool
// call named by the invoke element, never as raw XML content.
func TestGlimmerParserFumbledRecipientToolCallFallback(t *testing.T) {
	atem := glimmerTestATEM("muse.bash", `<atem:parameter name="command">pwd && ls -la</atem:parameter>
`)
	cases := map[string]struct {
		input    string
		thinking string
		content  string
	}{
		"namespace recipient": {input: ` to=muse<|message|>` + atem + `<|eom|>`},
		"missing recipient":   {input: `<|message|>` + atem + `<|eom|>`},
		"user recipient":      {input: ` to=user<|message|>` + atem + `<|eot|>`},
		"wrapper as recipient": {
			input: ` to=atem:function_calls<|message|>` + atem + `<|eom|>`,
		},
		"after thinking": {
			input:    ` to=self<|message|>let me look<|eom|><|start|>assistant<|message|>` + atem + `<|eom|>`,
			thinking: "let me look",
		},
		"implicit boundary": {
			input:   `<|message|>` + atem + `<|start|>assistant to=user<|message|>Done<|eot|>`,
			content: "Done",
		},
	}
	tools := []api.Tool{glimmerTestTool("muse.bash", map[string]api.ToolProperty{
		"command": {Type: api.PropertyType{"string"}},
	})}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			p := &GlimmerParser{}
			p.Init(tools, nil, nil)
			content, thinking, calls, err := p.Add(tc.input, true)
			if err != nil {
				t.Fatal(err)
			}
			if content != tc.content || thinking != tc.thinking || len(calls) != 1 {
				t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
			}
			if calls[0].Function.Name != "muse.bash" {
				t.Fatalf("call name = %q, want muse.bash", calls[0].Function.Name)
			}
			if command, ok := calls[0].Function.Arguments.Get("command"); !ok || command != "pwd && ls -la" {
				t.Fatalf("command = %#v, %v; want pwd && ls -la", command, ok)
			}
		})
	}
}

// TestGlimmerParserFumbledRecipientStreaming re-runs the fallback at every chunk
// boundary: the held block must never leak partial XML into the content
// stream regardless of where the model output is split.
func TestGlimmerParserFumbledRecipientStreaming(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("muse.bash", map[string]api.ToolProperty{
		"command": {Type: api.PropertyType{"string"}},
	})}
	input := `<|message|>` + glimmerTestATEM("muse.bash", `<atem:parameter name="command">pwd</atem:parameter>
`) + `<|eom|>`

	for split := 0; split <= len(input); split++ {
		p := &GlimmerParser{}
		p.Init(tools, nil, nil)

		var content, thinking string
		var calls []api.ToolCall
		for i, chunk := range []string{input[:split], input[split:]} {
			gotContent, gotThinking, gotCalls, err := p.Add(chunk, i == 1)
			if err != nil {
				t.Fatalf("split %d: %v", split, err)
			}
			content += gotContent
			thinking += gotThinking
			calls = append(calls, gotCalls...)
		}

		if content != "" || thinking != "" || len(calls) != 1 {
			t.Fatalf("split %d: content=%q thinking=%q calls=%v", split, content, thinking, calls)
		}
		if calls[0].Function.Name != "muse.bash" {
			t.Fatalf("split %d: call name = %q", split, calls[0].Function.Name)
		}
	}
}

func TestGlimmerParserPendingCallChain(t *testing.T) {
	p := &GlimmerParser{}
	p.Init([]api.Tool{glimmerTestTool("Read", nil)}, nil, nil)
	header := glimmerAssistantHeaderPrefix + " to=Bash" + glimmerMessageTag
	prefix := " to=self" + glimmerMessageTag + "plan" + header +
		glimmerATEMCallsOpen + `<atem:invoke name="Bash"><atem:parameter name="command">`
	if c, h, calls, err := p.Add(prefix, false); err != nil || c != "" || h != "plan" || len(calls) != 0 {
		t.Fatalf("prefix: content=%q thinking=%q calls=%v err=%v", c, h, calls, err)
	}

	// With room to append, neither extending the parameter nor waiting for
	// the next header should copy the buffer or decode the first call again.
	p.buffer.Grow(1024)
	pending := func(chunk string) {
		if c, h, calls, err := p.Add(chunk, false); err != nil || c != "" || h != "" || len(calls) != 0 {
			t.Fatalf("chunk %q: content=%q thinking=%q calls=%v err=%v", chunk, c, h, calls, err)
		}
	}
	if n := testing.AllocsPerRun(100, func() { pending("x") }); n != 0 {
		t.Errorf("parameter: %v allocations per chunk, want none", n)
	}
	pending(glimmerATEMParamClose + glimmerATEMInvokeClose + glimmerATEMCallsClose)
	if n := testing.AllocsPerRun(100, func() { pending(" ") }); n != 0 {
		t.Errorf("next header: %v allocations per chunk, want none", n)
	}

	second := header + glimmerTestATEM("Bash", "") + glimmerEndTurnTag
	for i := range len(second) - 1 {
		pending(second[i : i+1])
	}
	c, h, calls, err := p.Add(second[len(second)-1:], false)
	if err != nil || c != "" || h != "" || len(calls) != 2 || calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
		t.Fatalf("terminator: content=%q thinking=%q calls=%v err=%v", c, h, calls, err)
	}
	if c, h, calls, err := p.Add("", true); err != nil || c != "" || h != "" || len(calls) != 0 {
		t.Fatalf("EOF: content=%q thinking=%q calls=%v err=%v", c, h, calls, err)
	}

	p.Init([]api.Tool{glimmerTestTool("Read", nil)}, nil, nil)
	if _, _, calls, err := p.Add(prefix+glimmerATEMParamClose+glimmerATEMInvokeClose+glimmerATEMCallsClose+glimmerEndMessageTag, false); err != nil || len(calls) != 0 {
		t.Fatalf("terminator before a header: calls=%v err=%v", calls, err)
	}
	p.buffer.Grow(1024)
	if n := testing.AllocsPerRun(100, func() { pending(" ") }); n != 0 {
		t.Errorf("header after a terminator: %v allocations per chunk, want none", n)
	}
}

func TestGlimmerScanResumesAtSplitTag(t *testing.T) {
	scan := glimmerScan{status: glimmerHeaderPending}
	prefix := glimmerATEMCallsOpen + `<atem:invoke name="Bash"><atem:parameter name="command">` + strings.Repeat("x", 4096)
	for i := range len(glimmerATEMParamClose) {
		if _, status := scan.read(prefix+glimmerATEMParamClose[:i], false); status != glimmerHeaderPending || scan.pos != len(prefix) {
			t.Fatalf("split %d: status=%v resume=%d, want to wait at %d", i, status, scan.pos, len(prefix))
		}
	}
	body := prefix + glimmerATEMParamClose + glimmerATEMInvokeClose + "\u2002" + glimmerATEMCallsClose
	for i := len(prefix) + len(glimmerATEMParamClose); i < len(body); i++ {
		if _, status := scan.read(body[:i], false); status != glimmerHeaderPending {
			t.Fatalf("byte %d: status=%v, want to wait", i, status)
		}
	}
	if end, status := scan.read(body+glimmerEndTurnTag, false); status != glimmerHeaderValid || end != len(body) {
		t.Fatalf("status=%v end=%d, want the call to end at %d", status, end, len(body))
	}
}

func TestGlimmerParserRecoveredCallLiteralTags(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("ns.Read", nil)}
	for _, tc := range []struct{ recipient, name, command string }{
		{"Bash", "Bash", `grep -n "</atem:invoke>" glimmer.go`},
		{"ns", "ns.Read", glimmerATEMInvokeClose + glimmerEndMessageTag},
		{"ns", "ns.Read", glimmerEndMessageTag + glimmerATEMCallsOpen},
	} {
		body := glimmerTestATEM(tc.name, `<atem:parameter name="command">`+tc.command+`</atem:parameter>`)
		input := " to=" + tc.recipient + glimmerMessageTag + body + glimmerEndMessageTag
		p := &GlimmerParser{}
		p.Init(tools, nil, nil)
		content, thinking, calls, err := p.Add(input, false)
		if err != nil || content != "" || thinking != "" || len(calls) != 1 || calls[0].Function.Name != tc.name {
			t.Errorf("%q: content=%q thinking=%q calls=%v err=%v", tc.command, content, thinking, calls, err)
			continue
		}
		if got, _ := calls[0].Function.Arguments.Get("command"); got != tc.command {
			t.Errorf("command = %q, want %q", got, tc.command)
		}
	}
}

func TestGlimmerParserLiteralWrapperOpener(t *testing.T) {
	tool := glimmerTestTool("lookup", nil)
	value := "example " + glimmerEndMessageTag + glimmerATEMCallsOpen + `<atem:invoke name="other">`
	body := glimmerTestATEM("lookup", `<atem:parameter name="text">`+value+glimmerATEMParamClose)
	for _, header := range []string{" to=lookup", " to=user"} {
		glimmerCheckATEMCall(t, &GlimmerParser{}, []api.Tool{tool}, header+glimmerMessageTag+body+glimmerEndMessageTag,
			"lookup", map[string]any{"text": value})
	}
}

func TestGlimmerParserLiteralParameterDelimiters(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("ns.Read", nil), glimmerTestTool("commentary", nil)}
	header := glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag
	lookalike := glimmerEndTurnTag + " and " + glimmerAssistantHeaderPrefix + "X" + glimmerMessageTag + glimmerATEMCallsOpen + `<atem:invoke name="other">`
	for _, tc := range []struct{ recipient, name, value string }{
		{"ns.Read", "ns.Read", lookalike},
		{"", "ns.Read", lookalike},
		{"ns.Read", "ns.Read", header + " mentions " + glimmerATEMCallsOpen},
		{"user", "ns.Read", header + " mentions " + glimmerATEMCallsOpen},
		{"ns.Read", "ns.Read", header + glimmerATEMCallsOpen + "\u2002"},
		{"user", "ns.Read", header + " mentions " + glimmerATEMCallsOpen + `<atem:invoke name="other">`},
		{"ns.Read", "ns.Read", "echo </atem:parameter> in message"},
		{"ns.Read", "ns.Read", glimmerATEMInvokeClose + glimmerATEMCallsClose + glimmerEndMessageTag},
		{"ns", "ns.Read", "a </atem:parameter> b </atem:parameter>"},
		{"", "ns.Read", glimmerATEMCallsClose + glimmerEndTurnTag},
		{"Bash", "Bash", "echo </atem:parameter>" + glimmerEndMessageTag + " here"},
		{"commentary", "commentary", "example </atem:parameter>" + glimmerEndMessageTag + " text"},
		{"commentary", "commentary", "example </atem:parameter> is literal " + glimmerEndTurnTag + " text"},
		{"commentary", "commentary", "first " + glimmerATEMParamClose + " then " + header + " here"},
		{"commentary", "commentary", "first " + glimmerATEMParamClose + " then " + glimmerEndMessageTag + header + " here"},
		{"commentary", "commentary", "first " + glimmerATEMParamClose + "\u2002" + glimmerEndTurnTag + "\n" + header + " here"},
		{"commentary", "commentary", "first " + glimmerATEMParamClose + glimmerEndMessageTag + glimmerAssistantHeaderPrefix + " is literal"},
		{"commentary", "commentary", "first " + glimmerATEMParamClose + " then " + header + " here " + glimmerATEMCallsOpen},
	} {
		t.Run(tc.recipient+"/"+tc.value, func(t *testing.T) {
			body := glimmerTestATEM(tc.name, `<atem:parameter name="command">`+tc.value+glimmerATEMParamClose+
				"\n"+`<atem:parameter name="other">next</atem:parameter>`)
			input := glimmerMessageTag + body + glimmerEndMessageTag
			if tc.recipient != "" {
				input = " to=" + tc.recipient + input
			}
			for split := range len(input) {
				p := &GlimmerParser{renderer: "glimmer-1.5"}
				p.Init(tools, nil, nil)
				if c, h, calls, err := p.Add(input[:split], false); err != nil || c != "" || h != "" || len(calls) != 0 {
					t.Fatalf("premature output at byte %d: %q %q %v %v", split, c, h, calls, err)
				}
				c, h, calls, err := p.Add(input[split:], false)
				if err != nil || c != "" || h != "" || len(calls) != 1 || calls[0].Function.Name != tc.name {
					t.Fatalf("split %d: %q %q %v %v", split, c, h, calls, err)
				}
				want := map[string]any{"command": tc.value, "other": "next"}
				if got := calls[0].Function.Arguments.ToMap(); !reflect.DeepEqual(got, want) {
					t.Fatalf("split %d: got %#v, want %#v", split, got, want)
				}
				if c, h, calls, err := p.Add("", true); err != nil || c != "" || h != "" || len(calls) != 0 {
					t.Fatalf("extra output at EOF: %q %q %v %v", c, h, calls, err)
				}
			}
		})
	}
}

func TestGlimmerParserTruncatedWrapperBeforeCall(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("Read", nil)}
	first := glimmerMessageTag + glimmerATEMCallsOpen + `<atem:invoke name="Read"><atem:parameter name="command">before</atem:parameter>`
	second := glimmerAssistantHeaderPrefix + " to=Read" + glimmerMessageTag +
		glimmerTestATEM("Read", `<atem:parameter name="command">after</atem:parameter>`) + glimmerEndTurnTag
	for _, header := range []string{" to=Read", ""} {
		input := header + first + glimmerEndMessageTag + second
		for split := range len(input) {
			p := &GlimmerParser{}
			p.Init(tools, nil, nil)
			var content string
			var recovered int
			for i, part := range []string{input[:split], input[split:]} {
				text, thinking, calls, err := p.Add(part, i == 1)
				content += text
				if thinking != "" || header == "" && err != nil {
					t.Fatalf("header %q split %d: thinking=%q err=%v", header, split, thinking, err)
				}
				for _, call := range calls {
					if command, _ := call.Function.Arguments.Get("command"); command != "after" || call.Function.Name != "Read" || call.Function.Index != 0 {
						t.Fatalf("header %q split %d: unexpected call: %#v", header, split, call)
					}
					recovered++
				}
				if err != nil {
					break
				}
			}
			if header == "" && (recovered != 1 || content != strings.TrimPrefix(first, glimmerMessageTag)) {
				t.Fatalf("split %d: content=%q recovered=%d, want truncated text and one Read", split, content, recovered)
			}
		}
	}
}

func TestGlimmerParserTruncatedCallCannotBorrowLaterMessageClose(t *testing.T) {
	laterBody := "literal " + glimmerATEMInvokeClose + glimmerATEMCallsClose
	laterMessage := glimmerEndMessageTag + glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag + laterBody + glimmerEndTurnTag
	for _, tc := range []struct{ name, truncated string }{
		{
			name:      "open parameter control",
			truncated: glimmerATEMCallsOpen + `<atem:invoke name="Bash"><atem:parameter name="command">abc`,
		},
		{
			name:      "no parameter",
			truncated: glimmerATEMCallsOpen + `<atem:invoke name="Bash">`,
		},
		{
			name:      "closed parameter",
			truncated: glimmerATEMCallsOpen + `<atem:invoke name="Bash"><atem:parameter name="command">abc</atem:parameter>`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := " to=Bash" + glimmerMessageTag + tc.truncated + laterMessage
			check := func(chunks ...string) {
				t.Helper()
				p := &GlimmerParser{renderer: "glimmer-1.5"}
				p.Init([]api.Tool{glimmerTestTool("Read", nil)}, nil, nil)
				var content, thinking string
				var calls []api.ToolCall
				for i, chunk := range chunks {
					gotContent, gotThinking, gotCalls, err := p.Add(chunk, i == len(chunks)-1)
					if err != nil {
						t.Fatalf("chunk %d: %v", i, err)
					}
					content += gotContent
					thinking += gotThinking
					calls = append(calls, gotCalls...)
				}
				want := tc.truncated + laterBody
				if content != want || thinking != "" || len(calls) != 0 {
					t.Fatalf("content=%q thinking=%q calls=%v, want content=%q and no thinking or calls", content, thinking, calls, want)
				}
			}

			check(input)
			for split := 0; split <= len(input); split++ {
				check(input[:split], input[split:])
			}
			chunks := make([]string, len(input))
			for i := range chunks {
				chunks[i] = input[i : i+1]
			}
			check(chunks...)
		})
	}
}

func TestGlimmerParserUndeclaredArgumentValues(t *testing.T) {
	for _, tc := range []struct {
		name, value, want string
	}{
		{name: "integer", value: "42", want: `{"value":42}`},
		{name: "large integer", value: "9007199254740993", want: `{"value":9007199254740993}`},
		{name: "nested large integer", value: `{"ids":[9007199254740993]}`, want: `{"value":{"ids":[9007199254740993]}}`},
		{name: "large exponent", value: "1e300", want: `{"value":1e300}`},
		{name: "too large", value: "1e400", want: `{"value":"1e400"}`},
		{name: "nested too large", value: `{"limit":1e400}`, want: `{"value":"{\"limit\":1e400}"}`},
		{name: "decimal", value: "3.14", want: `{"value":3.14}`},
		{name: "quoted string", value: `"hello"`, want: `{"value":"hello"}`},
		{name: "boolean", value: "true", want: `{"value":true}`},
		{name: "null", value: "null", want: `{"value":null}`},
		{name: "array", value: "[1,2,3]", want: `{"value":[1,2,3]}`},
		{name: "literal text", value: "3 emails", want: `{"value":"3 emails"}`},
		{name: "trailing text", value: "42 trailing", want: `{"value":"42 trailing"}`},
		{name: "malformed array suffix", value: "42]", want: `{"value":"42]"}`},
		{name: "malformed object suffix", value: "42}", want: `{"value":"42}"}`},
		{name: "malformed suffix and trailing text", value: "42] trailing", want: `{"value":"42] trailing"}`},
		{name: "malformed boolean suffix", value: "true]", want: `{"value":"true]"}`},
		{name: "malformed string suffix", value: `"x"}`, want: `{"value":"\"x\"}"}`},
		{name: "malformed composite suffix", value: `{"x":1}]`, want: `{"value":"{\"x\":1}]"}`},
		{name: "empty", value: "", want: `{"value":""}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := glimmerTestATEM("Lookup", `<atem:parameter name="value">`+tc.value+`</atem:parameter>`)
			input := " to=Lookup" + glimmerMessageTag + body + glimmerEndTurnTag
			p := &GlimmerParser{}
			p.Init([]api.Tool{glimmerTestTool("Read", nil)}, nil, nil)
			content, thinking, calls, err := p.Add(input, true)
			if err != nil || content != "" || thinking != "" || len(calls) != 1 || calls[0].Function.Name != "Lookup" {
				t.Fatalf("content=%q thinking=%q calls=%v err=%v", content, thinking, calls, err)
			}
			got, err := json.Marshal(calls[0].Function.Arguments)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Errorf("arguments = %s, want %s", got, tc.want)
			}
			// Clients read these, and send them back in the next request.
			if err := json.Unmarshal(got, new(api.ToolCallFunctionArguments)); err != nil {
				t.Errorf("arguments %s: %v", got, err)
			}
		})
	}
}

func TestGlimmerParserUndeclaredToolCall(t *testing.T) {
	// Claude Code needs a structured call to report that Bash is unavailable.
	tools := []api.Tool{glimmerTestTool("Read", nil)}
	const command = `grep "</atem:invoke>|</atem:function_calls>|<|eom|>|<|start|>assistant<|message|>" glimmer.go`
	body := glimmerTestATEM("Bash", `<atem:parameter name="command">`+command+`</atem:parameter>
<atem:parameter name="run_in_background">false</atem:parameter>
<atem:parameter name="ids">[1234567890123456789]</atem:parameter>
<atem:parameter name="since">2026-12-22</atem:parameter>`)
	want := map[string]any{
		"command":           command,
		"run_in_background": false,
		"ids":               []any{json.Number("1234567890123456789")},
		"since":             "2026-12-22",
	}
	// Glimmer 1.5 also lists "tool" as a recipient.
	for _, recipient := range []string{"Bash", "tool", "Bash.Bash"} {
		t.Run(recipient, func(t *testing.T) {
			input := " to=" + recipient + "<|message|>" + body + glimmerEndTurnTag
			glimmerCheckATEMCall(t, &GlimmerParser{}, tools, input, "Bash", want)
		})
	}
}

func TestGlimmerParserBrokenCallDoesNotHoldAnswer(t *testing.T) {
	const invoke = `<atem:invoke name="Bash"><atem:parameter name="command">ls`
	const param = invoke + glimmerATEMParamClose
	for name, call := range map[string]string{
		"cut off in the name":    `<atem:invoke name="Ba`,
		"cut off after the name": `<atem:invoke name="Bash">`,
		"missing invoke close":   param + glimmerATEMCallsClose,
		"missing wrapper close":  param + glimmerATEMInvokeClose,
		"two calls in one block": strings.Repeat(param+glimmerATEMInvokeClose, 2) + glimmerATEMCallsClose,
	} {
		for _, before := range []string{"", " to=self<|message|>plan<|start|>assistant"} {
			p := &GlimmerParser{}
			p.Init([]api.Tool{glimmerTestTool("Read", nil)}, nil, nil)
			input := before + " to=Bash<|message|>" + glimmerATEMCallsOpen + call + "<|eom|><|start|>assistant to=user<|message|>Done"
			content, _, calls, err := p.Add(input, false)
			if err != nil || len(calls) != 0 || !strings.HasSuffix(content, "Done") || strings.Contains(content, "<|") {
				t.Errorf("%s after %q: content=%q calls=%v err=%v", name, before, content, calls, err)
			}
		}
	}
}

// A whole call comes back as written, whatever its argument quotes.
func TestGlimmerParserArgumentQuotesMessages(t *testing.T) {
	const answer = "<|start|>assistant to=user<|message|>Done"
	const header = "<|start|>assistant to=lookup<|message|>"
	call := glimmerTestATEM("lookup", `<atem:parameter name="text">quoted</atem:parameter>`)
	cutOff, _, _ := strings.Cut(call, glimmerATEMParamClose)
	for name, value := range map[string]string{
		"answer":                 "a<|eom|>" + answer,
		"answer, no recipient":   "a<|eom|><|start|>assistant<|message|>Done",
		"thinking":               "a<|eom|><|start|>assistant to=self<|message|>b",
		"short header":           "a<|eom|> to=lookup<|message|>b",
		"end of a call":          "a</atem:invoke></atem:function_calls><|eom|>" + answer,
		"call":                   call,
		"call in text":           "a " + call + " b",
		"call in a call":         "a " + glimmerTestATEM("lookup", `<atem:parameter name="text">b `+call+`</atem:parameter>`),
		"call with a header":     "a<|eom|>" + header + call + "<|eot|>",
		"call then an answer":    "a<|eom|>" + header + call + "<|eom|>" + answer + "<|eot|>",
		"sample call":            "a " + strings.Replace(call, glimmerATEMInvokeClose, "\n...\n"+glimmerATEMInvokeClose, 1) + "<|eom|>" + answer,
		"cut-off call":           "a " + cutOff,
		"call cut after a value": "a" + header + cutOff + glimmerATEMParamClose,
	} {
		for _, to := range [][2]string{{" to=lookup", "lookup"}, {" to=tool", "lookup"}, {"", "lookup"}, {" to=Bash", "Bash"}, {" to=tool", "Bash"}} {
			for _, before := range []string{"", " to=self<|message|>plan<|start|>assistant"} {
				input := before + to[0] + glimmerMessageTag + glimmerTestATEM(to[1], `<atem:parameter name="text">`+value+glimmerATEMParamClose) +
					"\n\u2002" + glimmerEndMessageTag + header + call + "\n"
				for _, size := range []int{len(input), 1} {
					p := &GlimmerParser{}
					p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
					var content string
					var got []string
					for i := 0; i < len(input); i += size {
						text, _, calls, err := p.Add(input[i:i+size], i+size == len(input))
						if err != nil {
							t.Fatalf("%s, %q after %q: %v", name, to, before, err)
						}
						content += text
						for _, call := range calls {
							text, _ := call.Function.Arguments.Get("text")
							got = append(got, call.Function.Name, text.(string))
						}
					}
					if want := []string{to[1], value, "lookup", "quoted"}; content != "" || !reflect.DeepEqual(got, want) {
						t.Errorf("%s, %q after %q: content=%q calls=%q, want %q", name, to, before, content, got, want)
					}
				}
			}
		}
	}
}

// Nothing the model writes after a call that it cuts off becomes part of it.
func TestGlimmerParserMessagesAfterCutOffCall(t *testing.T) {
	const cutOff = glimmerATEMCallsOpen + `<atem:invoke name="lookup"><atem:parameter name="text">abc`
	const self = "<|start|>assistant to=self<|message|>secret"
	const answer = "<|start|>assistant to=user<|message|>Done<|eot|>"
	call := "<|message|>" + glimmerTestATEM("lookup", `<atem:parameter name="text">real</atem:parameter>`)
	for _, tc := range []struct {
		name, next, content, thinking string
		calls                         int
	}{
		{"answer", "<|eom|>" + answer, "Done", "", 0},
		{"answer, no terminator", answer, "Done", "", 0},
		{"thinking, answer", "<|eom|>" + self + "<|eom|>" + answer, "Done", "secret", 0},
		{"thinking, answer, no terminator", self + "<|eom|>" + answer, "Done", "secret", 0},
		{"thinking, call", "<|eom|>" + self + "<|eom|><|start|>assistant to=lookup" + call, "", "secret", 1},
		{"call, answer", "<|eom|><|start|>assistant to=lookup" + call + "<|eom|>" + answer, "Done", "", 1},
		{"short header", "<|eom|> to=lookup" + call + "<|eot|>", "", "", 1},
		{"short header, answer", "<|eom|>to=lookup" + call + "<|eom|>" + answer, "Done", "", 1},
		{"two calls in one block, answer", "<|eom|><|start|>assistant to=tool" + strings.Replace(call, "</atem:invoke>", "</atem:invoke><atem:invoke>", 1) + "<|eom|>" + answer, "Done", "", 0},
	} {
		for _, to := range []string{"", " to=user", " to=tool", " to=commentary"} {
			for _, cut := range []string{cutOff, cutOff + glimmerATEMParamClose, cutOff + glimmerATEMInvokeClose + glimmerATEMCallsClose} {
				input := to + glimmerMessageTag + cut + tc.next
				for _, size := range []int{len(input), 1} {
					p := &GlimmerParser{renderer: "glimmer-1.5"}
					p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
					var content, thinking string
					var calls []api.ToolCall
					for i := 0; i < len(input); i += size {
						text, think, got, err := p.Add(input[i:i+size], i+size == len(input))
						if err != nil {
							t.Fatalf("%s after %q: %v", tc.name, input, err)
						}
						content += text
						thinking += think
						calls = append(calls, got...)
					}
					rest, ok := strings.CutPrefix(content, cut)
					if !ok || !strings.HasSuffix(rest, tc.content) || strings.Contains(rest, "<|") || thinking != tc.thinking || len(calls) != tc.calls {
						t.Errorf("%s after %q%q: content=%q thinking=%q calls=%v", tc.name, to, cut, content, thinking, calls)
					}
					for _, call := range calls {
						if text, _ := call.Function.Arguments.Get("text"); text != "real" {
							t.Errorf("%s after %q%q: call=%v", tc.name, to, cut, call)
						}
					}
				}
			}
		}
	}
}

func TestGlimmerParserMissingInvokeCloseDoesNotHoldAnswer(t *testing.T) {
	call := strings.Replace(glimmerTestATEM("lookup", `<atem:parameter name="n">1</atem:parameter>`), glimmerATEMInvokeClose, "", 1)
	answer := glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag + "Done"
	for _, header := range []string{"", " to=user", " to=tool", " to=commentary", " to=lookup"} {
		for _, end := range []string{"", glimmerEndMessageTag, "\n" + glimmerEndTurnTag + "\n"} {
			p := &GlimmerParser{renderer: "glimmer-1.5"}
			p.Init([]api.Tool{glimmerTestTool("lookup", nil), glimmerTestTool("commentary", nil)}, nil, nil)
			content, _, calls, err := p.Add(header+glimmerMessageTag+call+end+answer, false)
			if header == " to=lookup" {
				if err == nil {
					t.Errorf("to=lookup ending in %q: no error yet, content=%q calls=%v", end, content, calls)
				}
				continue
			}
			if err != nil || len(calls) != 0 || !strings.HasPrefix(content, call) || !strings.HasSuffix(content, "Done") || strings.Contains(content, "<|") {
				t.Errorf("%q ending in %q: content=%q calls=%v err=%v", header, end, content, calls, err)
			}
		}
	}
}

// Reading a call again for each token takes minutes here instead of milliseconds.
func TestGlimmerParserReadsLongCallsOnce(t *testing.T) {
	const thinking = " to=self<|message|>plan"
	const bash = "<|start|>assistant to=Bash<|message|>"
	long := bash + glimmerTestATEM("Bash", `<atem:parameter name="command">`+strings.Repeat("if a < b { c() }\n", 1<<15)+`</atem:parameter>`)
	many := thinking + strings.Repeat(bash+glimmerTestATEM("Bash", ""), 1<<12)
	const cutOff = glimmerATEMCallsOpen + `<atem:invoke name="Bash"><atem:parameter name="command">ls`
	for _, tc := range []struct {
		name, input string
		calls       int
	}{
		{"long argument", long, 1},
		{"after open thinking", thinking + long, 1},
		{"many calls in a row", many, 1 << 12},
		{"many openers in an argument", " to=Read<|message|>" + glimmerTestATEM("Read", `<atem:parameter name="path">`+bash+strings.Repeat(glimmerATEMCallsOpen+glimmerATEMInvokeOpen, 1<<13)+`</atem:parameter>`), 1},
		{"many quoted calls", many + "<|eom|><|start|>assistant to=user<|message|>Done", 0},
		{"many cut-off calls", thinking + strings.Repeat(bash+cutOff, 1<<12), 0},
		{"many calls after a cut-off one", " to=tool<|message|>" + cutOff + strings.TrimPrefix(many, thinking), 1 << 12},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := tc.input
			p := &GlimmerParser{}
			p.Init([]api.Tool{glimmerTestTool("Read", nil)}, nil, nil)
			var calls []api.ToolCall
			for start := time.Now(); input != ""; {
				n := min(4, len(input))
				_, _, got, err := p.Add(input[:n], n == len(input))
				if err != nil {
					t.Fatal(err)
				}
				calls = append(calls, got...)
				input = input[n:]
				if time.Since(start) > 10*time.Second {
					t.Fatalf("too slow, %d bytes left", len(input))
				}
			}
			if len(calls) != tc.calls {
				t.Fatalf("got %d calls, want %d", len(calls), tc.calls)
			}
		})
	}
}

func TestGlimmerParserContentThatResemblesToolCallStaysContent(t *testing.T) {
	atem := glimmerTestATEM("muse.bash", `<atem:parameter name="command">pwd</atem:parameter>
`)
	declared := []api.Tool{glimmerTestTool("muse.bash", map[string]api.ToolProperty{
		"command": {Type: api.PropertyType{"string"}},
	})}
	cases := map[string]struct {
		tools   []api.Tool
		input   string
		content string
	}{
		"undeclared tool": {
			tools:   declared,
			input:   ` to=user<|message|>` + glimmerTestATEM("other.run", "") + `<|eot|>`,
			content: glimmerTestATEM("other.run", ""),
		},
		"missing recipient prefix": {
			tools:   declared,
			input:   ` Bash<|message|>` + glimmerTestATEM("Bash", "") + glimmerEndTurnTag,
			content: glimmerTestATEM("Bash", ""),
		},
		"leading prose": {
			tools: declared,
			input: ` to=user<|message|>Running:
` + atem + `<|eot|>`,
			content: "Running:\n" + atem,
		},
		"trailing prose": {
			tools: declared,
			input: ` to=user<|message|>` + atem + `
Done.<|eot|>`,
			content: atem + "\nDone.",
		},
		"no tools declared": {
			tools:   nil,
			input:   ` to=user<|message|>` + atem + `<|eot|>`,
			content: atem,
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			p := &GlimmerParser{}
			p.Init(tc.tools, nil, nil)
			content, thinking, calls, err := p.Add(tc.input, true)
			if err != nil {
				t.Fatal(err)
			}
			if content != tc.content || thinking != "" || len(calls) != 0 {
				t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
			}
		})
	}
}

func TestGlimmerParserNoToolsRecipientRemainsContent(t *testing.T) {
	p := &GlimmerParser{}
	p.Init(nil, nil, nil)
	body := glimmerTestATEM("not_a_tool", "")
	content, thinking, calls, err := p.Add(` to=not_a_tool<|message|>`+body, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != body || thinking != "" || len(calls) != 0 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
}

func TestGlimmerParserImplicitMessageBoundary(t *testing.T) {
	tool := glimmerTestTool("get_weather", map[string]api.ToolProperty{
		"city": {Type: api.PropertyType{"string"}},
	})
	input := " to=self<|message|>Think" +
		"<|start|>assistant to=get_weather<|message|>" +
		glimmerTestATEM("get_weather", `<atem:parameter name="city">SF</atem:parameter>
`) +
		"<|start|>assistant to=user<|message|>Done<|eot|>"

	p := &GlimmerParser{}
	p.Init([]api.Tool{tool}, nil, nil)
	content, thinking, calls, err := p.Add(input, true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Done" || thinking != "Think" || len(calls) != 1 {
		t.Fatalf("got content=%q thinking=%q calls=%v", content, thinking, calls)
	}
}

func TestGlimmerParserWithholdsSplitControlToken(t *testing.T) {
	p := &GlimmerParser{}
	p.Init(nil, nil, nil)
	content, _, _, err := p.Add(" to=user<|message|>Hello<|eo", false)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Hello" {
		t.Fatalf("first content = %q, want Hello", content)
	}
	content, _, _, err = p.Add("t|>", true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "" {
		t.Fatalf("control token leaked as content: %q", content)
	}
}

func TestGlimmerParserLiteralStartTokenInMessages(t *testing.T) {
	tests := []struct {
		name      string
		recipient string
		content   string
		thinking  string
	}{
		{name: "content", recipient: "user", content: "Use `<|start|>` here."},
		{name: "thinking", recipient: "self", thinking: "Use `<|start|>` here."},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &GlimmerParser{}
			p.Init(nil, nil, nil)
			chunks := []string{" to=" + tt.recipient + "<|message|>Use `<", "|", "start", "|>` here."}
			var content, thinking string
			for i, chunk := range chunks {
				gotContent, gotThinking, calls, err := p.Add(chunk, i == len(chunks)-1)
				if err != nil {
					t.Fatal(err)
				}
				if len(calls) != 0 {
					t.Fatalf("chunk %d got calls=%v", i, calls)
				}
				content += gotContent
				thinking += gotThinking
			}
			if content != tt.content || thinking != tt.thinking {
				t.Fatalf("got content=%q thinking=%q", content, thinking)
			}
		})
	}
}

func FuzzGlimmerParser(f *testing.F) {
	tool := glimmerTestTool("echo", map[string]api.ToolProperty{
		"text": {Type: api.PropertyType{"string"}},
	})
	for _, seed := range []string{
		` to=user<|message|>Hello<|eot|>`,
		` to=self<|message|>Think<|eom|><|start|>assistant to=user<|message|>Done<|eot|>`,
		` to=echo<|message|>` + glimmerTestATEM("echo", `<atem:parameter name="text">value</atem:parameter>`),
		` to=Bash<|message|>` + glimmerTestATEM("Bash", ""),
		` to=self<|message|>Think<|start|>assistant to=tool<|message|>` + glimmerTestATEM("Bash", `<atem:parameter name="n">1</atem:parameter>`) + `<|eot|>`,
		` to=echo<|message|><atem:function_calls><atem:invoke name="other">`,
		`literal <|start|> and <|message|> text`,
	} {
		f.Add(seed, uint(0))
		f.Add(seed, uint(len(seed)/2))
	}

	f.Fuzz(func(t *testing.T, input string, split uint) {
		p := &GlimmerParser{}
		p.Init([]api.Tool{tool}, nil, nil)

		at := 0
		if len(input) > 0 {
			at = int(split % uint(len(input)+1))
		}

		var calls []api.ToolCall
		for i, chunk := range []string{input[:at], input[at:]} {
			_, _, got, err := p.Add(chunk, i == 1)
			if err != nil {
				return
			}
			calls = append(calls, got...)
		}

		lastIndex := -1
		for _, call := range calls {
			if name := call.Function.Name; name != "echo" && (name == "" || !strings.Contains(input, "to=")) {
				t.Fatalf("undeclared call without a recipient: %#v", call)
			}
			if call.Function.Index <= lastIndex {
				t.Fatalf("tool call indices are not increasing: %#v", calls)
			}
			lastIndex = call.Function.Index
		}
	})
}
