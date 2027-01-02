package parsers

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

const (
	glimmerRead = `{"function":{"name":"read","parameters":{"type":"object","properties":{
		"path":{"type":"string"},"limit":{"type":"integer"}}}}}`
	glimmerEdit = `{"function":{"name":"edit","parameters":{"type":"object","properties":{
		"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}}}}}`

	glimmerNext = "<|eom|><|start|>assistant"
)

func glimmerTools(t testing.TB, tools ...string) (out []api.Tool) {
	t.Helper()
	if err := json.Unmarshal([]byte("["+strings.Join(tools, ",")+"]"), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func glimmerBlock(name string, args ...string) string {
	s := "<atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n"
	for i := 0; i < len(args); i += 2 {
		s += `<atem:parameter name="` + args[i] + `">` + args[i+1] + "</atem:parameter>\n"
	}
	return s + "</atem:invoke>\n</atem:function_calls>"
}

func glimmerCall(name string, args ...string) string {
	return " to=" + name + "<|message|>" + glimmerBlock(name, args...)
}

// glimmerHalf is a call without arguments that has only a part of a parameter.
func glimmerHalf(name, part string) string {
	return strings.Replace(glimmerCall(name), "</atem:invoke>", part+"\n</atem:invoke>", 1)
}

// glimmerJSON is what parseGlimmer returns for a call with strings.
func glimmerJSON(name string, args ...string) string {
	a := api.NewToolCallFunctionArguments()
	for i := 0; i < len(args); i += 2 {
		a.Set(args[i], args[i+1])
	}
	return name + " " + a.String()
}

type glimmerResult struct {
	content, thinking string
	calls             []string // the name and arguments of each
	err               string
}

func parseGlimmer(tools []api.Tool, think *api.ThinkValue, chunks ...string) (r glimmerResult) {
	p := ParserForName("glimmer")
	p.Init(tools, nil, think)
	for i, chunk := range chunks {
		content, thinking, calls, err := p.Add(chunk, i == len(chunks)-1)
		r.content += content
		r.thinking += thinking
		for _, call := range calls {
			if call.Function.Index != len(r.calls) {
				r.err = fmt.Sprintf("call %d has index %d", len(r.calls), call.Function.Index)
			}
			r.calls = append(r.calls, call.Function.Name+" "+call.Function.Arguments.String())
		}
		if err != nil {
			r.err = err.Error()
			break
		}
	}
	return r
}

func TestGlimmerParser(t *testing.T) {
	readA := glimmerCall("read", "path", "a")
	nested := glimmerBlock("edit", "old", glimmerBlock("status")+"\n"+glimmerBlock("read", "path", "a"), "new", "x"+glimmerNext+readA+glimmerNext+" to=user<|message|>y")
	shown := `<atem:invoke name="read"><atem:parameter name="path">a ` + "`" + ` b</atem:parameter></atem:invoke>`
	unfinished := `<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a`
	transcript := "<|start|>assistant to=self<|message|>Hm.<|eom|><|start|>assistant" + readA + "<|eot|>"

	for _, tt := range []struct {
		name, input string
		want        glimmerResult
	}{
		{"answer", " to=user<|message|>Hello.<|eot|>", glimmerResult{content: "Hello."}},
		{
			"thinking, update and answer",
			" to=self<|message|>Hm.\n" + glimmerNext + " to=commentary<|message|>\nLooking. " + glimmerNext + " to=user<|message|>Done.<|eot|>",
			glimmerResult{content: "Looking.\n\nDone.", thinking: "Hm.\n"},
		},
		{
			"calls in parallel",
			" to=commentary<|message|>Reading." + glimmerNext + readA + glimmerNext + glimmerCall("read", "path", "b", "limit", "5") + "<|eot|>",
			glimmerResult{content: "Reading.", calls: []string{`read {"path":"a"}`, `read {"path":"b","limit":5}`}},
		},
		{"cut-off header", " to=self<|message|>Hm." + glimmerNext + " to=comm", glimmerResult{thinking: "Hm."}},
		{
			"no end tags", " to=commentary<|message|>Looking.<|start|>assistant to=self<|message|>Hm.<|start|>assistant" + readA + "<|start|>assistant to=user<|message|>Done.",
			glimmerResult{content: "Looking.\n\nDone.", thinking: "Hm.", calls: []string{`read {"path":"a"}`}},
		},
		{"no end tag before an answer without a recipient", " to=self<|message|>Hm.<|start|>assistant<|message|>Done.", glimmerResult{thinking: "Hm.", content: "Done."}},
		{"escaped tokens", " to=user<|message|>`< |eom|>` or `< \\|eo[mt]\\|>`, a < |b| and <|> too", glimmerResult{content: "`<|eom|>` or `<\\|eo[mt]\\|>`, a < |b| and <|> too"}},

		// Names and recipients.
		{"tool that isn't declared", glimmerCall("Bash", "command", "ls", "timeout", "5"), glimmerResult{calls: []string{`Bash {"command":"ls","timeout":5}`}}},
		{"repeated namespace", glimmerCall("read.read", "limit", "5"), glimmerResult{calls: []string{`read {"limit":5}`}}},
		{"unknown namespace", glimmerCall("functions.read"), glimmerResult{calls: []string{`functions.read {}`}}},
		{"to=tool", " to=tool<|message|>" + glimmerBlock("read", "limit", "5"), glimmerResult{calls: []string{`read {"limit":5}`}}},
		{"to=[read]", " to=[read]<|message|>" + glimmerBlock("read"), glimmerResult{calls: []string{`read {}`}}},
		{"no recipient", "<|message|>" + glimmerBlock("read"), glimmerResult{calls: []string{`read {}`}}},
		{"another tool's recipient", " to=edit<|message|>" + glimmerBlock("read"), glimmerResult{calls: []string{`read {}`}}},
		{"escaped names", glimmerCall("a&amp;b", "x&quot;", "1"), glimmerResult{calls: []string{`a&b {"x\"":1}`}}},
		{
			"<|message|> in a name",
			" to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read<|message|><atem:parameter name=\"path\">a</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
			glimmerResult{calls: []string{`read {"path":"a"}`}},
		},

		// Text that isn't a call.
		{"call shown in an answer", " to=user<|message|>" + glimmerBlock("read") + "<|eot|>", glimmerResult{content: glimmerBlock("read")}},
		{"call in a code block", " to=read<|message|>```\n" + glimmerBlock("read") + "\n```", glimmerResult{content: "```\n" + glimmerBlock("read") + "\n```"}},
		{"transcript in a code block", " to=user<|message|>```\n" + transcript + "\n```\nDone.<|eot|>", glimmerResult{content: "```\n" + transcript + "\n```\nDone."}},
		{"transcript in an update's code block", " to=commentary<|message|>```\n" + transcript + glimmerNext + " to=user<|message|>\n```" + glimmerNext + readA, glimmerResult{content: "```\n" + transcript + glimmerNext + " to=user<|message|>\n```", calls: []string{`read {"path":"a"}`}}},
		{"header in an answer", " to=user<|message|>See <|start|>assistant" + readA, glimmerResult{content: "See <|start|>assistant" + readA}},
		{"call in inline code", " to=self<|message|>It's `<|start|>assistant" + readA + "`." + glimmerNext + " to=user<|message|>Hi", glimmerResult{thinking: "It's `<|start|>assistant" + readA + "`.", content: "Hi"}},
		{"no end tag after a code block", " to=commentary<|message|>```\na\n```<|start|>assistant" + readA, glimmerResult{content: "```\na\n```", calls: []string{`read {"path":"a"}`}}},
		{"messages in inline code", " to=user<|message|>See `<|eom|> to=user<|message|>`.", glimmerResult{content: "See `<|eom|> to=user<|message|>`."}},
		{"a ` before a call", " to=user<|message|>The ` isn't escaped." + glimmerNext + readA, glimmerResult{content: "The ` isn't escaped.", calls: []string{`read {"path":"a"}`}}},
		{"messages in a call that an update shows", " to=commentary<|message|>" + nested + glimmerNext + readA, glimmerResult{content: nested, calls: []string{`read {"path":"a"}`}}},
		{"a ` in a call that an update shows", " to=commentary<|message|>" + shown + glimmerNext + " to=self<|message|>Hm." + glimmerNext + readA, glimmerResult{content: shown, thinking: "Hm.", calls: []string{`read {"path":"a"}`}}},
		{"half-written call in thinking", " to=self<|message|>" + glimmerBlock("read", "path", "a")[:75] + glimmerNext + " to=user<|message|>Hi", glimmerResult{thinking: glimmerBlock("read", "path", "a")[:75], content: "Hi"}},
		{"messages in a call that's shown", " to=user<|message|>" + nested, glimmerResult{content: nested}},
		{"tags mentioned before a call", " to=user<|message|><atem:invoke name=\"x\"> is missing." + glimmerNext + readA, glimmerResult{content: "<atem:invoke name=\"x\"> is missing.", calls: []string{`read {"path":"a"}`}}},
		{"code block that thinking leaves open", " to=self<|message|>```" + glimmerNext + " to=user<|message|>Hi<|eot|>", glimmerResult{thinking: "```", content: "Hi"}},
		{"mention of the wrapper", " to=read<|message|><atem:function_calls> starts a call.", glimmerResult{content: "<atem:function_calls> starts a call."}},
		{"mention of the tokens", " to=self<|message|><|eom|> ends it, <|start|>assistant starts it.", glimmerResult{thinking: "<|eom|> ends it, <|start|>assistant starts it."}},

		// Arguments that quote the format.
		{
			"transcript", glimmerCall("edit", "old", transcript, "new", "x</atem:parameter>") + glimmerNext + readA,
			glimmerResult{calls: []string{glimmerJSON("edit", "old", transcript, "new", "x</atem:parameter>"), `read {"path":"a"}`}},
		},
		{
			"calls in calls", glimmerCall("edit", "old", nested, "new", glimmerBlock("read", "path", nested)+nested) + glimmerNext + readA,
			glimmerResult{calls: []string{glimmerJSON("edit", "old", nested, "new", glimmerBlock("read", "path", nested)+nested), `read {"path":"a"}`}},
		},
		{
			"transcript of a cut-off call", glimmerCall("edit", "old", unfinished+glimmerNext+" to=user<|message|>Hi<|eot|>") + "<|eot|>",
			glimmerResult{calls: []string{glimmerJSON("edit", "old", unfinished+glimmerNext+" to=user<|message|>Hi<|eot|>")}},
		},
		{
			"start of a call", glimmerCall("edit", "old", `{"cut off", "`+unfinished+`"},`, "new", `{"unfinished", "`+unfinished+`"},`) + glimmerNext + readA,
			glimmerResult{calls: []string{glimmerJSON("edit", "old", `{"cut off", "`+unfinished+`"},`, "new", `{"unfinished", "`+unfinished+`"},`), `read {"path":"a"}`}},
		},
		{
			"opening tag", glimmerCall("edit", "old", "see <atem:parameter name=\"x\">\n", "new", "y"),
			glimmerResult{calls: []string{glimmerJSON("edit", "old", "see <atem:parameter name=\"x\">\n", "new", "y")}},
		},
		{
			"opening tag and closing tag", glimmerCall("edit", "old", `<atem:parameter name="x">`, "new", "</atem:invoke>"),
			glimmerResult{calls: []string{glimmerJSON("edit", "old", `<atem:parameter name="x">`, "new", "</atem:invoke>")}},
		},
		{
			"closing tags", glimmerCall("edit", "old", "a</atem:parameter> b</atem:invoke> c</atem:function_calls>", "new", "y"),
			glimmerResult{calls: []string{glimmerJSON("edit", "old", "a</atem:parameter> b</atem:invoke> c</atem:function_calls>", "new", "y")}},
		},
		{
			"closing tag and a message", glimmerCall("edit", "old", "a</atem:function_calls>"+glimmerNext+" to=user<|message|>b") + glimmerNext + readA,
			glimmerResult{calls: []string{glimmerJSON("edit", "old", "a</atem:function_calls>"+glimmerNext+" to=user<|message|>b"), `read {"path":"a"}`}},
		},
		{
			"closing tags and an end tag", glimmerCall("edit", "old", `print("</atem:parameter></atem:invoke></atem:function_calls><|eom|>")`) + "<|eot|>",
			glimmerResult{calls: []string{glimmerJSON("edit", "old", `print("</atem:parameter></atem:invoke></atem:function_calls><|eom|>")`)}},
		},
		{"text after the call", glimmerCall("read") + "\nWaiting.", glimmerResult{calls: []string{`read {}`}, content: "Waiting."}},
		{"example after the call", readA + "\nLike " + glimmerBlock("read", "path", "b"), glimmerResult{calls: []string{`read {"path":"a"}`}, content: "Like " + glimmerBlock("read", "path", "b")}},
		{"no end tag after the call", " to=read<|message|>Reading.\n" + glimmerBlock("read", "path", "a") + "<|start|>assistant to=user<|message|>Waiting.", glimmerResult{calls: []string{`read {"path":"a"}`}, content: "Reading.\n\nWaiting."}},

		// Calls that the model didn't finish.
		{"cut-off argument", " to=read<|message|>" + unfinished, glimmerResult{err: `parse Glimmer call to "read": unfinished parameter "path"`}},
		{
			"cut-off call before another", " to=read<|message|>" + unfinished + glimmerNext + readA,
			glimmerResult{err: `parse Glimmer call to "read": unfinished parameter "path"`},
		},
		{"cut-off call after a whole one", readA + "<atem:function_calls><atem:invoke name=\"read\"><atem:parameter name=\"path\">b", glimmerResult{calls: []string{`read {"path":"a"}`}, err: `parse Glimmer call to "read": unfinished parameter "path"`}},
		{"cut-off tag", " to=read<|message|><atem:func", glimmerResult{err: "parse Glimmer call: unfinished <atem:function_calls>"}},
		{"cut-off name", " to=read<|message|><atem:function_calls>\n<atem:invoke na", glimmerResult{err: "parse Glimmer call: unfinished <atem:function_calls>"}},
		{"cut-off end", strings.TrimSuffix(readA, "</atem:function_calls>"), glimmerResult{err: "parse Glimmer call: unfinished <atem:function_calls>"}},
		{"repeated parameter", glimmerCall("read", "path", "a", "path", "b"), glimmerResult{err: `parse Glimmer call to "read": repeated parameter "path"`}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tools := glimmerTools(t, glimmerRead, glimmerEdit)
			check := func(chunks ...string) {
				t.Helper()
				if got := parseGlimmer(tools, nil, chunks...); !reflect.DeepEqual(got, tt.want) {
					t.Fatalf("chunks %q:\ngot  %+v\nwant %+v", chunks, got, tt.want)
				}
			}
			check(tt.input)
			check(strings.Split(tt.input, "")...)
			for i := range tt.input {
				check(tt.input[:i], tt.input[i:])
			}
		})
	}
}

// The model can write half a parameter in a call to a tool that has none.
func TestGlimmerParserHalfParameter(t *testing.T) {
	const closing, opening = "</atem:parameter>", `<atem:parameter name="look">`
	const end = "\n</atem:invoke>\n</atem:function_calls>"
	tools := glimmerTools(t, glimmerRead, glimmerEdit, `{"type":"function","function":{"name":"look","parameters":{"type":"object","properties":{}}}}`,
		`{"type":"function","function":{"name":"aim","parameters":{"type":"object","required":["target"],"properties":{"target":{"type":"string"}}}}}`,
		`{"type":"function","function":{"name":"turn","parameters":{"type":"object","required":["to"]}}}`,
		`{"type":"function","function":{"name":"set","parameters":{"type":"object","properties":{},"additionalProperties":{"type":"string"}}}}`,
		`{"type":"function","function":{"name":"wait","parameters":{"type":"object","properties":{},"additionalProperties":false}}}`,
		`{"type":"function","function":{"name":"min","parameters":{"type":"object","properties":{},"minProperties":1}}}`,
		`{"type":"function","function":{"name":"ref","parameters":{"type":"object","properties":{},"$ref":"#/$defs/a","$defs":{"a":{"required":["to"]}}}}}`,
		`{"type":"function","function":{"name":"rest","parameters":{"type":"object","properties":{},"required":[]}}}`,
		`{"type":"function","function":{"name":"stop"}}`)
	readA := glimmerCall("read", "path", "a")
	quoted := glimmerHalf("look", closing) + glimmerHalf("look", opening)
	expected := func(name string) string {
		return `parse Glimmer call to "` + name + `": expected a parameter or </atem:invoke>`
	}
	unfinished := func(name string) string {
		return `parse Glimmer call to "` + name + `": unfinished parameter "look"`
	}

	for _, tt := range []struct {
		name, input string
		want        glimmerResult
	}{
		{"closing tag", glimmerHalf("look", closing) + "<|eot|>", glimmerResult{calls: []string{`look {}`}}},
		{"opening tag", glimmerHalf("look", opening) + "<|eot|>", glimmerResult{calls: []string{`look {}`}}},
		{"closing tag before another call", glimmerHalf("look", closing) + glimmerNext + readA, glimmerResult{calls: []string{`look {}`, `read {"path":"a"}`}}},
		{"opening tag before another call", glimmerHalf("look", opening) + glimmerNext + readA, glimmerResult{calls: []string{`look {}`, `read {"path":"a"}`}}},
		{"no other parameters allowed", glimmerHalf("wait", `<atem:parameter name="wait">`), glimmerResult{calls: []string{`wait {}`}}},
		{"end of the call as a value", glimmerCall("look", "look", "</atem:invoke>"), glimmerResult{calls: []string{glimmerJSON("look", "look", "</atem:invoke>")}}},
		{"end of a call in a value", glimmerCall("look", "look", end), glimmerResult{calls: []string{glimmerJSON("look", "look", end)}}},
		{"repeated namespace", glimmerHalf("look.look", opening), glimmerResult{calls: []string{`look {}`}}},
		{"repeated namespace in both", glimmerHalf("look.look", `<atem:parameter name="look.look">`), glimmerResult{calls: []string{`look {}`}}},
		{"in an argument", glimmerCall("edit", "old", quoted, "new", "x"), glimmerResult{calls: []string{glimmerJSON("edit", "old", quoted, "new", "x")}}},

		{"nothing required", glimmerHalf("rest", closing), glimmerResult{calls: []string{`rest {}`}}},
		{"repeated parameter after the end of a call", glimmerCall("look", "look", end, "look", "a"), glimmerResult{err: `parse Glimmer call to "look": repeated parameter "look"`}},
		{"text after the call", glimmerHalf("look", closing) + "a", glimmerResult{err: expected("look")}},

		{"closing tag twice", glimmerHalf("look", closing+closing), glimmerResult{err: expected("look")}},
		{"value", glimmerHalf("look", opening+"a"), glimmerResult{err: unfinished("look")}},
		{"required parameter, closing tag", glimmerHalf("aim", closing), glimmerResult{err: expected("aim")}},
		{"required parameter, opening tag", glimmerHalf("aim", opening), glimmerResult{err: unfinished("aim")}},
		{"required parameter that isn't declared, closing tag", glimmerHalf("turn", closing), glimmerResult{err: expected("turn")}},
		{"required parameter that isn't declared, opening tag", glimmerHalf("turn", opening), glimmerResult{err: unfinished("turn")}},
		{"other parameters allowed", glimmerHalf("set", opening), glimmerResult{err: unfinished("set")}},
		{"some parameter required", glimmerHalf("min", opening), glimmerResult{err: unfinished("min")}},
		{"schema elsewhere", glimmerHalf("ref", closing), glimmerResult{err: expected("ref")}},
		{"tool without a schema", glimmerHalf("stop", closing), glimmerResult{err: expected("stop")}},
		{"another name", glimmerHalf("look", `<atem:parameter name="target">`), glimmerResult{err: `parse Glimmer call to "look": unfinished parameter "target"`}},
		{"optional parameter", glimmerHalf("read", closing), glimmerResult{err: expected("read")}},
		{"tool that isn't declared", glimmerHalf("Bash", closing), glimmerResult{err: expected("Bash")}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for i := range tt.input {
				if got := parseGlimmer(tools, nil, tt.input[:i], tt.input[i:]); !reflect.DeepEqual(got, tt.want) {
					t.Fatalf("split at %d:\ngot  %+v\nwant %+v", i, got, tt.want)
				}
			}
		})
	}
}

func TestGlimmerParserWithoutToolsOrThinking(t *testing.T) {
	input := " to=self<|message|>Hm." + glimmerNext + glimmerCall("read") + "<|eot|>"
	if got := parseGlimmer(nil, nil, input); got.thinking != "Hm." || got.content != glimmerBlock("read") || len(got.calls) > 0 {
		t.Errorf("without tools: %+v", got)
	}
	got := parseGlimmer(glimmerTools(t, glimmerRead), &api.ThinkValue{Value: false}, input)
	if got.thinking != "" || got.content != "" || len(got.calls) != 1 {
		t.Errorf("without thinking: %+v", got)
	}
}

func TestGlimmerParserValues(t *testing.T) {
	tools := glimmerTools(t, `{"function":{"name":"run","parameters":{
		"type":"object",
		"$defs":{"level":{"type":"string","enum":["1","high"]}},
		"properties":{
			"text":{"type":"string"},"count":{"type":"integer"},"ratio":{"type":"number"},"on":{"type":"boolean"},
			"list":{"type":"array"},"map":{"type":"object"},"maybe":{"type":["string","null"]},"level":{"$ref":"#/$defs/level"},
			"size":{"anyOf":[{"type":"integer"},{"const":"auto"}]},"mode":{"type":["integer","string"],"enum":["1",2]},"pick":{"enum":[1,true,"a"]},
			"either":{"anyOf":[{"type":"string"},{"type":"number"},{"type":"array"}]}
		}}}}`)
	for _, tt := range []struct{ key, value, want string }{
		{"text", " two  spaces\n", `" two  spaces\n"`},
		{"text", "null", `"null"`},
		{"text", "[1]", `"[1]"`},
		{"count", "5", `5`},
		{"count", "+007", `7`},
		{"count", "10.0", `10`},
		{"count", "1e3", `1000`},
		{"count", "1.5", `"1.5"`},
		{"count", "1.0000000000000001", `"1.0000000000000001"`},
		{"count", "9007199254740993.0", `9007199254740993`},
		{"count", "9007199254740993", `9007199254740993`},
		{"count", "+9007199254740993", `9007199254740993`},
		{"count", "many", `"many"`},
		{"count", "true", `"true"`},
		{"count", "[1]", `"[1]"`},
		{"ratio", "2.50", `2.50`},
		{"ratio", "+.50", `0.50`},
		{"ratio", "NaN", `"NaN"`},
		{"ratio", "1e400", `"1e400"`},
		{"on", "True", `true`},
		{"on", "yes", `"yes"`},
		{"list", `[{"b": 1.0, "a": 12345678901234567890}]`, `[{"b":1.0,"a":12345678901234567890}]`},
		{"list", "[1,", `"[1,"`},
		{"list", `{"a": 1}`, `"{\"a\": 1}"`},
		{"map", ` {"b": [], "a": null} `, `{"b":[],"a":null}`},
		{"map", `{"a": 1e400}`, `"{\"a\": 1e400}"`},
		{"maybe", "null", `null`},
		{"maybe", "5", `"5"`},
		{"level", "1", `"1"`},
		{"level", "5", `"5"`},
		{"size", "1", `1`},
		{"size", "auto", `"auto"`},
		{"mode", "1", `"1"`},
		{"mode", "2", `2`},
		{"pick", "true", `true`},
		{"pick", "a", `"a"`},
		{"either", "9007199254740993", `9007199254740993`},
		{"either", "007", `"007"`},
		{"either", `["a", "b"]`, `["a","b"]`},
		{"either", "[a, b]", `"[a, b]"`},
		{"either", `{"a": 1}`, `"{\"a\": 1}"`},
		{"other", `{"a": 1}`, `{"a":1}`},
		{"other", "plain", `"plain"`},
	} {
		got := parseGlimmer(tools, nil, glimmerCall("run", tt.key, tt.value))
		if want := fmt.Sprintf(`run {%q:%s}`, tt.key, tt.want); len(got.calls) != 1 || got.calls[0] != want {
			t.Errorf("%s=%q: got %+v, want %s", tt.key, tt.value, got, want)
		}
	}
}

func TestGlimmerParserLongCall(t *testing.T) {
	tools := glimmerTools(t, glimmerEdit)
	repeat := func(line string) string { return strings.Repeat(line, 1<<20/len(line)) }
	for _, tt := range []struct{ name, text string }{
		{"code", repeat("if a < b {\n")},
		{"end tags", repeat("<|eom|>\n")},
		{"nested calls", repeat(glimmerBlock("read", "path", "a") + glimmerNext + " to=user<|message|>Hi\n")},
		{"closing tags", repeat("</atem:parameter>\n")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var p GlimmerParser
			p.Init(tools, nil, nil)
			input := glimmerCall("edit", "old", tt.text)
			var calls []api.ToolCall
			for len(input) > 0 {
				n := min(4, len(input))
				content, thinking, chunk, err := p.Add(input[:n], n == len(input))
				if err != nil {
					t.Fatal(err)
				}
				if content != "" || thinking != "" {
					t.Fatal("unexpected text outside the call")
				}
				calls = append(calls, chunk...)
				input = input[n:]

				// Add resumes at pos. Bound the work per chunk by the header
				// lookahead limit so rescanning can't grow with the argument.
				if pending := p.buf.Len() - p.pos; pending > 256 {
					t.Fatalf("left %d bytes to rescan on the next chunk", pending)
				}
				if p.tries != 0 {
					t.Fatal("reparsed the call before its argument was complete")
				}
			}
			if len(calls) != 1 {
				t.Fatalf("got %d calls, want 1", len(calls))
			}
			fn := calls[0].Function
			if fn.Name != "edit" || fn.Index != 0 {
				t.Fatalf("got call %d to %q, want call 0 to edit", fn.Index, fn.Name)
			}
			if old, _ := fn.Arguments.Get("old"); fn.Arguments.Len() != 1 || old != tt.text {
				t.Error("edit call did not preserve the original argument")
			}
		})
	}
}

func FuzzGlimmerParser(f *testing.F) {
	f.Add(" to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>`< |eot|>`<|eot|>", 20)
	f.Add(glimmerCall("read", "path", glimmerBlock("read", "path", "a")+glimmerNext)+glimmerNext+glimmerCall("read"), 100)
	f.Add("<|message|>```\n"+glimmerBlock("read")+"\n```\n<atem:function_calls></atem:function_calls>", 15)
	f.Add(glimmerHalf("look", "</atem:parameter>")+glimmerNext+glimmerHalf("look", `<atem:parameter name="look">`)+glimmerNext+glimmerCall("read", "path", "a"), 90)
	tools := glimmerTools(f, glimmerRead, `{"type":"function","function":{"name":"look","parameters":{"type":"object","properties":{}}}}`)
	f.Fuzz(func(t *testing.T, input string, split int) {
		if split < 0 || split > len(input) {
			t.Skip()
		}
		whole, parts := parseGlimmer(tools, nil, input), parseGlimmer(tools, nil, input[:split], input[split:])
		if !reflect.DeepEqual(whole, parts) {
			t.Errorf("whole %+v\nsplit %+v", whole, parts)
		}
	})
}
