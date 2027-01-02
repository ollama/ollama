package parsers

import (
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// Both Full and Flash select the glm-5.3 parser. Their templates open <think>
// in the input, so the replay starts with reasoning and no opening tag.
func TestGLM53PublisherToolReplay(t *testing.T) {
	var tools []api.Tool
	if err := json.Unmarshal([]byte(`[
	  {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"text":{"type":"string"},"literal":{"type":"string"},"empty":{"type":"string"},"structured":{"type":"object"},"array":{"type":"array"},"flag":{"type":"boolean"},"missing":{"type":"null"},"days":{"type":"integer"},"id":{"type":"integer"},"magnitude":{"type":"number"}}}}},
	  {"type":"function","function":{"name":"clock","parameters":{"type":"object"}}}
	]`), &tools); err != nil {
		t.Fatal(err)
	}
	const reasoning = " Check 東京.\n "
	const content = "Checking."
	const lookup = "<tool_call>lookup" +
		"<arg_key>text</arg_key><arg_value>\n 東京 &amp; <literal> <arg_key> </tool_call>\r\n</arg_value>" +
		"<arg_key>literal</arg_key><arg_value>null</arg_value>" +
		"<arg_key>empty</arg_key><arg_value></arg_value>" +
		`<arg_key>structured</arg_key><arg_value>{"z":[{"β":9007199254740993,"a":-0.0}],"b":false}</arg_value>` +
		`<arg_key>array</arg_key><arg_value>[{"z":1.0,"a":2},null,true]</arg_value>` +
		"<arg_key>flag</arg_key><arg_value>false</arg_value>" +
		"<arg_key>missing</arg_key><arg_value>null</arg_value>" +
		"<arg_key>days</arg_key><arg_value>2</arg_value><arg_key>id</arg_key><arg_value>9007199254740993</arg_value>" +
		"<arg_key>magnitude</arg_key><arg_value>1e30</arg_value></tool_call>"
	const clock = "<tool_call>clock</tool_call>"
	const args = `{"text":"\n 東京 \u0026amp; \u003cliteral\u003e \u003carg_key\u003e \u003c/tool_call\u003e\r\n","literal":"null","empty":"","structured":{"z":[{"β":9007199254740993,"a":-0.0}],"b":false},"array":[{"z":1.0,"a":2},null,true],"flag":false,"missing":null,"days":2,"id":9007199254740993,"magnitude":1e30}`
	const replay = reasoning + "</think>" + content + lookup + clock
	check := func(t *testing.T, chunks []string) {
		t.Helper()
		parser := ParserForName("glm-5.3")
		parser.Init(tools, nil, &api.ThinkValue{Value: false})
		var gotContent, gotThinking strings.Builder
		var gotCalls []api.ToolCall
		for i, chunk := range chunks {
			content, thinking, calls, err := parser.Add(chunk, i == len(chunks)-1)
			if err != nil {
				t.Fatal(err)
			}
			gotContent.WriteString(content)
			gotThinking.WriteString(thinking)
			gotCalls = append(gotCalls, calls...)
		}
		if gotContent.String() != content || gotThinking.String() != reasoning {
			t.Errorf("content/thinking = %q / %q, want %q / %q", &gotContent, &gotThinking, content, reasoning)
		}
		if len(gotCalls) != 2 {
			t.Fatalf("calls = %v, want two", gotCalls)
		}
		for key, want := range map[string]any{"days": 2, "id": int64(9007199254740993)} {
			if got, ok := gotCalls[0].Function.Arguments.Get(key); !ok || got != want {
				t.Errorf("Get(%q) = %v (%T), want %v (%T)", key, got, got, want, want)
			}
		}
		for i, want := range []struct{ name, args string }{{"lookup", args}, {"clock", "{}"}} {
			call := gotCalls[i].Function
			if got := call.Arguments.String(); call.Index != i || call.Name != want.name || got != want.args {
				t.Errorf("call %d = %s %s at index %d, want %s %s", i, call.Name, got, call.Index, want.name, want.args)
			}
		}
	}
	t.Run("single chunk", func(t *testing.T) { check(t, []string{replay}) })
	t.Run("padded JSON scalars", func(t *testing.T) {
		padded := strings.NewReplacer(
			"<arg_value>9007199254740993", "<arg_value>\t9007199254740993 ",
			"<arg_value>false", "<arg_value>\nfalse\t",
			"<arg_value>null</arg_value><arg_key>days", "<arg_value> null </arg_value><arg_key>days",
		).Replace(replay)
		check(t, []string{padded})
	})
	t.Run("every two-chunk split", func(t *testing.T) {
		for i := 0; i <= len(replay); i++ {
			t.Run(strconv.Itoa(i), func(t *testing.T) { check(t, []string{replay[:i], replay[i:]}) })
		}
	})
	t.Run("one byte at a time", func(t *testing.T) {
		chunks := make([]string, 0, len(replay)+1)
		for i := range len(replay) {
			chunks = append(chunks, replay[i:i+1])
		}
		check(t, append(chunks, ""))
	})
}

func TestGLM53StructuredArgumentOutsideFloat64Range(t *testing.T) {
	parser := ParserForName("glm-5.3")
	parser.Init([]api.Tool{tool("lookup", map[string]api.ToolProperty{
		"filter": {Type: api.PropertyType{"object"}},
	})}, nil, nil)
	_, _, calls, err := parser.Add(`</think><tool_call>lookup<arg_key>filter</arg_key><arg_value>{"limit":1e400}</arg_value></tool_call>`, true)
	if err != nil || len(calls) != 1 {
		t.Fatalf("calls %v, error %v", calls, err)
	}
	if got := calls[0].Function.Arguments.String(); got != `{"filter":{"limit":1e400}}` {
		t.Fatalf("arguments = %s", got)
	}
}

func FuzzGLM53ToolReplay(f *testing.F) {
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"integer"},"filter":{"type":"object"}}}}}]`), &tools); err != nil {
		f.Fatal(err)
	}
	for _, input := range []string{
		"</think>ordinary text",
		"reason</think><tool_call>lookup</tool_call>",
		"</think><tool_call>lookup<arg_key>id</arg_key><arg_value> 9007199254740993 </arg_value></tool_call>",
		`</think><tool_call>lookup<arg_key>filter</arg_key><arg_value>{"z":[true,null],"a":"東京"}</arg_value></tool_call>`,
		"</think><tool_call>lookup<arg_key>filter</arg_key><arg_value>{",
	} {
		f.Add(input, uint(len(input)/2))
	}
	f.Fuzz(func(t *testing.T, input string, split uint) {
		if len(input) > 4096 {
			t.Skip()
		}
		p := ParserForName("glm-5.3")
		p.Init(tools, nil, nil)
		at := int(split % uint(len(input)+1))
		index := 0
		for i, chunk := range []string{input[:at], input[at:]} {
			_, _, calls, err := p.Add(chunk, i == 1)
			if err != nil {
				return
			}
			for _, call := range calls {
				if call.Function.Index != index {
					t.Fatalf("call index = %d, want %d", call.Function.Index, index)
				}
				index++
			}
		}
	})
}

func TestGLM53PublisherArgumentNames(t *testing.T) {
	var tools []api.Tool
	if err := json.Unmarshal([]byte(`[
	  {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{
	    " bin ":{"type":"string"}, "label":{"type":"string"}
	  },"required":[" bin ","label"]}}}
	]`), &tools); err != nil {
		t.Fatal(err)
	}
	const args = `{" bin ":"null","label":"west"," extra ":"keep"}`
	const wire = "</think><tool_call>lookup" +
		"<arg_key> bin </arg_key><arg_value>null</arg_value>" +
		"<arg_key>label</arg_key><arg_value>west</arg_value>" +
		"<arg_key> extra </arg_key><arg_value>keep</arg_value>"
	for _, tc := range []struct{ name, input, want string }{
		{"complete", wire + "</tool_call>", args},
		{"missing outer close", wire, args},
		{"whitespace around a declared name", strings.Replace(wire, "</arg_value><arg_key>label", "</arg_value><arg_key>  label ", 1) + "</tool_call>", args},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parser := ParserForName("glm-5.3")
			parser.Init(tools, nil, nil)
			_, _, calls, err := parser.Add(tc.input, true)
			if err != nil || len(calls) != 1 {
				t.Fatalf("calls = %v, error = %v", calls, err)
			}
			if got := calls[0].Function.Arguments.String(); got != tc.want {
				t.Errorf("arguments = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestGLM53PublisherToolReplayAtEndOfStream(t *testing.T) {
	const start = "</think>Checking.<tool_call>"
	const key = "lookup<arg_key>label</arg_key><arg_value>"
	const pair = key + "ok</arg_value>"
	for _, tc := range []struct {
		name, wire, wantContent, wantError string
	}{
		{"complete XML and final text", pair + "</tool_call>Done.", "Checking.Done.", ""},
		{"outer close missing", pair, "Checking.", ""},
		{"outer close partially present", pair + "</too", "Checking.", ""},
		{"unfinished argument", key + "incomplete", "", "incomplete GLM tool call"},
		{"undeclared blank argument on incomplete call", pair + "<arg_key>  </arg_key><arg_value>x</arg_value>", "", "empty argument name"},
		{"required argument missing", "lookup<arg_key>other</arg_key><arg_value>x</arg_value>", "", "required argument"},
		{"tool not declared", "other<arg_key>label</arg_key><arg_value>x</arg_value>", "", "not declared"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			properties := api.NewToolPropertiesMap()
			properties.Set("label", api.ToolProperty{Type: api.PropertyType{"string"}})
			tools := []api.Tool{{Function: api.ToolFunction{
				Name: "lookup",
				Parameters: api.ToolFunctionParameters{
					Type: "object", Properties: properties, Required: []string{"label"},
				},
			}}}
			parser := ParserForName("glm-5.3")
			parser.Init(tools, nil, nil)
			content, thinking, calls, err := parser.Add(start+tc.wire, true)
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) || len(calls) != 0 {
					t.Fatalf("incomplete call = %v, error = %v", calls, err)
				}
				return
			}
			if err != nil || thinking != "" || len(calls) != 1 {
				t.Fatalf("content %q, thinking %q, calls %v, error %v", content, thinking, calls, err)
			}
			if content != tc.wantContent || calls[0].Function.Arguments.String() != `{"label":"ok"}` {
				t.Fatalf("content = %q, arguments = %s", content, calls[0].Function.Arguments.String())
			}
		})
	}
}

func TestGLM53ParserQuotedArgumentOpeningBeforeContent(t *testing.T) {
	for _, value := range []string{
		"Use <arg_key>k</arg_key><arg_value> for values",
		"Use <tool_call>f<arg_key>k</arg_key><arg_value> for calls",
	} {
		parser := ParserForName("glm-5.3")
		parser.Init(nil, nil, nil)
		content, _, calls, err := parser.Add("</think><tool_call>lookup<arg_key>label</arg_key><arg_value>"+value+"</arg_value></tool_call>Done.", true)
		if err != nil || len(calls) != 1 || content != "Done." {
			t.Fatalf("content = %q, calls = %v, error = %v", content, calls, err)
		}
		if got, _ := calls[0].Function.Arguments.Get("label"); got != value {
			t.Errorf("label = %q, want %q", got, value)
		}
	}
}
