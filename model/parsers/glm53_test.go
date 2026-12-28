package parsers

import (
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolsearch"
	"github.com/ollama/ollama/openai"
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
		"<arg_key>text</arg_key><arg_value>\n 東京 &amp; <literal> <arg_key>\r\n</arg_value>" +
		"<arg_key>literal</arg_key><arg_value>null</arg_value>" +
		"<arg_key>empty</arg_key><arg_value></arg_value>" +
		`<arg_key>structured</arg_key><arg_value>{"z":[{"β":9007199254740993,"a":-0.0}],"b":false}</arg_value>` +
		`<arg_key>array</arg_key><arg_value>[{"z":1.0,"a":2},null,true]</arg_value>` +
		"<arg_key>flag</arg_key><arg_value>false</arg_value>" +
		"<arg_key>missing</arg_key><arg_value>null</arg_value>" +
		"<arg_key>days</arg_key><arg_value>2</arg_value><arg_key>id</arg_key><arg_value>9007199254740993</arg_value>" +
		"<arg_key>magnitude</arg_key><arg_value>1e30</arg_value></tool_call>"
	const clock = "<tool_call>clock</tool_call>"
	const args = `{"text":"\n 東京 \u0026amp; \u003cliteral\u003e \u003carg_key\u003e\r\n","literal":"null","empty":"","structured":{"z":[{"β":9007199254740993,"a":-0.0}],"b":false},"array":[{"z":1.0,"a":2},null,true],"flag":false,"missing":null,"days":2,"id":9007199254740993,"magnitude":1e30}`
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

func TestGLM53DiscoveredToolArguments(t *testing.T) {
	var request openai.ResponsesRequest
	if err := json.Unmarshal([]byte(`{
		"tools":[
			{"type":"tool_search","execution":"client"},
			{"type":"namespace","name":"workspace","defer_loading":true,"tools":[
				{"type":"function","name":"_edit"},{"type":"function","name":"hidden"},
				{"type":"function","name":"visible","defer_loading":false}]}
		],
		"input":[
			{"type":"tool_search_call","call_id":"find","execution":"client","arguments":{"query":"edit"}},
			{"type":"tool_search_output","call_id":"find","tools":[{"type":"namespace","name":"workspace","tools":[
				{"type":"function","name":"_edit","parameters":{"type":"object","properties":{
					"updates":{"type":"array"},"enabled":{"type":"boolean"},"count":{"type":"integer"},"literal":{"type":"string"}
				}}}]}]},
			{"role":"user","content":"go ahead"}
		]
	}`), &request); err != nil {
		t.Fatal(err)
	}
	chat, err := openai.FromResponsesRequest(request)
	if err != nil {
		t.Fatal(err)
	}
	if len(chat.Tools) != 2 || chat.Tools[0].Function.Name != "tool_search" || chat.Tools[1].Function.Name != "workspace.visible" {
		t.Fatalf("initial tools = %v", chat.Tools)
	}
	const call = `</think><tool_call>workspace_edit<arg_key>updates</arg_key><arg_value>[{"ok":true}]</arg_value><arg_key>enabled</arg_key><arg_value>false</arg_value><arg_key>count</arg_key><arg_value>42</arg_value><arg_key>literal</arg_key><arg_value>[1]</arg_value></tool_call>`
	for split := 0; split <= len(call); split++ {
		var p glm53Parser
		initial := p.Init(chat.Tools, &chat.Messages[len(chat.Messages)-1], nil)
		p.InitMessages(chat.Messages)
		var calls []api.ToolCall
		for i, chunk := range []string{call[:split], call[split:]} {
			_, _, parsed, err := p.Add(chunk, i == 1)
			if err != nil {
				t.Fatal(err)
			}
			calls = append(calls, parsed...)
		}
		if len(initial) != 2 || len(calls) != 1 || calls[0].Function.Name != "workspace_edit" {
			t.Fatalf("split %d: initial=%v calls=%v", split, initial, calls)
		}
		if got := calls[0].Function.Arguments.String(); got != `{"updates":[{"ok":true}],"enabled":false,"count":42,"literal":"[1]"}` {
			t.Fatalf("split %d: %s", split, got)
		}
	}
}

func TestGLM53SearchHistoryDoesNotFilterSyntheticCalls(t *testing.T) {
	var initial api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"current","parameters":{"properties":{"v":{"type":"string"}}}}}]`), &initial); err != nil {
		t.Fatal(err)
	}
	const first = `[
		{"type":"function","name":"current","parameters":{"properties":{"v":{"type":"integer"}}}},
		{"type":"function","name":"found","parameters":{"properties":{"v":{"type":"string"}}}}
	]`
	const latest = `[{"type":"function","name":"found","parameters":{"properties":{"v":{"type":"integer"}}}}]`
	const fake = `[{"type":"function","name":"synthetic","parameters":{"properties":{"v":{"type":"integer"}}}}]`
	var p glm53Parser
	p.Init(initial, nil, nil)
	p.InitMessages([]api.Message{
		{Role: "tool", ToolName: "tool_search", Content: first},
		{Role: "tool", ToolName: "tool_search", Content: latest},
		{Role: "tool", ToolName: "tool_search", Content: "no results"},
		{Role: "tool", ToolName: "synthetic", Content: fake},
		{Role: "user", ToolName: "tool_search", Content: fake},
	})
	raw := "</think>"
	for _, name := range []string{"current", "found", "synthetic"} {
		raw += "<tool_call>" + name + "<arg_key>v</arg_key><arg_value>42</arg_value></tool_call>"
	}
	_, _, calls, err := p.Add(raw, true)
	if err != nil || len(calls) != 3 {
		t.Fatalf("calls=%v err=%v", calls, err)
	}
	for i, want := range []string{`{"v":"42"}`, `{"v":42}`, `{"v":"42"}`} {
		if got := calls[i].Function.Arguments.String(); got != want {
			t.Fatalf("%s: got %s, want %s", calls[i].Function.Name, got, want)
		}
	}
}

func TestSearchParserLookup(t *testing.T) {
	const schema = `[{"type":"function","name":"Monitor","parameters":{"type":"object","properties":{"duration":{"type":"integer"}}}},{"type":"function","name":"Status","parameters":{"type":"object"}}]`
	initial := []api.Tool{{Function: api.ToolFunction{Name: "ToolSearch"}}}
	messages := []api.Message{{Role: "tool", ToolName: "tool_search", Content: schema}}
	for _, tc := range []struct{ parser, name, raw, want string }{
		{"ministral", "Monitor", `[TOOL_CALLS]Monitor[ARGS]{"duration":4}`, `{"duration":4}`},
		{"ministral", "Status", `[TOOL_CALLS]Status[ARGS]{}`, `{}`},
		{"qwen3-coder", "Monitor", `<tool_call><function=Monitor><parameter=duration>4</parameter></function></tool_call>`, `{"duration":4}`},
	} {
		t.Run(tc.parser+"/"+tc.name, func(t *testing.T) {
			p := ParserForName(tc.parser)
			tools := toolsearch.InitParser(p, initial, messages, nil)
			if len(tools) != 1 || tools[0].Function.Name != "ToolSearch" {
				t.Fatalf("initial tools: %v", tools)
			}
			_, _, calls, err := p.Add(tc.raw, true)
			if err != nil || len(calls) != 1 || calls[0].Function.Name != tc.name || calls[0].Function.Arguments.String() != tc.want {
				t.Fatalf("calls=%v err=%v", calls, err)
			}
		})
	}
}
