package renderers

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGlimmerPromptNames(t *testing.T) {
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		t.Run(profile, func(t *testing.T) {
			tools := []api.Tool{glimmerReferenceWeatherTool(), glimmerReferenceWeatherTool()}
			tools[1].Function.Name = "geo.lookup"
			messages := []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a", Function: api.ToolCallFunction{Name: "get_weather"}}}},
				{Role: "tool", ToolCallID: "a", Content: "sunny"},
				{Role: "tool", ToolCallID: "b", ToolName: "geo.lookup", Content: "map"},
				{Role: "tool", ToolCallID: "unresolved", Content: "orphan"},
			}
			input := []any{messages, tools}
			before, _ := json.Marshal(input)
			prompt, err := RenderWithRenderer(profile, messages, tools, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, fragment := range []string{`{"name": "get_weather.get_weather", "description": "Get the weather"`, `"name": "geo.lookup"`, `assistant to=get_weather.get_weather`, `<atem:invoke name="get_weather.get_weather">`, `<tool_output name="get_weather.get_weather">`, `<tool_output name="geo.lookup">`, `<tool_output name="unresolved">`} {
				if !strings.Contains(prompt, fragment) {
					t.Errorf("missing %q", fragment)
				}
			}
			after, _ := json.Marshal(input)
			if string(before) != string(after) {
				t.Fatal("renderer mutated caller's tools or history")
			}
			tools[1].Function.Name = "get_weather.get_weather"
			if got, err := RenderWithRenderer(profile, messages, tools, nil); err == nil || err.Error() != "Ambiguous tool names after formatting" || got != "" {
				t.Errorf("accepted colliding tools: %v", err)
			}
		})
	}
}

func TestGlimmerPromptEscapedRecipients(t *testing.T) {
	tools := []api.Tool{glimmerReferenceWeatherTool(), glimmerReferenceWeatherTool()}
	tools[0].Function.Name = "one\"\n.two"
	tools[1].Function.Name = ".flat"
	got, err := (&GlimmerRenderer{}).Render([]api.Message{{Role: "user"}}, tools, nil)
	want := `# Valid recipients: "self", "one\"\n.*", ".flat", "user".`
	if err != nil || !strings.Contains(got, want) {
		t.Fatalf("missing %q: %v", want, err)
	}
}

func TestGlimmerFlatToolExample(t *testing.T) {
	tool := glimmerReferenceWeatherTool()
	tool.Function.Name = ".flat"
	got, err := (&GlimmerRenderer{}).Render([]api.Message{{Role: "user"}}, []api.Tool{tool}, nil)
	if err != nil || !strings.Contains(got, `Here's an example of how to call a function in the tool set:

to=example_function_name

<atem:function_calls>
<atem:invoke name="example_function_name">`) || strings.Contains(got, "example_tool_name.") {
		t.Fatalf("flat namespace example: %q, %v", got, err)
	}
}

func TestGlimmerRepeatedResults(t *testing.T) {
	call := func(id, name string) api.ToolCall {
		return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: name}}
	}
	result := func(id, text string) api.Message { return api.Message{Role: "tool", ToolCallID: id, Content: text} }
	first := api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call("a", "f"), call("b", "g")}}
	second := api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call("c", "f.f"), call("d", "f")}}
	a, b, c, d := result("a", "A"), result("b", "B"), result("c", "C"), result("d", "D")
	mismatched := d
	mismatched.ToolName = "g"
	dup := api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call("a", "f")}}
	for _, tc := range []struct {
		name  string
		tail  []api.Message
		order string
	}{
		{"already ordered", []api.Message{a, b, c, d}, "ABCD"},
		{"same wire name", []api.Message{d, b, c, a}, "ABCD"},
		{"explicit mismatch", []api.Message{mismatched, b, c, a}, "DBAC"},
		{"duplicate result", []api.Message{d, b, result("d", "X"), c, a}, "DBXAC"},
		{"duplicate call", []api.Message{dup, d, b, c, a}, "CBDA"},
		{"orphan", []api.Message{d, result("missing", "X"), a}, "AXD"},
		{"intervening user", []api.Message{d, {Role: "user", Content: "new"}, a}, "DA"},
		{"reset calls", []api.Message{{Role: "system", Content: "new"}, d, c, a}, "DCA"},
	} {
		for _, profile := range []string{"glimmer", "glimmer-1.5"} {
			t.Run(profile+"/"+tc.name, func(t *testing.T) {
				messages := append([]api.Message{first, second}, tc.tail...)
				before, _ := json.Marshal(messages)
				got, err := RenderWithRenderer(profile, messages, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				var order string
				for _, part := range strings.Split(got, "<tool_output name=")[1:] {
					_, body, _ := strings.Cut(part, "\n")
					text, _, _ := strings.Cut(body, "\n</tool_output>")
					order += text
				}
				if order != tc.order {
					t.Errorf("result order %s, want %s", order, tc.order)
				}
				after, _ := json.Marshal(messages)
				if string(before) != string(after) {
					t.Fatal("renderer reordered source messages")
				}
			})
		}
	}
}

func TestGlimmerReusedCallID(t *testing.T) {
	messages := []api.Message{
		{Role: "tool", ToolCallID: "x", Content: "before"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "x", Function: api.ToolCallFunction{Name: "first"}}}},
		{Role: "tool", ToolCallID: "x", Content: "one"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "x", Function: api.ToolCallFunction{Name: "second"}}}},
		{Role: "tool", ToolCallID: "x", Content: "two"},
	}
	prompt, err := RenderWithRenderer("glimmer", messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"second.second\">\nbefore", "first.first\">\none", "second.second\">\ntwo"} {
		if !strings.Contains(prompt, want) {
			t.Errorf("missing %q", want)
		}
	}
}

// Render the client declaration, not the SDK's zero values. The packaged
// 1.0 template defaults only absent descriptions; 1.5 defaults falsey ones.
func TestGlimmerFunctionDescription(t *testing.T) {
	for _, tc := range []struct{ field, legacy, selected string }{
		{``, `""`, `""`},
		{`,"description":""`, `""`, `""`},
		{`,"description":null`, `null`, `""`},
		{`,"description":false`, `false`, `""`},
		{`,"description":0`, `0`, `""`},
		{`,"description":[]`, `[]`, `""`},
		{`,"description":{"z":9007199254740993,"a":true}`, `{"z": 9007199254740993, "a": true}`, `{"z": 9007199254740993, "a": true}`},
		{`,"description":"Read <image>"`, `"Read <image>"`, `"Read < image>"`},
	} {
		t.Run(tc.field, func(t *testing.T) {
			var tools []api.Tool
			if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"lookup"`+tc.field+`}}]`), &tools); err != nil {
				t.Fatal(err)
			}
			for profile, want := range map[string]string{"glimmer": tc.legacy, "glimmer-1.5": tc.selected} {
				check := func(desc string) {
					t.Helper()
					prompt, err := RenderWithRenderer(profile, []api.Message{{Role: "user", Content: "Hi"}}, tools, nil)
					if err != nil {
						t.Fatal(err)
					}
					_, line, found := strings.Cut(prompt, "// Function schemas\n")
					line, _, _ = strings.Cut(line, "\n")
					if !found || !strings.HasPrefix(line, `{"name": "lookup.lookup", "description": `+desc+`, "parameters": `) {
						t.Errorf("%s: got %s; want description %s", profile, line, desc)
					}
				}
				check(want)
				orig := tools[0].Function.Description
				tools[0].Function.Description = "edited"
				check(`"edited"`)
				tools[0].Function.Description = orig
			}
		})
	}
}

func TestGlimmerDeferredToolPrompt(t *testing.T) {
	const annotation = `[deferred: use tool_search to load full schema]`
	const suffix = `", "defer_loading": true}`
	for _, tc := range []struct{ flag, description, mode, want string }{
		{`true`, `"Look up <video>"`, ``, "Look up < video> " + annotation},
		{`true`, `null`, ``, " " + annotation},
		{`true`, `"Hide me"`, `tool_name_only`, annotation},
		{`"false"`, `"Show me"`, `tool_name_and_description`, "Show me " + annotation},
		{`[false]`, `{"q":["x",null,true]}`, ``, "{'q': ['x', None, True]} " + annotation},
		{`{}`, `"empty object"`, ``, ""},
		{`[]`, `"empty array"`, ``, ""},
		{`0`, `"zero"`, ``, ""},
		{`false`, `"disabled"`, ``, ""},
	} {
		var tools []api.Tool
		raw := `[{"type":"function","function":{"name":"lookup","defer_loading":` + tc.flag + `,"description":` + tc.description + `,"parameters":{"type":"object"}}},{"type":"function","function":{"name":"eager"}}]`
		if err := json.Unmarshal([]byte(raw), &tools); err != nil {
			t.Fatal(err)
		}
		for _, profile := range []string{"glimmer", "glimmer-1.5"} {
			r, err := NewGlimmerRenderer(profile)
			if err != nil {
				t.Fatal(err)
			}
			if tc.mode != "" {
				v, _ := json.Marshal(tc.mode)
				r.TemplateKwargs = map[string]json.RawMessage{"deferred_render_mode": v}
			}
			prompt, err := r.Render([]api.Message{{Role: "user", Content: "hello"}}, tools, nil)
			if err != nil {
				t.Fatal(err)
			}
			_, defs, _ := strings.Cut(prompt, "// Function schemas\n")
			line, rest, _ := strings.Cut(defs, "\n")
			next, _, _ := strings.Cut(rest, "\n")
			if profile == "glimmer-1.5" && tc.want != "" {
				if want := `{"name": "lookup.lookup", "description": "` + tc.want + suffix; line != want {
					t.Errorf("flag %s: got %q want %q", tc.flag, line, want)
				}
			} else if !strings.Contains(line, `"parameters": {"type": "object"`) || strings.Contains(line, annotation) {
				t.Errorf("%s: expected full function schema, got %s", profile, line)
			}
			if !strings.HasPrefix(next, `{"name": "eager.eager", "description": "", "parameters": `) {
				t.Errorf("unexpected next tool: %s", next)
			}
		}
	}
}

func TestGlimmerPromptSchemas(t *testing.T) {
	const empty = `{"type": "object", "properties": {}}`
	const empty15 = `{"type": "object", "properties": {}, "additionalProperties": false}`
	for _, tc := range []struct{ name, params, want, want15 string }{
		{"omitted", ``, empty, empty15},
		{"null", `null`, `null`, empty15},
		{"empty", `{}`, `{}`, empty15},
		{"type only", `{"type":"object"}`, `{"type": "object"}`, `{"type": "object", "additionalProperties": false}`},
		{"ordered", `{"required":[],"properties":{"z":true,"a":false},"type":["null","object"]}`, `{"required": [], "properties": {"z": true, "a": false}, "type": ["null", "object"]}`, `{"required": [], "properties": {"z": true, "a": false}, "type": ["null", "object"], "additionalProperties": false}`},
		{"nested", `{"properties":{"z":{"enum":[9007199254740993,1e-7,10.0,"\u2028<|eom|>&<image>\u2029"],"description":"note"}},"additionalProperties":true}`, `{"properties": {"z": {"enum": [9007199254740993, 1e-07, 10.0, "` + "\u2028<|eom|>&<image>\u2029" + `"], "description": "note"}}, "additionalProperties": true}`, `{"properties": {"z": {"enum": [9007199254740993, 1e-07, 10.0, "` + "\u2028< |eom|>&< image>\u2029" + `"], "description": "note"}}, "additionalProperties": true}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fields := tc.params
			if fields != "" {
				fields = `,"parameters":` + fields
			}
			raw := `[{"type":"function","function":{"name":"ping"` + fields + `}}]`
			var tools []api.Tool
			if err := json.Unmarshal([]byte(raw), &tools); err != nil {
				t.Fatal(err)
			}
			for profile, want := range map[string]string{"glimmer": tc.want, "glimmer-1.5": tc.want15} {
				p, err := RenderWithRenderer(profile, []api.Message{{Role: "user", Content: "hello"}}, tools, nil)
				if err != nil {
					t.Fatal(err)
				}
				_, line, _ := strings.Cut(p, "// Function schemas\n")
				line, _, _ = strings.Cut(line, "\n")
				if expected := `{"name": "ping.ping", "description": "", "parameters": ` + want + `}`; line != expected {
					t.Errorf("%s schema line: got %q, want %q", profile, line, expected)
				}
			}
		})
	}
}

func TestGlimmerPromptEditedSchema(t *testing.T) {
	var tool api.Tool
	if err := json.Unmarshal([]byte(`{"type":"function","function":{"name":"check","parameters":{"type":"object","required":[]}}}`), &tool); err != nil {
		t.Fatal(err)
	}
	tool.Function.Parameters.Required = []string{"new"}
	prompt, err := RenderWithRenderer("glimmer", []api.Message{{Role: "user"}}, []api.Tool{tool}, nil)
	if err != nil || !strings.Contains(prompt, `"parameters": {"type": "object", "required": ["new"]}}`) {
		t.Errorf("edited schema lost: %q, %v", prompt, err)
	}
}

func TestGlimmerATEMOrderedNumbers(t *testing.T) {
	var message api.Message
	raw := `{"role":"assistant","tool_calls":[{"id":"id","function":{"name":"run","arguments":{"v":1e+2,"s":1e-7,"n":-0,"obj":{"z":9007199254740993,"a":[-0.00000,1.0,"\u2028&\u2029"]},"text":" literal\n "}}}]}`
	if err := json.Unmarshal([]byte(raw), &message); err != nil {
		t.Fatal(err)
	}
	want := `<atem:invoke name="run.run">
<atem:parameter name="v">100.0</atem:parameter>
<atem:parameter name="s">1e-07</atem:parameter>
<atem:parameter name="n">0</atem:parameter>
<atem:parameter name="obj">{"z": 9007199254740993, "a": [-0.0, 1.0, "` + "\u2028&\u2029" + `"]}</atem:parameter>
<atem:parameter name="text"> literal
 </atem:parameter>
</atem:invoke>`
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		got, err := RenderWithRenderer(profile, []api.Message{message}, nil, nil)
		if err != nil || !strings.Contains(got, want) {
			t.Errorf("%s: missing %q in %q, %v", profile, want, got, err)
		}
	}
}

func TestGlimmerImageResultOrder(t *testing.T) {
	messages := []api.Message{
		{Role: "developer", Content: "do not expand [img-0]"},
		{Role: "assistant", Thinking: "literal [img-1]", ToolCalls: []api.ToolCall{{ID: "a", Function: api.ToolCallFunction{Name: "read"}}, {ID: "b", Function: api.ToolCallFunction{Name: "read"}}}},
		{Role: "tool", ToolCallID: "b", Content: "β[img]end [img-00]", Images: []api.ImageData{{1}}},
		{Role: "tool", ToolCallID: "a", Content: "α[img]end [img-file]", Images: []api.ImageData{{2}}},
	}
	for _, v15 := range []bool{false, true} {
		r := GlimmerRenderer{v15: v15}
		plain, err := r.Render(messages, nil, nil)
		if err != nil || !strings.Contains(plain, "α<|patch|>end [img-file]") || !strings.Contains(plain, "β<|patch|>end [img-00]") {
			t.Errorf("standalone v15=%t: %q, %v", v15, plain, err)
		}
		r.useImgTags = true
		protected, err := r.Render(messages, nil, nil)
		if err != nil || strings.Count(protected, "[img-0]") != 1 || strings.Count(protected, "[img-1]") != 1 || !strings.Contains(protected, "α[img-1]end") || !strings.Contains(protected, "β[img-0]end") {
			t.Errorf("string-only v15=%t: %q, %v", v15, protected, err)
		}
		r.imageOffsets = make(map[int][]int)
		tagged, err := r.Render(messages, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Index(tagged, "α") >= strings.Index(tagged, "β") || !strings.Contains(tagged, messages[0].Content) || !strings.Contains(tagged, messages[1].Thinking) {
			t.Errorf("reordered v15=%t: %q", v15, tagged)
		}
		for id, prefix := range []string{"β", "α"} {
			want := strings.Index(tagged, prefix+"[img-") + len(prefix)
			if offsets := r.imageOffsets[id]; len(offsets) != 1 || offsets[0] != want {
				t.Errorf("v15=%t: image %d offsets %v want [%d]", v15, id, offsets, want)
			}
		}
	}
}

func TestGlimmerPromptNestedJSON(t *testing.T) {
	deep := strings.Repeat("[", 90) + "1" + strings.Repeat("]", 90)
	var tools []api.Tool
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"deep","parameters":{"default":`+deep+`,"examples":[{"z":1,"a":2,"z":3}]}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	var message api.Message
	if err := json.Unmarshal([]byte(`{"role":"assistant","tool_calls":[{"id":"x","function":{"name":"deep","arguments":{"value":`+deep+`}}}]}`), &message); err != nil {
		t.Fatal(err)
	}
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		var duplicate []api.Tool
		if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"test","parameters":{"examples":[{"z":1,"a":2,"z":3}]}}}]`), &duplicate); err != nil {
			t.Fatal(err)
		}
		if p, err := RenderWithRenderer(profile, []api.Message{{Role: "user"}}, duplicate, nil); err != nil || !strings.Contains(p, `"examples": [{"z": 3, "a": 2}]`) {
			t.Errorf("%s: duplicate schema keys did not collapse to the last value", profile)
		}
		p, err := RenderWithRenderer(profile, []api.Message{message}, tools, nil)
		if err != nil || strings.Count(p, deep) != 2 || !strings.Contains(p, `"examples": [{"z": 3, "a": 2}]`) {
			t.Errorf("%s: nested history/schema did not survive: %v", profile, err)
		}
	}
}

func TestGlimmerPreserveToolNames(t *testing.T) {
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		r, err := NewGlimmerRenderer(profile)
		if err != nil {
			t.Fatal(err)
		}
		r.PreserveToolNames = true
		tool := glimmerReferenceWeatherTool()
		messages := []api.Message{
			{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "one", Function: api.ToolCallFunction{Name: "get_weather"}}}},
			{Role: "tool", ToolCallID: "one", Content: "result"},
		}
		prompt, err := r.Render(messages, []api.Tool{tool}, nil)
		if err != nil || strings.Contains(prompt, "get_weather.get_weather") || !strings.Contains(prompt, `<tool_output name="get_weather">`) {
			t.Errorf("preserved names: %v, %q", err, prompt)
		}
		for _, name := range []string{"user", "self", "commentary"} {
			tool.Function.Name = name
			if _, err := r.Render(messages, []api.Tool{tool}, nil); err == nil || err.Error() != "Tool name '"+name+"' is a reserved Muse recipient" {
				t.Errorf("reserved tool %q: %v", name, err)
			}
		}
		messages[0].ToolCalls[0].Function.Name = "self"
		if _, err := r.Render(messages, nil, nil); err == nil {
			t.Error("reserved historical name accepted")
		}
	}
}

func TestGlimmerTemplateDates(t *testing.T) {
	for _, tc := range []struct{ profile, raw, dates string }{
		{"glimmer", `{"knowledge_cutoff":"2001-02-03","cutoff_date":"other","current_date":"fixed"}`, "Knowledge cutoff: 2001-02-03.\nCurrent date: fixed."},
		{"glimmer", `{"knowledge_cutoff":null,"current_date":null}`, "Knowledge cutoff: 2026-01-04.\nCurrent date: 2026-07-29."},
		{"glimmer-1.5", `{"knowledge_cutoff":"other","cutoff_date":"2003-04-05","current_date":"fixed"}`, "Knowledge cutoff: 2003-04-05.\n\nCurrent date: fixed."},
		{"glimmer-1.5", `{"cutoff_date":null,"current_date":null}`, "Knowledge cutoff: None.\n\nReasoning strength: 512."},
		{"glimmer-1.5", `{"cutoff_date":"","current_date":""}`, "Knowledge cutoff: .\n\nReasoning strength: 512."},
	} {
		r, err := NewGlimmerRenderer(tc.profile)
		if err != nil {
			t.Fatal(err)
		}
		r.currentDate = glimmerRefCurrentDate
		if err := json.Unmarshal([]byte(tc.raw), &r.TemplateKwargs); err != nil {
			t.Fatal(err)
		}
		got, err := r.Render([]api.Message{{Role: "user"}}, nil, nil)
		if err != nil || !strings.Contains(got, tc.dates) {
			t.Errorf("%s %s: missing %q (%v)", tc.profile, tc.raw, tc.dates, err)
		}
	}
}

func TestGlimmerTemplateMetadata(t *testing.T) {
	const kwargs = `{"tool_namespace_descriptions":{"get_weather":"description <image>"},"response_format":{"type":"json_schema","json_schema":{"schema":{"required":[],"description":"<image>"}}}}`
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		r, err := NewGlimmerRenderer(profile)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal([]byte(kwargs), &r.TemplateKwargs); err != nil {
			t.Fatal(err)
		}
		got, err := r.Render([]api.Message{{Role: "user"}}, []api.Tool{glimmerReferenceWeatherTool()}, nil)
		if err != nil {
			t.Fatal(err)
		}
		namespace := `{"name": "get_weather", "description": "description <image>"}`
		schema := `In your final response to the user's latest message the output must adhere to the following json schema: {"required": [], "description": "< image>"}`
		if strings.Contains(got, namespace) == r.v15 || strings.Contains(got, schema) != r.v15 {
			t.Errorf("wrong template metadata: %s", profile)
		}
	}
}

func TestGlimmerGenerationPreamble(t *testing.T) {
	const assistant = "<\x7cstart\x7c>assistant"
	const header = " to=self<\x7cmessage\x7c>"
	for _, name := range []string{"glimmer", "glimmer-1.5"} {
		t.Run(name, func(t *testing.T) {
			r, err := NewGlimmerRenderer(name)
			if err != nil {
				t.Fatal(err)
			}
			r.currentDate = glimmerRefCurrentDate
			msgs := []api.Message{{Role: "user", Content: "literal " + assistant + header}, {Role: "tool", ToolCallID: "id", ToolName: "weather", Content: "done"}}
			tools := []api.Tool{glimmerReferenceWeatherTool()}
			prompt, err := r.Render(msgs, tools, nil)
			if err != nil || !strings.HasSuffix(prompt, "<\x7ceot\x7c>"+assistant) {
				t.Fatalf("rendered %q, %v", prompt, err)
			}
			for _, tc := range []struct {
				prompt, want string
				known        bool
			}{
				{prompt, "", true},
				{prompt + header, header, true},
				{prompt + header + assistant, "", false},
				{strings.TrimSuffix(prompt, assistant), "", false},
				{"wrong" + prompt, "", false},
			} {
				got, known := r.GenerationPreamble(tc.prompt, msgs, tools, nil)
				if got != tc.want || known != tc.known {
					t.Errorf("preamble = %q, %t; want %q, %t", got, known, tc.want, tc.known)
				}
			}
		})
	}
}

// Captured at _create_response after real Muse request preparation:
// muse-inference 2593f4f4ffe11e0786decd688aa620b3f4abf5c8, ExecuTorch
// 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574, left-to-right input order.
// Only the input field names and JSON-string arguments are projected to api.Message.
func TestGlimmerServicePrompts(t *testing.T) {
	var fixture struct {
		Messages []api.Message
		Tools    []api.Tool
		Kwargs   map[string]json.RawMessage `json:"chat_template_kwargs"`
		Prompts  map[string]string
	}
	raw, err := os.ReadFile("testdata/glimmer_service_prompts.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &fixture); err != nil {
		t.Fatal(err)
	}
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		r, err := NewGlimmerRenderer(profile)
		if err != nil {
			t.Fatal(err)
		}
		r.TemplateKwargs = fixture.Kwargs
		got, err := r.Render(fixture.Messages, fixture.Tools, nil)
		if err != nil {
			t.Fatal(err)
		}
		// The Python worker accepts BOS separately. Strip exactly the one
		// structural marker declared by the native renderer, and nothing else.
		projected, ok := strings.CutPrefix(got, r.LeadingBOS())
		if !ok || projected != fixture.Prompts[profile] {
			t.Errorf("%s projected prompt: got %q, want %q", profile, projected, fixture.Prompts[profile])
		}
		if prefix, verified := r.GenerationPreamble(got, fixture.Messages, fixture.Tools, nil); !verified || prefix != "" {
			t.Errorf("%s verified preamble=%q, %v", profile, prefix, verified)
		}
	}
}
