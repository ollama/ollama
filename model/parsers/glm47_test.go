package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGLM47ParserAdd(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init([]api.Tool{
		tool("calculate", map[string]api.ToolProperty{
			"count":   {Type: api.PropertyType{"integer"}},
			"enabled": {Type: api.PropertyType{"boolean"}},
		}),
	}, nil, nil)

	// When thinking is enabled (thinkValue nil), the prompt ends with <think>,
	// so the model output does NOT include the opening <think> tag.
	content, thinking, calls, err := parser.Add("plan</think>Answer<tool_call>calculate<arg_key>count</arg_key><arg_value>3</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value></tool_call>", true)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}
	if thinking != "plan" {
		t.Fatalf("expected thinking 'plan', got %q", thinking)
	}
	if content != "Answer" {
		t.Fatalf("expected content 'Answer', got %q", content)
	}
	if len(calls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(calls))
	}
	expectedArgs := args(`{"count": 3, "enabled": true}`)
	if !toolCallEqual(api.ToolCall{Function: api.ToolCallFunction{Arguments: calls[0].Function.Arguments}}, api.ToolCall{Function: api.ToolCallFunction{Arguments: expectedArgs}}) {
		t.Fatalf("expected args %#v, got %#v", expectedArgs.ToMap(), calls[0].Function.Arguments.ToMap())
	}
}

func TestGLM47ParserNoThinkingContent(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init(nil, nil, nil)

	// When thinking is enabled but model has no thinking to output,
	// it should output </think> immediately followed by content.
	content, thinking, calls, err := parser.Add("</think>Plain answer", true)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}
	if thinking != "" {
		t.Fatalf("expected empty thinking, got %q", thinking)
	}
	if content != "Plain answer" {
		t.Fatalf("expected content 'Plain answer', got %q", content)
	}
	if len(calls) != 0 {
		t.Fatalf("expected no tool calls, got %d", len(calls))
	}
}

func TestGLM47ParserThinkingDisabled(t *testing.T) {
	parser := GLM47Parser{}
	// When thinking is disabled, parser stays in LookingForThinkingOpen state
	parser.Init(nil, nil, &api.ThinkValue{Value: false})

	// Model outputs plain content (prompt ended with </think>)
	content, thinking, calls, err := parser.Add("Plain answer", true)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}
	if thinking != "" {
		t.Fatalf("expected empty thinking, got %q", thinking)
	}
	if content != "Plain answer" {
		t.Fatalf("expected content 'Plain answer', got %q", content)
	}
	if len(calls) != 0 {
		t.Fatalf("expected no tool calls, got %d", len(calls))
	}
}

func TestGLM47ParserToolCallEscaping(t *testing.T) {
	toolCall, err := parseGLM46ToolCall(glm46EventRawToolCall{raw: `exec
<arg_key>expr</arg_key>
<arg_value>a < b && c > d</arg_value>`}, nil, false)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}

	expected := api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      "exec",
			Arguments: args(`{"expr": "a < b && c > d"}`),
		},
	}
	if !toolCallEqual(toolCall, expected) {
		t.Fatalf("expected %#v, got %#v", expected, toolCall)
	}
}

func TestGLM47ParserToolCloseTagInsideArgumentValue(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init([]api.Tool{
		tool("write_file", map[string]api.ToolProperty{
			"path":    {Type: api.PropertyType{"string"}},
			"content": {Type: api.PropertyType{"string"}},
		}),
	}, nil, &api.ThinkValue{Value: false})

	wantValue := "Wrap each call in <tool_call> and </tool_call>; keys go in <arg_key>."
	chunks := []string{
		"<tool_call>write_file<arg_key>path</arg_key><arg_value>docs/format.md</arg_value><arg_key>content</arg_key><arg_value>" +
			"Wrap each call in <tool_call> and </tool_",
		"call>; keys go in <arg_key>.</arg_value></tool_",
		"call>",
	}

	var calls []api.ToolCall
	for i, chunk := range chunks {
		content, thinking, got, err := parser.Add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatalf("chunk %d parse failed: %v", i+1, err)
		}
		if content != "" || thinking != "" {
			t.Errorf("chunk %d emitted content=%q thinking=%q, want neither", i+1, content, thinking)
		}
		calls = append(calls, got...)
	}

	if len(calls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(calls))
	}
	if calls[0].Function.Name != "write_file" {
		t.Fatalf("tool name=%q, want write_file", calls[0].Function.Name)
	}
	gotValue, ok := calls[0].Function.Arguments.Get("content")
	if !ok || gotValue != wantValue {
		t.Fatalf("content argument=%#v, %v; want %q", gotValue, ok, wantValue)
	}
}

func TestGLM47ParserPreservesStringArgumentNewlines(t *testing.T) {
	tests := []struct {
		name  string
		value string
	}{
		{
			name:  "trailing newline",
			value: "  two  spaces\n",
		},
		{
			name:  "leading and trailing newlines",
			value: "\nline1\nline2\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			parser := GLM47Parser{}
			parser.Init([]api.Tool{
				tool("write_file", map[string]api.ToolProperty{
					"content": {Type: api.PropertyType{"string"}},
				}),
			}, nil, &api.ThinkValue{Value: false})

			input := "<tool_call>write_file<arg_key>content</arg_key><arg_value>" + tc.value + "</arg_value></tool_call>"
			_, _, calls, err := parser.Add(input, true)
			if err != nil {
				t.Fatalf("parse failed: %v", err)
			}
			if len(calls) != 1 {
				t.Fatalf("expected 1 tool call, got %d", len(calls))
			}

			got, ok := calls[0].Function.Arguments.Get("content")
			if !ok || got != tc.value {
				t.Fatalf("content argument=%#v, %v; want %q", got, ok, tc.value)
			}
		})
	}
}

func TestGLM47ParserToolCallIndexing(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init(nil, nil, nil)

	input := `plan</think>
<tool_call>first<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>
<tool_call>second<arg_key>b</arg_key><arg_value>2</arg_value></tool_call>
<tool_call>third<arg_key>c</arg_key><arg_value>3</arg_value></tool_call>`

	_, _, calls, err := parser.Add(input, true)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}

	want := []api.ToolCall{
		{Function: api.ToolCallFunction{Name: "first", Arguments: args(`{"a":"1"}`), Index: 0}},
		{Function: api.ToolCallFunction{Name: "second", Arguments: args(`{"b":"2"}`), Index: 1}},
		{Function: api.ToolCallFunction{Name: "third", Arguments: args(`{"c":"3"}`), Index: 2}},
	}
	if len(calls) != len(want) {
		t.Fatalf("expected %d calls, got %d", len(want), len(calls))
	}
	for i := range want {
		if !toolCallEqual(calls[i], want[i]) {
			t.Fatalf("call %d mismatch: got %#v, want %#v", i, calls[i], want[i])
		}
	}
}

func TestGLM47ParserToolCallIndexingStreaming(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init(nil, nil, nil)

	var all []api.ToolCall

	_, _, calls, err := parser.Add("plan</think><tool_call>first<arg_key>a</arg_key><arg_value>1</arg_value></tool_call><tool_call>second<arg_key>b</arg_key>", false)
	if err != nil {
		t.Fatalf("step 1 parse failed: %v", err)
	}
	all = append(all, calls...)

	_, _, calls, err = parser.Add("<arg_value>2</arg_value></tool_call><tool_call>third<arg_key>c</arg_key><arg_value>3</arg_value></tool_call>", true)
	if err != nil {
		t.Fatalf("step 2 parse failed: %v", err)
	}
	all = append(all, calls...)

	want := []api.ToolCall{
		{Function: api.ToolCallFunction{Name: "first", Arguments: args(`{"a":"1"}`), Index: 0}},
		{Function: api.ToolCallFunction{Name: "second", Arguments: args(`{"b":"2"}`), Index: 1}},
		{Function: api.ToolCallFunction{Name: "third", Arguments: args(`{"c":"3"}`), Index: 2}},
	}
	if len(all) != len(want) {
		t.Fatalf("expected %d calls, got %d", len(want), len(all))
	}
	for i := range want {
		if !toolCallEqual(all[i], want[i]) {
			t.Fatalf("call %d mismatch: got %#v, want %#v", i, all[i], want[i])
		}
	}
}

func TestGLM47ParserToolCallIndexResetOnInit(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init(nil, nil, nil)

	_, _, _, err := parser.Add("plan</think><tool_call>first<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>", true)
	if err != nil {
		t.Fatalf("first parse failed: %v", err)
	}

	parser.Init(nil, nil, nil)
	_, _, calls, err := parser.Add("plan</think><tool_call>second<arg_key>b</arg_key><arg_value>2</arg_value></tool_call>", true)
	if err != nil {
		t.Fatalf("second parse failed: %v", err)
	}

	want := api.ToolCall{
		Function: api.ToolCallFunction{Name: "second", Arguments: args(`{"b":"2"}`), Index: 0},
	}
	if len(calls) != 1 {
		t.Fatalf("expected 1 call, got %d", len(calls))
	}
	if !toolCallEqual(calls[0], want) {
		t.Fatalf("got %#v, want %#v", calls[0], want)
	}
}

func TestGLM47ParserResetDiscardsPreviousStream(t *testing.T) {
	parser := ParserForName("glm-4.7")
	parser.Init(nil, nil, nil)
	if _, _, _, err := parser.Add("first plan</think><tool_call>unfinished", false); err != nil {
		t.Fatal(err)
	}

	parser.Init(nil, nil, &api.ThinkValue{Value: false})
	content, thinking, calls, err := parser.Add("Answer.<tool_call>lookup</tool_call>", true)
	if err != nil || content != "Answer." || thinking != "" || len(calls) != 1 || calls[0].Function.Name != "lookup" || calls[0].Function.Index != 0 {
		t.Fatalf("new stream produced content %q, thinking %q, calls %v, error %v", content, thinking, calls, err)
	}
}

func TestGLM53ParserKeepsReasoningAtLowestEffort(t *testing.T) {
	parser := ParserForName("glm-5.3")
	parser.Init([]api.Tool{tool("calendar", map[string]api.ToolProperty{"day": {Type: api.PropertyType{"integer"}}})}, nil, &api.ThinkValue{Value: false})
	content, thinking, calls, err := parser.Add("Check the calendar.</think><tool_call>calendar<arg_key>day</arg_key><arg_value>2</arg_value></tool_call>", true)
	if err != nil || content != "" || thinking != "Check the calendar." || len(calls) != 1 {
		t.Fatalf("parsed content %q, thinking %q, calls %v, error %v", content, thinking, calls, err)
	}
	want := api.ToolCall{Function: api.ToolCallFunction{Name: "calendar", Arguments: args(`{"day": 2}`)}}
	if !toolCallEqual(calls[0], want) {
		t.Fatalf("parsed call %#v, want %#v", calls[0], want)
	}
}

func TestGLM47ParserRecoversMissingLastArgValueCloseOnDone(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init([]api.Tool{
		tool("get_weather", map[string]api.ToolProperty{
			"city": {Type: api.PropertyType{"string"}},
			"unit": {Type: api.PropertyType{"string"}},
		}),
	}, nil, &api.ThinkValue{Value: false})

	input := "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Berlin</arg_value><arg_key>unit</arg_key><arg_value>celsius</tool_call>"
	content, thinking, calls, err := parser.Add(input, true)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}
	if content != "" || thinking != "" {
		t.Fatalf("content=%q thinking=%q, want neither", content, thinking)
	}
	if len(calls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(calls))
	}
	if calls[0].Function.Name != "get_weather" {
		t.Fatalf("tool name=%q, want get_weather", calls[0].Function.Name)
	}
	expectedArgs := args(`{"city": "Berlin", "unit": "celsius"}`)
	if !toolCallEqual(api.ToolCall{Function: api.ToolCallFunction{Arguments: calls[0].Function.Arguments}}, api.ToolCall{Function: api.ToolCallFunction{Arguments: expectedArgs}}) {
		t.Fatalf("expected args %#v, got %#v", expectedArgs.ToMap(), calls[0].Function.Arguments.ToMap())
	}
}

func TestGLM47ParserRejectsTruncatedLiteralCloseTagInsideArgValue(t *testing.T) {
	parser := GLM47Parser{}
	parser.Init([]api.Tool{
		tool("run", map[string]api.ToolProperty{
			"code": {Type: api.PropertyType{"string"}},
		}),
	}, nil, &api.ThinkValue{Value: false})

	input := `<tool_call>run<arg_key>code</arg_key><arg_value>print("</tool_call>")`
	_, _, calls, err := parser.Add(input, true)
	if err == nil {
		t.Fatalf("expected error for truncated literal close tag, got calls=%#v", calls)
	}
}
