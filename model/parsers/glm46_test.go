package parsers

import (
	"encoding/xml"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGLM46ParserStreaming(t *testing.T) {
	type step struct {
		input      string
		wantEvents []glm46Event
	}

	cases := []struct {
		desc  string
		steps []step
		only  bool
	}{
		{
			desc: "leading whitespace before think tag",
			steps: []step{
				{
					input:      "   \n\t  ",
					wantEvents: []glm46Event{},
				},
				{
					input:      "<think>thinking</think>",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "thinking"}},
				},
			},
		},
		{
			desc: "think tag with whitespace inside",
			steps: []step{
				{
					input: "<think>  \n  thinking content  \n  </think>regular content",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking content"},
						glm46EventContent{content: "regular content"},
					},
				},
			},
		},
		{
			desc: "tool call with leading whitespace after opening tag",
			steps: []step{
				{
					input: "<think></think><tool_call>  \n  test  \n  </tool_call>",
					wantEvents: []glm46Event{
						glm46EventRawToolCall{raw: "test"},
					},
				},
			},
		},
		{
			desc: "simple thinking then content",
			steps: []step{
				{
					input: "<think>I am thinking</think>Now I respond",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "I am thinking"},
						glm46EventContent{content: "Now I respond"},
					},
				},
			},
		},
		{
			desc: "streamed thinking content",
			steps: []step{
				{
					input:      "<think>hello",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "hello"}},
				},
				{
					input:      " world",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: " world"}},
				},
				{
					input: "</think>content",
					wantEvents: []glm46Event{
						glm46EventContent{content: "content"},
					},
				},
			},
		},
		{
			desc: "content before tool call",
			steps: []step{
				{
					input: "<think>Let me call a tool</think>here is text<tool_call>",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "Let me call a tool"},
						glm46EventContent{content: "here is text"},
					},
				},
				{
					input: "function_name\n<arg_key>param</arg_key>\n<arg_value>value</arg_value>\n</tool_call>",
					wantEvents: []glm46Event{
						glm46EventRawToolCall{raw: "function_name\n<arg_key>param</arg_key>\n<arg_value>value</arg_value>"},
					},
				},
			},
		},
		{
			desc: "tool call with content after",
			steps: []step{
				{
					input: "<think>thinking</think><tool_call>test</tool_call>after tool",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking"},
						glm46EventRawToolCall{raw: "test"},
						glm46EventContent{content: "after tool"},
					},
				},
			},
		},
		{
			desc: "trailing whitespace between content and tool call is trimmed",
			steps: []step{
				{
					input: "<think>thinking</think>content\n  \t  <tool_call>test</tool_call>",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking"},
						glm46EventContent{content: "content"},
						glm46EventRawToolCall{raw: "test"},
					},
				},
			},
		},
		{
			desc: "trailing whitespace between tool call and content is trimmed",
			steps: []step{
				{
					input: "<think>think</think><tool_call>test</tool_call>\n\t  after",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "think"},
						glm46EventRawToolCall{raw: "test"},
						glm46EventContent{content: "after"},
					},
				},
			},
		},
		{
			desc: "split thinking close tag",
			steps: []step{
				{
					input:      "<think>thinking content</th",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "thinking content"}},
				},
				{
					input: "ink>after",
					wantEvents: []glm46Event{
						glm46EventContent{content: "after"},
					},
				},
			},
		},
		{
			desc: "split thinking open tag",
			steps: []step{
				{
					input:      "  <thi",
					wantEvents: []glm46Event{},
				},
				{
					input:      "nk>content</think>",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "content"}},
				},
			},
		},
		{
			desc: "split tool open tag",
			steps: []step{
				{
					input:      "<think>think</think>content<tool",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "think"}, glm46EventContent{content: "content"}},
				},
				{
					input:      "_call>inside",
					wantEvents: []glm46Event{},
				},
				{
					input: "</tool_call>",
					wantEvents: []glm46Event{
						glm46EventRawToolCall{raw: "inside"},
					},
				},
			},
		},
		{
			desc: "partial thinking close tag fakeout",
			steps: []step{
				{
					input:      "<think>content</th",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "content"}},
				},
				{
					input:      "ought more",
					wantEvents: []glm46Event{glm46EventThinkingContent{content: "</thought more"}},
				},
			},
		},
		{
			desc: "partial thinking open tag fakeout",
			steps: []step{
				{
					input:      "  <thi",
					wantEvents: []glm46Event{},
				},
				{
					input: "nking is fun",
					wantEvents: []glm46Event{
						glm46EventContent{content: "  <thinking is fun"},
					},
				},
			},
		},
		{
			desc: "partial tool open tag fakeout",
			steps: []step{
				{
					input: "<think></think>content\n<tool",
					wantEvents: []glm46Event{
						glm46EventContent{content: "content"},
					},
				},
				{
					input: " fakeout",
					wantEvents: []glm46Event{
						glm46EventContent{content: "\n<tool fakeout"},
					},
				},
			},
		},
		{
			desc: "partial tool close tag fakeout",
			steps: []step{
				{
					input:      "<think></think><tool_call>content</tool",
					wantEvents: []glm46Event{},
				},
				{
					input:      " fakeout",
					wantEvents: []glm46Event{},
				},
				{
					input: "</tool_call>",
					wantEvents: []glm46Event{
						glm46EventRawToolCall{raw: "content</tool fakeout"},
					},
				},
			},
		},
		{
			desc: "empty thinking tag",
			steps: []step{
				{
					input: "<think></think>content here",
					wantEvents: []glm46Event{
						glm46EventContent{content: "content here"},
					},
				},
			},
		},
		{
			desc: "multiple tool calls in sequence",
			steps: []step{
				{
					input: "<think>think</think><tool_call>first</tool_call>between<tool_call>second</tool_call>end",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "think"},
						glm46EventRawToolCall{raw: "first"},
						glm46EventContent{content: "between"},
						glm46EventRawToolCall{raw: "second"},
						glm46EventContent{content: "end"},
					},
				},
			},
		},
		{
			desc: "no thinking tag - direct to content",
			steps: []step{
				{
					input: "just content here",
					wantEvents: []glm46Event{
						glm46EventContent{content: "just content here"},
					},
				},
			},
		},
		{
			desc: "no thinking tag - skip to content then tool call",
			steps: []step{
				{
					input: "Here's the answer:<tool_call>test</tool_call>done",
					wantEvents: []glm46Event{
						glm46EventContent{content: "Here's the answer:"},
						glm46EventRawToolCall{raw: "test"},
						glm46EventContent{content: "done"},
					},
				},
			},
		},
		{
			desc: "no thinking tag - whitespace preserved when no tags",
			steps: []step{
				{
					input: "  \n  content with leading whitespace",
					wantEvents: []glm46Event{
						glm46EventContent{content: "  \n  content with leading whitespace"},
					},
				},
			},
		},
		{
			desc: "whitespace after think close tag gets eaten",
			steps: []step{
				{
					input: "<think>thinking</think>  \n\t  content",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking"},
						glm46EventContent{content: "content"},
					},
				},
			},
		},
		{
			desc: "whitespace after tool_call close tag gets eaten",
			steps: []step{
				{
					input: "<think></think><tool_call>test</tool_call>  \n\t  content",
					wantEvents: []glm46Event{
						glm46EventRawToolCall{raw: "test"},
						glm46EventContent{content: "content"},
					},
				},
			},
		},
		{
			desc: "thinking content withholds trailing whitespace (single chunk)",
			steps: []step{
				{
					input: "<think>thinking content   ",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking content"},
					},
				},
				{
					input: "</think>after",
					wantEvents: []glm46Event{
						glm46EventContent{content: "after"},
					},
				},
			},
		},
		{
			desc: "thinking content withholds trailing whitespace with newlines",
			steps: []step{
				{
					input: "<think>thinking\n\n  ",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking"},
					},
				},
				{
					input: "</think>content",
					wantEvents: []glm46Event{
						glm46EventContent{content: "content"},
					},
				},
			},
		},
		{
			desc: "thinking content trailing whitespace emitted when more content arrives",
			steps: []step{
				{
					input: "<think>thinking   ",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking"},
					},
				},
				{
					input: "more thinking",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "   more thinking"},
					},
				},
				{
					input:      "</think>",
					wantEvents: []glm46Event{},
				},
			},
		},
		{
			desc: "thinking content withholds trailing whitespace before partial close tag",
			steps: []step{
				{
					input: "<think>thinking   </th",
					wantEvents: []glm46Event{
						glm46EventThinkingContent{content: "thinking"},
					},
				},
				{
					input: "ink>content",
					wantEvents: []glm46Event{
						glm46EventContent{content: "content"},
					},
				},
			},
		},
	}

	anyOnlies := false
	for _, tc := range cases {
		if tc.only {
			anyOnlies = true
		}
	}

	for _, tc := range cases {
		if anyOnlies && !tc.only {
			continue
		}

		t.Run(tc.desc, func(t *testing.T) {
			parser := GLM46Parser{}

			for i, step := range tc.steps {
				parser.buffer.WriteString(step.input)
				gotEvents := parser.parseEvents()

				if len(gotEvents) == 0 && len(step.wantEvents) == 0 {
					// avoid deep equal on empty vs. nil slices
					continue
				}

				if !reflect.DeepEqual(gotEvents, step.wantEvents) {
					t.Errorf("step %d: input %q: got events %#v, want %#v", i, step.input, gotEvents, step.wantEvents)
				}
			}
		})
	}
}

func TestGLM46ParserFinalizesCompleteToolCallOnDone(t *testing.T) {
	type chunk struct {
		content string
		done    bool
	}

	toolBody := `grep
<arg_key>pattern</arg_key>
<arg_value>needle</arg_value>
<arg_key>path</arg_key>
<arg_value>.</arg_value>`
	tests := []struct {
		name   string
		chunks []chunk
	}{
		{
			name: "empty final chunk",
			chunks: []chunk{
				{content: "<tool_call>" + toolBody},
				{done: true},
			},
		},
		{
			name: "tool body in final chunk",
			chunks: []chunk{
				{content: "<tool_call>" + toolBody, done: true},
			},
		},
		{
			name: "partial outer close in final chunk",
			chunks: []chunk{
				{content: "<tool_call>" + toolBody + "</tool_", done: true},
			},
		},
	}

	tools := glm46FinalizationTestTools()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser := GLM46Parser{}
			parser.Init(tools, nil, nil)

			var calls []api.ToolCall
			for _, chunk := range tt.chunks {
				content, thinking, got, err := parser.Add(chunk.content, chunk.done)
				if err != nil {
					t.Fatal(err)
				}
				if content != "" || thinking != "" {
					t.Fatalf("content=%q thinking=%q, want empty", content, thinking)
				}
				calls = append(calls, got...)
			}

			if len(calls) != 1 {
				t.Fatalf("got %d tool calls, want 1", len(calls))
			}
			if calls[0].Function.Name != "grep" {
				t.Fatalf("tool name=%q, want grep", calls[0].Function.Name)
			}
			if pattern, ok := calls[0].Function.Arguments.Get("pattern"); !ok || pattern != "needle" {
				t.Fatalf("pattern=%#v, %v; want needle", pattern, ok)
			}
			if path, ok := calls[0].Function.Arguments.Get("path"); !ok || path != "." {
				t.Fatalf("path=%#v, %v; want .", path, ok)
			}
		})
	}
}

func TestGLM46ParserRejectsIncompleteToolCallOnDone(t *testing.T) {
	tests := []struct {
		name  string
		input string
	}{
		{name: "empty body", input: "<tool_call>"},
		{name: "partial tool name", input: "<tool_call>gr"},
		{
			name: "incomplete argument value",
			input: `<tool_call>write
<arg_key>path</arg_key>
<arg_value>out.txt</arg_value>
<arg_key>content</arg_key>
<arg_value>partial`,
		},
		{
			name: "undeclared tool",
			input: `<tool_call>shell
<arg_key>command</arg_key>
<arg_value>echo unsafe</arg_value>`,
		},
		{
			name: "missing required argument",
			input: `<tool_call>write
<arg_key>path</arg_key>
<arg_value>out.txt</arg_value>`,
		},
	}

	tools := glm46FinalizationTestTools()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parser := GLM46Parser{}
			parser.Init(tools, nil, nil)

			content, thinking, calls, err := parser.Add(tt.input, true)
			if err == nil || !strings.Contains(err.Error(), "incomplete GLM tool call") {
				t.Fatalf("error=%v, want incomplete GLM tool call", err)
			}
			if content != "" || thinking != "" || len(calls) != 0 {
				t.Fatalf("content=%q thinking=%q calls=%v, want no output", content, thinking, calls)
			}
		})
	}
}

func glm46FinalizationTestTools() []api.Tool {
	grep := tool("grep", map[string]api.ToolProperty{
		"pattern": {Type: api.PropertyType{"string"}},
		"path":    {Type: api.PropertyType{"string"}},
	})
	grep.Function.Parameters.Required = []string{"pattern", "path"}

	write := tool("write", map[string]api.ToolProperty{
		"path":    {Type: api.PropertyType{"string"}},
		"content": {Type: api.PropertyType{"string"}},
	})
	write.Function.Parameters.Required = []string{"path", "content"}

	return []api.Tool{grep, write}
}

// TestGLMToolCallXMLOrderPreservation verifies that xml.Unmarshal preserves
// document order when collecting multiple elements with the same tag name into slices.
// This is a critical assumption for the GLM-4.6 parser's struct-based approach.
func TestGLMToolCallXMLOrderPreservation(t *testing.T) {
	testCases := []struct {
		name       string
		xml        string
		wantKeys   []string
		wantValues []string
	}{
		{
			name: "alternating keys and values",
			xml: `<tool_call>
function_name
<arg_key>first</arg_key>
<arg_value>A</arg_value>
<arg_key>second</arg_key>
<arg_value>B</arg_value>
<arg_key>third</arg_key>
<arg_value>C</arg_value>
</tool_call>`,
			wantKeys:   []string{"first", "second", "third"},
			wantValues: []string{"A", "B", "C"},
		},
		{
			name: "all keys then all values",
			xml: `<tool_call>
function_name
<arg_key>key1</arg_key>
<arg_key>key2</arg_key>
<arg_key>key3</arg_key>
<arg_value>val1</arg_value>
<arg_value>val2</arg_value>
<arg_value>val3</arg_value>
</tool_call>`,
			wantKeys:   []string{"key1", "key2", "key3"},
			wantValues: []string{"val1", "val2", "val3"},
		},
		{
			name: "mixed grouping",
			xml: `<tool_call>
function_name
<arg_key>a</arg_key>
<arg_value>1</arg_value>
<arg_key>b</arg_key>
<arg_key>c</arg_key>
<arg_value>2</arg_value>
<arg_value>3</arg_value>
</tool_call>`,
			wantKeys:   []string{"a", "b", "c"},
			wantValues: []string{"1", "2", "3"},
		},
		{
			name: "reverse order - all values then all keys",
			xml: `<tool_call>
function_name
<arg_value>X</arg_value>
<arg_value>Y</arg_value>
<arg_value>Z</arg_value>
<arg_key>x</arg_key>
<arg_key>y</arg_key>
<arg_key>z</arg_key>
</tool_call>`,
			wantKeys:   []string{"x", "y", "z"},
			wantValues: []string{"X", "Y", "Z"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var parsed GLMToolCallXML
			err := xml.Unmarshal([]byte(tc.xml), &parsed)
			if err != nil {
				t.Fatalf("failed to unmarshal XML: %v", err)
			}

			if !reflect.DeepEqual(parsed.Keys, tc.wantKeys) {
				t.Errorf("Keys order mismatch:\ngot:  %v\nwant: %v", parsed.Keys, tc.wantKeys)
			}

			if !reflect.DeepEqual(parsed.Values, tc.wantValues) {
				t.Errorf("Values order mismatch:\ngot:  %v\nwant: %v", parsed.Values, tc.wantValues)
			}
		})
	}
}

func TestGLM46ToolCallParsing(t *testing.T) {
	type testCase struct {
		name         string
		rawToolCall  string
		tools        []api.Tool
		wantToolCall api.ToolCall
	}

	cases := []testCase{
		{
			name:  "simple tool call",
			tools: []api.Tool{},
			rawToolCall: `get-current-weather
<arg_key>location</arg_key>
<arg_value>New York, NY</arg_value>
<arg_key>unit</arg_key>
<arg_value>celsius</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-current-weather",
					Arguments: args(`{"location": "New York, NY", "unit": "celsius"}`),
				},
			},
		},
		{
			name: "tool call with typed parameters",
			tools: []api.Tool{
				tool("calculate", map[string]api.ToolProperty{
					"x":       {Type: api.PropertyType{"number"}},
					"y":       {Type: api.PropertyType{"integer"}},
					"enabled": {Type: api.PropertyType{"boolean"}},
					"items":   {Type: api.PropertyType{"array"}},
				}),
			},
			rawToolCall: `calculate
<arg_key>x</arg_key>
<arg_value>3.14</arg_value>
<arg_key>y</arg_key>
<arg_value>42</arg_value>
<arg_key>enabled</arg_key>
<arg_value>true</arg_value>
<arg_key>items</arg_key>
<arg_value>["a", "b", "c"]</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "calculate",
					Arguments: args(`{"enabled": true, "items": ["a", "b", "c"], "x": 3.14, "y": 42}`),
				},
			},
		},
		{
			name:  "function name with whitespace",
			tools: []api.Tool{},
			rawToolCall: `  get-weather
<arg_key>city</arg_key>
<arg_value>Paris</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-weather",
					Arguments: args(`{"city": "Paris"}`),
				},
			},
		},
		{
			name:  "values with special characters",
			tools: []api.Tool{},
			rawToolCall: `execute-command
<arg_key>command</arg_key>
<arg_value>ls && echo "done"</arg_value>
<arg_key>message</arg_key>
<arg_value>a < b and c > d</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "execute-command",
					Arguments: args(`{"command": "ls && echo \"done\"", "message": "a < b and c > d"}`),
				},
			},
		},
		{
			name:  "unicode in function names and values",
			tools: []api.Tool{},
			rawToolCall: `获取天气
<arg_key>城市</arg_key>
<arg_value>北京</arg_value>
<arg_key>message</arg_key>
<arg_value>Hello! 你好! 🌟</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "获取天气",
					Arguments: args(`{"message": "Hello! 你好! 🌟", "城市": "北京"}`),
				},
			},
		},
		{
			name:  "empty value",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>param1</arg_key>
<arg_value></arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"param1": ""}`),
				},
			},
		},
		{
			name:  "special chars in arg_key names",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>param<1></arg_key>
<arg_value>value1</arg_value>
<arg_key>a&b</arg_key>
<arg_value>value2</arg_value>
<arg_key>x>y</arg_key>
<arg_value>value3</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"a&b": "value2", "param<1>": "value1", "x>y": "value3"}`),
				},
			},
		},
		{
			name:  "multiple consecutive ampersands",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>param</arg_key>
<arg_value>test &&&& more</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"param": "test &&&& more"}`),
				},
			},
		},
		{
			name:  "mixed special chars together",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>param</arg_key>
<arg_value><>&<>&</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"param": "<>&<>&"}`),
				},
			},
		},
		{
			name:  "newlines and tabs in parameter values",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>multiline</arg_key>
<arg_value>line1
	indented line2
line3</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"multiline": "line1\n\tindented line2\nline3"}`),
				},
			},
		},
		{
			name:  "single and double quotes in values",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>quotes</arg_key>
<arg_value>She said "Hello's there!"</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"quotes": "She said \"Hello's there!\""}`),
				},
			},
		},
		{
			name:  "CDATA-like content that should be treated as text",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>cdata</arg_key>
<arg_value><![CDATA[not actual cdata]]></arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"cdata": "<![CDATA[not actual cdata]]>"}`),
				},
			},
		},
		{
			name:  "all special XML entities",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>entities</arg_key>
<arg_value>&lt;&gt;&amp;&apos;&quot;</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"entities": "&lt;&gt;&amp;&apos;&quot;"}`),
				},
			},
		},
		{
			name:  "order preservation with multiple parameters",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>first</arg_key>
<arg_value>value1</arg_value>
<arg_key>second</arg_key>
<arg_value>value2</arg_value>
<arg_key>third</arg_key>
<arg_value>value3</arg_value>
<arg_key>fourth</arg_key>
<arg_value>value4</arg_value>
<arg_key>fifth</arg_key>
<arg_value>value5</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test-function",
					Arguments: args(`{"fifth": "value5", "first": "value1", "fourth": "value4", "second": "value2", "third": "value3"}`),
				},
			},
		},
		{
			name:  "order preservation with identical key names but different positions",
			tools: []api.Tool{},
			rawToolCall: `test-function
<arg_key>param</arg_key>
<arg_value>first occurrence</arg_value>
<arg_key>other</arg_key>
<arg_value>middle</arg_value>
<arg_key>param</arg_key>
<arg_value>second occurrence</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "test-function",
					// Later occurrence should overwrite earlier one
					Arguments: args(`{"other": "middle", "param": "second occurrence"}`),
				},
			},
		},
		{
			name: "array with mixed types",
			tools: []api.Tool{
				tool("process", map[string]api.ToolProperty{
					"items": {Type: api.PropertyType{"array"}},
				}),
			},
			rawToolCall: `process
<arg_key>items</arg_key>
<arg_value>[1, "hello", true, null]</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "process",
					Arguments: args(`{"items": [1, "hello", true, null]}`),
				},
			},
		},
		{
			name: "empty array",
			tools: []api.Tool{
				tool("test", map[string]api.ToolProperty{
					"tags": {Type: api.PropertyType{"array"}},
				}),
			},
			rawToolCall: `test
<arg_key>tags</arg_key>
<arg_value>[]</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "test",
					Arguments: args(`{"tags": []}`),
				},
			},
		},
		{
			name: "anyOf array or string - with array of objects",
			tools: []api.Tool{
				tool("TodoWrite", map[string]api.ToolProperty{
					"todos": {AnyOf: []api.ToolProperty{{Type: api.PropertyType{"array"}}, {Type: api.PropertyType{"string"}}}},
				}),
			},
			// <tool_call>TodoWrite
			// <arg_key>todos</arg_key>
			// <arg_value>[{"content": "Set up HTML file and basic structure", "id": "1", "priority": "high", "status": "pending"}, {"content": "Create 3D scene with Three.js", "id": "2", "priority": "high", "status": "pending"}, {"content": "Implement terrain generation with blocks", "id": "3", "priority": "high", "status": "pending"}, {"content": "Add player controls (movement, camera)", "id": "4", "priority": "high", "status": "pending"}, {"content": "Implement block placement/destruction", "id": "5", "priority": "medium", "status": "pending"}, {"content": "Add lighting and textures", "id": "6", "priority": "medium", "status": "pending"}, {"content": "Test and optimize performance", "id": "7", "priority": "low", "status": "pending"}]</arg_value>
			// </tool_call>
			rawToolCall: `TodoWrite
<arg_key>todos</arg_key>
<arg_value>[{"content": "task 1", "status": "pending", "priority": "high", "id": "1"}, {"content": "task 2", "status": "completed", "priority": "low", "id": "2"}]</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "TodoWrite",
					Arguments: args(`{"todos": [{"content": "task 1", "id": "1", "priority": "high", "status": "pending"}, {"content": "task 2", "id": "2", "priority": "low", "status": "completed"}]}`),
				},
			},
		},
		{
			name: "anyOf array or string - with plain string",
			tools: []api.Tool{
				tool("TodoWrite", map[string]api.ToolProperty{
					"todos": {Type: api.PropertyType{"array", "string"}},
				}),
			},
			rawToolCall: `TodoWrite
<arg_key>todos</arg_key>
<arg_value>Error: could not load todos</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "TodoWrite",
					Arguments: args(`{"todos": "Error: could not load todos"}`),
				},
			},
		},
		{
			name:  "unclosed arg_value at end",
			tools: []api.Tool{},
			rawToolCall: `get-weather
<arg_key>city</arg_key>
<arg_value>Paris`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-weather",
					Arguments: args(`{"city": "Paris"}`),
				},
			},
		},
		{
			name:  "unclosed arg_value before next arg_key",
			tools: []api.Tool{},
			rawToolCall: `get-weather
<arg_key>city</arg_key>
<arg_value>Paris<arg_key>unit</arg_key>
<arg_value>celsius</arg_value>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-weather",
					Arguments: args(`{"city": "Paris", "unit": "celsius"}`),
				},
			},
		},
		{
			name:  "multiple unclosed arg_values",
			tools: []api.Tool{},
			rawToolCall: `get-weather
<arg_key>city</arg_key>
<arg_value>Paris<arg_key>unit</arg_key>
<arg_value>celsius`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-weather",
					Arguments: args(`{"city": "Paris", "unit": "celsius"}`),
				},
			},
		},
		{
			name:        "unopened arg_value after arg_key",
			tools:       []api.Tool{},
			rawToolCall: "get-weather\n<arg_key>city</arg_key>\nNew York</arg_value>\n<arg_key>unit</arg_key>\ncelsius</arg_value>",
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-weather",
					Arguments: args(`{"city": "New York", "unit": "celsius"}`),
				},
			},
		},
		{
			name:        "mixed unopened and valid arg_values",
			tools:       []api.Tool{},
			rawToolCall: "get-weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>unit</arg_key>\ncelsius</arg_value>",
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      "get-weather",
					Arguments: args(`{"city": "Paris", "unit": "celsius"}`),
				},
			},
		},
	}

	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotToolCall, err := parseGLM46ToolCall(glm46EventRawToolCall{raw: tc.rawToolCall}, tc.tools, false)
			if err != nil {
				t.Errorf("case %d (%s): %v", i, tc.name, err)
			}
			if !toolCallEqual(gotToolCall, tc.wantToolCall) {
				t.Errorf("case %d (%s): got tool call %#v, want %#v", i, tc.name, gotToolCall, tc.wantToolCall)
			}
		})
	}
}

func TestGLM46ParserTruncatedToolCallNoCloseTag(t *testing.T) {
	parser := GLM46Parser{}
	parser.Init(nil, nil, nil)

	// Simulate truncated output: tool call open tag and partial content,
	// but generation ends before closing tag (e.g. hit num_predict limit).
	content, thinking, calls, err := parser.Add("<think>Let me help</think><tool_call>get-weather\n<arg_key>city</arg_key>\n<arg_value>Par", true)
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	if thinking != "Let me help" {
		t.Fatalf("expected thinking %q, got %q", "Let me help", thinking)
	}
	if len(calls) != 0 {
		t.Fatalf("expected no tool calls, got %d", len(calls))
	}
	if content != "get-weather\n<arg_key>city</arg_key>\n<arg_value>Par" {
		t.Fatalf("expected truncated content as fallback, got %q", content)
	}
}

func TestGLM46ParserTruncatedToolCallNoCloseTagStreaming(t *testing.T) {
	parser := GLM46Parser{}
	parser.Init(nil, nil, nil)

	// First chunk: thinking + content before tool call
	content, thinking, calls, err := parser.Add("<think>thinking</think>Here is the result:<tool_call>", false)
	if err != nil {
		t.Fatalf("step 1: unexpected error: %v", err)
	}
	if thinking != "thinking" {
		t.Fatalf("step 1: expected thinking %q, got %q", "thinking", thinking)
	}
	if content != "Here is the result:" {
		t.Fatalf("step 1: expected content %q, got %q", "Here is the result:", content)
	}
	if len(calls) != 0 {
		t.Fatalf("step 1: expected no calls, got %d", len(calls))
	}

	// Second chunk: partial tool content, generation done (truncated)
	content, _, calls, err = parser.Add("get-weather\n<arg_key>city</arg_key>\n<arg_value>incomplete...", true)
	if err != nil {
		t.Fatalf("step 2: unexpected error: %v", err)
	}
	if len(calls) != 0 {
		t.Fatalf("step 2: expected no calls, got %d", len(calls))
	}
	if content != "get-weather\n<arg_key>city</arg_key>\n<arg_value>incomplete..." {
		t.Fatalf("step 2: expected truncated content as fallback, got %q", content)
	}
}

func TestGLM46ParserInvalidToolCallXML(t *testing.T) {
	parser := GLM46Parser{}
	parser.Init(nil, nil, nil)

	// Tool call with mismatched arg_key/arg_value counts causes a parse error.
	// The parser should fall back to returning the raw content instead of HTTP 500.
	content, _, calls, err := parser.Add("<think></think><tool_call>get-weather\n<arg_key>city</arg_key>\n<arg_key>extra</arg_key>\n<arg_value>Paris</arg_value></tool_call>", true)
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	if len(calls) != 0 {
		t.Fatalf("expected no tool calls, got %d", len(calls))
	}
	expectedContent := "get-weather\n<arg_key>city</arg_key>\n<arg_key>extra</arg_key>\n<arg_value>Paris</arg_value>"
	if content != expectedContent {
		t.Fatalf("expected raw content as fallback, got %q", content)
	}
}

func TestGLM46ParserValidToolCallAfterInvalid(t *testing.T) {
	parser := GLM46Parser{}
	parser.Init(nil, nil, nil)

	// Invalid tool call followed by valid one — invalid falls back to content,
	// valid one is still parsed correctly.
	input := "<think></think><tool_call></tool_call><tool_call>get-weather\n<arg_key>city</arg_key>\n<arg_value>SF</arg_value></tool_call>"
	content, _, calls, err := parser.Add(input, true)
	if err != nil {
		t.Fatalf("expected no error, got %v", err)
	}
	// Empty tool call body falls back to content (empty function name error)
	_ = content
	if len(calls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(calls))
	}
	if calls[0].Function.Name != "get-weather" {
		t.Fatalf("expected tool name %q, got %q", "get-weather", calls[0].Function.Name)
	}
}

func TestGLM46ParserContentDrainOnDone(t *testing.T) {
	parser := GLM46Parser{}
	parser.Init(nil, nil, nil)

	// Content with trailing whitespace — on done, should be flushed
	content, _, _, err := parser.Add("<think></think>Hello world\n", true)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if content != "Hello world\n" {
		t.Fatalf("expected %q, got %q", "Hello world\n", content)
	}
}

func TestRepairGLM46XML(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  string
	}{
		{
			name:  "already valid",
			input: `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
			want:  `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
		},
		{
			name:  "missing </arg_value> at end",
			input: `func<arg_key>k</arg_key><arg_value>v`,
			want:  `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
		},
		{
			name:  "missing </arg_value> before next arg_key",
			input: `func<arg_key>a</arg_key><arg_value>1<arg_key>b</arg_key><arg_value>2</arg_value>`,
			want:  `func<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>b</arg_key><arg_value>2</arg_value>`,
		},
		{
			name:  "no tags at all",
			input: `just plain text`,
			want:  `just plain text`,
		},
		{
			name:  "missing <arg_value> open tag",
			input: `func<arg_key>k</arg_key>v</arg_value>`,
			want:  `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
		},
		{
			name:  "missing </arg_key> close tag",
			input: `func<arg_key>k<arg_value>v</arg_value>`,
			want:  `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
		},
		{
			name:  "missing <arg_key> open tag",
			input: `func k</arg_key><arg_value>v</arg_value>`,
			want:  `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
		},
		{
			name:  "all closing tags missing",
			input: `func<arg_key>k<arg_value>v`,
			want:  `func<arg_key>k</arg_key><arg_value>v</arg_value>`,
		},
		{
			name:  "all opening tags missing",
			input: "func k</arg_key>v</arg_value>",
			want:  "func<arg_key>k</arg_key><arg_value>v</arg_value>",
		},
		{
			name:  "multiple pairs with mixed missing tags",
			input: `func<arg_key>a</arg_key>1</arg_value><arg_key>b<arg_value>2</arg_value>`,
			want:  `func<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>b</arg_key><arg_value>2</arg_value>`,
		},
		{
			name:  "newlines preserved",
			input: "func\n<arg_key>city</arg_key>\nNew York</arg_value>",
			want:  "func\n<arg_key>city</arg_key><arg_value>\nNew York</arg_value>",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := repairGLM46XML(tc.input)
			if got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}
