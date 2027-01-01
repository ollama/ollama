package parsers

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/ollama/ollama/api"
)

// tool creates a test tool with the given name and properties
func tool(name string, props map[string]api.ToolProperty) api.Tool {
	t := api.Tool{Type: "function", Function: api.ToolFunction{Name: name}}
	t.Function.Parameters.Type = "object"
	t.Function.Parameters.Properties = testPropsMap(props)
	return t
}

func TestQwenParserStreaming(t *testing.T) {
	type step struct {
		input      string
		wantEvents []qwenEvent
	}

	cases := []struct {
		desc  string
		steps []step
	}{
		{
			desc: "simple message streamed word by word",
			steps: []step{
				{
					input:      "hi",
					wantEvents: []qwenEvent{qwenEventContent{content: "hi"}},
				},
				{
					input:      " there",
					wantEvents: []qwenEvent{qwenEventContent{content: " there"}},
				},
			},
		},
		{
			desc: "content before tool call",
			steps: []step{
				{
					input:      "hi there<tool_call>",
					wantEvents: []qwenEvent{qwenEventContent{content: "hi there"}},
				},
			},
		},
		{
			desc: "multiple tool calls in one message",
			steps: []step{
				{
					input: "before1<tool_call>in tool call</tool_call>after1<tool_call>in tool call 2</tool_call>after2",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "before1"},
						qwenEventRawToolCall{raw: "in tool call"},
						qwenEventContent{content: "after1"},
						qwenEventRawToolCall{raw: "in tool call 2"},
						qwenEventContent{content: "after2"},
					},
				},
			},
		},
		{
			desc: "tool calls with split tags",
			steps: []step{
				{
					input: "before<tool",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "before"},
					},
				},
				{
					input:      "_call>in tool call</tool",
					wantEvents: []qwenEvent{},
				},
				{
					input: "_call>af",
					wantEvents: []qwenEvent{
						qwenEventRawToolCall{raw: "in tool call"},
						qwenEventContent{content: "af"},
					},
				},
				{
					input: "ter",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "ter"},
					},
				},
			},
		},
		{
			desc: "tool call tags split character by character",
			steps: []step{
				{input: "<", wantEvents: []qwenEvent{}},
				{input: "t", wantEvents: []qwenEvent{}},
				{input: "o", wantEvents: []qwenEvent{}},
				{input: "o", wantEvents: []qwenEvent{}},
				{input: "l", wantEvents: []qwenEvent{}},
				{input: "_", wantEvents: []qwenEvent{}},
				{input: "c", wantEvents: []qwenEvent{}},
				{input: "a", wantEvents: []qwenEvent{}},
				{input: "l", wantEvents: []qwenEvent{}},
				{input: "l", wantEvents: []qwenEvent{}},
				{input: ">", wantEvents: []qwenEvent{}},
				{input: "a", wantEvents: []qwenEvent{}},
				{input: "b", wantEvents: []qwenEvent{}},
				{input: "c", wantEvents: []qwenEvent{}},
				{input: "<", wantEvents: []qwenEvent{}},
				{input: "/", wantEvents: []qwenEvent{}},
				{input: "t", wantEvents: []qwenEvent{}},
				{input: "o", wantEvents: []qwenEvent{}},
				{input: "o", wantEvents: []qwenEvent{}},
				{input: "l", wantEvents: []qwenEvent{}},
				{input: "_", wantEvents: []qwenEvent{}},
				{input: "c", wantEvents: []qwenEvent{}},
				{input: "a", wantEvents: []qwenEvent{}},
				{input: "l", wantEvents: []qwenEvent{}},
				{input: "l", wantEvents: []qwenEvent{}},
				{input: ">", wantEvents: []qwenEvent{qwenEventRawToolCall{raw: "abc"}}},
			},
		},
		{
			desc: "trailing whitespace between content and tool call",
			steps: []step{
				{
					input: "abc\n<tool_call>def</tool_call>",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "abc"},
						qwenEventRawToolCall{raw: "def", spaceBefore: "\n"},
					},
				},
			},
		},
		{
			desc: "unambiguous empty: partial tool open at buffer start",
			steps: []step{
				{
					input:      "<tool_ca",
					wantEvents: []qwenEvent{},
				},
				{
					input: "ll>abc</tool_call>",
					wantEvents: []qwenEvent{
						qwenEventRawToolCall{raw: "abc"},
					},
				},
			},
		},
		{
			desc: "trailing whitespace between tool call and content",
			steps: []step{
				{
					input: "<tool_call>abc</tool_call>\ndef",
					wantEvents: []qwenEvent{
						qwenEventRawToolCall{raw: "abc", spaceAfter: "\n"},
						qwenEventContent{content: "def"},
					},
				},
			},
		},
		{
			desc: "empty content before tool call",
			steps: []step{
				{
					input: "\n<tool_call>abc</tool_call>",
					wantEvents: []qwenEvent{
						qwenEventRawToolCall{raw: "abc", spaceBefore: "\n"},
					},
				},
			},
		},
		{
			desc: "partial tool open tag fakeout",
			steps: []step{
				{
					input: "abc\n<tool_call",
					wantEvents: []qwenEvent{
						// \n should not be emitted yet because `<tool_call` might be a tool
						// open tag, in which case the whitespace should be trimmed
						qwenEventContent{content: "abc"},
					},
				},
				{
					input: " fakeout",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "\n<tool_call fakeout"},
					},
				},
			},
		},
		{
			desc: "token-by-token whitespace handling",
			steps: []step{
				{
					input: "a",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "a"},
					},
				},
				{
					input:      "\n",
					wantEvents: []qwenEvent{},
				},
				{
					input: "b",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "\nb"},
					},
				},
			},
		},
		{
			desc: "unicode content",
			steps: []step{
				{
					input: "你好 🌍<tool_call>test</tool_call>مرحبا",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "你好 🌍"},
						qwenEventRawToolCall{raw: "test"},
						qwenEventContent{content: "مرحبا"},
					},
				},
			},
		},
		{
			desc: "arabic text handling",
			steps: []step{
				{
					input:      "مرحبا بالعالم",
					wantEvents: []qwenEvent{qwenEventContent{content: "مرحبا بالعالم"}},
				},
			},
		},
		{
			desc: "emoji passthrough",
			steps: []step{
				{
					input:      "✅",
					wantEvents: []qwenEvent{qwenEventContent{content: "✅"}},
				},
			},
		},
		{
			desc: "emoji after tool call",
			steps: []step{
				{
					input: "<tool_call>test</tool_call>完成 ✅",
					wantEvents: []qwenEvent{
						qwenEventRawToolCall{raw: "test"},
						qwenEventContent{content: "完成 ✅"},
					},
				},
			},
		},
		{
			desc: "unicode streaming with whitespace handling",
			steps: []step{
				{
					input: "مرحبا",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "مرحبا"},
					},
				},
				{
					input:      " \n",
					wantEvents: []qwenEvent{},
				},
				{
					input: "世界",
					wantEvents: []qwenEvent{
						qwenEventContent{content: " \n世界"},
					},
				},
			},
		},
		{
			desc: "non-breaking space withheld across chunks",
			steps: []step{
				{
					input: "Hello\u00a0",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "Hello"},
					},
				},
				{
					input: "world",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "\u00a0world"},
					},
				},
			},
		},
		{
			desc: "ideographic space before partial tool",
			steps: []step{
				{
					input: "Hello\u3000<tool",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "Hello"},
					},
				},
				{
					input:      "_call>abc",
					wantEvents: []qwenEvent{},
				},
				{
					input: "</tool_call>def",
					wantEvents: []qwenEvent{
						qwenEventRawToolCall{raw: "abc", spaceBefore: "\u3000"},
						qwenEventContent{content: "def"},
					},
				},
			},
		},
		{
			desc: "ideographic space before partial tool fakeout",
			steps: []step{
				{
					input: "Hello\u3000<tool",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "Hello"},
					},
				},
				{
					input: "fakeout>abc",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "\u3000<toolfakeout>abc"},
					},
				},
			},
		},
		{
			desc: "unicode with partial tool tag",
			steps: []step{
				{
					input: "测试🎯 <to",
					wantEvents: []qwenEvent{
						qwenEventContent{content: "测试🎯"},
					},
				},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.desc, func(t *testing.T) {
			parser := Qwen3CoderParser{}

			for i, step := range tc.steps {
				parser.acc.WriteString(step.input)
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

func TestQwenToolParser(t *testing.T) {
	type step struct {
		name         string
		rawToolCall  string
		tools        []api.Tool
		wantToolCall api.ToolCall
	}

	steps := []step{
		{
			name: "literal function close in string parameter",
			tools: []api.Tool{tool("write", map[string]api.ToolProperty{
				"content": {Type: api.PropertyType{"string"}},
			})},
			rawToolCall: `<function=write><parameter=content>text = "</function>"</parameter></function>`,
			wantToolCall: api.ToolCall{Function: api.ToolCallFunction{
				Name:      "write",
				Arguments: testArgs(map[string]any{"content": `text = "</function>"`}),
			}},
		},
		{
			name:  "simple tool call",
			tools: []api.Tool{},
			rawToolCall: `<function=get_current_temperature>
<parameter=location>
San Francisco
</parameter>
<parameter=unit>
celsius
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "get_current_temperature",
					Arguments: testArgs(map[string]any{
						"location": "San Francisco",
						"unit":     "celsius",
					}),
				},
			},
		},
		{
			name:  "names with spaces",
			tools: []api.Tool{},
			rawToolCall: `<function=get current temperature>
<parameter=location with spaces>
San Francisco
</parameter>
<parameter=unit with spaces>
celsius
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "get current temperature",
					Arguments: testArgs(map[string]any{
						"location with spaces": "San Francisco",
						"unit with spaces":     "celsius",
					}),
				},
			},
		},
		// this mirrors the reference implementation's behavior, but unclear if it
		// ever happens. If so, then we should probably remove them instead, this
		// test is to just document the current behavior and test that we don't get
		// xml errors
		{
			name:  "names with quotes",
			tools: []api.Tool{},
			rawToolCall: `<function="get current temperature">
<parameter="location with spaces">
San Francisco
</parameter>
<parameter="unit with spaces">
"celsius"
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "\"get current temperature\"",
					Arguments: testArgs(map[string]any{
						"\"location with spaces\"": "San Francisco",
						"\"unit with spaces\"":     "\"celsius\"",
					}),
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
			rawToolCall: `<function=calculate>
<parameter=x>
3.14
</parameter>
<parameter=y>
42
</parameter>
<parameter=enabled>
true
</parameter>
<parameter=items>
["a", "b", "c"]
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "calculate",
					Arguments: testArgs(map[string]any{
						"x":       3.14,
						"y":       42,
						"enabled": true,
						"items":   []any{"a", "b", "c"},
					}),
				},
			},
		},
		// regression test for <https://github.com/ollama/ollama/issues/12357>
		{
			name:  "ampersands in parameter values",
			tools: []api.Tool{},
			rawToolCall: `<function=exec>
<parameter=command>
ls && echo "done"
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "exec",
					Arguments: testArgs(map[string]any{
						"command": "ls && echo \"done\"",
					}),
				},
			},
		},
		{
			name:  "angle brackets in parameter values",
			tools: []api.Tool{},
			rawToolCall: `<function=exec>
<parameter=command>
ls && echo "a > b and a < b"
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "exec",
					Arguments: testArgs(map[string]any{
						"command": "ls && echo \"a > b and a < b\"",
					}),
				},
			},
		},
		{
			name:  "unicode in function names and parameters",
			tools: []api.Tool{},
			rawToolCall: `<function=获取天气>
<parameter=城市>
北京
</parameter>
<parameter=message>
Hello! 你好! 🌟 مرحبا
</parameter>
</function>`,
			wantToolCall: api.ToolCall{
				Function: api.ToolCallFunction{
					Name: "获取天气",
					Arguments: testArgs(map[string]any{
						"城市":      "北京",
						"message": "Hello! 你好! 🌟 مرحبا",
					}),
				},
			},
		},
	}

	for i, step := range steps {
		gotToolCall, err := parseToolCall(qwenEventRawToolCall{raw: step.rawToolCall}, step.tools)
		if err != nil {
			t.Errorf("step %d (%s): %v", i, step.name, err)
		}
		if !toolCallEqual(gotToolCall, step.wantToolCall) {
			t.Errorf("step %d (%s): got tool call %#v, want %#v", i, step.name, gotToolCall, step.wantToolCall)
		}
	}
}

func TestTrailingWhitespaceLenUnicode(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  int
	}{
		{
			name:  "ascii space",
			input: "Hello ",
			want:  1,
		},
		{
			name:  "non-breaking space",
			input: "Hello\u00a0",
			want:  2,
		},
		{
			name:  "ideographic space",
			input: "Hello\u3000",
			want:  3,
		},
		{
			name:  "multiple runes of whitespace",
			input: "Hi\u00a0\u3000",
			want:  5,
		},
	}

	for _, tc := range cases {
		got := trailingWhitespaceLen(tc.input)
		if got != tc.want {
			t.Errorf("%s: trailingWhitespaceLen(%q) = %d, want %d", tc.name, tc.input, got, tc.want)
		}
	}
}

func TestQwenToolCallValueParsing(t *testing.T) {
	cases := []struct {
		desc      string
		raw       string
		paramType api.PropertyType
		want      any
	}{
		{
			desc:      "default string value (no type specified)",
			paramType: api.PropertyType{},
			raw:       "some-string",
			want:      "some-string",
		},
		{
			desc:      "trim a single leading and trailing newline",
			paramType: api.PropertyType{},
			raw:       "\nsome-string\n",
			want:      "some-string",
		},
		{
			desc:      "trim at most one leading and trailing newline",
			paramType: api.PropertyType{},
			raw:       "\n\nsome-string\n\n",
			want:      "\nsome-string\n",
		},
		{
			desc:      "newline really has to be the first character to be trimmed",
			paramType: api.PropertyType{},
			raw:       " \nsome-string\n ",
			want:      " \nsome-string\n ",
		},
		{
			desc:      "numeric type",
			paramType: api.PropertyType{"number"},
			raw:       "123",
			want:      123,
		},
		// Integer parsing tests
		{
			desc:      "integer type",
			paramType: api.PropertyType{"integer"},
			raw:       "42",
			want:      42,
		},
		{
			desc:      "negative integer",
			paramType: api.PropertyType{"integer"},
			raw:       "-100",
			want:      -100,
		},
		{
			desc:      "zero integer",
			paramType: api.PropertyType{"integer"},
			raw:       "0",
			want:      0,
		},
		{
			desc:      "integer with leading zeros",
			paramType: api.PropertyType{"integer"},
			raw:       "007",
			want:      7,
		},
		{
			desc:      "large integer",
			paramType: api.PropertyType{"integer"},
			raw:       "2147483648", // Just beyond int32 max
			want:      int64(2147483648),
		},
		// Float/number parsing tests
		{
			desc:      "float type",
			paramType: api.PropertyType{"number"},
			raw:       "3.14",
			want:      3.14,
		},
		{
			desc:      "negative float",
			paramType: api.PropertyType{"number"},
			raw:       "-273.15",
			want:      -273.15,
		},
		{
			desc:      "float without decimal part",
			paramType: api.PropertyType{"number"},
			raw:       "100.0",
			want:      100,
		},
		{
			desc:      "scientific notation positive",
			paramType: api.PropertyType{"number"},
			raw:       "1.23e5",
			want:      123000, // Will be int since it has no decimal part
		},
		{
			desc:      "large whole number stays exact",
			paramType: api.PropertyType{"number"},
			raw:       "9007199254740993",
			want:      int64(9007199254740993),
		},
		{
			desc:      "whole number beyond int64",
			paramType: api.PropertyType{"number"},
			raw:       "1e20",
			want:      1e20,
		},
		{
			desc:      "negative whole number beyond int64",
			paramType: api.PropertyType{"string", "number"},
			raw:       "-18446744073709551616",
			want:      -18446744073709551616.0,
		},
		{
			desc:      "smallest int64 with a decimal point",
			paramType: api.PropertyType{"number"},
			raw:       "-9223372036854775808.0",
			want:      int64(-1 << 63),
		},
		{
			desc:      "scientific notation negative",
			paramType: api.PropertyType{"number"},
			raw:       "1.5e-3",
			want:      0.0015,
		},
		{
			desc:      "very small float",
			paramType: api.PropertyType{"number"},
			raw:       "0.00000001",
			want:      0.00000001,
		},
		// String parsing tests
		{
			desc:      "explicit string type",
			paramType: api.PropertyType{"string"},
			raw:       "hello world",
			want:      "hello world",
		},
		{
			desc:      "string with special characters",
			paramType: api.PropertyType{"string"},
			raw:       "/usr/local/bin/test-file_v2.0.sh",
			want:      "/usr/local/bin/test-file_v2.0.sh",
		},
		{
			desc:      "string with quotes",
			paramType: api.PropertyType{"string"},
			raw:       `He said "hello" to me`,
			want:      `He said "hello" to me`,
		},
		{
			desc:      "multiline string",
			paramType: api.PropertyType{"string"},
			raw:       "line one\nline two\nline three",
			want:      "line one\nline two\nline three",
		},
		{
			desc:      "empty string",
			paramType: api.PropertyType{"string"},
			raw:       "",
			want:      "",
		},
		{
			desc:      "string that looks like a number",
			paramType: api.PropertyType{"string"},
			raw:       "12345",
			want:      "12345",
		},
		// Boolean parsing tests
		{
			desc:      "boolean true",
			paramType: api.PropertyType{"boolean"},
			raw:       "true",
			want:      true,
		},
		{
			desc:      "boolean false",
			paramType: api.PropertyType{"boolean"},
			raw:       "false",
			want:      false,
		},
		{
			desc:      "boolean case insensitive true",
			paramType: api.PropertyType{"boolean"},
			raw:       "True",
			want:      true,
		},
		{
			desc:      "boolean case insensitive false",
			paramType: api.PropertyType{"boolean"},
			raw:       "FALSE",
			want:      false,
		},
		// Null parsing tests
		{
			desc:      "null value lowercase",
			paramType: api.PropertyType{"string"},
			raw:       "null",
			want:      nil,
		},
		{
			desc:      "null value case insensitive",
			paramType: api.PropertyType{"integer"},
			raw:       "NULL",
			want:      nil,
		},
		// Array parsing tests
		{
			desc:      "array of strings",
			paramType: api.PropertyType{"array"},
			raw:       `["foo", "bar", "baz"]`,
			want:      []any{"foo", "bar", "baz"},
		},
		{
			desc:      "array of numbers",
			paramType: api.PropertyType{"array"},
			raw:       `[1, 2.5, 9007199254740993]`,
			want:      []any{json.Number("1"), json.Number("2.5"), json.Number("9007199254740993")},
		},
		{
			desc:      "array of mixed types",
			paramType: api.PropertyType{"array"},
			raw:       `["string", 123, true, null]`,
			want:      []any{"string", json.Number("123"), true, nil},
		},
		{
			desc:      "empty array",
			paramType: api.PropertyType{"array"},
			raw:       `[]`,
			want:      []any{},
		},
		// Object parsing tests
		{
			desc:      "simple object",
			paramType: api.PropertyType{"object"},
			raw:       `{"key": "value", "number": 42}`,
			want:      map[string]any{"key": "value", "number": json.Number("42")},
		},
		{
			desc:      "nested object",
			paramType: api.PropertyType{"object"},
			raw:       `{"outer": {"inner": "value"}}`,
			want:      map[string]any{"outer": map[string]any{"inner": "value"}},
		},
		{
			desc:      "empty object",
			paramType: api.PropertyType{"object"},
			raw:       `{}`,
			want:      map[string]any{},
		},
		// Error cases and fallback behavior
		{
			desc:      "invalid integer falls back to string",
			paramType: api.PropertyType{"integer"},
			raw:       "not-a-number",
			want:      "not-a-number",
		},
		{
			desc:      "invalid float falls back to string",
			paramType: api.PropertyType{"number"},
			raw:       "3.14.159",
			want:      "3.14.159",
		},
		{
			desc:      "invalid boolean falls back to false",
			paramType: api.PropertyType{"boolean"},
			raw:       "yes",
			want:      false,
		},
		{
			desc:      "invalid JSON array falls back to string",
			paramType: api.PropertyType{"array"},
			raw:       "[1, 2, unclosed",
			want:      "[1, 2, unclosed",
		},
		{
			desc:      "trailing data after a JSON value",
			paramType: api.PropertyType{"object"},
			raw:       `{"id":9007199254740993} true`,
			want:      `{"id":9007199254740993} true`,
		},
		{
			desc:      "invalid JSON object falls back to string",
			paramType: api.PropertyType{"object"},
			raw:       `{"key": unclosed`,
			want:      `{"key": unclosed`,
		},
		// Edge cases
		{
			desc:      "integer overflow should use int64",
			paramType: api.PropertyType{"integer"},
			raw:       "2147483648", // Beyond int32 max
			want:      int64(2147483648),
		},
		{
			desc:      "float with many decimal places",
			paramType: api.PropertyType{"number"},
			raw:       "3.141592653589793",
			want:      3.141592653589793,
		},
		{
			desc:      "string with JSON-like content",
			paramType: api.PropertyType{"string"},
			raw:       `{"this": "is", "just": "a string"}`,
			want:      `{"this": "is", "just": "a string"}`,
		},
		{
			desc:      "whitespace-only string",
			paramType: api.PropertyType{"string"},
			raw:       "   ",
			want:      "   ",
		},
		// Unknown parameter (no type specified in tools)
		{
			desc:      "parameter not in tool definition defaults to string",
			paramType: api.PropertyType{},
			raw:       "some value",
			want:      "some value",
		},
		// Union type tests
		{
			desc:      "string or number union - valid number",
			paramType: api.PropertyType{"string", "number"},
			raw:       "42.5",
			want:      42.5,
		},
		{
			desc:      "string or number union - non-numeric string",
			paramType: api.PropertyType{"string", "number"},
			raw:       "hello",
			want:      "hello",
		},
		{
			desc:      "number or string union - valid number (order shouldn't matter)",
			paramType: api.PropertyType{"number", "string"},
			raw:       "42.5",
			want:      42.5,
		},
		{
			desc:      "integer or null union - valid integer",
			paramType: api.PropertyType{"integer", "null"},
			raw:       "123",
			want:      123,
		},
		{
			desc:      "integer or null union - null value",
			paramType: api.PropertyType{"integer", "null"},
			raw:       "null",
			want:      nil,
		},
		{
			desc:      "null or integer union - null value (order shouldn't matter)",
			paramType: api.PropertyType{"null", "integer"},
			raw:       "null",
			want:      nil,
		},
		{
			desc:      "boolean or string union - valid boolean",
			paramType: api.PropertyType{"boolean", "string"},
			raw:       "true",
			want:      true,
		},
		{
			desc:      "boolean or string union - non-boolean becomes string",
			paramType: api.PropertyType{"boolean", "string"},
			raw:       "yes",
			want:      "yes",
		},
		{
			desc:      "string or boolean union - valid boolean (precedence test)",
			paramType: api.PropertyType{"string", "boolean"},
			raw:       "false",
			want:      false, // Should be boolean, not string "false"
		},
		{
			desc:      "integer or number union - integer value",
			paramType: api.PropertyType{"integer", "number"},
			raw:       "42",
			want:      42,
		},
		{
			desc:      "integer or number union - float value",
			paramType: api.PropertyType{"integer", "number"},
			raw:       "42.5",
			want:      42.5,
		},
		{
			desc:      "number or integer union - integer value (precedence test)",
			paramType: api.PropertyType{"number", "integer"},
			raw:       "42",
			want:      42, // Should try integer first due to precedence
		},
		{
			desc:      "array or object union - valid array",
			paramType: api.PropertyType{"array", "object"},
			raw:       `[1, 2, 3]`,
			want:      []any{json.Number("1"), json.Number("2"), json.Number("3")},
		},
		{
			desc:      "array or object union - valid object",
			paramType: api.PropertyType{"array", "object"},
			raw:       `{"key": "value"}`,
			want:      map[string]any{"key": "value"},
		},
		{
			desc:      "object or array union - valid array (precedence test)",
			paramType: api.PropertyType{"object", "array"},
			raw:       `[1, 2, 3]`,
			want:      []any{json.Number("1"), json.Number("2"), json.Number("3")},
		},
		{
			desc:      "complex multi-type union - null",
			paramType: api.PropertyType{"string", "number", "boolean", "null"},
			raw:       "null",
			want:      nil,
		},
		{
			desc:      "complex multi-type union - boolean",
			paramType: api.PropertyType{"string", "number", "boolean", "null"},
			raw:       "true",
			want:      true,
		},
		{
			desc:      "complex multi-type union - number",
			paramType: api.PropertyType{"string", "number", "boolean", "null"},
			raw:       "3.14",
			want:      3.14,
		},
		{
			desc:      "complex multi-type union - string",
			paramType: api.PropertyType{"string", "number", "boolean", "null"},
			raw:       "hello",
			want:      "hello",
		},
		{
			desc:      "integer string union - integer string becomes integer",
			paramType: api.PropertyType{"integer", "string"},
			raw:       "123",
			want:      123,
		},
		{
			desc:      "string integer union - integer string becomes integer (precedence)",
			paramType: api.PropertyType{"string", "integer"},
			raw:       "123",
			want:      123, // Integer has higher precedence than string
		},
		{
			desc:      "anyOf array or string - with array of objects",
			paramType: api.PropertyType{"array", "string"},
			raw:       `[{"content": "task 1", "status": "pending", "priority": "high", "id": "1"}, {"content": "task 2", "status": "completed", "priority": "low", "id": "2"}]`,
			want: []any{
				map[string]any{"content": "task 1", "status": "pending", "priority": "high", "id": "1"},
				map[string]any{"content": "task 2", "status": "completed", "priority": "low", "id": "2"},
			},
		},
		{
			desc:      "anyOf array or string - with plain string",
			paramType: api.PropertyType{"array", "string"},
			raw:       "Error: could not load data",
			want:      "Error: could not load data",
		},
	}

	for _, tc := range cases {
		t.Run(tc.desc, func(t *testing.T) {
			got := parseValue(tc.raw, tc.paramType)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("got %v (type %T), want %v (type %T)", got, got, tc.want, tc.want)
			}
		})
	}
}

func TestQwen3CoderParserToolCallIndexing(t *testing.T) {
	parser := Qwen3CoderParser{}
	parser.Init(nil, nil, nil)

	input := `<tool_call><function=first><parameter=a>1</parameter></function></tool_call>
<tool_call><function=second><parameter=b>2</parameter></function></tool_call>
<tool_call><function=third><parameter=c>3</parameter></function></tool_call>`
	_, _, calls, err := parser.Add(input, true)
	if err != nil {
		t.Fatalf("parse failed: %v", err)
	}

	want := []api.ToolCall{
		{Function: api.ToolCallFunction{Name: "first", Arguments: testArgs(map[string]any{"a": "1"}), Index: 0}},
		{Function: api.ToolCallFunction{Name: "second", Arguments: testArgs(map[string]any{"b": "2"}), Index: 1}},
		{Function: api.ToolCallFunction{Name: "third", Arguments: testArgs(map[string]any{"c": "3"}), Index: 2}},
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

func TestQwen3CoderParserDoneFlushesBufferedContent(t *testing.T) {
	for _, tt := range []struct {
		name   string
		chunks []string
		want   string
	}{
		{name: "trailing whitespace", chunks: []string{"answer", " \n"}, want: "answer \n"},
		{name: "partial opener", chunks: []string{"answer ", "<tool_"}, want: "answer <tool_"},
		{name: "empty open tool call", chunks: []string{"<tool_call>"}, want: "<tool_call>"},
		{name: "truncated tool call", chunks: []string{"<tool_call>", "<function=test>"}, want: "<tool_call><function=test>"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			parser := Qwen3CoderParser{}
			parser.Init(nil, nil, nil)

			var got string
			for _, chunk := range tt.chunks {
				content, _, calls, err := parser.Add(chunk, false)
				if err != nil {
					t.Fatal(err)
				}
				if len(calls) != 0 {
					t.Fatalf("calls = %v, want none", calls)
				}
				got += content
			}
			content, _, calls, err := parser.Add("", true)
			if err != nil {
				t.Fatal(err)
			}
			got += content
			if len(calls) != 0 {
				t.Fatalf("calls = %v, want none", calls)
			}
			if got != tt.want {
				t.Fatalf("content = %q, want %q", got, tt.want)
			}

			content, _, calls, err = parser.Add("next", true)
			if err != nil {
				t.Fatal(err)
			}
			if content != "next" || len(calls) != 0 {
				t.Fatalf("parser was not reset after done: content = %q, calls = %v", content, calls)
			}
		})
	}
}

func TestQwen3CoderParserToolCallIndexingStreaming(t *testing.T) {
	parser := Qwen3CoderParser{}
	parser.Init([]api.Tool{tool("write", map[string]api.ToolProperty{
		"content": {Type: api.PropertyType{"string"}},
	})}, nil, nil)

	var all []api.ToolCall

	content, _, calls, err := parser.Add(`Before<tool_call><function=first><parameter=a>1</parameter></function></tool_call>Between<tool_call><function=write><parameter=content>text = "</fun`, false)
	if err != nil {
		t.Fatalf("step 1 parse failed: %v", err)
	}
	all = append(all, calls...)

	c, _, calls, err := parser.Add(`ction>"</parameter></function></tool_call>After<tool_call><function=third><parameter=c>3</parameter></function></tool_call>`, true)
	if err != nil {
		t.Fatalf("step 2 parse failed: %v", err)
	}
	all = append(all, calls...)
	if content+c != "BeforeBetweenAfter" {
		t.Fatalf("unexpected content: %q", content+c)
	}

	want := []api.ToolCall{
		{Function: api.ToolCallFunction{Name: "first", Arguments: testArgs(map[string]any{"a": "1"}), Index: 0}},
		{Function: api.ToolCallFunction{Name: "write", Arguments: testArgs(map[string]any{"content": `text = "</function>"`}), Index: 1}},
		{Function: api.ToolCallFunction{Name: "third", Arguments: testArgs(map[string]any{"c": "3"}), Index: 2}},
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

func TestQwen3CoderParserToolCallIndexResetOnInit(t *testing.T) {
	parser := Qwen3CoderParser{}
	parser.Init(nil, nil, nil)

	_, _, _, err := parser.Add("<tool_call><function=first><parameter=a>1</parameter></function></tool_call>", true)
	if err != nil {
		t.Fatalf("first parse failed: %v", err)
	}

	parser.Init(nil, nil, nil)
	_, _, calls, err := parser.Add("<tool_call><function=second><parameter=b>2</parameter></function></tool_call>", true)
	if err != nil {
		t.Fatalf("second parse failed: %v", err)
	}

	want := api.ToolCall{
		Function: api.ToolCallFunction{Name: "second", Arguments: testArgs(map[string]any{"b": "2"}), Index: 0},
	}
	if len(calls) != 1 {
		t.Fatalf("expected 1 call, got %d", len(calls))
	}
	if !toolCallEqual(calls[0], want) {
		t.Fatalf("got %#v, want %#v", calls[0], want)
	}
}

func TestQwen3CoderParserRejectsMalformedParameters(t *testing.T) {
	for _, raw := range []string{
		`<function=write><parameter=content>print('ok')</function>`,
		`<function=write><parameter=content>print('ok')</parameter=content></function>`,
		`<function=write><parameter=content>text = "</function>"</parameter>`,
		// Reduced shape from #18563's follow-up: the outer edits parameter is unclosed.
		`<function=edit>
<parameter=path>src/orders.py</parameter>
<parameter=edits>
<parameter=oldText>before</parameter>
<parameter=newText>after</parameter>
</function>`,
	} {
		input := toolOpenTag + raw + toolCloseTag
		parser := Qwen3CoderParser{}
		parser.Init([]api.Tool{tool("write", nil), tool("edit", nil)}, nil, nil)
		_, _, calls, err := parser.Add(input, true)
		if err == nil || len(calls) != 0 {
			t.Errorf("raw=%q: expected rejection without tool calls, got calls=%#v, err=%v", raw, calls, err)
		}

		// Without tools, the text goes back as content.
		parser = Qwen3CoderParser{}
		parser.Init(nil, nil, nil)
		content, _, calls, err := parser.Add(input, true)
		if err != nil || len(calls) != 0 || content != input {
			t.Errorf("raw=%q without tools: content=%q calls=%#v err=%v", raw, content, calls, err)
		}
	}
}

func TestQwenXMLTransform(t *testing.T) {
	cases := []struct {
		desc string
		raw  string
		want string
	}{
		{
			desc: "simple example",
			raw: `<function=get_current_temperature>
<parameter=location>
San Francisco
</parameter>
<parameter=unit>
celsius
</parameter>
</function>`,
			want: `<function name="get_current_temperature">
<parameter name="location">
San Francisco
</parameter>
<parameter name="unit">
celsius
</parameter>
</function>`,
		},
		// even though quotes aren't expected in these tags, we have these tests to
		// make sure they're escaped so they don't blow up the xml parser in case
		// they happen
		{
			desc: "names with quotes",
			raw: `<function="get current temperature">
<parameter="location with spaces">
San Francisco
</parameter>
<parameter="unit with spaces">
celsius
</parameter>
</function>`,
			want: `<function name="&#34;get current temperature&#34;">
<parameter name="&#34;location with spaces&#34;">
San Francisco
</parameter>
<parameter name="&#34;unit with spaces&#34;">
celsius
</parameter>
</function>`,
		},
		{
			desc: "ampersands in parameter values",
			raw: `<function=get_current_temperature>
		<parameter=location>
		San Francisco & San Jose
		</parameter>
		</function>`,
			want: `<function name="get_current_temperature">
		<parameter name="location">
		San Francisco &amp; San Jose
		</parameter>
		</function>`,
		},
	}

	for _, tc := range cases {
		got := transformToXML(tc.raw)
		if got != tc.want {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}

func TestTrailingWhitespaceLen(t *testing.T) {
	cases := []struct {
		desc string
		s    string
		want int
	}{
		{desc: "no whitespace", s: "abc", want: 0},
		{desc: "trailing whitespace", s: "abc ", want: 1},
		{desc: "trailing whitespace with newlines", s: "abc \n", want: 2},
		{desc: "only whitespace", s: " \n  ", want: 4},
		{desc: "leading whitespace doesn't count", s: " \n abc", want: 0},
		{desc: "unicode with trailing space", s: "测试🎯 ", want: 1},
		{desc: "unicode with trailing tab and newline", s: "مرحبا\t\n", want: 2},
	}

	for _, tc := range cases {
		got := trailingWhitespaceLen(tc.s)
		if got != tc.want {
			t.Errorf("got %d, want %d", got, tc.want)
		}
	}
}

func TestOverlapFunction(t *testing.T) {
	cases := []struct {
		desc  string
		s     string
		delim string
		want  int
	}{
		{desc: "no overlap", s: "hello", delim: "<tool", want: 0},
		{desc: "full overlap", s: "hello<tool", delim: "<tool>", want: 5},
		{desc: "partial overlap", s: "hello<to", delim: "<tool>", want: 3},
		{desc: "unicode with partial overlap", s: "测试🎯<to", delim: "<tool>", want: 3},
		{desc: "unicode string with no overlap", s: "مرحبا", delim: "<tool>", want: 0},
		{desc: "unicode at boundary", s: "世界<", delim: "<tool>", want: 1},
		{desc: "unicode delimiter single rune", s: "hello🔧", delim: "🔧工具", want: len("🔧")},
		{desc: "unicode delimiter multiple runes", s: "hello🔧工", delim: "🔧工具", want: len("🔧工")},
	}

	for _, tc := range cases {
		t.Run(tc.desc, func(t *testing.T) {
			got := overlap(tc.s, tc.delim)
			if got != tc.want {
				t.Errorf("overlap(%q, %q) = %d, want %d", tc.s, tc.delim, got, tc.want)
			}
		})
	}
}

// JSON has no NaN or infinity, so returning one empties the whole response.
func TestNonFiniteArgumentsStayText(t *testing.T) {
	for name, parse := range map[string]func(string) any{
		"typed":         func(s string) any { return parseTypedToolValue(s, api.PropertyType{"number"}) },
		"functiongemma": func(s string) any { return (&FunctionGemmaParser{}).parseValue(s) },
		"lfm2": func(s string) any {
			v, _ := parsePythonLiteral(s)
			return v
		},
		"olmo3": func(s string) any {
			v, _ := parseOlmo3Value(s)
			return v
		},
	} {
		for _, value := range []string{"NaN", "nan", "Infinity", "-inf", "1e400"} {
			if got := parse(value); got != value {
				t.Errorf("%s: %s became %v (%T)", name, value, got, got)
			}
		}
	}
}

// qwen3-coder sometimes leaves out the <tool_call> opener, typically after a
// sentence of reasoning (#18530, #17353). With tools available, a bare
// <function= block is parsed as a tool call.
func TestQwen3CoderParserImplicitToolCallOpener(t *testing.T) {
	tools := []api.Tool{tool("read_file", map[string]api.ToolProperty{"path": {Type: api.PropertyType{"string"}}})}
	wantCall := func(path string) api.ToolCall {
		return api.ToolCall{Function: api.ToolCallFunction{Name: "read_file", Arguments: args(`{"path": "` + path + `"}`)}}
	}

	for _, tt := range []struct {
		name      string
		tools     []api.Tool
		chunks    []string
		wantText  string
		wantCalls []api.ToolCall
	}{
		{
			name:  "preamble, missing opener, closer present (observed output)",
			tools: tools,
			chunks: []string{
				"I'll start by looking at the file.\n\n<function=read_file>\n<parameter=path>\napp/inc/pris.php\n</parameter>\n</function>\n</tool_call>",
			},
			wantText:  "I'll start by looking at the file.",
			wantCalls: []api.ToolCall{wantCall("app/inc/pris.php")},
		},
		{
			name:  "opener split across chunks is not leaked as content",
			tools: tools,
			chunks: []string{
				"Läser filen.\n\n<func",
				"tion=read_file>\n<parameter=path>\na.php\n</parameter>\n</func",
				"tion>\n</tool_call>",
			},
			wantText:  "Läser filen.",
			wantCalls: []api.ToolCall{wantCall("a.php")},
		},
		{
			name:      "both opener and closer missing",
			tools:     tools,
			chunks:    []string{"Checking.\n<function=read_file>\n<parameter=path>\nb.php\n</parameter>\n</function>"},
			wantText:  "Checking.",
			wantCalls: []api.ToolCall{wantCall("b.php")},
		},
		{
			name:      "explicit opener still works",
			tools:     tools,
			chunks:    []string{"Checking.\n<tool_call>\n<function=read_file>\n<parameter=path>\nc.php\n</parameter>\n</function>\n</tool_call>"},
			wantText:  "Checking.",
			wantCalls: []api.ToolCall{wantCall("c.php")},
		},
		{
			name:     "without tools a bare <function= stays content",
			tools:    nil,
			chunks:   []string{"<function=read_file>\n<parameter=path>\na.php\n</parameter>\n</function>\n</tool_call>"},
			wantText: "<function=read_file>\n<parameter=path>\na.php\n</parameter>\n</function>\n</tool_call>",
		},
		{
			name:     "prose mentioning <function= is returned unchanged",
			tools:    tools,
			chunks:   []string{"Use the ", "<function=name> syntax to call it."},
			wantText: "Use the <function=name> syntax to call it.",
		},
		{
			name:     "implicit call that does not parse is returned as content, not an error",
			tools:    tools,
			chunks:   []string{"Writing. <function=write><parameter=content>print('ok')</function></tool_call>"},
			wantText: "Writing. <function=write><parameter=content>print('ok')</function></tool_call>",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			parser := Qwen3CoderParser{}
			parser.Init(tt.tools, nil, nil)

			var text string
			var calls []api.ToolCall
			for i, chunk := range tt.chunks {
				content, _, c, err := parser.Add(chunk, i == len(tt.chunks)-1)
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				text += content
				calls = append(calls, c...)
			}
			if text != tt.wantText {
				t.Errorf("content = %q, want %q", text, tt.wantText)
			}
			if len(calls) != len(tt.wantCalls) {
				t.Fatalf("got %d tool calls, want %d: %#v", len(calls), len(tt.wantCalls), calls)
			}
			for i := range calls {
				calls[i].Function.Index = 0
				if !toolCallEqual(calls[i], tt.wantCalls[i]) {
					t.Errorf("call %d = %#v, want %#v", i, calls[i], tt.wantCalls[i])
				}
			}
		})
	}
}

// A bare <function= only becomes a tool call when the name is one of the
// declared tools; anything else is ordinary text and is returned unchanged.
func TestQwen3CoderParserImplicitOpenerRequiresDeclaredTool(t *testing.T) {
	tools := []api.Tool{tool("read_file", map[string]api.ToolProperty{"path": {Type: api.PropertyType{"string"}}})}
	readFile := func(path string) api.ToolCall {
		return api.ToolCall{Function: api.ToolCallFunction{Name: "read_file", Arguments: args(`{"path": "` + path + `"}`)}}
	}

	for _, tt := range []struct {
		name      string
		chunks    []string
		wantText  string
		wantCalls []api.ToolCall
	}{
		{
			name:     "well-formed block for an undeclared function stays content",
			chunks:   []string{"For example:\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>"},
			wantText: "For example:\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>",
		},
		{
			name:     "undeclared function without any closer stays content",
			chunks:   []string{"For example:\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>"},
			wantText: "For example:\n<function=delete_all>\n<parameter=path>\n/\n</parameter>\n</function>",
		},
		{
			name:      "an example with another name before a real call",
			chunks:    []string{"Tools are called like <function=example> in the docs.\n\n<function=read_file>\n<parameter=path>\nd.php\n</parameter>\n</function>\n</tool_call>"},
			wantText:  "Tools are called like <function=example> in the docs.",
			wantCalls: []api.ToolCall{readFile("d.php")},
		},
		{
			name:      "declared name split across chunks",
			chunks:    []string{"Reading.\n<function=read_", "file>\n<parameter=path>\ne.php\n</parameter>\n</function>\n</tool_call>"},
			wantText:  "Reading.",
			wantCalls: []api.ToolCall{readFile("e.php")},
		},
		{
			name:      "name split right after the opener",
			chunks:    []string{"Reading.\n<function=", "read_file>\n<parameter=path>\nf.php\n</parameter>\n</function>\n</tool_call>"},
			wantText:  "Reading.",
			wantCalls: []api.ToolCall{readFile("f.php")},
		},
		{
			name:     "an unfinished opener at end of stream is returned as content",
			chunks:   []string{"Reading.\n<function=read_fi"},
			wantText: "Reading.\n<function=read_fi",
		},
		{
			name:     "<function= followed by a line break is not a tag",
			chunks:   []string{"The tag is <function=\nwhich takes a name."},
			wantText: "The tag is <function=\nwhich takes a name.",
		},
		{
			name:      "explicit <tool_call> is unaffected by the name check",
			chunks:    []string{"<tool_call>\n<function=read_file>\n<parameter=path>\ng.php\n</parameter>\n</function>\n</tool_call>"},
			wantCalls: []api.ToolCall{readFile("g.php")},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			parser := Qwen3CoderParser{}
			parser.Init(tools, nil, nil)

			var text string
			var calls []api.ToolCall
			for i, chunk := range tt.chunks {
				content, _, c, err := parser.Add(chunk, i == len(tt.chunks)-1)
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				text += content
				calls = append(calls, c...)
			}
			if text != tt.wantText {
				t.Errorf("content = %q, want %q", text, tt.wantText)
			}
			if len(calls) != len(tt.wantCalls) {
				t.Fatalf("got %d tool calls, want %d: %#v", len(calls), len(tt.wantCalls), calls)
			}
			for i := range calls {
				calls[i].Function.Index = 0
				if !toolCallEqual(calls[i], tt.wantCalls[i]) {
					t.Errorf("call %d = %#v, want %#v", i, calls[i], tt.wantCalls[i])
				}
			}
		})
	}
}

// Text after an undeclared <function=name> is streamed as it arrives instead of
// being held back until the end of the response.
func TestQwen3CoderParserUndeclaredImplicitOpenerIsStreamed(t *testing.T) {
	parser := Qwen3CoderParser{}
	parser.Init([]api.Tool{tool("read_file", nil)}, nil, nil)

	content, _, calls, err := parser.Add("Call it as <function=other> and then ", false)
	if err != nil || len(calls) != 0 {
		t.Fatalf("err = %v, calls = %v", err, calls)
	}
	if content != "Call it as <function=other> and then" {
		t.Errorf("first chunk content = %q, want the text up to the trailing space", content)
	}
}
