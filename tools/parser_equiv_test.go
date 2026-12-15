package tools

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

func equivTools(t testing.TB, names ...string) []api.Tool {
	t.Helper()
	var out []api.Tool
	for _, n := range names {
		var tool api.Tool
		js := fmt.Sprintf(`{"type":"function","function":{"name":%q,"description":"d","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}`, n)
		if err := json.Unmarshal([]byte(js), &tool); err != nil {
			t.Fatal(err)
		}
		out = append(out, tool)
	}
	return out
}

// parserOutcome is everything observable from feeding a stream to a Parser.
type parserOutcome struct {
	Calls     []string // "index:name:args-json"
	Content   string   // concatenation of the content returned by every Add
	Remaining string   // Parser.Content() after the last Add
}

func runParser(tools []api.Tool, tag string, chunks []string) parserOutcome {
	p := NewParserWithTag(tools, tag)
	var out parserOutcome
	var content strings.Builder
	for _, c := range chunks {
		calls, text := p.Add(c)
		for _, call := range calls {
			args, _ := json.Marshal(call.Function.Arguments.ToMap())
			out.Calls = append(out.Calls, fmt.Sprintf("%d:%s:%s", call.Function.Index, call.Function.Name, args))
		}
		content.WriteString(text)
	}
	out.Content = content.String()
	out.Remaining = p.Content()
	return out
}

// chunkings returns the named ways of cutting s into chunks. Cuts are on byte
// boundaries (including inside multi-byte runes), as a token stream can be.
func chunkings(s string) map[string][]string {
	fixed := func(n int) []string {
		var out []string
		for i := 0; i < len(s); i += n {
			out = append(out, s[i:min(i+n, len(s))])
		}
		return out
	}
	random := func(seed uint64) []string {
		r := rand.New(rand.NewPCG(seed, 99))
		var out []string
		for i := 0; i < len(s); {
			n := 1 + r.IntN(9)
			out = append(out, s[i:min(i+n, len(s))])
			i += n
		}
		return out
	}
	m := map[string][]string{
		"whole":  {s},
		"1-byte": fixed(1),
		"2-byte": fixed(2),
		"3-byte": fixed(3),
		"4-byte": fixed(4),
		"7-byte": fixed(7),
	}
	for seed := uint64(1); seed <= 8; seed++ {
		m[fmt.Sprintf("random-%d", seed)] = random(seed)
	}
	return m
}

type parserCase struct {
	name  string
	tag   string
	tools []string
	text  string
	want  parserOutcome
	// remainingVaries marks cases where Parser.Content() after the stream
	// currently depends on how the stream was chunked.
	remainingVaries bool
	// chunkingDivergence marks cases where the calls/content currently depend
	// on how the stream was chunked (see TestParserChunkingDivergence_Current).
	chunkingDivergence bool
}

func TestParserChunkingEquivalence(t *testing.T) {
	const nested = `{"name":"search","arguments":{"q":"a \"b\" {c} \\ d }","filter":{"x":[1,{"y":"}"}]},"u":"é世"}}`
	cases := []parserCase{
		{
			name:  "single call",
			tag:   "<tool_call>",
			tools: []string{"get_weather"},
			text:  `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>`,
			want:  parserOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`}, Content: "", Remaining: ""},
		},
		{
			name:  "text before and after",
			tag:   "<tool_call>",
			tools: []string{"get_weather"},
			text:  "Sure, checking.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>\nDone.",
			want:  parserOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`}, Content: "Sure, checking.\n", Remaining: ""},
		},
		{
			name:  "two calls",
			tag:   "<tool_call>",
			tools: []string{"get_weather", "search"},
			text:  `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call><tool_call>{"name":"search","arguments":{"q":"go"}}</tool_call>`,
			want:  parserOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`, `1:search:{"q":"go"}`}},
		},
		{
			name:  "nested braces quotes and escapes",
			tag:   "<tool_call>",
			tools: []string{"search"},
			text:  "<tool_call>" + nested + "</tool_call>",
			want: parserOutcome{
				Calls: []string{`0:search:{"filter":{"x":[1,{"y":"}"}]},"q":"a \"b\" {c} \\ d }","u":"é世"}`},
			},
		},
		{
			name:  "tool name that is a prefix of another (longer called)",
			tag:   "<tool_call>",
			tools: []string{"get", "get_weather", "get_weather_forecast"},
			text:  `<tool_call>{"name":"get_weather_forecast","arguments":{"city":"Paris"}}</tool_call>`,
			want:  parserOutcome{Calls: []string{`0:get_weather_forecast:{"city":"Paris"}`}},
		},
		{
			name:  "tool name that is a prefix of another (shortest called)",
			tag:   "<tool_call>",
			tools: []string{"get_weather_forecast", "get_weather", "get"},
			text:  `<tool_call>{"name":"get","arguments":{"k":1}}</tool_call>`,
			want:  parserOutcome{Calls: []string{`0:get:{"k":1}`}},
		},
		{
			name:  "parameters key and string-encoded arguments",
			tag:   "<tool_call>",
			tools: []string{"f", "g"},
			text:  `<tool_call>{"name":"f","parameters":{"a":1}}</tool_call><tool_call>{"name":"g","arguments":"{\"b\":2}"}</tool_call>`,
			want:  parserOutcome{Calls: []string{`0:f:{"a":1}`, `1:g:{"b":2}`}},
		},
		{
			name:  "no tool call, plain text",
			tag:   "<tool_call>",
			tools: []string{"f"},
			text:  "just some text with < and <tool_ almost and a } brace",
			want:  parserOutcome{Content: "just some text with < and <tool_ almost and a } brace"},
		},
		{
			name:  "text ending in partial tag is released when no more input",
			tag:   "<tool_call>",
			tools: []string{"f"},
			text:  "hello <tool_ca",
			want:  parserOutcome{Content: "hello "},
		},
		{
			name:  "unterminated call yields nothing",
			tag:   "<tool_call>",
			tools: []string{"f"},
			text:  `<tool_call>{"name":"f","arguments":{"a":"unfinished`,
			want:  parserOutcome{},
		},
		{
			name:  "unknown tool name never completes",
			tag:   "<tool_call>",
			tools: []string{"f"},
			text:  `<tool_call>{"name":"zzz","arguments":{"a":1}}</tool_call>`,
			want:  parserOutcome{},
		},
		{
			name:  "brace tag whole object",
			tag:   "{",
			tools: []string{"get_weather"},
			text:  `{"name":"get_weather","arguments":{"city":"Paris"}}`,
			want:  parserOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`}},
		},
		{
			name:  "brace tag with leading whitespace",
			tag:   "{",
			tools: []string{"get_weather"},
			text:  "  \n" + `{"name":"get_weather","arguments":{"city":"Paris"}}`,
			want:  parserOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`}, Content: "  \n"},
		},
		{
			name:  "brace tag with text first is plain content",
			tag:   "{",
			tools: []string{"get_weather"},
			text:  `Here you go: {"name":"get_weather","arguments":{"city":"Paris"}}`,
			// The whole-string parse returns the object a second time from Content()
			// (the buffer is not cleared when the parser gives up); chunked parses do not.
			want:            parserOutcome{Content: `Here you go: {"name":"get_weather","arguments":{"city":"Paris"}}`, Remaining: `{"name":"get_weather","arguments":{"city":"Paris"}}`},
			remainingVaries: true,
		},
		{
			name:  "brace tag nested",
			tag:   "{",
			tools: []string{"search"},
			text:  nested,
			want:  parserOutcome{Calls: []string{`0:search:{"filter":{"x":[1,{"y":"}"}]},"q":"a \"b\" {c} \\ d }","u":"é世"}`}},
		},
		{
			name:  "brace tag trailing text after call",
			tag:   "{",
			tools: []string{"f"},
			text:  `{"name":"f","arguments":{"a":1}} thanks`,
			// Text after the call is swallowed (current behavior).
			want: parserOutcome{Calls: []string{`0:f:{"a":1}`}},
		},
		{
			name:  "brace tag json that is not a tool call",
			tag:   "{",
			tools: []string{"f"},
			text:  `{"answer": 42}`,
			want:  parserOutcome{Content: `{"answer": 42}`},
		},
		{
			name:  "bracket tag array of two calls",
			tag:   "[",
			tools: []string{"f", "g"},
			text:  `[{"name":"f","arguments":{"a":1}},{"name":"g","arguments":{"b":[1,2]}}]`,
			want:  parserOutcome{Calls: []string{`0:f:{"a":1}`, `1:g:{"b":[1,2]}`}},
			// Chunked parses currently lose the second call; see
			// TestParserChunkingDivergence_Current.
			chunkingDivergence: true,
		},
		{
			name:  "special token tag",
			tag:   "[TOOL_CALLS]",
			tools: []string{"f"},
			text:  `[TOOL_CALLS][{"name":"f","arguments":{"a":"x"}}]`,
			want:  parserOutcome{Calls: []string{`0:f:{"a":"x"}`}},
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			tools := equivTools(t, tt.tools...)

			whole := runParser(tools, tt.tag, []string{tt.text})
			if diff := cmp.Diff(tt.want, whole); diff != "" {
				t.Errorf("whole-string outcome (-want +got):\n%s", diff)
			}

			if tt.chunkingDivergence {
				return // pinned in TestParserChunkingDivergence_Current
			}
			for name, chunks := range chunkings(tt.text) {
				t.Run(name, func(t *testing.T) {
					got := runParser(tools, tt.tag, chunks)
					if tt.remainingVaries {
						got.Remaining = whole.Remaining
					}
					if diff := cmp.Diff(whole, got); diff != "" {
						t.Errorf("outcome differs from whole-string parse (-whole +chunked):\n%s", diff)
					}
				})
			}
		})
	}
}

// Content returned incrementally must never contain bytes that later turn out
// to be part of a tool call: concatenated across chunks it is a prefix of the
// plain text before the call.
func TestParserIncrementalContentNeverLeaksToolCall(t *testing.T) {
	tools := equivTools(t, "get_weather")
	text := "Let me check <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call> ok"
	for name, chunks := range chunkings(text) {
		t.Run(name, func(t *testing.T) {
			p := NewParserWithTag(tools, "<tool_call>")
			var content strings.Builder
			for _, c := range chunks {
				_, s := p.Add(c)
				content.WriteString(s)
				if strings.Contains(content.String(), "<tool") || strings.Contains(content.String(), "get_weather") {
					t.Fatalf("tool call text leaked into content: %q", content.String())
				}
			}
		})
	}
}

// Characterizes input after a completed brace-tag call.
func TestParserAfterDone(t *testing.T) {
	tools := equivTools(t, "f")
	p := NewParserWithTag(tools, "{")
	calls, content := p.Add(`{"name":"f","arguments":{"a":1}}`)
	if len(calls) != 1 || content != "" {
		t.Fatalf("calls=%d content=%q", len(calls), content)
	}
	// Current behavior: the parser is not "done" after the call (the closing
	// brace is left in the buffer) and later text is swallowed rather than returned.
	calls, content = p.Add(" later text {}")
	if len(calls) != 0 || content != "" {
		t.Errorf("after call: calls=%d content=%q", len(calls), content)
	}
}

// TestParserAddCallCount_Current logs the number of Add calls and total bytes
// scanned (as buffer length per call) for a large tool call, as a rough view of
// how much re-scanning the parser does per chunk.
func TestParserAddCallCount_Current(t *testing.T) {
	tools := equivTools(t, "tool_9")
	val := strings.Repeat("abcdefgh", 2048)
	text := `<tool_call>{"name":"tool_9","arguments":{"data":"` + val + `","n":3}}</tool_call>`
	chunks := chunkings(text)["4-byte"]
	p := NewParserWithTag(tools, "<tool_call>")
	var scanned int
	for _, c := range chunks {
		p.Add(c)
		scanned += len(p.GetBuffer())
	}
	t.Logf("%d bytes in %d Add calls; sum of buffer lengths after each Add = %d", len(text), len(chunks), scanned)
}

// lossyChunkings lists the chunkings under which parsing an array of two
// calls with the "[" tag currently loses the second call and emits its JSON as
// content. The whole-string parse and every other chunking yield both calls.
// A fix may legitimately change this, but must do so knowingly.
var lossyChunkings = map[string]bool{
	"1-byte": true, "2-byte": true, "3-byte": true, "4-byte": true, "random-4": true, "random-7": true,
}

func TestParserChunkingDivergence_Current(t *testing.T) {
	tools := equivTools(t, "f", "g")
	text := `[{"name":"f","arguments":{"a":1}},{"name":"g","arguments":{"b":[1,2]}}]`
	both := parserOutcome{Calls: []string{`0:f:{"a":1}`, `1:g:{"b":[1,2]}`}}
	lossy := parserOutcome{Calls: []string{`0:f:{"a":1}`}, Content: `},{"name":"g","arguments":{"b":[1,2]}}]`}
	for name, chunks := range chunkings(text) {
		t.Run(name, func(t *testing.T) {
			want := both
			if lossyChunkings[name] {
				want = lossy
			}
			if diff := cmp.Diff(want, runParser(tools, "[", chunks)); diff != "" {
				t.Errorf("outcome (-want +got):\n%s", diff)
			}
		})
	}
}
