package parsers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

func qwenEquivTools(t testing.TB) []api.Tool {
	t.Helper()
	var tools []api.Tool
	for _, js := range []string{
		`{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},"tags":{"type":"array"},"opts":{"type":"object"},"ratio":{"type":"number"}}}}}`,
		`{"type":"function","function":{"name":"get","description":"d","parameters":{"type":"object","properties":{"k":{"type":"string"}}}}}`,
		`{"type":"function","function":{"name":"write_file","description":"d","parameters":{"type":"object","properties":{"path":{"type":"string"},"data":{"type":"string"}}}}}`,
	} {
		var tool api.Tool
		if err := json.Unmarshal([]byte(js), &tool); err != nil {
			t.Fatal(err)
		}
		tools = append(tools, tool)
	}
	return tools
}

type qwenOutcome struct {
	Calls   []string // "index:name:args-json"
	Content string   // concatenation of content returned by every Add
	Err     string   // first error, "" if none
	Thought string   // concatenation of thinking returned (always empty for this parser)
}

// runQwen feeds chunks with done=false, then a final empty Add with done=true,
// the way the server drives the parser. It stops at the first error.
func runQwen(t testing.TB, chunks []string) qwenOutcome {
	t.Helper()
	p := Qwen3CoderParser{}
	p.Init(qwenEquivTools(t), nil, nil)
	var out qwenOutcome
	var content, thinking strings.Builder
	feed := func(s string, done bool) bool {
		c, th, calls, err := p.Add(s, done)
		content.WriteString(c)
		thinking.WriteString(th)
		for _, call := range calls {
			var buf bytes.Buffer
			enc := json.NewEncoder(&buf)
			enc.SetEscapeHTML(false)
			_ = enc.Encode(call.Function.Arguments.ToMap())
			out.Calls = append(out.Calls, fmt.Sprintf("%d:%s:%s", call.Function.Index, call.Function.Name, strings.TrimSpace(buf.String())))
		}
		if err != nil {
			out.Err = err.Error()
			return false
		}
		return true
	}
	ok := true
	for _, c := range chunks {
		if ok = feed(c, false); !ok {
			break
		}
	}
	if ok {
		feed("", true)
	}
	out.Content = content.String()
	out.Thought = thinking.String()
	return out
}

func qwenChunkings(s string) map[string][]string {
	fixed := func(n int) []string {
		var out []string
		for i := 0; i < len(s); i += n {
			out = append(out, s[i:min(i+n, len(s))])
		}
		return out
	}
	random := func(seed uint64) []string {
		r := rand.New(rand.NewPCG(seed, 5))
		var out []string
		for i := 0; i < len(s); {
			n := 1 + r.IntN(9)
			out = append(out, s[i:min(i+n, len(s))])
			i += n
		}
		return out
	}
	m := map[string][]string{
		"whole":   {s},
		"1-byte":  fixed(1),
		"3-byte":  fixed(3),
		"4-byte":  fixed(4),
		"11-byte": fixed(11),
	}
	for seed := uint64(1); seed <= 8; seed++ {
		m[fmt.Sprintf("random-%d", seed)] = random(seed)
	}
	return m
}

func TestQwen3CoderChunkingEquivalence(t *testing.T) {
	call := func(name string, params ...string) string {
		var sb strings.Builder
		sb.WriteString("<tool_call>\n<function=" + name + ">\n")
		for i := 0; i+1 < len(params); i += 2 {
			sb.WriteString("<parameter=" + params[i] + ">\n" + params[i+1] + "\n</parameter>\n")
		}
		sb.WriteString("</function>\n</tool_call>")
		return sb.String()
	}

	cases := []struct {
		name string
		text string
		want qwenOutcome
		// wsAfterCall: whitespace directly after </tool_call> is trimmed only when
		// it arrives in the same chunk as the closing tag, so returned content
		// currently differs by chunking in whitespace only.
		wsAfterCall bool
	}{
		{
			name: "single call",
			text: call("get_weather", "city", "Paris"),
			want: qwenOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`}},
		},
		{
			name:        "text before and after",
			text:        "Let me check.\n\n" + call("get_weather", "city", "Paris") + "\n\nAll done.",
			want:        qwenOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`}, Content: "Let me check.All done."},
			wsAfterCall: true,
		},
		{
			name: "two calls",
			text: call("get_weather", "city", "Paris") + "\n" + call("write_file", "path", "/tmp/x", "data", "hello"),
			want: qwenOutcome{Calls: []string{`0:get_weather:{"city":"Paris"}`, `1:write_file:{"data":"hello","path":"/tmp/x"}`}},
		},
		{
			name: "typed parameters",
			text: call("get_weather", "city", "Zürich", "days", "3", "metric", "true", "tags", `["a","b"]`, "opts", `{"k":{"n":1}}`, "ratio", "2.5"),
			want: qwenOutcome{Calls: []string{`0:get_weather:{"city":"Zürich","days":3,"metric":true,"opts":{"k":{"n":1}},"ratio":2.5,"tags":["a","b"]}`}},
		},
		{
			name: "multi-line value with markup-like text",
			text: call("write_file", "path", "a.html", "data", "<div class=\"x\">\n  <b>1 < 2 && 3 > 2</b>\n</div>\n{\"json\": \"yes\"}"),
			want: qwenOutcome{Calls: []string{`0:write_file:{"data":"<div class=\"x\">\n  <b>1 < 2 && 3 > 2</b>\n</div>\n{\"json\": \"yes\"}","path":"a.html"}`}},
		},
		{
			name: "tool name that is a prefix of another",
			text: call("get", "k", "v") + call("get_weather", "city", "X"),
			want: qwenOutcome{Calls: []string{`0:get:{"k":"v"}`, `1:get_weather:{"city":"X"}`}},
		},
		{
			name: "unknown tool and parameter pass through as strings",
			text: call("mystery", "p", "7"),
			want: qwenOutcome{Calls: []string{`0:mystery:{"p":"7"}`}},
		},
		{
			name: "null value",
			text: call("get_weather", "city", "null"),
			want: qwenOutcome{Calls: []string{`0:get_weather:{"city":null}`}},
		},
		{
			name: "no tool call, plain text with partial tag lookalikes",
			text: "a < b and <tool and <tool_ca end",
			want: qwenOutcome{Content: "a < b and <tool and <tool_ca end"},
		},
		{
			name: "trailing whitespace is released at done",
			text: "hello   \n",
			want: qwenOutcome{Content: "hello   \n"},
		},
		{
			name: "multibyte text",
			text: "日本語 ok é " + call("get_weather", "city", "東京"),
			want: qwenOutcome{Calls: []string{`0:get_weather:{"city":"東京"}`}, Content: "日本語 ok é"},
		},
		{
			name: "unterminated call is returned as content at done",
			text: "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
			want: qwenOutcome{Content: "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar"},
		},
		{
			name: "malformed call returns an error",
			text: "before <tool_call>\nnot xml at all\n</tool_call> after",
			want: qwenOutcome{Err: "UNSET"}, // earlier content in the same chunk is dropped with the error
		},
		{
			name: "call then malformed call",
			text: call("get_weather", "city", "A") + "<tool_call>\n<function=x>\n<parameter=p>\n1\n</tool_call>",
			want: qwenOutcome{Err: "UNSET"},
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			whole := runQwen(t, []string{tt.text})
			if tt.want.Err == "UNSET" {
				// Calls parsed earlier in the same chunk as a failing call are
				// dropped (Add returns only the error), so only the error text is
				// compared across chunkings.
				if want := qwenErrors[tt.name]; whole.Err != want {
					t.Errorf("error = %q, want %q", whole.Err, want)
				}
				if len(whole.Calls) != 0 {
					t.Errorf("whole-string parse returned calls alongside an error: %v", whole.Calls)
				}
				tt.want.Err = whole.Err
				tt.want.Calls = whole.Calls
			}
			if diff := cmp.Diff(tt.want, whole); diff != "" {
				t.Errorf("whole-string outcome (-want +got):\n%s", diff)
			}

			for name, chunks := range qwenChunkings(tt.text) {
				t.Run(name, func(t *testing.T) {
					got := runQwen(t, chunks)
					if tt.want.Err != "" {
						if got.Err != whole.Err {
							t.Errorf("error = %q, want %q", got.Err, whole.Err)
						}
						return
					}
					if tt.wsAfterCall {
						strip := func(s string) string { return strings.Join(strings.Fields(s), "") }
						if strip(got.Content) != strip(whole.Content) {
							t.Errorf("content = %q, want %q (ignoring whitespace)", got.Content, whole.Content)
						}
						got.Content = whole.Content
					}
					if diff := cmp.Diff(whole, got); diff != "" {
						t.Errorf("outcome differs from whole-string parse (-whole +chunked):\n%s", diff)
					}
				})
			}
		})
	}
}

// qwenErrors pins the error text for the malformed-call cases.
var qwenErrors = map[string]string{
	"malformed call returns an error": "EOF",
	"call then malformed call":        "XML syntax error on line 5: unexpected EOF",
}

// TestQwen3CoderLargeValue checks that a large argument value arrives intact
// regardless of chunking.
func TestQwen3CoderLargeValue(t *testing.T) {
	for _, size := range []int{2 << 10, 80 << 10} {
		t.Run(fmt.Sprintf("%dKB", size>>10), func(t *testing.T) {
			val := strings.Repeat("abcdefgh", size/8)
			text := "<tool_call>\n<function=write_file>\n<parameter=data>\n" + val + "\n</parameter>\n</function>\n</tool_call>"
			for _, name := range []string{"whole", "1-byte", "4-byte", "11-byte", "random-3"} {
				chunks := qwenChunkings(text)[name]
				got := runQwen(t, chunks)
				if got.Err != "" || len(got.Calls) != 1 {
					t.Fatalf("%s: err=%q calls=%d", name, got.Err, len(got.Calls))
				}
				want := fmt.Sprintf(`0:write_file:{"data":%q}`, val)
				if got.Calls[0] != want {
					t.Errorf("%s: call mismatch (len %d, want %d)", name, len(got.Calls[0]), len(want))
				}
				if got.Content != "" {
					t.Errorf("%s: content %q", name, got.Content)
				}
			}
		})
	}
}

// TestQwen3CoderCallIndexAcrossInit checks that Init resets call numbering.
func TestQwen3CoderCallIndexAcrossInit(t *testing.T) {
	tools := qwenEquivTools(t)
	text := "<tool_call>\n<function=get>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>"
	p := Qwen3CoderParser{}
	p.Init(tools, nil, nil)
	for want := range 2 {
		_, _, calls, err := p.Add(text, true)
		if err != nil || len(calls) != 1 || calls[0].Function.Index != want {
			t.Fatalf("call %d: err=%v calls=%+v", want, err, calls)
		}
	}
	p.Init(tools, nil, nil)
	_, _, calls, err := p.Add(text, true)
	if err != nil || len(calls) != 1 || calls[0].Function.Index != 0 {
		t.Fatalf("after Init: err=%v calls=%+v", err, calls)
	}
}

// TestQwen3CoderAddCount_Current logs how many Add calls a large call takes at
// 4-byte chunking. Every Add re-examines the whole accumulated tool body.
func TestQwen3CoderAddCount_Current(t *testing.T) {
	val := strings.Repeat("abcdefgh", 2048)
	text := "<tool_call>\n<function=write_file>\n<parameter=data>\n" + val + "\n</parameter>\n</function>\n</tool_call>"
	chunks := qwenChunkings(text)["4-byte"]
	t.Logf("%d bytes in %d Add calls", len(text), len(chunks))
}
