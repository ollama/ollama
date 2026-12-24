package llm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
)

// tcDelta describes one SSE chunk's delta.
type tcDelta struct {
	content   string
	reasoning string
	calls     []tcCallDelta
	finish    string // finish_reason, empty for none
}

type tcCallDelta struct {
	index int
	id    string
	name  string
	args  string
}

func tcSSE(deltas []tcDelta) string {
	var sb strings.Builder
	for _, d := range deltas {
		delta := map[string]any{}
		if d.content != "" {
			delta["content"] = d.content
		}
		if d.reasoning != "" {
			delta["reasoning_content"] = d.reasoning
		}
		if len(d.calls) > 0 {
			var calls []map[string]any
			for _, c := range d.calls {
				fn := map[string]any{}
				if c.name != "" {
					fn["name"] = c.name
				}
				fn["arguments"] = c.args
				call := map[string]any{"index": c.index, "function": fn}
				if c.id != "" {
					call["id"] = c.id
				}
				calls = append(calls, call)
			}
			delta["tool_calls"] = calls
		}
		choice := map[string]any{"delta": delta}
		if d.finish != "" {
			choice["finish_reason"] = d.finish
		}
		b, err := json.Marshal(map[string]any{"choices": []any{choice}})
		if err != nil {
			panic(err)
		}
		fmt.Fprintf(&sb, "data: %s\n\n", b)
	}
	sb.WriteString("data: [DONE]\n\n")
	return sb.String()
}

func tcChat(t testing.TB, body string) ([]ChatResponse, error) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, body)
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	t.Cleanup(srv.Close)

	var port int
	fmt.Sscanf(srv.URL[strings.LastIndex(srv.URL, ":")+1:], "%d", &port)
	runner := &llamaServerRunner{
		port:    port,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	opts := api.DefaultOptions()
	var out []ChatResponse
	err := runner.Chat(t.Context(), ChatRequest{
		Messages: []api.Message{{Role: "user", Content: "x"}},
		Options:  &opts,
	}, func(cr ChatResponse) { out = append(out, cr) })
	return out, err
}

// tcSummary renders responses compactly: content/thinking/done and tool calls
// as "index:id:name:args-json" (arguments print as null when none were sent).
func tcSummary(rs []ChatResponse) []string {
	var out []string
	for _, r := range rs {
		var calls []string
		for _, c := range r.Message.ToolCalls {
			args, _ := json.Marshal(c.Function.Arguments.ToMap())
			calls = append(calls, fmt.Sprintf("%d:%s:%s:%s", c.Function.Index, c.ID, c.Function.Name, args))
		}
		reason := "-" // DoneReason's zero value is DoneReasonStop, so only show it when done
		if r.Done {
			reason = r.DoneReason.String()
		}
		out = append(out, fmt.Sprintf("role=%s content=%q thinking=%q done=%v reason=%s calls=%v", r.Message.Role, r.Message.Content, r.Message.Thinking, r.Done, reason, calls))
	}
	return out
}

// splitRunes splits s into pieces of n runes.
func splitRunes(s string, n int) []string {
	r := []rune(s)
	var out []string
	for i := 0; i < len(r); i += n {
		out = append(out, string(r[i:min(i+n, len(r))]))
	}
	return out
}

func TestLlamaServerChatToolCallDeltasEquivalence(t *testing.T) {
	const args = `{"path":"/tmp/a b.txt","body":"line1\nline2 \"quoted\" é世","n":[1,2,{"k":null}],"ok":true}`

	// One tool call whose id/name arrive first and whose arguments are cut into pieces of n runes.
	single := func(n int) []tcDelta {
		pieces := splitRunes(args, n)
		var ds []tcDelta
		for i, p := range pieces {
			c := tcCallDelta{index: 0, args: p}
			if i == 0 {
				c.id, c.name = "call_1", "write_file"
			}
			ds = append(ds, tcDelta{calls: []tcCallDelta{c}})
		}
		return append(ds, tcDelta{finish: "tool_calls"})
	}

	tests := []struct {
		name   string
		deltas []tcDelta
		want   []string
	}{
		{
			name:   "args in one delta",
			deltas: single(10000),
			want:   []string{"role=assistant content=\"\" thinking=\"\" done=true reason=stop calls=[0:call_1:write_file:{\"body\":\"line1\\nline2 \\\"quoted\\\" é世\",\"n\":[1,2,{\"k\":null}],\"ok\":true,\"path\":\"/tmp/a b.txt\"}]"},
		},
		{name: "args in 1-rune deltas", deltas: single(1)},
		{name: "args in 3-rune deltas", deltas: single(3)},
		{name: "args in 7-rune deltas", deltas: single(7)},
		{
			name: "id and name split across deltas",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "call_", name: "get_", args: ""}}},
				{calls: []tcCallDelta{{index: 0, id: "abc", name: "weather", args: `{"city":`}}},
				{calls: []tcCallDelta{{index: 0, args: `"Paris"}`}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:call_abc:get_weather:{"city":"Paris"}]`},
		},
		{
			name: "id repeated in every delta is concatenated",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c1", name: "f", args: `{"a":`}}},
				{calls: []tcCallDelta{{index: 0, id: "c1", args: `1}`}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c1c1:f:{"a":1}]`},
		},
		{
			name: "name repeated in every delta is concatenated",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c1", name: "f", args: `{"a":`}}},
				{calls: []tcCallDelta{{index: 0, name: "f", args: `1}`}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c1:ff:{"a":1}]`},
		},
		{
			name: "two calls interleaved by index",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "first", args: `{"x":`}}},
				{calls: []tcCallDelta{{index: 1, id: "c1", name: "second", args: `{"y":`}}},
				{calls: []tcCallDelta{{index: 0, args: `1}`}, {index: 1, args: `"two"}`}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c0:first:{"x":1} 1:c1:second:{"y":"two"}]`},
		},
		{
			name: "calls arriving highest index first still ordered by index",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 1, id: "c1", name: "second", args: `{}`}}},
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "first", args: `{"a":1}`}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c0:first:{"a":1} 1:c1:second:{}]`},
		},
		{
			name: "sparse indexes keep their own index and order",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 2, id: "c2", name: "third", args: `{"z":3}`}}},
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "first", args: `{"a":1}`}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c0:first:{"a":1} 2:c2:third:{"z":3}]`},
		},
		{
			name: "content and reasoning interleaved with tool call deltas",
			deltas: []tcDelta{
				{reasoning: "think "},
				{content: "Let me "},
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "f", args: `{"a"`}}},
				{content: "check."},
				{calls: []tcCallDelta{{index: 0, args: `:1}`}}},
				{reasoning: "more"},
				{finish: "tool_calls"},
			},
			want: []string{
				`role=assistant content="" thinking="think " done=false reason=- calls=[]`,
				`role=assistant content="Let me " thinking="" done=false reason=- calls=[]`,
				`role=assistant content="check." thinking="" done=false reason=- calls=[]`,
				`role=assistant content="" thinking="more" done=false reason=- calls=[]`,
				`role=assistant content="" thinking="" done=true reason=stop calls=[0:c0:f:{"a":1}]`,
			},
		},
		{
			name: "content in finishing chunk is carried by the final response",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "f", args: `{}`}}},
				{content: "bye", finish: "stop"},
			},
			want: []string{`role=assistant content="bye" thinking="" done=true reason=stop calls=[0:c0:f:{}]`},
		},
		{
			name: "finish length",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "f", args: `{"a":1}`}}},
				{finish: "length"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=length calls=[0:c0:f:{"a":1}]`},
		},
		{
			name: "empty arguments",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "noargs", args: ""}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c0:noargs:null]`},
		},
		{
			name: "whitespace-only arguments",
			deltas: []tcDelta{
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "noargs", args: "  \n"}}},
				{finish: "tool_calls"},
			},
			want: []string{`role=assistant content="" thinking="" done=true reason=stop calls=[0:c0:noargs:null]`},
		},
		{
			name: "stream ends without finish_reason drops tool calls silently",
			deltas: []tcDelta{
				{content: "partial"},
				{calls: []tcCallDelta{{index: 0, id: "c0", name: "f", args: `{"a":1}`}}},
			},
			want: []string{`role=assistant content="partial" thinking="" done=false reason=- calls=[]`},
		},
		{
			name:   "no tool calls",
			deltas: []tcDelta{{content: "hi"}, {finish: "stop"}},
			want: []string{
				`role=assistant content="hi" thinking="" done=false reason=- calls=[]`,
				`role=assistant content="" thinking="" done=true reason=stop calls=[]`,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tcChat(t, tcSSE(tt.deltas))
			if err != nil {
				t.Fatal(err)
			}
			sum := tcSummary(got)
			if tt.want == nil {
				// Chunked variants must equal the one-delta result.
				ref, err := tcChat(t, tcSSE(single(10000)))
				if err != nil {
					t.Fatal(err)
				}
				tt.want = tcSummary(ref)
			}
			if diff := cmp.Diff(tt.want, sum); diff != "" {
				t.Errorf("responses (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLlamaServerChatToolCallInvalidArguments(t *testing.T) {
	for _, tt := range []struct {
		name   string
		args   []string
		wantIn string
	}{
		{"truncated json", []string{`{"a":`, `1`}, `llama-server returned invalid tool call arguments for "f"`},
		{"not json", []string{`hello`}, `llama-server returned invalid tool call arguments for "f"`},
		{"json array rather than object", []string{`[1,2]`}, `llama-server returned invalid tool call arguments for "f"`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var ds []tcDelta
			for i, a := range tt.args {
				c := tcCallDelta{index: 0, args: a}
				if i == 0 {
					c.id, c.name = "c0", "f"
				}
				ds = append(ds, tcDelta{calls: []tcCallDelta{c}})
			}
			ds = append(ds, tcDelta{finish: "tool_calls"})
			got, err := tcChat(t, tcSSE(ds))
			if err == nil || !strings.Contains(err.Error(), tt.wantIn) {
				t.Fatalf("err = %v, want containing %q", err, tt.wantIn)
			}
			if len(got) != 0 {
				t.Errorf("responses before error = %v", tcSummary(got))
			}
		})
	}
}

func TestLlamaServerChatToolCallLargeArguments(t *testing.T) {
	for _, size := range []int{8 << 10, 80 << 10} {
		t.Run(fmt.Sprintf("%dKB", size>>10), func(t *testing.T) {
			payload := strings.Repeat("a", size-12)
			args := `{"data":"` + payload + `"}`
			var ds []tcDelta
			for i, p := range splitRunes(args, 4) {
				c := tcCallDelta{index: 0, args: p}
				if i == 0 {
					c.id, c.name = "call_1", "write_file"
				}
				ds = append(ds, tcDelta{calls: []tcCallDelta{c}})
			}
			ds = append(ds, tcDelta{finish: "tool_calls"})

			got, err := tcChat(t, tcSSE(ds))
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || len(got[0].Message.ToolCalls) != 1 {
				t.Fatalf("responses = %d", len(got))
			}
			call := got[0].Message.ToolCalls[0]
			if call.ID != "call_1" || call.Function.Name != "write_file" {
				t.Errorf("call = %s %s", call.ID, call.Function.Name)
			}
			if data, _ := call.Function.Arguments.ToMap()["data"].(string); data != payload {
				t.Errorf("data length = %d, want %d", len(data), len(payload))
			}
		})
	}
}

// TestLlamaServerChatToolCallCount_Current records how many responses the
// callback receives for a tool call streamed in N deltas.
func TestLlamaServerChatToolCallCount_Current(t *testing.T) {
	args := `{"data":"` + strings.Repeat("a", 2048) + `"}`
	var ds []tcDelta
	for i, p := range splitRunes(args, 4) {
		c := tcCallDelta{index: 0, args: p}
		if i == 0 {
			c.id, c.name = "call_1", "write_file"
		}
		ds = append(ds, tcDelta{calls: []tcCallDelta{c}})
	}
	ds = append(ds, tcDelta{finish: "tool_calls"})
	got, err := tcChat(t, tcSSE(ds))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d tool-call deltas -> %d callback responses", len(ds)-1, len(got))
}
