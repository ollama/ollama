package openai

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// respEquivSummarize renders an event sequence as one line per event: the
// event type, sequence number and JSON payload. For the nested "response"
// object only status, output and usage are kept (the rest is request echo).
// Values that legitimately vary between runs (random reasoning item ids,
// wall-clock timestamps) are normalized.
func respEquivSummarize(t testing.TB, events []ResponsesStreamEvent) string {
	t.Helper()
	randomID := regexp.MustCompile(`(rs|fc)_[A-Z2-7]{26}`)
	var lines []string
	for _, ev := range events {
		raw, err := json.Marshal(ev.Data)
		if err != nil {
			t.Fatal(err)
		}
		var data map[string]any
		if err := json.Unmarshal(raw, &data); err != nil {
			t.Fatal(err)
		}
		seq := data["sequence_number"]
		if typ := data["type"]; typ != ev.Event {
			t.Fatalf("event %q has payload type %v", ev.Event, typ)
		}
		delete(data, "sequence_number")
		delete(data, "type")
		if resp, ok := data["response"].(map[string]any); ok {
			data["response"] = map[string]any{
				"status": resp["status"],
				"output": resp["output"],
				"usage":  resp["usage"],
			}
		}
		out, err := json.Marshal(data)
		if err != nil {
			t.Fatal(err)
		}
		lines = append(lines, fmt.Sprintf("%v %s %s", seq, ev.Event, randomID.ReplaceAllString(string(out), "${1}_ID")))
	}
	return strings.Join(lines, "\n")
}

func respEquivChunk(content, thinking string) api.ChatResponse {
	return api.ChatResponse{Message: api.Message{Role: "assistant", Content: content, Thinking: thinking}}
}

func respEquivDone() api.ChatResponse {
	return api.ChatResponse{Done: true, DoneReason: "stop", Metrics: api.Metrics{PromptEvalCount: 7, EvalCount: 5}}
}

func respEquivToolCall(id, name string, args map[string]any) api.ToolCall {
	a := api.NewToolCallFunctionArguments()
	for k, v := range args {
		a.Set(k, v)
	}
	return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: name, Arguments: a}}
}

func respEquivRun(t testing.TB, chunks []api.ChatResponse) string {
	t.Helper()
	c := NewResponsesStreamConverter("resp_1", "msg_1", "test-model", ResponsesRequest{Model: "test-model"})
	var all []ResponsesStreamEvent
	for _, ch := range chunks {
		all = append(all, c.Process(ch)...)
	}
	return respEquivSummarize(t, all)
}

func TestResponsesStreamConverterEventSequenceEquivalence(t *testing.T) {
	// "世" is e4 b8 96; "é" is c3 a9.
	world := "世"
	cases := []struct {
		name   string
		chunks []api.ChatResponse
	}{
		{"content only", []api.ChatResponse{respEquivChunk("Hel", ""), respEquivChunk("lo", ""), respEquivChunk(" ", ""), respEquivChunk("world", ""), respEquivDone()}},
		{"content in final chunk", []api.ChatResponse{respEquivChunk("Hi", ""), {Message: api.Message{Content: "!"}, Done: true, DoneReason: "stop", Metrics: api.Metrics{PromptEvalCount: 1, EvalCount: 2}}}},
		{"thinking then content", []api.ChatResponse{respEquivChunk("", "Let me "), respEquivChunk("", "think."), respEquivChunk("Answer", ""), respEquivChunk(" 42", ""), respEquivDone()}},
		{"thinking only", []api.ChatResponse{respEquivChunk("", "a"), respEquivChunk("", "b"), respEquivDone()}},
		{"thinking and content in same chunk", []api.ChatResponse{respEquivChunk("x", "t1"), respEquivChunk("y", "t2"), respEquivDone()}},
		{"content then thinking again", []api.ChatResponse{respEquivChunk("", "t1"), respEquivChunk("A", ""), respEquivChunk("", "t2"), respEquivChunk("B", ""), respEquivDone()}},
		{"empty chunks", []api.ChatResponse{respEquivChunk("", ""), respEquivChunk("a", ""), respEquivChunk("", ""), respEquivChunk("", ""), respEquivChunk("b", ""), respEquivDone()}},
		{"only empty chunks", []api.ChatResponse{respEquivChunk("", ""), respEquivDone()}},
		{"done with no chunks before", []api.ChatResponse{respEquivDone()}},
		{
			"tool call after thinking and content",
			[]api.ChatResponse{
				respEquivChunk("", "plan"),
				respEquivChunk("Calling tool. ", ""),
				{Message: api.Message{ToolCalls: []api.ToolCall{respEquivToolCall("call_1", "get_weather", map[string]any{"city": "Paris"})}}},
				respEquivChunk("ignored after tool call", ""),
				respEquivDone(),
			},
		},
		{
			"two tool calls in one chunk",
			[]api.ChatResponse{
				{Message: api.Message{ToolCalls: []api.ToolCall{
					respEquivToolCall("call_a", "f", map[string]any{"x": 1}),
					respEquivToolCall("call_b", "g", map[string]any{"y": "z"}),
				}}},
				respEquivDone(),
			},
		},
		{
			"tool call then tool call in separate chunks",
			[]api.ChatResponse{
				{Message: api.Message{ToolCalls: []api.ToolCall{respEquivToolCall("call_a", "f", map[string]any{"x": 1})}}},
				{Message: api.Message{ToolCalls: []api.ToolCall{respEquivToolCall("call_b", "g", map[string]any{"y": 2})}}},
				respEquivDone(),
			},
		},
		{
			"multibyte rune split across chunks",
			[]api.ChatResponse{
				respEquivChunk("hi "+world[:1], ""),
				respEquivChunk(world[1:2], ""),
				respEquivChunk(world[2:]+" é"[:2], ""),
				respEquivChunk(" é"[2:]+"!", ""),
				respEquivDone(),
			},
		},
		{
			"multibyte rune split across thinking chunks",
			[]api.ChatResponse{
				respEquivChunk("", world[:2]),
				respEquivChunk("", world[2:]),
				respEquivChunk("ok", ""),
				respEquivDone(),
			},
		},
		{"chunks after done are ignored", []api.ChatResponse{respEquivChunk("a", ""), respEquivDone(), respEquivChunk("late", ""), respEquivDone()}},
		{
			"done metrics and cache count",
			[]api.ChatResponse{
				respEquivChunk("a", ""),
				{Done: true, DoneReason: "stop", Metrics: api.Metrics{PromptEvalCount: 100, EvalCount: 20, PromptEvalCachedCount: new(64)}},
			},
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			got := respEquivRun(t, tt.chunks)
			want, ok := respEquivGolden[tt.name]
			if !ok || got != want {
				t.Logf("GOLDEN-BEGIN %s\n%s\nGOLDEN-END", tt.name, got)
				if !ok {
					t.Fatalf("no golden for %q", tt.name)
				}
				t.Fatalf("event sequence differs from golden\nwant:\n%s\n\ngot:\n%s", want, got)
			}
		})
	}
}

// The accumulated text and thinking reported in the final events must equal the
// concatenation of every delta, however many chunks there are.
func TestResponsesStreamConverterAccumulationEquivalence(t *testing.T) {
	for _, n := range []int{1, 2, 100, 2000} {
		t.Run(fmt.Sprintf("N=%d", n), func(t *testing.T) {
			c := NewResponsesStreamConverter("resp_1", "msg_1", "m", ResponsesRequest{Model: "m"})
			var think, text strings.Builder
			var events []ResponsesStreamEvent
			for i := range n {
				piece := fmt.Sprintf("<%d>", i)
				think.WriteString(piece)
				events = append(events, c.Process(respEquivChunk("", piece))...)
			}
			for i := range n {
				piece := fmt.Sprintf("[%d]", i)
				text.WriteString(piece)
				events = append(events, c.Process(respEquivChunk(piece, ""))...)
			}
			events = append(events, c.Process(respEquivDone())...)

			var gotThink, gotText []string
			var deltaText strings.Builder
			for _, ev := range events {
				data, _ := ev.Data.(map[string]any)
				switch ev.Event {
				case "response.reasoning_summary_text.done":
					gotThink = append(gotThink, data["text"].(string))
				case "response.output_text.done":
					gotText = append(gotText, data["text"].(string))
				case "response.output_text.delta":
					deltaText.WriteString(data["delta"].(string))
				}
			}
			if len(gotThink) != 1 || gotThink[0] != think.String() {
				t.Errorf("reasoning done text mismatch: %d events, len %d want %d", len(gotThink), len(strings.Join(gotThink, "")), think.Len())
			}
			if len(gotText) != 1 || gotText[0] != text.String() {
				t.Errorf("output_text.done text mismatch: %d events, len %d want %d", len(gotText), len(strings.Join(gotText, "")), text.Len())
			}
			if deltaText.String() != text.String() {
				t.Errorf("concatenated deltas != text")
			}

			// The completed response carries the same text, and the sequence numbers are gapless.
			last := events[len(events)-1]
			if last.Event != "response.completed" {
				t.Fatalf("last event = %s", last.Event)
			}
			raw, _ := json.Marshal(last.Data)
			if !strings.Contains(string(raw), strings.ReplaceAll(text.String(), `"`, `\"`)) {
				t.Errorf("response.completed does not contain the full text")
			}
			for i, ev := range events {
				if seq := ev.Data.(map[string]any)["sequence_number"]; seq != i {
					t.Fatalf("event %d (%s) has sequence_number %v", i, ev.Event, seq)
				}
			}
		})
	}
}

func TestResponsesStreamConverterMultibyteJoinsOnDone(t *testing.T) {
	// A rune split across chunks is emitted as raw partial bytes in each delta
	// (marshaled as U+FFFD) but the accumulated text is the intact string.
	c := NewResponsesStreamConverter("resp_1", "msg_1", "m", ResponsesRequest{Model: "m"})
	var events []ResponsesStreamEvent
	for _, piece := range []string{"\xe4", "\xb8", "\x96"} {
		events = append(events, c.Process(respEquivChunk(piece, ""))...)
	}
	events = append(events, c.Process(respEquivDone())...)
	for _, ev := range events {
		if ev.Event == "response.output_text.done" {
			if got := ev.Data.(map[string]any)["text"]; got != "世" {
				t.Errorf("output_text.done text = %q, want 世", got)
			}
		}
	}
}

// respEquivGolden pins the exact event sequence (type, sequence number, payload)
// the converter emits for each stream above.
var respEquivGolden = map[string]string{
	"content only": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":0}
3 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
4 response.output_text.delta {"content_index":0,"delta":"Hel","item_id":"msg_1","logprobs":[],"output_index":0}
5 response.output_text.delta {"content_index":0,"delta":"lo","item_id":"msg_1","logprobs":[],"output_index":0}
6 response.output_text.delta {"content_index":0,"delta":" ","item_id":"msg_1","logprobs":[],"output_index":0}
7 response.output_text.delta {"content_index":0,"delta":"world","item_id":"msg_1","logprobs":[],"output_index":0}
8 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":0,"text":"Hello world"}
9 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"Hello world","type":"output_text"}}
10 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"Hello world","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":0}
11 response.completed {"response":{"output":[{"content":[{"annotations":[],"logprobs":[],"text":"Hello world","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"content in final chunk": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":0}
3 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
4 response.output_text.delta {"content_index":0,"delta":"Hi","item_id":"msg_1","logprobs":[],"output_index":0}
5 response.output_text.delta {"content_index":0,"delta":"!","item_id":"msg_1","logprobs":[],"output_index":0}
6 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":0,"text":"Hi!"}
7 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"Hi!","type":"output_text"}}
8 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"Hi!","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":0}
9 response.completed {"response":{"output":[{"content":[{"annotations":[],"logprobs":[],"text":"Hi!","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":1,"input_tokens_details":{"cached_tokens":0},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}}}`,
	"thinking then content": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":0}
3 response.reasoning_summary_text.delta {"delta":"Let me ","item_id":"rs_ID","output_index":0,"summary_index":0}
4 response.reasoning_summary_text.delta {"delta":"think.","item_id":"rs_ID","output_index":0,"summary_index":0}
5 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":0,"summary_index":0,"text":"Let me think."}
6 response.output_item.done {"item":{"encrypted_content":"Let me think.","id":"rs_ID","summary":[{"text":"Let me think.","type":"summary_text"}],"type":"reasoning"},"output_index":0}
7 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":1}
8 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
9 response.output_text.delta {"content_index":0,"delta":"Answer","item_id":"msg_1","logprobs":[],"output_index":1}
10 response.output_text.delta {"content_index":0,"delta":" 42","item_id":"msg_1","logprobs":[],"output_index":1}
11 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":1,"text":"Answer 42"}
12 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"Answer 42","type":"output_text"}}
13 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"Answer 42","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":1}
14 response.completed {"response":{"output":[{"encrypted_content":"Let me think.","id":"rs_ID","summary":[{"text":"Let me think.","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"Answer 42","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"thinking only": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":0}
3 response.reasoning_summary_text.delta {"delta":"a","item_id":"rs_ID","output_index":0,"summary_index":0}
4 response.reasoning_summary_text.delta {"delta":"b","item_id":"rs_ID","output_index":0,"summary_index":0}
5 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":0,"summary_index":0,"text":"ab"}
6 response.output_item.done {"item":{"encrypted_content":"ab","id":"rs_ID","summary":[{"text":"ab","type":"summary_text"}],"type":"reasoning"},"output_index":0}
7 response.completed {"response":{"output":[{"encrypted_content":"ab","id":"rs_ID","summary":[{"text":"ab","type":"summary_text"}],"type":"reasoning"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"thinking and content in same chunk": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":0}
3 response.reasoning_summary_text.delta {"delta":"t1","item_id":"rs_ID","output_index":0,"summary_index":0}
4 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":0,"summary_index":0,"text":"t1"}
5 response.output_item.done {"item":{"encrypted_content":"t1","id":"rs_ID","summary":[{"text":"t1","type":"summary_text"}],"type":"reasoning"},"output_index":0}
6 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":1}
7 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
8 response.output_text.delta {"content_index":0,"delta":"x","item_id":"msg_1","logprobs":[],"output_index":1}
9 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":1,"text":"x"}
10 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"x","type":"output_text"}}
11 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"x","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":1}
12 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":2}
13 response.reasoning_summary_text.delta {"delta":"t2","item_id":"rs_ID","output_index":2,"summary_index":0}
14 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":2,"summary_index":0,"text":"t2"}
15 response.output_item.done {"item":{"encrypted_content":"t2","id":"rs_ID","summary":[{"text":"t2","type":"summary_text"}],"type":"reasoning"},"output_index":2}
16 response.output_item.added {"item":{"content":[],"id":"msg_1_2","role":"assistant","status":"in_progress","type":"message"},"output_index":3}
17 response.content_part.added {"content_index":0,"item_id":"msg_1_2","output_index":3,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
18 response.output_text.delta {"content_index":0,"delta":"y","item_id":"msg_1_2","logprobs":[],"output_index":3}
19 response.output_text.done {"content_index":0,"item_id":"msg_1_2","logprobs":[],"output_index":3,"text":"y"}
20 response.content_part.done {"content_index":0,"item_id":"msg_1_2","output_index":3,"part":{"annotations":[],"logprobs":[],"text":"y","type":"output_text"}}
21 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"y","type":"output_text"}],"id":"msg_1_2","role":"assistant","status":"completed","type":"message"},"output_index":3}
22 response.completed {"response":{"output":[{"encrypted_content":"t1","id":"rs_ID","summary":[{"text":"t1","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"x","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},{"encrypted_content":"t2","id":"rs_ID","summary":[{"text":"t2","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"y","type":"output_text"}],"id":"msg_1_2","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"content then thinking again": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":0}
3 response.reasoning_summary_text.delta {"delta":"t1","item_id":"rs_ID","output_index":0,"summary_index":0}
4 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":0,"summary_index":0,"text":"t1"}
5 response.output_item.done {"item":{"encrypted_content":"t1","id":"rs_ID","summary":[{"text":"t1","type":"summary_text"}],"type":"reasoning"},"output_index":0}
6 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":1}
7 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
8 response.output_text.delta {"content_index":0,"delta":"A","item_id":"msg_1","logprobs":[],"output_index":1}
9 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":1,"text":"A"}
10 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"A","type":"output_text"}}
11 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"A","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":1}
12 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":2}
13 response.reasoning_summary_text.delta {"delta":"t2","item_id":"rs_ID","output_index":2,"summary_index":0}
14 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":2,"summary_index":0,"text":"t2"}
15 response.output_item.done {"item":{"encrypted_content":"t2","id":"rs_ID","summary":[{"text":"t2","type":"summary_text"}],"type":"reasoning"},"output_index":2}
16 response.output_item.added {"item":{"content":[],"id":"msg_1_2","role":"assistant","status":"in_progress","type":"message"},"output_index":3}
17 response.content_part.added {"content_index":0,"item_id":"msg_1_2","output_index":3,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
18 response.output_text.delta {"content_index":0,"delta":"B","item_id":"msg_1_2","logprobs":[],"output_index":3}
19 response.output_text.done {"content_index":0,"item_id":"msg_1_2","logprobs":[],"output_index":3,"text":"B"}
20 response.content_part.done {"content_index":0,"item_id":"msg_1_2","output_index":3,"part":{"annotations":[],"logprobs":[],"text":"B","type":"output_text"}}
21 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"B","type":"output_text"}],"id":"msg_1_2","role":"assistant","status":"completed","type":"message"},"output_index":3}
22 response.completed {"response":{"output":[{"encrypted_content":"t1","id":"rs_ID","summary":[{"text":"t1","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"A","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},{"encrypted_content":"t2","id":"rs_ID","summary":[{"text":"t2","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"B","type":"output_text"}],"id":"msg_1_2","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"empty chunks": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":0}
3 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
4 response.output_text.delta {"content_index":0,"delta":"a","item_id":"msg_1","logprobs":[],"output_index":0}
5 response.output_text.delta {"content_index":0,"delta":"b","item_id":"msg_1","logprobs":[],"output_index":0}
6 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":0,"text":"ab"}
7 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"ab","type":"output_text"}}
8 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"ab","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":0}
9 response.completed {"response":{"output":[{"content":[{"annotations":[],"logprobs":[],"text":"ab","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"only empty chunks": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.completed {"response":{"output":[],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"done with no chunks before": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.completed {"response":{"output":[],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"tool call after thinking and content": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":0}
3 response.reasoning_summary_text.delta {"delta":"plan","item_id":"rs_ID","output_index":0,"summary_index":0}
4 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":0,"summary_index":0,"text":"plan"}
5 response.output_item.done {"item":{"encrypted_content":"plan","id":"rs_ID","summary":[{"text":"plan","type":"summary_text"}],"type":"reasoning"},"output_index":0}
6 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":1}
7 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
8 response.output_text.delta {"content_index":0,"delta":"Calling tool. ","item_id":"msg_1","logprobs":[],"output_index":1}
9 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":1,"text":"Calling tool. "}
10 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"Calling tool. ","type":"output_text"}}
11 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"Calling tool. ","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":1}
12 response.output_item.added {"item":{"arguments":"","call_id":"call_1","id":"fc_ID_0","name":"get_weather","status":"in_progress","type":"function_call"},"output_index":2}
13 response.function_call_arguments.delta {"delta":"{\"city\":\"Paris\"}","item_id":"fc_ID_0","output_index":2}
14 response.function_call_arguments.done {"arguments":"{\"city\":\"Paris\"}","item_id":"fc_ID_0","output_index":2}
15 response.output_item.done {"item":{"arguments":"{\"city\":\"Paris\"}","call_id":"call_1","id":"fc_ID_0","name":"get_weather","status":"completed","type":"function_call"},"output_index":2}
16 response.output_item.added {"item":{"content":[],"id":"msg_1_2","role":"assistant","status":"in_progress","type":"message"},"output_index":3}
17 response.content_part.added {"content_index":0,"item_id":"msg_1_2","output_index":3,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
18 response.output_text.delta {"content_index":0,"delta":"ignored after tool call","item_id":"msg_1_2","logprobs":[],"output_index":3}
19 response.output_text.done {"content_index":0,"item_id":"msg_1_2","logprobs":[],"output_index":3,"text":"ignored after tool call"}
20 response.content_part.done {"content_index":0,"item_id":"msg_1_2","output_index":3,"part":{"annotations":[],"logprobs":[],"text":"ignored after tool call","type":"output_text"}}
21 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"ignored after tool call","type":"output_text"}],"id":"msg_1_2","role":"assistant","status":"completed","type":"message"},"output_index":3}
22 response.completed {"response":{"output":[{"encrypted_content":"plan","id":"rs_ID","summary":[{"text":"plan","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"Calling tool. ","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},{"arguments":"{\"city\":\"Paris\"}","call_id":"call_1","id":"fc_ID_0","name":"get_weather","status":"completed","type":"function_call"},{"content":[{"annotations":[],"logprobs":[],"text":"ignored after tool call","type":"output_text"}],"id":"msg_1_2","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"two tool calls in one chunk": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"arguments":"","call_id":"call_a","id":"fc_ID_0","name":"f","status":"in_progress","type":"function_call"},"output_index":0}
3 response.function_call_arguments.delta {"delta":"{\"x\":1}","item_id":"fc_ID_0","output_index":0}
4 response.function_call_arguments.done {"arguments":"{\"x\":1}","item_id":"fc_ID_0","output_index":0}
5 response.output_item.done {"item":{"arguments":"{\"x\":1}","call_id":"call_a","id":"fc_ID_0","name":"f","status":"completed","type":"function_call"},"output_index":0}
6 response.output_item.added {"item":{"arguments":"","call_id":"call_b","id":"fc_ID_1","name":"g","status":"in_progress","type":"function_call"},"output_index":1}
7 response.function_call_arguments.delta {"delta":"{\"y\":\"z\"}","item_id":"fc_ID_1","output_index":1}
8 response.function_call_arguments.done {"arguments":"{\"y\":\"z\"}","item_id":"fc_ID_1","output_index":1}
9 response.output_item.done {"item":{"arguments":"{\"y\":\"z\"}","call_id":"call_b","id":"fc_ID_1","name":"g","status":"completed","type":"function_call"},"output_index":1}
10 response.completed {"response":{"output":[{"arguments":"{\"x\":1}","call_id":"call_a","id":"fc_ID_0","name":"f","status":"completed","type":"function_call"},{"arguments":"{\"y\":\"z\"}","call_id":"call_b","id":"fc_ID_1","name":"g","status":"completed","type":"function_call"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"tool call then tool call in separate chunks": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"arguments":"","call_id":"call_a","id":"fc_ID_0","name":"f","status":"in_progress","type":"function_call"},"output_index":0}
3 response.function_call_arguments.delta {"delta":"{\"x\":1}","item_id":"fc_ID_0","output_index":0}
4 response.function_call_arguments.done {"arguments":"{\"x\":1}","item_id":"fc_ID_0","output_index":0}
5 response.output_item.done {"item":{"arguments":"{\"x\":1}","call_id":"call_a","id":"fc_ID_0","name":"f","status":"completed","type":"function_call"},"output_index":0}
6 response.output_item.added {"item":{"arguments":"","call_id":"call_b","id":"fc_ID_0","name":"g","status":"in_progress","type":"function_call"},"output_index":1}
7 response.function_call_arguments.delta {"delta":"{\"y\":2}","item_id":"fc_ID_0","output_index":1}
8 response.function_call_arguments.done {"arguments":"{\"y\":2}","item_id":"fc_ID_0","output_index":1}
9 response.output_item.done {"item":{"arguments":"{\"y\":2}","call_id":"call_b","id":"fc_ID_0","name":"g","status":"completed","type":"function_call"},"output_index":1}
10 response.completed {"response":{"output":[{"arguments":"{\"x\":1}","call_id":"call_a","id":"fc_ID_0","name":"f","status":"completed","type":"function_call"},{"arguments":"{\"y\":2}","call_id":"call_b","id":"fc_ID_0","name":"g","status":"completed","type":"function_call"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"multibyte rune split across chunks": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":0}
3 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
4 response.output_text.delta {"content_index":0,"delta":"hi �","item_id":"msg_1","logprobs":[],"output_index":0}
5 response.output_text.delta {"content_index":0,"delta":"�","item_id":"msg_1","logprobs":[],"output_index":0}
6 response.output_text.delta {"content_index":0,"delta":"� �","item_id":"msg_1","logprobs":[],"output_index":0}
7 response.output_text.delta {"content_index":0,"delta":"�!","item_id":"msg_1","logprobs":[],"output_index":0}
8 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":0,"text":"hi 世 é!"}
9 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"hi 世 é!","type":"output_text"}}
10 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"hi 世 é!","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":0}
11 response.completed {"response":{"output":[{"content":[{"annotations":[],"logprobs":[],"text":"hi 世 é!","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"multibyte rune split across thinking chunks": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"id":"rs_ID","summary":[],"type":"reasoning"},"output_index":0}
3 response.reasoning_summary_text.delta {"delta":"��","item_id":"rs_ID","output_index":0,"summary_index":0}
4 response.reasoning_summary_text.delta {"delta":"�","item_id":"rs_ID","output_index":0,"summary_index":0}
5 response.reasoning_summary_text.done {"item_id":"rs_ID","output_index":0,"summary_index":0,"text":"世"}
6 response.output_item.done {"item":{"encrypted_content":"世","id":"rs_ID","summary":[{"text":"世","type":"summary_text"}],"type":"reasoning"},"output_index":0}
7 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":1}
8 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
9 response.output_text.delta {"content_index":0,"delta":"ok","item_id":"msg_1","logprobs":[],"output_index":1}
10 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":1,"text":"ok"}
11 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":1,"part":{"annotations":[],"logprobs":[],"text":"ok","type":"output_text"}}
12 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"ok","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":1}
13 response.completed {"response":{"output":[{"encrypted_content":"世","id":"rs_ID","summary":[{"text":"世","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[],"logprobs":[],"text":"ok","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"chunks after done are ignored": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":0}
3 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
4 response.output_text.delta {"content_index":0,"delta":"a","item_id":"msg_1","logprobs":[],"output_index":0}
5 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":0,"text":"a"}
6 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"a","type":"output_text"}}
7 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"a","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":0}
8 response.completed {"response":{"output":[{"content":[{"annotations":[],"logprobs":[],"text":"a","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":12}}}`,
	"done metrics and cache count": `0 response.created {"response":{"output":[],"status":"in_progress","usage":null}}
1 response.in_progress {"response":{"output":[],"status":"in_progress","usage":null}}
2 response.output_item.added {"item":{"content":[],"id":"msg_1","role":"assistant","status":"in_progress","type":"message"},"output_index":0}
3 response.content_part.added {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"","type":"output_text"}}
4 response.output_text.delta {"content_index":0,"delta":"a","item_id":"msg_1","logprobs":[],"output_index":0}
5 response.output_text.done {"content_index":0,"item_id":"msg_1","logprobs":[],"output_index":0,"text":"a"}
6 response.content_part.done {"content_index":0,"item_id":"msg_1","output_index":0,"part":{"annotations":[],"logprobs":[],"text":"a","type":"output_text"}}
7 response.output_item.done {"item":{"content":[{"annotations":[],"logprobs":[],"text":"a","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},"output_index":0}
8 response.completed {"response":{"output":[{"content":[{"annotations":[],"logprobs":[],"text":"a","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}],"status":"completed","usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":64},"output_tokens":20,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":120}}}`,
}
