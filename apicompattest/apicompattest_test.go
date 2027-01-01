package apicompattest

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func sse(events ...any) []byte {
	var out strings.Builder
	for i := 0; i < len(events); i += 2 {
		data, err := json.Marshal(events[i+1])
		if err != nil {
			panic(err)
		}
		if name := events[i].(string); name != "" {
			fmt.Fprintf(&out, "event: %s\n", name)
		}
		fmt.Fprintf(&out, "data: %s\n\n", data)
	}
	return []byte(out.String())
}

func stream(body []byte) Response {
	return Response{Status: 200, ContentType: "text/event-stream", Body: body}
}

type m = map[string]any

func anthropicEvent(name string, fields m) (string, m) {
	fields["type"] = name
	return name, fields
}

// anthropicStream is text_thinking, with the given index for the thinking block.
func anthropicStream(thinkingIndex int, closeText bool) []byte {
	var events []any
	add := func(name string, fields m) {
		n, f := anthropicEvent(name, fields)
		events = append(events, n, f)
	}
	add("message_start", m{"message": m{"id": "msg_1", "role": "assistant", "content": []any{}}})
	add("content_block_start", m{"index": 0, "content_block": m{"type": "text", "text": ""}})
	add("content_block_delta", m{"index": 0, "delta": m{"type": "text_delta", "text": "text 1, "}})
	add("content_block_delta", m{"index": 0, "delta": m{"type": "text_delta", "text": "part 2. "}})
	if closeText {
		add("content_block_stop", m{"index": 0})
	}
	add("content_block_start", m{"index": thinkingIndex, "content_block": m{"type": "thinking", "thinking": ""}})
	add("content_block_delta", m{"index": thinkingIndex, "delta": m{"type": "thinking_delta", "thinking": "thought 1, "}})
	add("content_block_delta", m{"index": thinkingIndex, "delta": m{"type": "thinking_delta", "thinking": "part 2. "}})
	add("content_block_stop", m{"index": thinkingIndex})
	add("message_delta", m{"delta": m{"stop_reason": "end_turn"}})
	add("message_stop", m{})
	return sse(events...)
}

func TestAnthropicStream(t *testing.T) {
	s := New("text_thinking", Stop, Text, Thinking)

	if err := AnthropicMessages.Check(s, true, stream(anthropicStream(1, true))); err != nil {
		t.Errorf("valid stream rejected: %v", err)
	}

	// #17101: the thinking block reused the open text block's index.
	err := AnthropicMessages.Check(s, true, stream(anthropicStream(0, false)))
	if err == nil || !strings.Contains(err.Error(), "block index 0 is already used") {
		t.Errorf("overlapping block indexes not reported, got: %v", err)
	}
}

func TestAnthropicStreamDroppedThinking(t *testing.T) {
	// #19109: thinking after text never reached the client.
	s := New("thinking_text_thinking", Stop, Thinking, Text, Thinking)
	var events []any
	add := func(name string, fields m) {
		n, f := anthropicEvent(name, fields)
		events = append(events, n, f)
	}
	add("message_start", m{"message": m{"id": "msg_1"}})
	add("content_block_start", m{"index": 0, "content_block": m{"type": "thinking"}})
	add("content_block_delta", m{"index": 0, "delta": m{"type": "thinking_delta", "thinking": "thought 1, part 2. "}})
	add("content_block_stop", m{"index": 0})
	add("content_block_start", m{"index": 1, "content_block": m{"type": "text"}})
	add("content_block_delta", m{"index": 1, "delta": m{"type": "text_delta", "text": "text 1, part 2. "}})
	add("content_block_stop", m{"index": 1})
	add("message_delta", m{"delta": m{"stop_reason": "end_turn"}})
	add("message_stop", m{})

	err := AnthropicMessages.Check(s, true, stream(sse(events...)))
	if err == nil || !strings.Contains(err.Error(), "thinking") {
		t.Errorf("dropped thinking not reported, got: %v", err)
	}
}

func responsesEvent(seq *int, name string, fields m) []any {
	fields["type"] = name
	fields["sequence_number"] = *seq
	*seq++
	return []any{name, fields}
}

func TestResponsesStreamOverlappingItems(t *testing.T) {
	// #19958: reasoning after text was added at the open message's index.
	s := New("text_thinking", Stop, Text, Thinking)
	seq := 0
	var events []any
	add := func(name string, fields m) { events = append(events, responsesEvent(&seq, name, fields)...) }
	response := func(status string, output []any) m {
		return m{"id": "resp_1", "created_at": 1, "status": status, "output": output}
	}
	message := m{"id": "msg_1", "type": "message", "content": []any{m{"type": "output_text", "text": "text 1, part 2. "}}}
	reasoning := m{"id": "rs_1", "type": "reasoning", "summary": []any{m{"type": "summary_text", "text": "thought 1, part 2. "}}}

	add("response.created", m{"response": response("in_progress", []any{})})
	add("response.output_item.added", m{"output_index": 0, "item": m{"id": "msg_1", "type": "message"}})
	add("response.output_text.delta", m{"output_index": 0, "item_id": "msg_1", "delta": "text 1, part 2. "})
	add("response.output_item.added", m{"output_index": 0, "item": m{"id": "rs_1", "type": "reasoning"}})
	add("response.reasoning_summary_text.delta", m{"output_index": 0, "item_id": "rs_1", "delta": "thought 1, part 2. "})
	add("response.output_item.done", m{"output_index": 0, "item": reasoning})
	add("response.output_item.done", m{"output_index": 1, "item": message})
	add("response.completed", m{"response": response("completed", []any{reasoning, message})})

	err := Responses.Check(s, true, stream(sse(events...)))
	if err == nil || !strings.Contains(err.Error(), "output_index 0 is already used by item msg_1") {
		t.Errorf("overlapping output indexes not reported, got: %v", err)
	}
}

func TestResponsesStreamCreatedAtChanges(t *testing.T) {
	// #19105: created_at changed between response.created and response.completed.
	s := New("empty", Stop)
	seq := 0
	var events []any
	events = append(events, responsesEvent(&seq, "response.created", m{"response": m{"id": "resp_1", "created_at": 1}})...)
	events = append(events, responsesEvent(&seq, "response.completed", m{"response": m{"id": "resp_1", "created_at": 2, "output": []any{}}})...)

	err := Responses.Check(s, true, stream(sse(events...)))
	if err == nil || !strings.Contains(err.Error(), "created_at 2") {
		t.Errorf("changed created_at not reported, got: %v", err)
	}
}

func TestResponsesStreamToolCall(t *testing.T) {
	scenario := New("tool", Stop, ToolCall)
	const arguments = `{"location":"City 1"}`
	toolCall := func(args string) m {
		return m{"id": "fc_1", "type": "function_call", "name": "get_weather", "arguments": args}
	}
	tests := []struct {
		name           string
		deltas         []string
		omitAddedIndex bool
		wantError      string
	}{
		{name: "split arguments", deltas: []string{`{"location":`, `"City 1"}`}},
		{name: "incorrect arguments", deltas: []string{`{"location":"City 2"}`}, wantError: "streamed deltas: tool call"},
		{name: "missing index", deltas: []string{arguments}, omitAddedIndex: true, wantError: "missing or invalid output_index"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			seq := 0
			var events []any
			add := func(name string, fields m) {
				events = append(events, responsesEvent(&seq, name, fields)...)
			}
			added := m{"item": toolCall("")}
			if !tt.omitAddedIndex {
				added["output_index"] = 0
			}
			add("response.created", m{"response": m{"id": "resp_1", "created_at": 1}})
			add("response.output_item.added", added)
			for _, delta := range tt.deltas {
				add("response.function_call_arguments.delta", m{"output_index": 0, "item_id": "fc_1", "delta": delta})
			}
			add("response.function_call_arguments.done", m{"output_index": 0, "item_id": "fc_1", "arguments": arguments})
			add("response.output_item.done", m{"output_index": 0, "item": toolCall(arguments)})
			add("response.completed", m{"response": m{"id": "resp_1", "created_at": 1, "output": []any{toolCall(arguments)}}})

			err := Responses.Check(scenario, true, stream(sse(events...)))
			switch {
			case tt.wantError == "" && err != nil:
				t.Errorf("valid stream rejected: %v", err)
			case tt.wantError != "" && (err == nil || !strings.Contains(err.Error(), tt.wantError)):
				t.Errorf("got %v, want error containing %q", err, tt.wantError)
			}
		})
	}
}

func TestResponsesStreamToolCallArgumentsDone(t *testing.T) {
	scenario := New("two_tools", Stop, ToolCall, ToolCall)
	const weather = `{"location":"City 1"}`
	const clock = `{"timezone":"Zone 2"}`
	for _, tt := range []struct {
		name      string
		arguments any
		wantError bool
	}{
		{"equivalent JSON", ` { "location" : "City \u0031" } `, false},
		{"conflicting arguments", `{"location":"City 2"}`, true},
		{"other call's arguments", clock, true},
		{"invalid JSON", `{"location":`, true},
		{"not a string", m{"location": "City 1"}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			seq := 0
			var events []any
			add := func(name string, fields m) { events = append(events, responsesEvent(&seq, name, fields)...) }
			first := m{"id": "fc_1", "type": "function_call", "name": "get_weather", "arguments": weather}
			second := m{"id": "fc_2", "type": "function_call", "name": "get_time", "arguments": clock}
			add("response.created", m{"response": m{"id": "resp_1", "created_at": 1}})
			for i, item := range []m{first, second} {
				add("response.output_item.added", m{"output_index": i, "item": m{"id": item["id"], "type": "function_call", "name": item["name"], "arguments": ""}})
				add("response.function_call_arguments.delta", m{"output_index": i, "item_id": item["id"], "delta": item["arguments"]})
			}
			// The second call finishes its arguments first. Only the first call's done payload varies.
			add("response.function_call_arguments.done", m{"output_index": 1, "item_id": "fc_2", "arguments": clock})
			add("response.function_call_arguments.done", m{"output_index": 0, "item_id": "fc_1", "arguments": tt.arguments})
			add("response.output_item.done", m{"output_index": 0, "item": first})
			add("response.output_item.done", m{"output_index": 1, "item": second})
			add("response.completed", m{"response": m{"id": "resp_1", "created_at": 1, "output": []any{first, second}}})

			err := Responses.Check(scenario, true, stream(sse(events...)))
			if tt.wantError {
				if err == nil || !strings.Contains(err.Error(), "response.function_call_arguments.done") {
					t.Errorf("expected arguments.done error, got %v", err)
				}
			} else if err != nil {
				t.Errorf("valid stream rejected: %v", err)
			}
		})
	}
}

func chatChunk(delta m, finish any) m {
	return m{"id": "chatcmpl_1", "object": "chat.completion.chunk", "created": 1, "choices": []any{m{"index": 0, "delta": delta, "finish_reason": finish}}}
}

func TestChatStreamToolCallIndexes(t *testing.T) {
	s := New("two_tools", Stop, ToolCall, ToolCall)
	toolCall := func(index int, id, name, args string) m {
		return m{"tool_calls": []any{m{"index": index, "id": id, "type": "function", "function": m{"name": name, "arguments": args}}}}
	}
	body := func(secondIndex int) []byte {
		return append(sse(
			"", chatChunk(toolCall(0, "call_1", "get_weather", `{"location":"City 1"}`), nil),
			"", chatChunk(toolCall(secondIndex, "call_2", "get_time", `{"timezone":"Zone 2"}`), nil),
			"", chatChunk(m{}, "tool_calls"),
		), "data: [DONE]\n\n"...)
	}

	if err := ChatCompletions.Check(s, true, stream(body(1))); err != nil {
		t.Errorf("valid stream rejected: %v", err)
	}

	// #15457: every tool call had index 0.
	err := ChatCompletions.Check(s, true, stream(body(0)))
	if err == nil || !strings.Contains(err.Error(), "reuses index 0") {
		t.Errorf("reused tool call index not reported, got: %v", err)
	}
}

func TestChatStreamErrorAfterFirstChunk(t *testing.T) {
	// #18953: the failure became a blank chunk and the stream just ended.
	s := New("text_error", Error, Text)
	body := sse(
		"", chatChunk(m{"role": "assistant", "content": "text 1, "}, nil),
		"", chatChunk(m{"content": "part 2. "}, nil),
		"", m{"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "", "choices": []any{m{"index": 0, "delta": m{}}}},
	)
	err := ChatCompletions.Check(s, true, stream(body))
	if err == nil || !strings.Contains(err.Error(), "no error chunk") || !strings.Contains(err.Error(), "[DONE]") {
		t.Errorf("silently truncated stream not reported, got: %v", err)
	}
}

func TestNonStreamingError(t *testing.T) {
	s := New("text_error", Error, Text)
	for _, f := range Formats() {
		t.Run(f.Name, func(t *testing.T) {
			body, _ := json.Marshal(m{"type": "error", "error": m{"type": "api_error", "message": ErrorMessage}})
			if err := f.Check(s, false, Response{Status: 500, ContentType: "application/json", Body: body}); err != nil {
				t.Errorf("valid error rejected: %v", err)
			}
			if err := f.Check(s, false, Response{Status: 200, ContentType: "application/json", Body: []byte("{}")}); err == nil {
				t.Error("success response to a failed request not reported")
			}
		})
	}
}

func TestParseSSETruncated(t *testing.T) {
	if _, complete := parseSSE([]byte("event: a\ndata: {}\n\nevent: b\ndata: {")); complete {
		t.Error("cut-off stream reported as complete")
	}
	events, complete := parseSSE([]byte("event: a\r\ndata: {}\r\n\r\ndata: [DONE]\n\n"))
	if !complete || len(events) != 2 || events[0].Name != "a" || events[1].Data != "[DONE]" {
		t.Errorf("got %+v, complete=%t", events, complete)
	}
}

func TestScenarios(t *testing.T) {
	if got := len(Generate(1)); got != 9 {
		t.Errorf("Generate(1) returned %d scenarios, want 9", got)
	}

	names := map[string]bool{}
	for _, s := range Scenarios() {
		if names[s.Name] {
			t.Errorf("duplicate scenario name %q", s.Name)
		}
		names[s.Name] = true
		if s.Ending == Error && len(s.Stream()) == 0 {
			t.Errorf("%s: fails before the first chunk", s.Name)
		}
	}

	s := New("thinking_tool", Stop, Thinking, ToolCall)
	want := Output{
		Thinking:  "thought 1, part 2. ",
		ToolCalls: []Call{{Name: "get_weather", Arguments: `{"location":"City 1"}`}},
	}
	if got := s.Want(); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("Want() = %+v, want %+v", got, want)
	}
	final := s.Final()
	if final.Message.Thinking != want.Thinking || len(final.Message.ToolCalls) != 1 || !final.Done {
		t.Errorf("Final() = %+v", final)
	}
}

func TestMergedChunking(t *testing.T) {
	type chunk struct {
		thinking, text string
		calls          int
	}
	chunks := func(s Scenario) []chunk {
		var got []chunk
		for _, response := range s.Stream() {
			if !response.Done {
				got = append(got, chunk{response.Message.Thinking, response.Message.Content, len(response.Message.ToolCalls)})
			}
		}
		return got
	}

	tests := []struct {
		s    Scenario
		want []chunk
	}{
		{
			// The end of the thinking shares a chunk with the start of the text.
			merged(New("thinking_text", Stop, Thinking, Text)),
			[]chunk{{"thought 1, ", "", 0}, {"part 2. ", "text 1, ", 0}, {"", "part 2. ", 0}},
		},
		{
			// Text before tool calls, and back-to-back calls, share a chunk.
			merged(New("text_tool_tool", Stop, Text, ToolCall, ToolCall)),
			[]chunk{{"", "text 1, ", 0}, {"", "part 2. ", 2}},
		},
		{
			// Thinking after text cannot share a chunk without changing the order.
			merged(New("text_thinking", Stop, Text, Thinking)),
			[]chunk{{"", "text 1, ", 0}, {"", "part 2. ", 0}, {"thought 1, ", "", 0}, {"part 2. ", "", 0}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.s.Name, func(t *testing.T) {
			if got := chunks(tt.s); fmt.Sprint(got) != fmt.Sprint(tt.want) {
				t.Errorf("chunks %+v, want %+v", got, tt.want)
			}
			separate := tt.s
			separate.Chunking = Separate
			if fmt.Sprint(tt.s.Final().Message) != fmt.Sprint(separate.Final().Message) {
				t.Errorf("merged final %+v, separate final %+v", tt.s.Final().Message, separate.Final().Message)
			}
		})
	}

	if s := New("text_thinking", Stop, Text, Thinking); s.canMerge() {
		t.Error("text followed by thinking reported as mergeable")
	}
}
