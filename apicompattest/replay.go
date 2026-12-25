package apicompattest

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	firstPrompt = "Hi"
	followUp    = "What next?"
)

// Replay builds the next request from the client's view of a completed stream.
// Use the actual blocks, arguments and call IDs from the wire. The scenario is
// the independent expectation for what should reach the model on the next turn.
func (f Format) Replay(s Scenario, body []byte) ([]byte, error) {
	var problems problemList
	req, ok := decodeObject(&problems, "request", f.Request(false))
	if !ok {
		return nil, problems.err()
	}
	user := map[string]any{"role": "user", "content": followUp}
	messages := asArray(req["messages"])
	switch f.Name {
	case AnthropicMessages.Name:
		var content, results []any
		for _, block := range checkAnthropicStream(&problems, s, body) {
			b := block.start
			switch block.kind {
			case Text:
				b["text"] = block.text.String()
			case Thinking:
				b["thinking"] = block.text.String()
			case ToolCall:
				if block.sawDelta {
					b["input"] = json.RawMessage(block.partialInput.String())
				}
				id := asString(b["id"])
				results = append(results, map[string]any{"type": "tool_result", "tool_use_id": id, "content": "result for " + id})
			}
			content = append(content, b)
		}
		// Tool results must come before any text in the next user message.
		slices.Reverse(results)
		user["content"] = append(results, map[string]any{"type": "text", "text": followUp})
		req["messages"] = append(messages, map[string]any{"role": "assistant", "content": content}, user)
	case ChatCompletions.Name:
		output, calls := checkChatStream(&problems, s, body)
		assistant := map[string]any{"role": "assistant", "content": output.Text, "reasoning": output.Thinking}
		var tools []any
		for _, call := range calls {
			tools = append(tools, map[string]any{
				"type":     "function",
				"id":       call.id,
				"function": map[string]any{"name": call.name, "arguments": call.arguments.String()},
			})
		}
		if len(tools) > 0 {
			assistant["tool_calls"] = tools
		}
		messages = append(messages, assistant)
		for _, call := range slices.Backward(calls) {
			messages = append(messages, map[string]any{"role": "tool", "tool_call_id": call.id, "content": "result for " + call.id})
		}
		req["messages"] = append(messages, user)
	case Responses.Name:
		output := checkResponsesStream(&problems, s, body)
		input := []any{map[string]any{"role": "user", "content": req["input"]}}
		input = append(input, output...)
		for _, v := range slices.Backward(output) {
			if item := asObject(v); item["type"] == "function_call" {
				id := asString(item["call_id"])
				input = append(input, map[string]any{"type": "function_call_output", "call_id": id, "output": "result for " + id})
			}
		}
		req["input"] = append(input, user)
	default:
		return nil, fmt.Errorf("unknown format %q", f.Name)
	}
	if err := problems.err(); err != nil {
		return nil, err
	}
	return json.Marshal(req)
}

// CheckReplay checks the native history after the middleware converted the next request.
func (f Format) CheckReplay(s Scenario, messages []api.Message) error {
	if len(messages) < 3 || messages[0].Role != "user" || messages[0].Content != firstPrompt ||
		messages[len(messages)-1].Role != "user" || messages[len(messages)-1].Content != followUp {
		return fmt.Errorf("expected user messages around the replayed turn, got %v", messages)
	}
	var problems problemList
	var got Output
	var callIDs []string

	turn := messages[1 : len(messages)-1]
	// Only Responses can represent one reply as multiple assistant messages.
	var assistants int
	for assistants < len(turn) && turn[assistants].Role == "assistant" {
		msg := turn[assistants]
		got.Text += msg.Content
		got.Thinking += msg.Thinking
		for _, call := range msg.ToolCalls {
			callIDs = append(callIDs, call.ID)
			got.ToolCalls = append(got.ToolCalls, newCall(&problems, call.Function.Name, call.Function.Arguments.String()))
		}
		assistants++
	}
	if assistants == 0 || (f.Name != Responses.Name && assistants != 1) {
		problems.add("replayed a single turn as %d assistant messages", assistants)
	}
	results := turn[assistants:]

	want := s.Want()
	var wantIDs []string
	for _, seg := range s.Segments {
		if seg.Kind == ToolCall {
			wantIDs = append(wantIDs, seg.Call.ID)
		}
	}
	if f.Name == Responses.Name {
		// Merged items may have a newline between them. Keep whitespace
		// inside each item significant.
		got.Text = removeItemSeparators(s, Text, got.Text)
		got.Thinking = removeItemSeparators(s, Thinking, got.Thinking)
	}
	compareOutput(&problems, "replayed assistant", want, got)
	if !slices.Equal(callIDs, wantIDs) {
		problems.add("tool call IDs %q, want %q", callIDs, wantIDs)
	}

	// The client answered in reverse order so pairing by position cannot pass.
	if len(results) != len(wantIDs) {
		problems.add("got %d tool results, want %d", len(results), len(wantIDs))
		return problems.err()
	}
	for i, msg := range results {
		call := len(wantIDs) - 1 - i
		id := wantIDs[call]
		if msg.Role != "tool" || msg.ToolCallID != id || msg.Content != "result for "+id {
			problems.add("tool result %d: got %+v, want result for %s", i, msg, id)
		}
		if f.Name == ChatCompletions.Name && msg.ToolName != want.ToolCalls[call].Name {
			problems.add("tool result %d: name %q, want %q", i, msg.ToolName, want.ToolCalls[call].Name)
		}
	}
	return problems.err()
}

func removeItemSeparators(s Scenario, kind Kind, got string) string {
	var parts []string
	for _, seg := range s.Segments {
		if seg.Kind == kind {
			parts = append(parts, strings.Join(seg.Chunks, ""))
		}
	}
	if got == strings.Join(parts, "\n") {
		return strings.Join(parts, "")
	}
	return got
}
