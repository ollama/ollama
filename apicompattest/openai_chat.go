package apicompattest

import (
	"encoding/json"
	"fmt"
	"strings"
)

var ChatCompletions = Format{
	Name:    "openai_chat_completions",
	Path:    "/v1/chat/completions",
	Request: chatRequest,
	Check:   checkChat,
}

func chatRequest(stream bool) []byte {
	body, err := json.Marshal(map[string]any{
		"model":    Model,
		"stream":   stream,
		"messages": []any{map[string]any{"role": "user", "content": firstPrompt}},
		"tools": []any{
			map[string]any{"type": "function", "function": map[string]any{"name": "get_weather", "description": "Get the weather", "parameters": schema("location")}},
			map[string]any{"type": "function", "function": map[string]any{"name": "get_time", "description": "Get the time", "parameters": schema("timezone")}},
		},
	})
	if err != nil {
		panic(err)
	}
	return body
}

func chatFinishReason(scenario Scenario) string {
	switch {
	case scenario.Ending == Length:
		return "length"
	case scenario.Has(ToolCall):
		return "tool_calls"
	default:
		return "stop"
	}
}

func checkChat(scenario Scenario, stream bool, resp Response) error {
	var problems problemList
	if !checkStatus(&problems, scenario, stream, resp, errorMessageOf) {
		return problems.err()
	}
	if stream {
		checkChatStream(&problems, scenario, resp.Body)
	} else {
		checkChatCompletion(&problems, scenario, resp.Body)
	}
	return problems.err()
}

type chatToolCall struct {
	id, name  string
	arguments strings.Builder
}

func checkChatStream(problems *problemList, scenario Scenario, body []byte) (Output, []*chatToolCall) {
	events, complete := parseSSE(body)
	if !complete {
		problems.add("stream ends partway through an event")
	}
	if len(events) == 0 || events[len(events)-1].Data != "[DONE]" {
		problems.add("stream does not end with data: [DONE]")
	}

	var (
		id            string
		created       json.Number
		text          strings.Builder
		thinking      strings.Builder
		calls         []*chatToolCall
		byIndex       = map[int]*chatToolCall{}
		finishReasons []string
		errorMessage  string
		errorAt       = -1
	)
	for i, ev := range events {
		where := fmt.Sprintf("chunk %d", i)
		if ev.Name != "" {
			problems.add("%s: has event name %q; chat completion chunks are data-only", where, ev.Name)
		}
		if ev.Data == "[DONE]" {
			if i != len(events)-1 {
				problems.add("%s: [DONE] before the end of the stream", where)
			}
			continue
		}
		if errorAt != -1 {
			problems.add("%s: sent after the error chunk", where)
		}
		data, ok := decodeObject(problems, where, []byte(ev.Data))
		if !ok {
			continue
		}
		if _, ok := data["error"]; ok {
			errorMessage = errorMessageOf(data)
			errorAt = i
			continue
		}

		if object := asString(data["object"]); object != "chat.completion.chunk" {
			problems.add("%s: object %q, want chat.completion.chunk", where, object)
		}
		if id == "" {
			id = asString(data["id"])
			created, _ = data["created"].(json.Number)
		} else {
			if got := asString(data["id"]); got != id {
				problems.add("%s: id %q, but the stream started with %q", where, got, id)
			}
			if got, _ := data["created"].(json.Number); got != created {
				problems.add("%s: created %s, but the stream started with %s", where, got, created)
			}
		}

		for _, v := range asArray(data["choices"]) {
			choice := asObject(v)
			if reason, ok := choice["finish_reason"].(string); ok {
				finishReasons = append(finishReasons, reason)
			}
			delta := asObject(choice["delta"])
			text.WriteString(asString(delta["content"]))
			thinking.WriteString(asString(delta["reasoning"]))
			for _, v := range asArray(delta["tool_calls"]) {
				callDelta := asObject(v)
				index, ok := asInt(callDelta["index"])
				if !ok {
					problems.add("%s: tool call delta without an index", where)
					continue
				}
				function := asObject(callDelta["function"])
				callID := asString(callDelta["id"])
				call := byIndex[index]
				// A delta with a new id starts a new call, which must take the
				// next unused index.
				if callID != "" && (call == nil || call.id != callID) {
					if call != nil {
						problems.add("%s: tool call %s reuses index %d of tool call %s", where, callID, index, call.id)
					} else if index != len(calls) {
						problems.add("%s: tool call %s has index %d, want %d", where, callID, index, len(calls))
					}
					call = &chatToolCall{id: callID, name: asString(function["name"])}
					calls = append(calls, call)
					byIndex[index] = call
				} else if call == nil {
					problems.add("%s: tool call delta for index %d, which no call has started", where, index)
					continue
				}
				call.arguments.WriteString(asString(function["arguments"]))
			}
		}
	}

	if scenario.Ending == Error {
		if errorAt == -1 {
			problems.add("stream has no error chunk")
		} else if !strings.Contains(errorMessage, ErrorMessage) {
			problems.add("error message %q, want it to contain %q", errorMessage, ErrorMessage)
		}
	} else {
		if errorAt != -1 {
			problems.add("unexpected error chunk: %q", errorMessage)
		}
		if want := chatFinishReason(scenario); len(finishReasons) != 1 || finishReasons[0] != want {
			problems.add("finish reasons %q, want exactly one %q", finishReasons, want)
		}
	}

	got := Output{Text: text.String(), Thinking: thinking.String()}
	for _, call := range calls {
		got.ToolCalls = append(got.ToolCalls, newCall(problems, call.name, call.arguments.String()))
	}
	compareOutput(problems, "streamed deltas", scenario.Want(), got)
	return got, calls
}

func checkChatCompletion(problems *problemList, scenario Scenario, body []byte) {
	completion, ok := decodeObject(problems, "response", body)
	if !ok {
		return
	}
	if object := asString(completion["object"]); object != "chat.completion" {
		problems.add("object %q, want chat.completion", object)
	}
	choices := asArray(completion["choices"])
	if len(choices) != 1 {
		problems.add("%d choices, want 1", len(choices))
		return
	}
	choice := asObject(choices[0])
	if got, want := asString(choice["finish_reason"]), chatFinishReason(scenario); got != want {
		problems.add("finish_reason %q, want %q", got, want)
	}
	message := asObject(choice["message"])
	got := Output{Text: asString(message["content"]), Thinking: asString(message["reasoning"])}
	for _, v := range asArray(message["tool_calls"]) {
		function := asObject(asObject(v)["function"])
		got.ToolCalls = append(got.ToolCalls, newCall(problems, asString(function["name"]), asString(function["arguments"])))
	}
	compareOutput(problems, "response message", scenario.Want(), got)
}
