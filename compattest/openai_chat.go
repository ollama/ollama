package compattest

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ChatCompletions is the OpenAI Chat Completions API, /v1/chat/completions.
var ChatCompletions = Format{
	Name:    "openai_chat_completions",
	Path:    "/v1/chat/completions",
	Request: chatRequest,
	Check:   checkChat,
}

func chatRequest(stream bool) []byte {
	b, err := json.Marshal(map[string]any{
		"model":    Model,
		"stream":   stream,
		"messages": []any{map[string]any{"role": "user", "content": "Hi"}},
		"tools": []any{
			map[string]any{"type": "function", "function": map[string]any{"name": "get_weather", "description": "Get the weather", "parameters": schema("location")}},
			map[string]any{"type": "function", "function": map[string]any{"name": "get_time", "description": "Get the time", "parameters": schema("timezone")}},
		},
	})
	if err != nil {
		panic(err)
	}
	return b
}

func chatFinishReason(s Scenario) string {
	switch {
	case s.Ending == Length:
		return "length"
	case s.Has(ToolCall):
		return "tool_calls"
	default:
		return "stop"
	}
}

func checkChat(s Scenario, stream bool, r Response) error {
	var p problems
	if !checkEnvelope(&p, s, stream, r, errorMessageAt) {
		return p.err()
	}
	if stream {
		checkChatStream(&p, s, r.Body)
	} else {
		checkChatCompletion(&p, s, r.Body)
	}
	return p.err()
}

type chatToolCall struct {
	id, name  string
	arguments strings.Builder
}

func checkChatStream(p *problems, s Scenario, body []byte) {
	events, complete := parseSSE(body)
	if !complete {
		p.addf("stream ends partway through an event")
	}
	if len(events) == 0 || events[len(events)-1].Data != "[DONE]" {
		p.addf("stream does not end with data: [DONE]")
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
			p.addf("%s: has event name %q; chat completion chunks are data-only", where, ev.Name)
		}
		if ev.Data == "[DONE]" {
			if i != len(events)-1 {
				p.addf("%s: [DONE] before the end of the stream", where)
			}
			continue
		}
		if errorAt != -1 {
			p.addf("%s: sent after the error chunk", where)
		}
		data, ok := decodeObject(p, where, []byte(ev.Data))
		if !ok {
			continue
		}
		if e, ok := data["error"]; ok {
			errorMessage = str(obj(e)["message"])
			errorAt = i
			continue
		}

		if o := str(data["object"]); o != "chat.completion.chunk" {
			p.addf("%s: object %q, want chat.completion.chunk", where, o)
		}
		if id == "" {
			id = str(data["id"])
			created, _ = data["created"].(json.Number)
		} else {
			if got := str(data["id"]); got != id {
				p.addf("%s: id %q, but the stream started with %q", where, got, id)
			}
			if got, _ := data["created"].(json.Number); got != created {
				p.addf("%s: created %s, but the stream started with %s", where, got, created)
			}
		}

		for _, c := range arr(data["choices"]) {
			choice := obj(c)
			if reason, ok := choice["finish_reason"].(string); ok {
				finishReasons = append(finishReasons, reason)
			}
			delta := obj(choice["delta"])
			text.WriteString(str(delta["content"]))
			thinking.WriteString(str(delta["reasoning"]))
			for _, t := range arr(delta["tool_calls"]) {
				tc := obj(t)
				index, ok := num(tc["index"])
				if !ok {
					p.addf("%s: tool call delta without an index", where)
					continue
				}
				fn := obj(tc["function"])
				callID := str(tc["id"])
				existing := byIndex[index]
				if callID != "" && (existing == nil || existing.id != callID) {
					// A new call: it must take the next unused index.
					if existing != nil {
						p.addf("%s: tool call %s reuses index %d of tool call %s", where, callID, index, existing.id)
					} else if index != len(calls) {
						p.addf("%s: tool call %s has index %d, want %d", where, callID, index, len(calls))
					}
					existing = &chatToolCall{id: callID, name: str(fn["name"])}
					calls = append(calls, existing)
					byIndex[index] = existing
				} else if existing == nil {
					p.addf("%s: tool call delta for index %d, which no call has started", where, index)
					continue
				}
				existing.arguments.WriteString(str(fn["arguments"]))
			}
		}
	}

	if s.Ending == Error {
		if errorAt == -1 {
			p.addf("stream has no error chunk")
		} else if !strings.Contains(errorMessage, ErrorMessage) {
			p.addf("error message %q, want it to contain %q", errorMessage, ErrorMessage)
		}
	} else {
		if errorAt != -1 {
			p.addf("unexpected error chunk: %q", errorMessage)
		}
		if want := chatFinishReason(s); len(finishReasons) != 1 || finishReasons[0] != want {
			p.addf("finish reasons %q, want exactly one %q", finishReasons, want)
		}
	}

	got := Output{Text: text.String(), Thinking: thinking.String()}
	for _, c := range calls {
		got.ToolCalls = append(got.ToolCalls, call(p, c.name, c.arguments.String()))
	}
	compareOutput(p, "streamed deltas", s.Want(), got)
}

func checkChatCompletion(p *problems, s Scenario, body []byte) {
	m, ok := decodeObject(p, "response", body)
	if !ok {
		return
	}
	if o := str(m["object"]); o != "chat.completion" {
		p.addf("object %q, want chat.completion", o)
	}
	choices := arr(m["choices"])
	if len(choices) != 1 {
		p.addf("%d choices, want 1", len(choices))
		return
	}
	choice := obj(choices[0])
	if want := chatFinishReason(s); str(choice["finish_reason"]) != want {
		p.addf("finish_reason %q, want %q", str(choice["finish_reason"]), want)
	}
	message := obj(choice["message"])
	got := Output{Text: str(message["content"]), Thinking: str(message["reasoning"])}
	for _, t := range arr(message["tool_calls"]) {
		fn := obj(obj(t)["function"])
		got.ToolCalls = append(got.ToolCalls, call(p, str(fn["name"]), str(fn["arguments"])))
	}
	compareOutput(p, "response message", s.Want(), got)
}
