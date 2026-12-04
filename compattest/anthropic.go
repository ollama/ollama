package compattest

import (
	"encoding/json"
	"fmt"
	"strings"
)

// AnthropicMessages is the Anthropic Messages API, /v1/messages.
var AnthropicMessages = Format{
	Name:    "anthropic_messages",
	Path:    "/v1/messages",
	Request: anthropicRequest,
	Check:   checkAnthropic,
}

func anthropicRequest(stream bool) []byte {
	b, err := json.Marshal(map[string]any{
		"model":      Model,
		"max_tokens": 1024,
		"stream":     stream,
		"messages":   []any{map[string]any{"role": "user", "content": "Hi"}},
		"tools": []any{
			map[string]any{"name": "get_weather", "description": "Get the weather", "input_schema": schema("location")},
			map[string]any{"name": "get_time", "description": "Get the time", "input_schema": schema("timezone")},
		},
	})
	if err != nil {
		panic(err)
	}
	return b
}

func schema(property string) map[string]any {
	return map[string]any{
		"type":       "object",
		"properties": map[string]any{property: map[string]any{"type": "string"}},
		"required":   []string{property},
	}
}

func anthropicStopReason(s Scenario) string {
	switch {
	case s.Has(ToolCall):
		return "tool_use"
	case s.Ending == Length:
		return "max_tokens"
	default:
		return "end_turn"
	}
}

func anthropicKind(blockType string) (Kind, bool) {
	switch blockType {
	case "text":
		return Text, true
	case "thinking":
		return Thinking, true
	case "tool_use":
		return ToolCall, true
	}
	return 0, false
}

func checkAnthropic(s Scenario, stream bool, r Response) error {
	var p problems
	if !checkEnvelope(&p, s, stream, r, errorMessageAt) {
		return p.err()
	}
	if stream {
		checkAnthropicStream(&p, s, r.Body)
	} else {
		checkAnthropicMessage(&p, s, r.Body)
	}
	return p.err()
}

type anthropicBlock struct {
	kind     Kind
	text     strings.Builder
	name     string
	input    string // tool input sent on content_block_start
	partial  strings.Builder
	sawDelta bool
}

func checkAnthropicStream(p *problems, s Scenario, body []byte) {
	events, complete := parseSSE(body)
	if !complete {
		p.addf("stream ends partway through an event")
	}
	if len(events) == 0 {
		p.addf("stream has no events")
		return
	}
	if events[0].Name != "message_start" {
		p.addf("first event %q, want message_start", events[0].Name)
	}

	var blocks []*anthropicBlock
	byIndex := map[int]*anthropicBlock{}
	open := -1 // index of the open block, as sent
	terminal := ""
	stopReason := ""
	errorMessage := ""

	for i, ev := range events {
		where := fmt.Sprintf("event %d (%s)", i, ev.Name)
		if terminal != "" {
			p.addf("%s: sent after %s", where, terminal)
			continue
		}
		data, ok := decodeObject(p, where, []byte(ev.Data))
		if !ok {
			continue
		}
		if t := str(data["type"]); t != ev.Name {
			p.addf("%s: data type %q does not match the event name", where, t)
		}

		switch ev.Name {
		case "message_start":
			if i != 0 {
				p.addf("%s: message_start after the first event", where)
			}
		case "content_block_start":
			index, _ := num(data["index"])
			block := obj(data["content_block"])
			kind, known := anthropicKind(str(block["type"]))
			if !known {
				p.addf("%s: unknown block type %q", where, str(block["type"]))
			}
			if open != -1 {
				p.addf("%s: block %d starts while block %d is still open", where, index, open)
			}
			if _, used := byIndex[index]; used {
				p.addf("%s: block index %d is already used by an earlier block", where, index)
			} else if index != len(blocks) {
				p.addf("%s: block index %d, want %d (indexes count up from 0, one per block)", where, index, len(blocks))
			}
			b := &anthropicBlock{kind: kind, name: str(block["name"])}
			if input, ok := block["input"]; ok && len(obj(input)) > 0 {
				b.input = jsonString(input)
			}
			blocks = append(blocks, b)
			// Deltas and the stop refer to the block by the index it was sent
			// with, so follow that numbering even when it is wrong.
			byIndex[index] = b
			open = index
		case "content_block_delta":
			index, _ := num(data["index"])
			if index != open {
				p.addf("%s: delta for block %d, but the open block is %d", where, index, open)
				continue
			}
			b := byIndex[index]
			delta := obj(data["delta"])
			switch t := str(delta["type"]); {
			case t == "text_delta" && b.kind == Text:
				b.text.WriteString(str(delta["text"]))
			case t == "thinking_delta" && b.kind == Thinking:
				b.text.WriteString(str(delta["thinking"]))
			case t == "signature_delta" && b.kind == Thinking:
			case t == "input_json_delta" && b.kind == ToolCall:
				b.partial.WriteString(str(delta["partial_json"]))
				b.sawDelta = true
			default:
				p.addf("%s: %s in a %s block", where, t, b.kind)
			}
		case "content_block_stop":
			index, _ := num(data["index"])
			if index != open {
				p.addf("%s: stops block %d, but the open block is %d", where, index, open)
			}
			open = -1
		case "message_delta":
			if open != -1 {
				p.addf("%s: block %d is still open", where, open)
			}
			stopReason = str(obj(data["delta"])["stop_reason"])
		case "message_stop":
			if open != -1 {
				p.addf("%s: block %d is still open", where, open)
			}
			terminal = ev.Name
		case "error":
			errorMessage = str(obj(data["error"])["message"])
			terminal = ev.Name
		case "ping":
		default:
			p.addf("%s: unknown event", where)
		}
	}

	if s.Ending == Error {
		if terminal != "error" {
			p.addf("stream ends with %q, want an error event", events[len(events)-1].Name)
		} else if !strings.Contains(errorMessage, ErrorMessage) {
			p.addf("error event message %q, want it to contain %q", errorMessage, ErrorMessage)
		}
	} else {
		if terminal != "message_stop" {
			p.addf("stream ends with %q, want message_stop", events[len(events)-1].Name)
		}
		if want := anthropicStopReason(s); stopReason != want {
			p.addf("stop_reason %q, want %q", stopReason, want)
		}
	}

	var got Output
	var kinds []Kind
	for _, b := range blocks {
		kinds = append(kinds, b.kind)
		switch b.kind {
		case Text:
			got.Text += b.text.String()
		case Thinking:
			got.Thinking += b.text.String()
		case ToolCall:
			input := b.input
			if b.sawDelta {
				input = b.partial.String()
			}
			got.ToolCalls = append(got.ToolCalls, call(p, b.name, input))
		}
	}
	compareOutput(p, "streamed blocks", s.Want(), got)
	compareKinds(p, s, kinds)
}

func checkAnthropicMessage(p *problems, s Scenario, body []byte) {
	m, ok := decodeObject(p, "response", body)
	if !ok {
		return
	}
	if t := str(m["type"]); t != "message" {
		p.addf("response type %q, want message", t)
	}
	if role := str(m["role"]); role != "assistant" {
		p.addf("response role %q, want assistant", role)
	}
	if want := anthropicStopReason(s); str(m["stop_reason"]) != want {
		p.addf("stop_reason %q, want %q", str(m["stop_reason"]), want)
	}

	var got Output
	for i, v := range arr(m["content"]) {
		block := obj(v)
		switch t := str(block["type"]); t {
		case "text":
			got.Text += str(block["text"])
		case "thinking":
			got.Thinking += str(block["thinking"])
		case "tool_use":
			got.ToolCalls = append(got.ToolCalls, call(p, str(block["name"]), jsonString(block["input"])))
		default:
			p.addf("content block %d: unknown type %q", i, t)
		}
	}
	compareOutput(p, "response content", s.Want(), got)
}
