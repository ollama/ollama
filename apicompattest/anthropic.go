package apicompattest

import (
	"encoding/json"
	"fmt"
	"strings"
)

var AnthropicMessages = Format{
	Name:    "anthropic_messages",
	Path:    "/v1/messages",
	Request: anthropicRequest,
	Check:   checkAnthropic,
}

func anthropicRequest(stream bool) []byte {
	body, err := json.Marshal(map[string]any{
		"model":      Model,
		"max_tokens": 1024,
		"stream":     stream,
		"messages":   []any{map[string]any{"role": "user", "content": firstPrompt}},
		"tools": []any{
			map[string]any{"name": "get_weather", "description": "Get the weather", "input_schema": schema("location")},
			map[string]any{"name": "get_time", "description": "Get the time", "input_schema": schema("timezone")},
		},
	})
	if err != nil {
		panic(err)
	}
	return body
}

func schema(property string) map[string]any {
	return map[string]any{
		"type":       "object",
		"properties": map[string]any{property: map[string]any{"type": "string"}},
		"required":   []string{property},
	}
}

func anthropicStopReason(scenario Scenario) string {
	switch {
	case scenario.Ending == Length:
		return "max_tokens"
	case scenario.Has(ToolCall):
		return "tool_use"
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

func checkAnthropic(scenario Scenario, stream bool, resp Response) error {
	var problems problemList
	if !checkStatus(&problems, scenario, stream, resp, errorMessageOf) {
		return problems.err()
	}
	if stream {
		checkAnthropicStream(&problems, scenario, resp.Body)
	} else {
		checkAnthropicMessage(&problems, scenario, resp.Body)
	}
	return problems.err()
}

type anthropicBlock struct {
	start        map[string]any
	kind         Kind
	text         strings.Builder
	startInput   string
	partialInput strings.Builder
	sawDelta     bool
}

func checkAnthropicStream(problems *problemList, scenario Scenario, body []byte) []*anthropicBlock {
	events, complete := parseSSE(body)
	if !complete {
		problems.add("stream ends partway through an event")
	}
	if len(events) == 0 {
		problems.add("stream has no events")
		return nil
	}
	if events[0].Name != "message_start" {
		problems.add("first event %q, want message_start", events[0].Name)
	}

	var blocks []*anthropicBlock
	byIndex := map[int]*anthropicBlock{}
	openIndex := -1
	lastEvent := ""
	stopReason := ""
	errorMessage := ""

	for i, ev := range events {
		where := fmt.Sprintf("event %d (%s)", i, ev.Name)
		if lastEvent != "" {
			problems.add("%s: sent after %s", where, lastEvent)
			continue
		}
		data, ok := decodeObject(problems, where, []byte(ev.Data))
		if !ok {
			continue
		}
		if dataType := asString(data["type"]); dataType != ev.Name {
			problems.add("%s: data type %q does not match the event name", where, dataType)
		}

		switch ev.Name {
		case "message_start":
			if i != 0 {
				problems.add("%s: message_start after the first event", where)
			}
		case "content_block_start":
			index, _ := asInt(data["index"])
			contentBlock := asObject(data["content_block"])
			kind, known := anthropicKind(asString(contentBlock["type"]))
			if !known {
				problems.add("%s: unknown block type %q", where, asString(contentBlock["type"]))
			}
			if openIndex != -1 {
				problems.add("%s: block %d starts while block %d is still open", where, index, openIndex)
			}
			if _, used := byIndex[index]; used {
				problems.add("%s: block index %d is already used by an earlier block", where, index)
			} else if index != len(blocks) {
				problems.add("%s: block index %d, want %d", where, index, len(blocks))
			}
			block := &anthropicBlock{start: contentBlock, kind: kind}
			if input, ok := contentBlock["input"]; ok && len(asObject(input)) > 0 {
				block.startInput = toJSON(input)
			}
			blocks = append(blocks, block)
			// Follow the index as sent, even when it is wrong, since later
			// deltas refer to the block by it.
			byIndex[index] = block
			openIndex = index
		case "content_block_delta":
			index, _ := asInt(data["index"])
			if index != openIndex {
				problems.add("%s: delta for block %d, but the open block is %d", where, index, openIndex)
				continue
			}
			block := byIndex[index]
			delta := asObject(data["delta"])
			switch deltaType := asString(delta["type"]); {
			case deltaType == "text_delta" && block.kind == Text:
				block.text.WriteString(asString(delta["text"]))
			case deltaType == "thinking_delta" && block.kind == Thinking:
				block.text.WriteString(asString(delta["thinking"]))
			case deltaType == "signature_delta" && block.kind == Thinking:
			case deltaType == "input_json_delta" && block.kind == ToolCall:
				block.partialInput.WriteString(asString(delta["partial_json"]))
				block.sawDelta = true
			default:
				problems.add("%s: %s in a %s block", where, deltaType, block.kind)
			}
		case "content_block_stop":
			index, _ := asInt(data["index"])
			if index != openIndex {
				problems.add("%s: stops block %d, but the open block is %d", where, index, openIndex)
			}
			openIndex = -1
		case "message_delta":
			if openIndex != -1 {
				problems.add("%s: block %d is still open", where, openIndex)
			}
			stopReason = asString(asObject(data["delta"])["stop_reason"])
		case "message_stop":
			if openIndex != -1 {
				problems.add("%s: block %d is still open", where, openIndex)
			}
			lastEvent = ev.Name
		case "error":
			errorMessage = errorMessageOf(data)
			lastEvent = ev.Name
		case "ping":
		default:
			problems.add("%s: unknown event", where)
		}
	}

	if scenario.Ending == Error {
		if lastEvent != "error" {
			problems.add("stream ends with %q, want an error event", events[len(events)-1].Name)
		} else if !strings.Contains(errorMessage, ErrorMessage) {
			problems.add("error event message %q, want it to contain %q", errorMessage, ErrorMessage)
		}
	} else {
		if lastEvent != "message_stop" {
			problems.add("stream ends with %q, want message_stop", events[len(events)-1].Name)
		}
		if want := anthropicStopReason(scenario); stopReason != want {
			problems.add("stop_reason %q, want %q", stopReason, want)
		}
	}

	var got Output
	var kinds []Kind
	for _, block := range blocks {
		kinds = append(kinds, block.kind)
		switch block.kind {
		case Text:
			got.Text += block.text.String()
		case Thinking:
			got.Thinking += block.text.String()
		case ToolCall:
			input := block.startInput
			if block.sawDelta {
				input = block.partialInput.String()
			}
			got.ToolCalls = append(got.ToolCalls, newCall(problems, asString(block.start["name"]), input))
		}
	}
	compareOutput(problems, "streamed blocks", scenario.Want(), got)
	compareItemOrder(problems, scenario, kinds)
	return blocks
}

func checkAnthropicMessage(problems *problemList, scenario Scenario, body []byte) {
	message, ok := decodeObject(problems, "response", body)
	if !ok {
		return
	}
	if messageType := asString(message["type"]); messageType != "message" {
		problems.add("response type %q, want message", messageType)
	}
	if role := asString(message["role"]); role != "assistant" {
		problems.add("response role %q, want assistant", role)
	}
	if got, want := asString(message["stop_reason"]), anthropicStopReason(scenario); got != want {
		problems.add("stop_reason %q, want %q", got, want)
	}

	var got Output
	for i, v := range asArray(message["content"]) {
		block := asObject(v)
		switch blockType := asString(block["type"]); blockType {
		case "text":
			got.Text += asString(block["text"])
		case "thinking":
			got.Thinking += asString(block["thinking"])
		case "tool_use":
			got.ToolCalls = append(got.ToolCalls, newCall(problems, asString(block["name"]), toJSON(block["input"])))
		default:
			problems.add("content block %d: unknown type %q", i, blockType)
		}
	}
	compareOutput(problems, "response content", scenario.Want(), got)
}
