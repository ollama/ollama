package apicompattest

import (
	"encoding/json"
	"fmt"
	"strings"
)

var Responses = Format{
	Name:    "openai_responses",
	Path:    "/v1/responses",
	Request: responsesRequest,
	Check:   checkResponses,
}

func responsesRequest(stream bool) []byte {
	body, err := json.Marshal(map[string]any{
		"model":  Model,
		"stream": stream,
		"input":  "Hi",
		"tools": []any{
			map[string]any{"type": "function", "name": "get_weather", "description": "Get the weather", "parameters": schema("location")},
			map[string]any{"type": "function", "name": "get_time", "description": "Get the time", "parameters": schema("timezone")},
		},
	})
	if err != nil {
		panic(err)
	}
	return body
}

func responsesKind(itemType string) (Kind, bool) {
	switch itemType {
	case "message":
		return Text, true
	case "reasoning":
		return Thinking, true
	case "function_call":
		return ToolCall, true
	}
	return 0, false
}

func checkResponses(scenario Scenario, stream bool, resp Response) error {
	var problems problemList
	if !checkStatus(&problems, scenario, stream, resp, errorMessageOf) {
		return problems.err()
	}
	if stream {
		checkResponsesStream(&problems, scenario, resp.Body)
	} else if response, ok := decodeObject(&problems, "response", resp.Body); ok {
		if object := asString(response["object"]); object != "response" {
			problems.add("object %q, want response", object)
		}
		compareOutput(&problems, "response output", scenario.Want(), responsesOutput(&problems, asArray(response["output"])))
	}
	return problems.err()
}

func responsesOutput(problems *problemList, items []any) Output {
	var output Output
	for _, v := range items {
		item := asObject(v)
		switch asString(item["type"]) {
		case "message":
			for _, part := range asArray(item["content"]) {
				output.Text += asString(asObject(part)["text"])
			}
		case "reasoning":
			var summary, content string
			for _, part := range asArray(item["summary"]) {
				summary += asString(asObject(part)["text"])
			}
			for _, part := range asArray(item["content"]) {
				content += asString(asObject(part)["text"])
			}
			output.Thinking += summary
			if summary == "" {
				output.Thinking += content
			}
		case "function_call":
			output.ToolCalls = append(output.ToolCalls, newCall(problems, asString(item["name"]), asString(item["arguments"])))
		}
	}
	return output
}

type responsesItem struct {
	id        string
	kind      Kind
	index     int
	open      bool
	doneItem  map[string]any
	deltaText strings.Builder
}

// responsesItemEvents are the events inside an output item, which carry its output_index.
var responsesItemEvents = map[string]bool{
	"response.content_part.added":            true,
	"response.content_part.done":             true,
	"response.output_text.delta":             true,
	"response.output_text.done":              true,
	"response.reasoning_summary_part.added":  true,
	"response.reasoning_summary_part.done":   true,
	"response.reasoning_summary_text.delta":  true,
	"response.reasoning_summary_text.done":   true,
	"response.reasoning_text.delta":          true,
	"response.reasoning_text.done":           true,
	"response.function_call_arguments.delta": true,
	"response.function_call_arguments.done":  true,
}

func checkResponsesStream(problems *problemList, scenario Scenario, body []byte) {
	events, complete := parseSSE(body)
	if !complete {
		problems.add("stream ends partway through an event")
	}
	if len(events) == 0 {
		problems.add("stream has no events")
		return
	}
	if events[0].Name != "response.created" {
		problems.add("first event %q, want response.created", events[0].Name)
	}

	var (
		responseID, createdAt string
		lastSequence          = -1
		items                 []*responsesItem
		byIndex               = map[int]*responsesItem{}
		lastEvent             string
		finalResponse         map[string]any
	)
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
		if sequence, ok := asInt(data["sequence_number"]); ok {
			if sequence <= lastSequence {
				problems.add("%s: sequence_number %d after %d", where, sequence, lastSequence)
			}
			lastSequence = sequence
		}

		if response := asObject(data["response"]); response != nil {
			id := asString(response["id"])
			created := fmt.Sprint(response["created_at"])
			if responseID == "" {
				responseID, createdAt = id, created
			} else {
				if id != responseID {
					problems.add("%s: response id %q, but response.created announced %q", where, id, responseID)
				}
				if created != createdAt {
					problems.add("%s: created_at %s, but response.created announced %s", where, created, createdAt)
				}
			}
		}

		switch {
		case ev.Name == "response.output_item.added":
			index, ok := asInt(data["output_index"])
			if !ok {
				problems.add("%s: missing or invalid output_index", where)
				continue
			}
			added := asObject(data["item"])
			kind, known := responsesKind(asString(added["type"]))
			if !known {
				problems.add("%s: unknown item type %q", where, asString(added["type"]))
			}
			if previous, used := byIndex[index]; used {
				problems.add("%s: output_index %d is already used by item %s", where, index, previous.id)
			} else if index != len(items) {
				problems.add("%s: output_index %d, want %d", where, index, len(items))
			}
			item := &responsesItem{id: asString(added["id"]), kind: kind, index: index, open: true}
			for _, other := range items {
				if other.id == item.id {
					problems.add("%s: item id %s is already used", where, item.id)
				}
			}
			items = append(items, item)
			byIndex[index] = item
		case ev.Name == "response.output_item.done":
			index, ok := asInt(data["output_index"])
			if !ok {
				problems.add("%s: missing or invalid output_index", where)
				continue
			}
			done := asObject(data["item"])
			item := byIndex[index]
			switch {
			case item == nil:
				problems.add("%s: output_index %d was never added", where, index)
			case !item.open:
				problems.add("%s: item %s at output_index %d is already done", where, item.id, index)
			case asString(done["id"]) != item.id:
				problems.add("%s: item %s done at output_index %d, but that index belongs to item %s", where, asString(done["id"]), index, item.id)
			default:
				item.open = false
				item.doneItem = done
			}
		case responsesItemEvents[ev.Name]:
			index, ok := asInt(data["output_index"])
			if !ok {
				problems.add("%s: missing or invalid output_index", where)
				continue
			}
			item := byIndex[index]
			if item == nil || !item.open {
				problems.add("%s: output_index %d is not an open item", where, index)
				continue
			}
			if id, ok := data["item_id"].(string); ok && id != item.id {
				problems.add("%s: item_id %s at output_index %d, which belongs to item %s", where, id, index, item.id)
			}
			if strings.HasSuffix(ev.Name, ".delta") {
				item.deltaText.WriteString(asString(data["delta"]))
			} else if ev.Name == "response.function_call_arguments.done" {
				if item.kind != ToolCall || asString(data["item_id"]) == "" {
					problems.add("%s: expected a function call with an item_id at output_index %d", where, index)
					continue
				}
				arguments, ok := data["arguments"].(string)
				if !ok || strings.TrimSpace(arguments) == "" {
					problems.add("%s: missing or invalid arguments for item %s", where, item.id)
					continue
				}
				got, err := canonicalJSON(arguments)
				if err != nil {
					problems.add("%s: invalid arguments for item %s: %v", where, item.id, err)
				} else if want, err := canonicalJSON(item.deltaText.String()); err != nil || got != want {
					problems.add("%s: arguments for item %s do not match streamed deltas", where, item.id)
				}
			}
		case ev.Name == "response.completed", ev.Name == "response.incomplete", ev.Name == "response.failed":
			lastEvent = ev.Name
			finalResponse = asObject(data["response"])
			for _, item := range items {
				if item.open {
					problems.add("%s: item %s at output_index %d is still open", where, item.id, item.index)
				}
			}
		case ev.Name == "response.created", ev.Name == "response.in_progress":
		default:
			problems.add("%s: unknown event", where)
		}
	}

	switch {
	case scenario.Ending == Error && lastEvent != "response.failed":
		problems.add("stream ends with %q, want response.failed", lastEvent)
	case scenario.Ending == Error:
		if message := errorMessageOf(finalResponse); !strings.Contains(message, ErrorMessage) {
			problems.add("response.failed error message %q, want it to contain %q", message, ErrorMessage)
		}
	case scenario.Ending == Length && lastEvent != "response.completed" && lastEvent != "response.incomplete":
		problems.add("stream ends with %q, want response.completed or response.incomplete", lastEvent)
	case scenario.Ending == Stop && lastEvent != "response.completed":
		problems.add("stream ends with %q, want response.completed", lastEvent)
	}

	var fromDeltas Output
	var kinds []Kind
	var doneItems []any
	for _, item := range items {
		kinds = append(kinds, item.kind)
		switch item.kind {
		case Text:
			fromDeltas.Text += item.deltaText.String()
		case Thinking:
			fromDeltas.Thinking += item.deltaText.String()
		case ToolCall:
			if item.doneItem != nil {
				fromDeltas.ToolCalls = append(fromDeltas.ToolCalls, newCall(problems, asString(item.doneItem["name"]), item.deltaText.String()))
			}
		}
		if item.doneItem != nil {
			doneItems = append(doneItems, item.doneItem)
		}
	}
	want := scenario.Want()
	compareOutput(problems, "streamed deltas", want, fromDeltas)
	compareOutput(problems, "output_item.done items", want, responsesOutput(problems, doneItems))
	compareItemOrder(problems, scenario, kinds)

	if finalResponse != nil {
		output := asArray(finalResponse["output"])
		var gotIDs, wantIDs []string
		for _, v := range output {
			gotIDs = append(gotIDs, asString(asObject(v)["id"]))
		}
		for _, item := range items {
			wantIDs = append(wantIDs, item.id)
		}
		if fmt.Sprint(gotIDs) != fmt.Sprint(wantIDs) {
			problems.add("%s output items %v, want the streamed items in streamed order %v", lastEvent, gotIDs, wantIDs)
		}
		compareOutput(problems, lastEvent+" output", want, responsesOutput(problems, output))
	}
}
