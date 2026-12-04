package compattest

import (
	"encoding/json"
	"fmt"
	"strings"
)

// Responses is the OpenAI Responses API, /v1/responses.
var Responses = Format{
	Name:    "openai_responses",
	Path:    "/v1/responses",
	Request: responsesRequest,
	Check:   checkResponses,
}

func responsesRequest(stream bool) []byte {
	b, err := json.Marshal(map[string]any{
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
	return b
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

func checkResponses(s Scenario, stream bool, r Response) error {
	var p problems
	if !checkEnvelope(&p, s, stream, r, errorMessageAt) {
		return p.err()
	}
	if stream {
		checkResponsesStream(&p, s, r.Body)
	} else {
		m, ok := decodeObject(&p, "response", r.Body)
		if ok {
			if o := str(m["object"]); o != "response" {
				p.addf("object %q, want response", o)
			}
			compareOutput(&p, "response output", s.Want(), responsesOutput(&p, arr(m["output"])))
		}
	}
	return p.err()
}

// responsesOutput assembles the output of a list of Responses output items.
func responsesOutput(p *problems, items []any) Output {
	var o Output
	for _, v := range items {
		item := obj(v)
		switch str(item["type"]) {
		case "message":
			for _, c := range arr(item["content"]) {
				o.Text += str(obj(c)["text"])
			}
		case "reasoning":
			var summary, content string
			for _, c := range arr(item["summary"]) {
				summary += str(obj(c)["text"])
			}
			for _, c := range arr(item["content"]) {
				content += str(obj(c)["text"])
			}
			o.Thinking += summary
			if summary == "" {
				o.Thinking += content
			}
		case "function_call":
			o.ToolCalls = append(o.ToolCalls, call(p, str(item["name"]), str(item["arguments"])))
		}
	}
	return o
}

type responsesItem struct {
	id     string
	kind   Kind
	index  int
	open   bool
	final  map[string]any // the item as output_item.done sent it
	deltas strings.Builder
}

// Events that belong to an output item and carry its output_index.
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

func checkResponsesStream(p *problems, s Scenario, body []byte) {
	events, complete := parseSSE(body)
	if !complete {
		p.addf("stream ends partway through an event")
	}
	if len(events) == 0 {
		p.addf("stream has no events")
		return
	}
	if events[0].Name != "response.created" {
		p.addf("first event %q, want response.created", events[0].Name)
	}

	var (
		responseID, createdAt string
		lastSequence          = -1
		items                 []*responsesItem
		byIndex               = map[int]*responsesItem{}
		terminal              string
		final                 map[string]any
	)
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
		if seq, ok := num(data["sequence_number"]); ok {
			if seq <= lastSequence {
				p.addf("%s: sequence_number %d after %d", where, seq, lastSequence)
			}
			lastSequence = seq
		}

		// Every event that carries the response object must describe the
		// same response.
		if resp := obj(data["response"]); resp != nil {
			id := str(resp["id"])
			created := fmt.Sprint(resp["created_at"])
			if responseID == "" {
				responseID, createdAt = id, created
			} else {
				if id != responseID {
					p.addf("%s: response id %q, but response.created announced %q", where, id, responseID)
				}
				if created != createdAt {
					p.addf("%s: created_at %s, but response.created announced %s", where, created, createdAt)
				}
			}
		}

		switch {
		case ev.Name == "response.output_item.added":
			index, _ := num(data["output_index"])
			item := obj(data["item"])
			kind, known := responsesKind(str(item["type"]))
			if !known {
				p.addf("%s: unknown item type %q", where, str(item["type"]))
			}
			if prev, used := byIndex[index]; used {
				p.addf("%s: output_index %d is already used by item %s", where, index, prev.id)
			} else if index != len(items) {
				p.addf("%s: output_index %d, want %d (indexes count up from 0, one per item)", where, index, len(items))
			}
			it := &responsesItem{id: str(item["id"]), kind: kind, index: index, open: true}
			for _, other := range items {
				if other.id == it.id {
					p.addf("%s: item id %s is already used", where, it.id)
				}
			}
			items = append(items, it)
			byIndex[index] = it
		case ev.Name == "response.output_item.done":
			index, _ := num(data["output_index"])
			item := obj(data["item"])
			it := byIndex[index]
			switch {
			case it == nil:
				p.addf("%s: output_index %d was never added", where, index)
			case !it.open:
				p.addf("%s: item %s at output_index %d is already done", where, it.id, index)
			case str(item["id"]) != it.id:
				p.addf("%s: item %s done at output_index %d, but that index belongs to item %s", where, str(item["id"]), index, it.id)
			default:
				it.open = false
				it.final = item
			}
		case responsesItemEvents[ev.Name]:
			index, _ := num(data["output_index"])
			it := byIndex[index]
			if it == nil || !it.open {
				p.addf("%s: output_index %d is not an open item", where, index)
				continue
			}
			if id, ok := data["item_id"].(string); ok && id != it.id {
				p.addf("%s: item_id %s at output_index %d, which belongs to item %s", where, id, index, it.id)
			}
			if strings.HasSuffix(ev.Name, ".delta") {
				it.deltas.WriteString(str(data["delta"]))
			}
		case ev.Name == "response.completed", ev.Name == "response.incomplete", ev.Name == "response.failed":
			terminal = ev.Name
			final = obj(data["response"])
			for _, it := range items {
				if it.open {
					p.addf("%s: item %s at output_index %d is still open", where, it.id, it.index)
				}
			}
		case ev.Name == "response.created", ev.Name == "response.in_progress":
		default:
			p.addf("%s: unknown event", where)
		}
	}

	switch {
	case s.Ending == Error && terminal != "response.failed":
		p.addf("stream ends with %q, want response.failed", terminal)
	case s.Ending == Error:
		msg := str(obj(final["error"])["message"])
		if !strings.Contains(msg, ErrorMessage) {
			p.addf("response.failed error message %q, want it to contain %q", msg, ErrorMessage)
		}
	case s.Ending == Length && terminal != "response.completed" && terminal != "response.incomplete":
		p.addf("stream ends with %q, want response.completed or response.incomplete", terminal)
	case s.Ending == Stop && terminal != "response.completed":
		p.addf("stream ends with %q, want response.completed", terminal)
	}

	// What a client assembles from the deltas.
	var got Output
	var kinds []Kind
	var done []any
	for _, it := range items {
		kinds = append(kinds, it.kind)
		switch it.kind {
		case Text:
			got.Text += it.deltas.String()
		case Thinking:
			got.Thinking += it.deltas.String()
		case ToolCall:
			if it.final != nil {
				got.ToolCalls = append(got.ToolCalls, call(p, str(it.final["name"]), str(it.final["arguments"])))
			}
		}
		if it.final != nil {
			done = append(done, it.final)
		}
	}
	want := s.Want()
	compareOutput(p, "streamed deltas", want, got)
	compareOutput(p, "output_item.done items", want, responsesOutput(p, done))
	compareKinds(p, s, kinds)

	// The final response must list the streamed items, in streamed order.
	if final != nil {
		output := arr(final["output"])
		var gotIDs, wantIDs []string
		for _, v := range output {
			gotIDs = append(gotIDs, str(obj(v)["id"]))
		}
		for _, it := range items {
			wantIDs = append(wantIDs, it.id)
		}
		if fmt.Sprint(gotIDs) != fmt.Sprint(wantIDs) {
			p.addf("%s output items %v, want the streamed items in streamed order %v", terminal, gotIDs, wantIDs)
		}
		compareOutput(p, terminal+" output", want, responsesOutput(p, output))
	}
}
