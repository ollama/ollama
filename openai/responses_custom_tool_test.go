package openai

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

func TestResponsesCustomToolHistory(t *testing.T) {
	body := []byte(`{"model":"test","input":[
		{"role":"user","content":"Read both notes."},
		{"type":"function_call","call_id":"ordinary","name":"read_file","arguments":"{\"path\":\"first.txt\"}"},
		{"type":"custom_tool_call","call_id":"freeform","namespace":"workspace","name":"read_note","input":"  Read \"note\" at C:\\notes\n\t雪 <marker>\r\n  "},
		{"type":"custom_tool_call_output","call_id":"freeform","output":[{"type":"input_text","text":"marker\n"},{"type":"input_text","text":"雪  "}]},
		{"type":"function_call_output","call_id":"ordinary","output":"first note"},
		{"role":"assistant","content":"Read both notes."},
		{"role":"user","content":"Continue."}
	]}`)
	want := []api.Message{
		{Role: "user", Content: "Read both notes."},
		{Role: "assistant", ToolCalls: []api.ToolCall{
			{ID: "ordinary", Function: api.ToolCallFunction{Name: "read_file", Arguments: testArgs(map[string]any{"path": "first.txt"})}},
			{ID: "freeform", Function: api.ToolCallFunction{Name: "workspace.read_note", Arguments: testArgs(map[string]any{"input": "  Read \"note\" at C:\\notes\n\t雪 <marker>\r\n  "})}},
		}},
		{Role: "tool", ToolCallID: "freeform", Content: "marker\n雪  "},
		{Role: "tool", ToolCallID: "ordinary", Content: "first note"},
		{Role: "assistant", Content: "Read both notes."},
		{Role: "user", Content: "Continue."},
	}
	var request ResponsesRequest
	if err := json.Unmarshal(body, &request); err != nil {
		t.Fatal(err)
	}
	chat, err := FromResponsesRequest(request)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, chat.Messages, argsComparer); diff != "" {
		t.Fatalf("tool history changed (-want +got):\n%s", diff)
	}

	if _, err := PrepareStandaloneCompaction(body); err != nil {
		t.Fatalf("compaction rejected custom tool history: %v", err)
	}
}

func TestResponsesCustomToolHistoryValidation(t *testing.T) {
	for _, tt := range []struct{ name, item, want string }{
		{"missing call ID", `{"type":"custom_tool_call","name":"read_note","input":"text"}`, "call_id"},
		{"blank name", `{"type":"custom_tool_call","call_id":"c","name":"  ","input":"text"}`, "name"},
		{"missing input", `{"type":"custom_tool_call","call_id":"c","name":"read_note"}`, "requires input"},
		{"object input", `{"type":"custom_tool_call","call_id":"c","name":"read_note","input":{}}`, "input"},
		{"missing output call ID", `{"type":"custom_tool_call_output","name":"read_note","output":"text"}`, "call_id"},
		{"null output", `{"type":"custom_tool_call_output","call_id":"c","output":null}`, "requires output"},
		{"object output", `{"type":"custom_tool_call_output","call_id":"c","output":{}}`, "output must be a string or array"},
		{"unknown output content", `{"type":"custom_tool_call_output","call_id":"c","output":[{"type":"unknown"}]}`, "unknown content type"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var request ResponsesRequest
			err := json.Unmarshal([]byte(`{"model":"test","input":[`+tt.item+`]}`), &request)
			if err == nil || !strings.Contains(err.Error(), "input[0]:") || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want input[0] error containing %q", err, tt.want)
			}
		})
	}
}

const customToolRequest = `{"model":"test","input":"Add a file.","tools":[
	{"type":"custom","name":"apply_patch","description":"Edit files.","format":{"type":"grammar","syntax":"lark","definition":"start: \"*** Begin Patch\""}},
	{"type":"namespace","name":"notes","tools":[{"type":"custom","name":"write"}]},
	{"type":"function","name":"list_files","parameters":{"type":"object","properties":{}}}
]}`

func customToolCalls() []api.ToolCall {
	return []api.ToolCall{
		{ID: "call_1", Function: api.ToolCallFunction{Name: "apply_patch", Arguments: testArgs(map[string]any{"input": "*** Begin Patch\n+\"hello\" <雪>\n"})}},
		{ID: "call_2", Function: api.ToolCallFunction{Name: "notes.write", Arguments: testArgs(map[string]any{"input": ""})}},
		{ID: "call_3", Function: api.ToolCallFunction{Name: "list_files", Arguments: testArgs(map[string]any{})}},
	}
}

func TestResponsesCustomToolDeclaration(t *testing.T) {
	var request ResponsesRequest
	if err := json.Unmarshal([]byte(customToolRequest), &request); err != nil {
		t.Fatal(err)
	}
	chat, err := FromResponsesRequest(request)
	if err != nil {
		t.Fatal(err)
	}
	if len(chat.Tools) != 3 {
		t.Fatalf("got %d tools, want 3", len(chat.Tools))
	}
	for i, name := range []string{"apply_patch", "notes.write"} {
		tool := chat.Tools[i]
		if tool.Type != "function" || tool.Function.Name != name {
			t.Errorf("tool %d = %s %q, want function %q", i, tool.Type, tool.Function.Name, name)
		}
		if diff := cmp.Diff([]string{"input"}, tool.Function.Parameters.Required); diff != "" {
			t.Errorf("%s: required parameters (-want +got):\n%s", name, diff)
		}
		if tool.Function.Parameters.Properties == nil {
			t.Errorf("%s: no parameters", name)
			continue
		}
		if input, ok := tool.Function.Parameters.Properties.Get("input"); !ok || input.Type.String() != "string" {
			t.Errorf("%s: input parameter = %+v, want a string", name, input)
		}
	}
	description := chat.Tools[0].Function.Description
	if !strings.HasPrefix(description, "Edit files.") || !strings.Contains(description, `start: "*** Begin Patch"`) {
		t.Errorf("description = %q, want the tool's description and its grammar", description)
	}
}

func TestToResponseEmitsCustomToolCall(t *testing.T) {
	var request ResponsesRequest
	if err := json.Unmarshal([]byte(customToolRequest), &request); err != nil {
		t.Fatal(err)
	}
	response := ToResponse("test", "resp_1", "item_1", api.ChatResponse{Message: api.Message{ToolCalls: customToolCalls()}}, request)

	got, err := json.Marshal(response.Output)
	if err != nil {
		t.Fatal(err)
	}
	want := `[
		{"id":"ctc_resp_1_0","type":"custom_tool_call","status":"completed","call_id":"call_1","name":"apply_patch","input":"*** Begin Patch\n+\"hello\" <雪>\n"},
		{"id":"ctc_resp_1_1","type":"custom_tool_call","status":"completed","call_id":"call_2","namespace":"notes","name":"write","input":""},
		{"id":"fc_resp_1_2","type":"function_call","status":"completed","call_id":"call_3","name":"list_files","arguments":"{}"}
	]`
	var gotItems, wantItems any
	if err := errors.Join(json.Unmarshal(got, &gotItems), json.Unmarshal([]byte(want), &wantItems)); err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(wantItems, gotItems); diff != "" {
		t.Errorf("output (-want +got):\n%s", diff)
	}

	tools, err := json.Marshal(response.Tools[0])
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(tools), `"syntax":"lark"`) {
		t.Errorf("the response's tool lost its format: %s", tools)
	}
}

func TestResponsesStreamConverterEmitsCustomToolCall(t *testing.T) {
	var request ResponsesRequest
	if err := json.Unmarshal([]byte(customToolRequest), &request); err != nil {
		t.Fatal(err)
	}
	converter := NewResponsesStreamConverter("resp_1", "item_1", "test", request)
	events := converter.Process(api.ChatResponse{Message: api.Message{ToolCalls: customToolCalls()[:1]}})
	events = append(events, converter.Process(api.ChatResponse{Done: true})...)

	input := "*** Begin Patch\n+\"hello\" <雪>\n"
	var names []string
	for _, event := range events {
		data := event.Data.(map[string]any)
		switch event.Event {
		case "response.output_item.added", "response.output_item.done":
			item := data["item"].(map[string]any)
			wantInput := input
			if event.Event == "response.output_item.added" {
				wantInput = ""
			}
			if item["type"] != "custom_tool_call" || item["name"] != "apply_patch" || item["call_id"] != "call_1" || item["input"] != wantInput {
				t.Errorf("%s: item = %v", event.Event, item)
			}
			if _, ok := item["arguments"]; ok {
				t.Errorf("%s: a custom tool call has no arguments: %v", event.Event, item)
			}
		case "response.custom_tool_call_input.delta":
			if data["delta"] != input {
				t.Errorf("delta = %q, want %q", data["delta"], input)
			}
		case "response.custom_tool_call_input.done":
			if data["input"] != input {
				t.Errorf("input = %q, want %q", data["input"], input)
			}
		case "response.completed":
			output := data["response"].(map[string]any)["output"].([]any)
			if len(output) != 1 || output[0].(map[string]any)["type"] != "custom_tool_call" {
				t.Errorf("final output = %v, want one custom tool call", output)
			}
		}
		names = append(names, event.Event)
	}
	want := []string{
		"response.created",
		"response.in_progress",
		"response.output_item.added",
		"response.custom_tool_call_input.delta",
		"response.custom_tool_call_input.done",
		"response.output_item.done",
		"response.completed",
	}
	if diff := cmp.Diff(want, names); diff != "" {
		t.Errorf("events (-want +got):\n%s", diff)
	}
}

func TestCustomToolInput(t *testing.T) {
	for _, tt := range []struct{ name, arguments, want string }{
		{"text", `{"input":"line 1\n\"line 2\""}`, "line 1\n\"line 2\""},
		{"empty text", `{"input":""}`, ""},
		{"other name", `{"patch":"text"}`, `{"patch":"text"}`},
		{"not a string", `{"input":{"a":1}}`, `{"input":{"a":1}}`},
		{"no arguments", `{}`, `{}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := customToolInput(tt.arguments); got != tt.want {
				t.Errorf("customToolInput(%s) = %q, want %q", tt.arguments, got, tt.want)
			}
		})
	}
}
