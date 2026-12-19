package middleware

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

func TestResponsesCustomToolOutput(t *testing.T) {
	const patch = "*** Begin Patch\n*** Add File: probe.txt\n+hello\n*** End Patch"

	tests := []struct {
		name      string
		tools     string
		callID    string
		callName  string
		wantName  string
		wantSpace string
	}{
		{
			name:     "top-level custom tool",
			tools:    `[{"type":"custom","name":"apply_patch","description":"Accept raw patch text.","format":{"type":"text"}},{"type":"function","name":"lookup","description":"Look up a key.","parameters":{"type":"object","properties":{"key":{"type":"string"}}}}]`,
			callID:   "call_patch",
			callName: "apply_patch",
			wantName: "apply_patch",
		},
		{
			name:      "namespaced custom tool",
			tools:     `[{"type":"namespace","name":"workspace","tools":[{"type":"custom","name":"apply_patch","description":"Accept raw patch text.","format":{"type":"text"}}]}]`,
			callID:    "call_patch",
			callName:  "workspace.apply_patch",
			wantName:  "apply_patch",
			wantSpace: "workspace",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name+"/non-streaming", func(t *testing.T) {
			var captured api.ChatRequest
			router := gin.New()
			router.Use(ResponsesMiddleware(), captureRequestMiddleware(&captured))
			router.POST("/v1/responses", func(c *gin.Context) {
				c.JSON(http.StatusOK, api.ChatResponse{
					Message: api.Message{
						Role: "assistant",
						ToolCalls: []api.ToolCall{
							{ID: tt.callID, Function: api.ToolCallFunction{Name: tt.callName, Arguments: testArgs(map[string]any{"input": patch})}},
							{ID: "call_lookup", Function: api.ToolCallFunction{Name: "lookup", Arguments: testArgs(map[string]any{"key": "kiwi"})}},
						},
					},
					Done: true,
				})
			})

			body := `{"model":"test","input":"Call apply_patch exactly once.","tools":` + tt.tools + `,"stream":false}`
			req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			resp := httptest.NewRecorder()
			router.ServeHTTP(resp, req)

			if resp.Code != http.StatusOK {
				t.Fatalf("status = %d, body = %s", resp.Code, resp.Body.String())
			}
			var response struct {
				Output []map[string]any `json:"output"`
			}
			if err := json.Unmarshal(resp.Body.Bytes(), &response); err != nil {
				t.Fatalf("decode response: %v: %s", err, resp.Body.String())
			}
			var custom map[string]any
			var function map[string]any
			for _, item := range response.Output {
				switch item["name"] {
				case tt.wantName:
					custom = item
				case "lookup":
					function = item
				}
			}
			if custom == nil {
				t.Fatalf("output missing custom tool call: %#v", response.Output)
			}
			if got := custom["type"]; got != "custom_tool_call" {
				t.Fatalf("custom tool call type = %v, want custom_tool_call; item = %#v", got, custom)
			}
			if got := custom["input"]; got != patch {
				t.Fatalf("custom tool call input = %#v, want %q", got, patch)
			}
			if _, ok := custom["arguments"]; ok {
				t.Fatalf("custom tool call unexpectedly has arguments: %#v", custom)
			}
			if tt.wantSpace != "" {
				if got := custom["namespace"]; got != tt.wantSpace {
					t.Fatalf("custom tool call namespace = %#v, want %q", got, tt.wantSpace)
				}
			}
			if function == nil || function["type"] != "function_call" || function["arguments"] == nil {
				t.Fatalf("ordinary function call changed: %#v", function)
			}

			var internalTool *api.Tool
			for i := range captured.Tools {
				name := captured.Tools[i].Function.Name
				if name == tt.callName {
					internalTool = &captured.Tools[i]
				}
			}
			if internalTool == nil {
				t.Fatalf("captured tools missing %q: %#v", tt.callName, captured.Tools)
			}
			if internalTool.Type != "function" || internalTool.Function.Parameters.Type != "object" {
				t.Fatalf("internal custom tool = %#v, want function with input schema", internalTool)
			}
			properties := internalTool.Function.Parameters.Properties.ToMap()
			if _, ok := properties["input"]; !ok {
				t.Fatalf("internal custom tool parameters = %#v, want input property", internalTool.Function.Parameters)
			}
		})

		t.Run(tt.name+"/streaming", func(t *testing.T) {
			router := gin.New()
			router.Use(ResponsesMiddleware())
			router.POST("/v1/responses", func(c *gin.Context) {
				c.JSON(http.StatusOK, api.ChatResponse{
					Message: api.Message{
						Role: "assistant",
						ToolCalls: []api.ToolCall{
							{ID: tt.callID, Function: api.ToolCallFunction{Name: tt.callName, Arguments: testArgs(map[string]any{"input": patch})}},
						},
					},
					Done: true,
				})
			})

			body := `{"model":"test","input":"Call apply_patch exactly once.","tools":` + tt.tools + `,"stream":true}`
			req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			resp := httptest.NewRecorder()
			router.ServeHTTP(resp, req)

			if resp.Code != http.StatusOK {
				t.Fatalf("status = %d, body = %s", resp.Code, resp.Body.String())
			}
			var doneItem map[string]any
			var inputDelta, inputDone any
			for _, frame := range strings.Split(resp.Body.String(), "\n\n") {
				var data string
				for _, line := range strings.Split(frame, "\n") {
					if strings.HasPrefix(line, "data: ") {
						data = strings.TrimPrefix(line, "data: ")
						break
					}
				}
				if data == "" {
					continue
				}
				var event map[string]any
				if err := json.Unmarshal([]byte(data), &event); err != nil {
					t.Fatalf("decode event: %v: %s", err, data)
				}
				switch event["type"] {
				case "response.output_item.done":
					item, _ := event["item"].(map[string]any)
					if item["name"] == tt.wantName {
						doneItem = item
					}
				case "response.custom_tool_call_input.delta":
					inputDelta = event["delta"]
				case "response.custom_tool_call_input.done":
					inputDone = event["input"]
				}
			}
			if doneItem == nil {
				t.Fatalf("stream missing custom output_item.done: %s", resp.Body.String())
			}
			if got := doneItem["type"]; got != "custom_tool_call" {
				t.Fatalf("streamed custom tool item type = %v, want custom_tool_call; item = %#v", got, doneItem)
			}
			if got := doneItem["input"]; got != patch {
				t.Fatalf("streamed custom tool input = %#v, want %q", got, patch)
			}
			if inputDelta != patch || inputDone != patch {
				t.Fatalf("custom tool input events = delta %#v done %#v, want %q", inputDelta, inputDone, patch)
			}
		})
	}
}
