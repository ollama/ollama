package server

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

// Recovery of an abandoned Nemotron tool call, end to end through the chat
// handler: it follows the thinking mode of the rendered prompt (including inline
// /think and /no_think) and the done reason.
func TestChatNemotronAbandonedToolCallRecovery(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	mock := &mockRunner{}
	s := newServerWithMockRunner(t, mock)
	const modelName = "review-nemotron"
	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "nemotron_h_moe",
		"nemotron_h_moe.context_length": uint32(4096),
	}, nil)
	stream := false
	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: modelName, Files: map[string]string{"model.gguf": digest}, Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("create model: %d %s", w.Code, w.Body)
	}

	var tools []api.Tool
	for _, name := range []string{"scratchpad", "list_machines", "write_file"} {
		params := api.ToolFunctionParameters{Type: "object", Properties: api.NewToolPropertiesMap()}
		if name != "list_machines" {
			params.Properties.Set("text", api.ToolProperty{Type: api.PropertyType{"string"}})
			params.Required = []string{"text"}
		}
		tools = append(tools, api.Tool{Type: "function", Function: api.ToolFunction{Name: name, Parameters: params}})
	}
	const scratch = "<tool_call><function=scratchpad><parameter=text>notes</think>\n"
	const list = "<tool_call><function=list_machines></function></tool_call>"
	const captured = scratch + list
	off := &api.ThinkValue{Value: false}
	for _, tc := range []struct {
		name         string
		think        *api.ThinkValue
		prompt       string
		raw          string
		reason       llm.DoneReason
		stop         bool
		wantThinking bool
		wantList     bool
	}{
		{name: "explicit_off", think: off, raw: captured, wantList: true},
		{name: "default_on", raw: captured, wantThinking: true},
		{name: "token_limit", think: off, raw: captured, reason: llm.DoneReasonLength},
		{name: "configured_stop", think: off, raw: captured, stop: true},
		{name: "inline_off", prompt: " /no_think", raw: captured, wantList: true},
		{name: "inline_on", think: off, prompt: " /think", raw: captured, wantThinking: true},
		{name: "missing_required_argument", think: off, raw: scratch + `<tool_call><function=write_file>{"text":"hi"}</function></tool_call>`},
		// A quoted example ending in </think> right before a complete call looks
		// the same as the failure and is recovered. Documented on
		// recoverAbandonedToolCall.
		{name: "quoted_boundary_is_ambiguous", think: off, raw: "<tool_call><function=write_file><parameter=text>Example: </think>\n" + list, wantList: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mock.CompletionFn = func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
				emit(llm.CompletionResponse{Content: tc.raw})
				emit(llm.CompletionResponse{Done: true, DoneReason: tc.reason})
				return nil
			}
			opts := map[string]any{}
			if tc.stop {
				opts["stop"] = []string{"END"}
			}
			w := createRequest(t, s.ChatHandler, api.ChatRequest{
				Model: modelName, Messages: []api.Message{{Role: "user", Content: "Hello" + tc.prompt}},
				Tools: tools, Think: tc.think, Options: opts, Stream: &stream,
			})
			suffix := "<think></think>"
			if tc.wantThinking {
				suffix = "<think>"
			}
			if !strings.HasSuffix(strings.TrimSpace(mock.CompletionRequest.Prompt), suffix) {
				t.Fatalf("expected rendered assistant prefix to end in %q", suffix)
			}
			if w.Code == http.StatusInternalServerError && !tc.wantList && strings.Contains(w.Body.String(), "XML syntax error") {
				return
			}
			if w.Code != http.StatusOK {
				t.Fatalf("chat returned HTTP %d: %s", w.Code, w.Body)
			}
			var resp api.ChatResponse
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			calls := resp.Message.ToolCalls
			if tc.wantList {
				if len(calls) != 1 || calls[0].Function.Name != "list_machines" {
					t.Fatalf("expected one list_machines call, got %s", w.Body)
				}
				return
			}
			for _, call := range calls {
				if tc.name == "missing_required_argument" && call.Function.Name == "write_file" && call.Function.Arguments.ToMap()["text"] == "hi" {
					continue
				}
				t.Errorf("unexpected recovered call %q with arguments %v", call.Function.Name, call.Function.Arguments.ToMap())
			}
		})
	}
}
