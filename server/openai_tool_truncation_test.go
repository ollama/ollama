package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/openai"
)

func TestOpenAIDropIncompleteToolCalls(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")

	mock := mockRunner{contextLength: 4096}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "native", gguftest.KV{"tokenizer.chat_template": "{{ tools }} {{ messages }}"}, "", nil)

	router := gin.New()
	router.POST("/api/chat", s.ChatHandler)
	router.POST("/v1/chat/completions", middleware.ChatMiddleware(), s.ChatHandler)
	router.POST("/v1/responses", middleware.ResponsesMiddleware(), s.ChatHandler)

	const (
		wantCallID   = "call_1"
		wantCallName = "read_file"
		wantCallArgs = `{"path":"README.md"}`
		chatToolJSON = `[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]`
		respToolJSON = `[{"type":"function","name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}]`
	)

	completeCall := func() api.ToolCall {
		args := api.NewToolCallFunctionArguments()
		args.Set("path", "README.md")
		return api.ToolCall{
			ID: wantCallID,
			Function: api.ToolCallFunction{
				Name:      wantCallName,
				Arguments: args,
			},
		}
	}

	for _, tt := range []struct {
		name      string
		toolCalls []api.ToolCall
	}{
		{name: "all_dropped", toolCalls: nil},
		{name: "complete_call_survives", toolCalls: []api.ToolCall{completeCall()}},
	} {
		mock.ChatFn = func(_ context.Context, _ llm.ChatRequest, yield func(llm.ChatResponse)) error {
			// Emit partial text first so streaming exercises ChatWriter's empty-trailer
			// path when all tool calls are dropped and ResponsesWriter closing an open
			// message item with status "incomplete".
			yield(llm.ChatResponse{
				Message: api.Message{Role: "assistant", Content: "partial"},
			})
			yield(llm.ChatResponse{
				Message:    api.Message{Role: "assistant", ToolCalls: tt.toolCalls},
				Done:       true,
				DoneReason: llm.DoneReasonLength,
			})
			return nil
		}

		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("chat_completions/%s/stream=%t", tt.name, stream), func(t *testing.T) {
				mock.ChatRequest = llm.ChatRequest{}
				body := fmt.Sprintf(`{"model":"native","max_tokens":16,"stream":%t,"messages":[{"role":"user","content":"hi"}],"tools":%s}`, stream, chatToolJSON)
				w := NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
				if !mock.ChatRequest.DropIncompleteToolCalls {
					t.Fatal("expected /v1/chat/completions to set DropIncompleteToolCalls")
				}
				if w.Code != http.StatusOK {
					t.Fatalf("got %d %s, want 200", w.Code, w.Body.String())
				}
				if stream {
					if ct := w.Result().Header.Get("Content-Type"); ct != "text/event-stream" {
						t.Fatalf("Content-Type = %q, want text/event-stream", ct)
					}
					chunks, sawDone := parseChatCompletionSSE(t, w.Body.String())
					if !sawDone {
						t.Fatalf("missing data: [DONE] in stream: %s", w.Body.String())
					}
					var finishReasons []string
					var gotCalls []openai.ToolCall
					for _, chunk := range chunks {
						for _, choice := range chunk.Choices {
							if choice.FinishReason != nil {
								finishReasons = append(finishReasons, *choice.FinishReason)
							}
							gotCalls = append(gotCalls, choice.Delta.ToolCalls...)
						}
					}
					if len(finishReasons) != 1 || finishReasons[0] != "length" {
						t.Fatalf("finishReasons = %v, want [length] (stream: %s)", finishReasons, w.Body.String())
					}
					if len(gotCalls) != len(tt.toolCalls) {
						t.Fatalf("got %d streamed tool calls (%+v), want %d", len(gotCalls), gotCalls, len(tt.toolCalls))
					}
					if len(tt.toolCalls) > 0 {
						got := gotCalls[0]
						if got.ID != wantCallID || got.Function.Name != wantCallName || got.Function.Arguments != wantCallArgs {
							t.Fatalf("unexpected streamed tool call: %+v", got)
						}
					}
					return
				}

				var resp openai.ChatCompletion
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Fatalf("unmarshal response: %v (%s)", err, w.Body.String())
				}
				if len(resp.Choices) != 1 || resp.Choices[0].FinishReason == nil || *resp.Choices[0].FinishReason != "length" {
					t.Fatalf("expected finish_reason=length, got %+v", resp.Choices)
				}
				gotCalls := resp.Choices[0].Message.ToolCalls
				if len(gotCalls) != len(tt.toolCalls) {
					t.Fatalf("got %d tool calls, want %d: %+v", len(gotCalls), len(tt.toolCalls), gotCalls)
				}
				if len(tt.toolCalls) > 0 {
					got := gotCalls[0]
					if got.ID != wantCallID || got.Function.Name != wantCallName || got.Function.Arguments != wantCallArgs {
						t.Fatalf("unexpected tool call: %+v", got)
					}
				}
			})

			t.Run(fmt.Sprintf("responses/%s/stream=%t", tt.name, stream), func(t *testing.T) {
				mock.ChatRequest = llm.ChatRequest{}
				body := fmt.Sprintf(`{"model":"native","max_output_tokens":16,"stream":%t,"input":"hi","tools":%s}`, stream, respToolJSON)
				w := NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
				if !mock.ChatRequest.DropIncompleteToolCalls {
					t.Fatal("expected /v1/responses to set DropIncompleteToolCalls")
				}
				if w.Code != http.StatusOK {
					t.Fatalf("got %d %s, want 200", w.Code, w.Body.String())
				}
				if stream {
					if ct := w.Result().Header.Get("Content-Type"); ct != "text/event-stream" {
						t.Fatalf("Content-Type = %q, want text/event-stream", ct)
					}
					events := parseResponsesSSE(t, w.Body.String())
					var incompleteResp *openai.ResponsesResponse
					var msgStatus string
					for _, ev := range events {
						if ev.name == "response.failed" {
							t.Fatalf("unexpected response.failed event: %s", ev.data)
						}
						if ev.name == "response.output_item.done" {
							var payload struct {
								Item openai.ResponsesOutputItem `json:"item"`
							}
							if err := json.Unmarshal([]byte(ev.data), &payload); err != nil {
								t.Fatalf("unmarshal output_item.done: %v (%s)", err, ev.data)
							}
							if payload.Item.Type == "message" {
								msgStatus = payload.Item.Status
							}
						}
						if ev.name == "response.incomplete" {
							if incompleteResp != nil {
								t.Fatalf("expected single response.incomplete event, got multiple: %s", w.Body.String())
							}
							var payload struct {
								Response openai.ResponsesResponse `json:"response"`
							}
							if err := json.Unmarshal([]byte(ev.data), &payload); err != nil {
								t.Fatalf("unmarshal response.incomplete: %v (%s)", err, ev.data)
							}
							incompleteResp = &payload.Response
						}
					}
					wantMsgStatus := "incomplete"
					if len(tt.toolCalls) > 0 {
						// processToolCalls closes the preceding message item as completed before emitting the surviving call.
						wantMsgStatus = "completed"
					}
					if msgStatus != wantMsgStatus {
						t.Fatalf("streamed message item status = %q, want %q", msgStatus, wantMsgStatus)
					}
					if incompleteResp == nil {
						t.Fatalf("missing response.incomplete event in stream: %s", w.Body.String())
					}
					assertResponsesOutput(t, *incompleteResp, len(tt.toolCalls), wantCallID, wantCallName, wantCallArgs)
					return
				}

				var resp openai.ResponsesResponse
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Fatalf("unmarshal response: %v (%s)", err, w.Body.String())
				}
				assertResponsesOutput(t, resp, len(tt.toolCalls), wantCallID, wantCallName, wantCallArgs)
			})
		}
	}

	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("native_chat_unchanged/stream=%t", stream), func(t *testing.T) {
			mock.ChatRequest = llm.ChatRequest{}
			mock.ChatFn = func(_ context.Context, _ llm.ChatRequest, yield func(llm.ChatResponse)) error {
				yield(llm.ChatResponse{Done: true, DoneReason: llm.DoneReasonLength})
				return nil
			}
			body := fmt.Sprintf(`{"model":"native","stream":%t,"messages":[{"role":"user","content":"hi"}]}`, stream)
			w := NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(body)))
			if mock.ChatRequest.DropIncompleteToolCalls {
				t.Fatal("native /api/chat must leave DropIncompleteToolCalls false")
			}
			if w.Code != http.StatusOK {
				t.Fatalf("got %d %s, want 200", w.Code, w.Body.String())
			}
		})
	}
}

type sseEvent struct {
	name string
	data string
}

func parseChatCompletionSSE(t *testing.T, body string) ([]openai.ChatCompletionChunk, bool) {
	t.Helper()
	var chunks []openai.ChatCompletionChunk
	sawDone := false
	for _, line := range strings.Split(body, "\n") {
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			continue
		}
		var errResp struct {
			Error json.RawMessage `json:"error"`
		}
		if err := json.Unmarshal([]byte(payload), &errResp); err == nil && len(errResp.Error) > 0 && string(errResp.Error) != "null" {
			t.Fatalf("unexpected error frame in stream: %s", payload)
		}
		var chunk openai.ChatCompletionChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			t.Fatalf("unmarshal SSE chunk: %v (%s)", err, payload)
		}
		chunks = append(chunks, chunk)
	}
	return chunks, sawDone
}

func parseResponsesSSE(t *testing.T, body string) []sseEvent {
	t.Helper()
	var events []sseEvent
	var cur sseEvent
	for _, line := range strings.Split(body, "\n") {
		switch {
		case strings.HasPrefix(line, "event: "):
			cur.name = strings.TrimPrefix(line, "event: ")
		case strings.HasPrefix(line, "data: "):
			cur.data = strings.TrimPrefix(line, "data: ")
		case line == "":
			if cur.name != "" || cur.data != "" {
				events = append(events, cur)
				cur = sseEvent{}
			}
		}
	}
	if cur.name != "" || cur.data != "" {
		events = append(events, cur)
	}
	return events
}

func assertResponsesOutput(t *testing.T, resp openai.ResponsesResponse, wantCalls int, wantID, wantName, wantArgs string) {
	t.Helper()
	if resp.Status != "incomplete" || resp.IncompleteDetails == nil || resp.IncompleteDetails.Reason != "max_output_tokens" {
		t.Fatalf("expected incomplete/max_output_tokens, got status=%q incomplete_details=%+v", resp.Status, resp.IncompleteDetails)
	}
	var gotCalls []openai.ResponsesOutputItem
	for _, item := range resp.Output {
		if item.Type == "function_call" {
			gotCalls = append(gotCalls, item)
		}
	}
	if len(gotCalls) != wantCalls {
		t.Fatalf("got %d function_call items, want %d: %+v", len(gotCalls), wantCalls, resp.Output)
	}
	if wantCalls > 0 {
		got := gotCalls[0]
		if got.Status != "completed" || got.CallID != wantID || got.Name != wantName || got.Arguments != wantArgs {
			t.Fatalf("unexpected function_call item: %+v", got)
		}
	}
}
