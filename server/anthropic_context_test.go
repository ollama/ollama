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

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/types/errtypes"
)

func TestAnthropicContextWindow(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")

	// The runner can have a smaller window than the configured default.
	mock := mockRunner{contextLength: 8}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "native", gguftest.KV{"tokenizer.chat_template": "{{ messages }}"}, "", nil)
	createMinimalGGUFModel(t, s, "rendered", nil, `{{ range .Messages }}{{ .Content }} {{ end }}`, nil)
	router := gin.New()
	router.POST("/api/chat", s.ChatHandler)
	router.POST("/v1/messages", middleware.AnthropicMessagesMiddleware(), s.ChatHandler)

	mock.Template = "one two three four five six seven eight nine"
	mock.ChatFn = func(_ context.Context, req llm.ChatRequest, _ func(llm.ChatResponse)) error {
		if req.Shift || len(req.Messages) != 3 {
			t.Errorf("expected the full history without shifting, got %+v", req)
		}
		return errtypes.PromptTooLongError{PromptTokens: 9, ContextLength: 8, Message: "runner rejected the prompt"}
	}

	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("native/stream=%t", stream), func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"native","shift":false,"truncate":false,"stream":%t,"messages":[{"role":"user","content":"first"},{"role":"assistant","content":"second"},{"role":"user","content":"third"}]}`, stream)
			w := NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(body)))
			if mock.ChatRequest.DropIncompleteToolCalls {
				t.Fatal("native chat must still reject incomplete tool calls")
			}
			if w.Code != http.StatusBadRequest || w.Body.String() != `{"error":"runner rejected the prompt"}` {
				t.Fatalf("unexpected native error: %d %s", w.Code, w.Body.String())
			}
		})

		t.Run(fmt.Sprintf("input/stream=%t", stream), func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"native","max_tokens":16,"stream":%t,"messages":[{"role":"user","content":"one two three four five"},{"role":"assistant","content":"six seven"},{"role":"user","content":"eight nine"}]}`, stream)
			w := NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
			if !mock.ChatRequest.DropIncompleteToolCalls {
				t.Fatal("expected Anthropic requests to discard incomplete tool calls at the limit")
			}
			if w.Code != http.StatusBadRequest || w.Result().Header.Get("Content-Type") != "application/json" {
				t.Fatalf("expected a JSON 400, got %d %s", w.Code, w.Body.String())
			}
			var resp anthropic.ErrorResponse
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			if resp.Type != "error" || resp.Error.Type != "invalid_request_error" || resp.Error.Message != "prompt is too long: 9 tokens > 8 maximum" {
				t.Fatalf("unexpected overflow error: %+v", resp)
			}
		})

		for _, tt := range []struct {
			maxTokens int
			reason    llm.DoneReason
			want      string
		}{
			{16, llm.DoneReasonLength, "model_context_window_exceeded"},
			{2, llm.DoneReasonLength, "max_tokens"},
			{16, llm.DoneReasonStop, "end_turn"},
		} {
			t.Run(fmt.Sprintf("%s/stream=%t", tt.want, stream), func(t *testing.T) {
				mock.CompletionResponse = llm.CompletionResponse{
					Content: "answer", Done: true, DoneReason: tt.reason,
					PromptEvalCount: 6, PromptEvalCachedCount: new(4), EvalCount: 2,
				}
				body := fmt.Sprintf(`{"model":"rendered","max_tokens":%d,"stream":%t,"messages":[{"role":"user","content":"hi"}]}`, tt.maxTokens, stream)
				w := NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
				if mock.CompletionRequest.Shift || mock.CompletionRequest.Truncate {
					t.Fatal("expected both shift and truncate to be disabled")
				}
				got := w.Body.String()
				if w.Code != http.StatusOK || !strings.Contains(got, `"text":"answer"`) || !strings.Contains(got, `"stop_reason":"`+tt.want+`"`) {
					t.Fatalf("expected partial output with %s, got %d %s", tt.want, w.Code, got)
				}
				if stream && (!strings.Contains(got, "event: message_delta") || !strings.Contains(got, "event: message_stop")) {
					t.Fatalf("missing final events: %s", got)
				}
			})
		}
	}
}

func TestAnthropicWebSearchContextWindow(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")

	mock := mockRunner{contextLength: 4096}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "native", gguftest.KV{"tokenizer.chat_template": "{{ tools }} {{ messages }}"}, "", nil)
	router := gin.New()
	router.POST("/v1/messages", middleware.AnthropicMessagesMiddleware(), s.ChatHandler)
	router.POST("/web_search", func(c *gin.Context) {
		c.JSON(http.StatusOK, api.WebSearchResponse{Results: []api.WebSearchResult{{
			Title: "Test", URL: "https://example.com", Content: "search result",
		}}})
	})
	backend := httptest.NewServer(router)
	defer backend.Close()
	t.Setenv("OLLAMA_HOST", backend.URL)
	originalEndpoint := anthropic.WebSearchEndpoint
	anthropic.WebSearchEndpoint = backend.URL + "/web_search"
	t.Cleanup(func() { anthropic.WebSearchEndpoint = originalEndpoint })

	mock.ChatFn = func(_ context.Context, req llm.ChatRequest, yield func(llm.ChatResponse)) error {
		if last := req.Messages[len(req.Messages)-1]; last.Role == "tool" {
			if req.Shift || !req.DropIncompleteToolCalls || len(req.Messages) != 3 || !strings.Contains(last.Content, "search result") {
				t.Errorf("unexpected follow-up: %+v", req)
			}
			return errtypes.PromptTooLongError{PromptTokens: 5010, ContextLength: 4096, Message: "search results did not fit"}
		}
		args := api.NewToolCallFunctionArguments()
		args.Set("query", "test")
		yield(llm.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{
			ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: args},
		}}}})
		yield(llm.ChatResponse{Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 12, EvalCount: 3})
		return nil
	}

	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"native","max_tokens":100,"stream":%t,"messages":[{"role":"user","content":"search"}],"tools":[{"type":"web_search_20250305","name":"web_search"}]}`, stream)
			w := NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
			got := w.Body.String()
			if w.Code != http.StatusOK || strings.Contains(got, "api_error") {
				t.Fatalf("expected completed search, got %d %s", w.Code, got)
			}
			if stream && w.Result().Header.Get("Content-Type") != "text/event-stream" {
				t.Fatal("expected a web search event stream")
			}
			for _, want := range []string{
				`"server_tool_use"`, `"web_search_tool_result"`, `"https://example.com"`,
				`"stop_reason":"model_context_window_exceeded"`,
				`"input_tokens":12`, `"output_tokens":3`,
			} {
				if !strings.Contains(got, want) {
					t.Errorf("missing %s in %s", want, got)
				}
			}
			if stream && (strings.Count(got, "event: message_delta") != 1 || strings.Count(got, "event: message_stop") != 1) {
				t.Fatalf("expected one final delta and stop event, got %s", got)
			}
		})
	}
}
