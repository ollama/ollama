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
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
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
	router.POST("/v1/messages", middleware.AnthropicMessagesMiddleware(), s.ChatHandler)

	mock.Template = "one two three four five six seven eight nine"
	mock.ChatFn = func(_ context.Context, req llm.ChatRequest, _ func(llm.ChatResponse)) error {
		if req.Shift || len(req.Messages) != 3 {
			t.Errorf("expected the full history without shifting, got %+v", req)
		}
		return llm.PromptTooLongError{PromptTokens: 9, ContextLength: 8}
	}

	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("input/stream=%t", stream), func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"native","max_tokens":16,"stream":%t,"messages":[{"role":"user","content":"one two three four five"},{"role":"assistant","content":"six seven"},{"role":"user","content":"eight nine"}]}`, stream)
			w := NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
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
