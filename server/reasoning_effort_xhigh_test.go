package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
)

// qwen4NativeChatTemplate stands in for a Qwen4 GGUF chat template. The think
// tags mark the model as thinking-capable; the effort check is the one that
// returns HTTP 500 when Ollama rewrites "xhigh" to "max" (issue #20598).
const qwen4NativeChatTemplate = "{{ '<think></think>' }}{% if reasoning_effort is defined and reasoning_effort not in ['xhigh', 'high', 'low', 'off'] %}{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}{% endif %}{{ messages[0]['content'] }}"

func TestIssue20598ReasoningEffortXHigh(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	mock := mockRunner{
		CompletionResponse: llm.CompletionResponse{Content: "OK", Done: true, DoneReason: llm.DoneReasonStop},
		ChatFn: func(_ context.Context, _ llm.ChatRequest, fn func(llm.ChatResponse)) error {
			fn(llm.ChatResponse{
				Message:    api.Message{Role: "assistant", Content: "OK"},
				Done:       true,
				DoneReason: llm.DoneReasonStop,
			})
			return nil
		},
	}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "qwen4-gguf", gguftest.KV{
		"tokenizer.chat_template": qwen4NativeChatTemplate,
	}, "", nil)
	createMinimalGGUFModel(t, s, "legacy-go", nil, "{{ .Prompt }}", nil)
	created := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    "qwen-renderer",
		From:     "legacy-go",
		Renderer: "qwen3.8",
		Parser:   "qwen3.5",
		Stream:   &stream,
	})
	if created.Code != http.StatusOK {
		t.Fatalf("create renderer model: %d %s", created.Code, created.Body.String())
	}

	show := createRequest(t, s.ShowHandler, api.ShowRequest{Model: "qwen4-gguf"})
	if show.Code != http.StatusOK {
		t.Fatalf("show: %d %s", show.Code, show.Body.String())
	}
	if strings.Contains(show.Body.String(), `"thinking":`) {
		t.Fatalf("native template must not advertise a renderer thinking contract: %s", show.Body.String())
	}

	chatRouter := gin.New()
	chatRouter.POST("/v1/chat/completions", middleware.ChatMiddleware(lookupThinking), s.ChatHandler)
	responsesRouter := gin.New()
	responsesRouter.POST("/v1/responses", middleware.ResponsesMiddleware(lookupThinking), s.ChatHandler)
	anthropicRouter := gin.New()
	anthropicRouter.POST("/v1/messages", middleware.AnthropicMessagesMiddleware(lookupThinking), s.ChatHandler)

	// Omitted effort on a thinking model with no renderer contract defaults to true.
	for _, tt := range []struct {
		name     string
		extra    string
		want     any
		wantCode int
	}{
		{name: "xhigh", extra: `"reasoning_effort":"xhigh"`, want: "xhigh", wantCode: http.StatusOK},
		{name: "high", extra: `"reasoning_effort":"high"`, want: "high", wantCode: http.StatusOK},
		{name: "low", extra: `"reasoning_effort":"low"`, want: "low", wantCode: http.StatusOK},
		{name: "medium", extra: `"reasoning_effort":"medium"`, want: "medium", wantCode: http.StatusOK},
		{name: "max", extra: `"reasoning_effort":"max"`, want: "max", wantCode: http.StatusOK},
		{name: "none", extra: `"reasoning_effort":"none"`, want: false, wantCode: http.StatusOK},
		{name: "minimal", extra: `"reasoning_effort":"minimal"`, want: "low", wantCode: http.StatusOK},
		{name: "ultra", extra: `"reasoning_effort":"ultra"`, want: "max", wantCode: http.StatusOK},
		{name: "omitted", extra: `"temperature":0`, want: true, wantCode: http.StatusOK},
		{name: "nested xhigh", extra: `"reasoning_effort":"low","reasoning":{"effort":"xhigh"}`, want: "xhigh", wantCode: http.StatusOK},
		{name: "future", extra: `"reasoning_effort":"future"`, wantCode: http.StatusBadRequest},
	} {
		t.Run("chat/"+tt.name, func(t *testing.T) {
			mock.ChatRequest = llm.ChatRequest{}
			body := `{"model":"qwen4-gguf","stream":false,"messages":[{"role":"user","content":"Say OK"}],` + tt.extra + `}`
			rec := httptest.NewRecorder()
			chatRouter.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
			if rec.Code != tt.wantCode {
				t.Fatalf("status=%d, want %d: %s", rec.Code, tt.wantCode, rec.Body.String())
			}
			if tt.wantCode != http.StatusOK {
				return
			}
			if got := thinkOf(mock.ChatRequest.Think); got != tt.want {
				t.Fatalf("runner think=%#v, want %#v", got, tt.want)
			}
		})
	}

	t.Run("responses/xhigh", func(t *testing.T) {
		mock.ChatRequest = llm.ChatRequest{}
		body := `{"model":"qwen4-gguf","stream":false,"input":"Say OK","reasoning":{"effort":"xhigh"}}`
		rec := httptest.NewRecorder()
		responsesRouter.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d: %s", rec.Code, rec.Body.String())
		}
		if got := thinkOf(mock.ChatRequest.Think); got != "xhigh" {
			t.Fatalf("runner think=%#v, want xhigh", got)
		}
	})

	t.Run("anthropic/xhigh stays high", func(t *testing.T) {
		mock.ChatRequest = llm.ChatRequest{}
		body := `{"model":"qwen4-gguf","stream":false,"max_tokens":64,"messages":[{"role":"user","content":"Say OK"}],"output_config":{"effort":"xhigh"}}`
		rec := httptest.NewRecorder()
		anthropicRouter.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d: %s", rec.Code, rec.Body.String())
		}
		if got := thinkOf(mock.ChatRequest.Think); got != "high" {
			t.Fatalf("runner think=%#v, want high", got)
		}
	})

	for _, tt := range []struct {
		name, model, extra string
		want               any
	}{
		{name: "legacy aliases xhigh to max", model: "legacy-go", extra: `"reasoning_effort":"xhigh"`, want: "max"},
		{name: "legacy keeps high", model: "legacy-go", extra: `"reasoning_effort":"high"`, want: "high"},
		{name: "legacy none", model: "legacy-go", extra: `"reasoning_effort":"none"`, want: false},
		{name: "renderer keeps xhigh", model: "qwen-renderer", extra: `"reasoning_effort":"xhigh"`, want: "xhigh"},
		{name: "renderer keeps medium", model: "qwen-renderer", extra: `"reasoning_effort":"medium"`, want: "medium"},
	} {
		t.Run("convert/"+tt.name, func(t *testing.T) {
			code, got, resp := captureConvertedThink(t, middleware.ChatMiddleware(lookupThinking), `{"model":"`+tt.model+`","messages":[{"role":"user","content":"Say OK"}],`+tt.extra+`}`)
			if code != http.StatusOK {
				t.Fatalf("status=%d: %s", code, resp)
			}
			if got != tt.want {
				t.Fatalf("think=%#v, want %#v", got, tt.want)
			}
		})
	}

	for _, tt := range []struct {
		name     string
		think    any
		want     any
		wantCode int
	}{
		{name: "xhigh", think: "xhigh", want: "xhigh", wantCode: http.StatusOK},
		{name: "high", think: "high", want: "high", wantCode: http.StatusOK},
		{name: "medium", think: "medium", want: "medium", wantCode: http.StatusOK},
		{name: "low", think: "low", want: "low", wantCode: http.StatusOK},
		{name: "max", think: "max", want: "max", wantCode: http.StatusOK},
		{name: "true", think: true, want: true, wantCode: http.StatusOK},
		{name: "false", think: false, want: false, wantCode: http.StatusOK},
		{name: "future", think: "future", wantCode: http.StatusBadRequest},
		{name: "nope", think: "nope", wantCode: http.StatusBadRequest},
	} {
		t.Run("api/chat/"+tt.name, func(t *testing.T) {
			mock.ChatRequest = llm.ChatRequest{}
			rec := createRequest(t, s.ChatHandler, api.ChatRequest{
				Model:    "qwen4-gguf",
				Messages: []api.Message{{Role: "user", Content: "Say OK"}},
				Think:    &api.ThinkValue{Value: tt.think},
				Stream:   &stream,
			})
			if rec.Code != tt.wantCode {
				t.Fatalf("status=%d, want %d: %s", rec.Code, tt.wantCode, rec.Body.String())
			}
			if tt.wantCode != http.StatusOK {
				if !strings.Contains(rec.Body.String(), "invalid think value") {
					t.Fatalf("expected legacy validation error: %s", rec.Body.String())
				}
				return
			}
			if got := thinkOf(mock.ChatRequest.Think); got != tt.want {
				t.Fatalf("runner think=%#v, want %#v", got, tt.want)
			}
		})
	}

	t.Run("api/generate/xhigh", func(t *testing.T) {
		mock.ChatRequest = llm.ChatRequest{}
		rec := createRequest(t, s.GenerateHandler, api.GenerateRequest{
			Model:  "qwen4-gguf",
			Prompt: "Say OK",
			Think:  &api.ThinkValue{Value: "xhigh"},
			Stream: &stream,
		})
		if rec.Code != http.StatusOK {
			t.Fatalf("status=%d: %s", rec.Code, rec.Body.String())
		}
		if got := thinkOf(mock.ChatRequest.Think); got != "xhigh" {
			t.Fatalf("template think=%#v, want xhigh", got)
		}
	})

	t.Run("api/chat legacy xhigh still rejected", func(t *testing.T) {
		rec := createRequest(t, s.ChatHandler, api.ChatRequest{
			Model:    "legacy-go",
			Messages: []api.Message{{Role: "user", Content: "Say OK"}},
			Think:    &api.ThinkValue{Value: "xhigh"},
			Stream:   &stream,
		})
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "invalid think value") {
			t.Fatalf("status=%d body=%s, want 400 invalid think value", rec.Code, rec.Body.String())
		}
	})
}

func captureConvertedThink(t *testing.T, mw gin.HandlerFunc, body string) (int, any, string) {
	t.Helper()
	var captured api.ChatRequest
	router := gin.New()
	router.POST("/", mw, func(c *gin.Context) {
		if err := json.NewDecoder(c.Request.Body).Decode(&captured); err != nil {
			t.Error(err)
		}
		c.Status(http.StatusOK)
	})
	req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec.Code, thinkOf(captured.Think), rec.Body.String()
}

func thinkOf(think *api.ThinkValue) any {
	if think == nil {
		return nil
	}
	return think.Value
}
