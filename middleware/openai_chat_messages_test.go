package middleware

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/openai"
)

// Regression test for ollama/ollama#20005: a wrong-typed `messages` value on
// POST /v1/chat/completions must be rejected by the request validator with a
// caller-facing message, not with the raw Go decoder error that leaks
// internal package/struct names (openai.Message, ChatCompletionRequest).
func TestChatMiddleware_WrongTypedMessages(t *testing.T) {
	gin.SetMode(gin.TestMode)

	router := gin.New()
	router.Use(ChatMiddleware())
	router.Handle(http.MethodPost, "/v1/chat/completions", func(c *gin.Context) {
		c.Status(http.StatusOK)
	})

	testCases := []struct {
		name string
		body string
		want string
	}{
		{
			name: "messages is a string",
			body: `{"model":"smollm2:135m","messages":"not-an-array"}`,
			want: "messages must be an array of objects; got string",
		},
		{
			name: "messages is a number",
			body: `{"model":"smollm2:135m","messages":42}`,
			want: "messages must be an array of objects; got number",
		},
		{
			name: "messages is an object",
			body: `{"model":"smollm2:135m","messages":{"role":"user"}}`,
			want: "messages must be an array of objects; got object",
		},
		{
			name: "messages is a boolean",
			body: `{"model":"smollm2:135m","messages":true}`,
			want: "messages must be an array of objects; got boolean",
		},
		{
			name: "message element is a string",
			body: `{"model":"smollm2:135m","messages":["hello"]}`,
			want: "messages must be an array of objects; got string at index 0",
		},
		{
			name: "message element is a number",
			body: `{"model":"smollm2:135m","messages":[{"role":"user","content":"hi"}, 7]}`,
			want: "messages must be an array of objects; got number at index 1",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			req, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(tc.body))
			req.Header.Set("Content-Type", "application/json")

			resp := httptest.NewRecorder()
			router.ServeHTTP(resp, req)

			if resp.Code != http.StatusBadRequest {
				t.Fatalf("expected status 400, got %d: %s", resp.Code, resp.Body.String())
			}

			var errResp openai.ErrorResponse
			if err := json.Unmarshal(resp.Body.Bytes(), &errResp); err != nil {
				t.Fatalf("failed to unmarshal error response: %v: %s", err, resp.Body.String())
			}
			if errResp.Error.Message != tc.want {
				t.Fatalf("expected error message %q, got %q", tc.want, errResp.Error.Message)
			}
			if errResp.Error.Type != "invalid_request_error" {
				t.Fatalf("expected error type %q, got %q", "invalid_request_error", errResp.Error.Type)
			}
			for _, leaked := range []string{"openai.Message", "ChatCompletionRequest", "cannot unmarshal"} {
				if strings.Contains(resp.Body.String(), leaked) {
					t.Fatalf("response leaks internal decoder detail %q: %s", leaked, resp.Body.String())
				}
			}
		})
	}
}

func TestChatMiddleware_WrongTypedMessages_ValidBodiesStillPass(t *testing.T) {
	gin.SetMode(gin.TestMode)

	router := gin.New()
	router.Use(ChatMiddleware())
	router.Handle(http.MethodPost, "/v1/chat/completions", func(c *gin.Context) {
		c.Status(http.StatusOK)
	})

	// A well-formed body reaches the endpoint.
	req, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"smollm2:135m","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)
	if resp.Code != http.StatusOK {
		t.Fatalf("expected status 200 for a valid body, got %d: %s", resp.Code, resp.Body.String())
	}

	// An empty messages array is still rejected by the existing validator
	// wording, unchanged.
	req, _ = http.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"smollm2:135m","messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	resp = httptest.NewRecorder()
	router.ServeHTTP(resp, req)
	if resp.Code != http.StatusBadRequest {
		t.Fatalf("expected status 400 for an empty messages array, got %d: %s", resp.Code, resp.Body.String())
	}
	var errResp openai.ErrorResponse
	if err := json.Unmarshal(resp.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("failed to unmarshal error response: %v: %s", err, resp.Body.String())
	}
	if errResp.Error.Message != "[] is too short - 'messages'" {
		t.Fatalf("expected empty-messages error %q, got %q", "[] is too short - 'messages'", errResp.Error.Message)
	}
}
