package server

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The models Claude Desktop sends with its names for them are the ones that answer.
func TestClaudeDesktopMessages(t *testing.T) {
	setTestHome(t, t.TempDir())
	cloud := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if h := r.Header.Get("X-Ollama-Models"); h != "" {
			t.Errorf("ollama.com got %s", h)
		}
		body, _ := io.ReadAll(r.Body)
		w.Write(append([]byte(r.URL.String()+" "), body...))
	}))
	defer cloud.Close()
	old := cloudProxyBaseURL
	cloudProxyBaseURL = cloud.URL
	t.Cleanup(func() { cloudProxyBaseURL = old })
	handler, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}

	const models = `{"claude-opus-5":"qwen4","claude-sonnet-5":"glm-5.4:cloud"}`
	for _, tt := range []struct{ models, name, want string }{
		{models, "claude-opus-5", "model 'qwen4' not found"},
		{models, "claude-sonnet-5", `/v1/messages?beta=true {"max_tokens":1,"messages":[{"role":"user","content":"a<b"}],"model":"glm-5.4"}`},
		{models, "claude-haiku-5", "model 'claude-haiku-5' not found"},
		{models, "llama4", "model 'llama4' not found"},
		{"", "claude-opus-5", "model 'claude-opus-5' not found"},
	} {
		req := httptest.NewRequest(http.MethodPost, "/v1/messages?beta=true", strings.NewReader(`{"model":"`+tt.name+`","max_tokens":1,"messages":[{"role":"user","content":"a<b"}]}`))
		req.Header.Set("X-Ollama-Models", tt.models)
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, req)
		if got := recorder.Body.String(); !strings.Contains(got, tt.want) {
			t.Errorf("%s with %q got %d %s, want %s", tt.name, tt.models, recorder.Code, got, tt.want)
		}
	}
}

// Claude Desktop asks how long its messages are, and others are told that isn't known.
func TestClaudeDesktopCountTokens(t *testing.T) {
	setTestHome(t, t.TempDir())
	handler, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		models, body string
		status       int
		want         string
	}{
		{`{"claude-opus-5":"qwen4"}`, `{"model":"claude-opus-5","messages":[{"role":"user","content":"sixteen letters."}]}`, http.StatusOK, `{"input_tokens":5}`},
		{`{"claude-opus-5":"qwen4"}`, `{"model":`, http.StatusBadRequest, `"type":"invalid_request_error"`},
		{"", `{"model":"qwen4","messages":[{"role":"user","content":"sixteen letters."}]}`, http.StatusNotFound, "404 page not found"},
	} {
		req := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens?beta=true", strings.NewReader(tt.body))
		req.Header.Set("X-Ollama-Models", tt.models)
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, req)
		if got := recorder.Body.String(); recorder.Code != tt.status || !strings.Contains(got, tt.want) {
			t.Errorf("%s from %q got %d %s, want %d %s", tt.body, tt.models, recorder.Code, got, tt.status, tt.want)
		}
	}
}
