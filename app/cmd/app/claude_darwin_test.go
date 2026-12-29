package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// What an open Claude Desktop still asks the app goes on to Ollama's server, with the
// models its names stand for.
func TestPassClaudeOn(t *testing.T) {
	ollama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		fmt.Fprintf(w, "%s %s %s %s", r.Method, r.URL, r.Header.Get("X-Ollama-Models"), body)
	}))
	defer ollama.Close()
	t.Setenv("OLLAMA_HOST", ollama.URL)

	var headers atomic.Pointer[map[string]string]
	claude := passClaudeOn(&headers)
	for _, want := range []string{
		`POST /v1/messages?beta=true  {"model":"claude-opus-5"}`,
		`POST /v1/messages?beta=true {"claude-opus-5":"qwen4"} {"model":"claude-opus-5"}`,
	} {
		w := httptest.NewRecorder()
		claude.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/messages?beta=true", strings.NewReader(`{"model":"claude-opus-5"}`)))
		if got := w.Body.String(); got != want {
			t.Errorf("Ollama got %s, want %s", got, want)
		}
		headers.Store(&map[string]string{"X-Ollama-Models": `{"claude-opus-5":"qwen4"}`})
	}
}
