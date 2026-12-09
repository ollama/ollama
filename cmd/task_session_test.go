package cmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestLauncherRunsEmbeddingModel(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			json.NewEncoder(w).Encode(api.ShowResponse{Capabilities: []model.Capability{model.CapabilityEmbedding}})
		case "/api/embed":
			var req api.EmbedRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != "embed" || req.Input != "hello" {
				t.Errorf("embedding request: %+v, %v", req, err)
			}
			json.NewEncoder(w).Encode(api.EmbedResponse{Embeddings: [][]float32{{0.25}}})
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	w.WriteString("hello")
	w.Close()
	stdin := os.Stdin
	os.Stdin = r
	defer func() { os.Stdin = stdin }()
	root := NewCLI()
	root.SetContext(t.Context())
	out := captureStdout(t, func() { err = launchInteractiveModel(root, "embed") })
	if err != nil || !strings.Contains(out, "0.25") {
		t.Fatalf("launcher output %q, error %v", out, err)
	}
}

func TestAgentSessionCompatibility(t *testing.T) {
	chat := &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}
	for _, tt := range []struct {
		name string
		tty  bool
		opts runOptions
		info *api.ShowResponse
		want bool
	}{
		{"terminal prompt", true, runOptions{Prompt: "review this"}, chat, true},
		{"terminal without a prompt", true, runOptions{}, chat, true},
		{"redirected empty input", false, runOptions{}, chat, false},
		{"redirected prompt", false, runOptions{Prompt: "hello"}, chat, true},
		{"structured", true, runOptions{Format: "json"}, chat, true},
		{"custom schema", true, runOptions{Format: `{"type":"object"}`}, chat, false},
		{"keepalive", true, runOptions{KeepAlive: &api.Duration{Duration: time.Minute}}, chat, false},
		{"runner", true, runOptions{Runner: "mlx"}, chat, false},
		{"saved conversation", true, runOptions{}, &api.ShowResponse{Capabilities: chat.Capabilities, Messages: []api.Message{{Role: "user", Content: "hello"}}}, false},
		{"missing audio file", true, runOptions{MultiModal: true, Prompt: "transcribe ./note.wav"}, chat, true},
		{"without tools", true, runOptions{}, &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion}}, true},
		{"plain audio terminal", true, runOptions{}, &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityAudio}}, false},
		{"model-specific thinking", true, runOptions{Think: &api.ThinkValue{Value: "future"}}, chat, false},
		{"without completion", true, runOptions{}, &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityTools}}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := useAgentSession(tt.tty, tt.opts, tt.info); got != tt.want {
				t.Fatalf("task session = %t, want %t", got, tt.want)
			}
		})
	}
}
