//go:build windows || darwin

package ui

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/types/model"
)

func TestDesktopChatThinkingTransport(t *testing.T) {
	for _, tc := range []struct {
		name     string
		input    string
		capable  bool
		expected string
	}{
		{"disabled", `,"think":false`, true, "false"},
		{"enabled", `,"think":true`, true, "true"},
		{"named level", `,"think":"low"`, true, `"low"`},
		{"capable default", "", true, "true"},
		{"noncapable default", "", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			payloads := make(chan map[string]json.RawMessage, 1)
			local := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/show":
					show := api.ShowResponse{}
					if tc.capable {
						show.Capabilities = []model.Capability{model.CapabilityThinking}
					}
					_ = json.NewEncoder(w).Encode(show)
				case "/api/chat":
					var payload map[string]json.RawMessage
					if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
						http.Error(w, "decode chat request", http.StatusBadRequest)
						return
					}
					select {
					case payloads <- payload:
					default:
						http.Error(w, "unexpected second chat request", http.StatusBadRequest)
						return
					}
					_ = json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "391"}})
				default:
					http.NotFound(w, r)
				}
			}))
			defer local.Close()
			t.Setenv("OLLAMA_HOST", local.URL)
			database := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
			defer database.Close()
			server := &Server{Store: database}
			request := httptest.NewRequest(http.MethodPost, "/api/v1/chat/new", strings.NewReader(`{"model":"test-model","prompt":"17 x 23"`+tc.input+`}`))
			request.SetPathValue("id", "new")
			response := httptest.NewRecorder()
			if err := server.chat(response, request); err != nil {
				t.Fatal(err)
			}
			select {
			case payload := <-payloads:
				if got := string(payload["think"]); got != tc.expected {
					t.Errorf("think = %q, want %q", got, tc.expected)
				}
			default:
				t.Fatalf("chat endpoint was never called, desktop response: %s", response.Body.String())
			}
		})
	}
}
