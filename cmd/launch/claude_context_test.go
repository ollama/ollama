package launch

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
)

type contextTestTransport func(*http.Request) (*http.Response, error)

func (f contextTestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestClaudeResolveServingContext(t *testing.T) {
	for _, tt := range []struct {
		name, body string
		status     int
		want       int
		format     string
	}{
		{name: "known unloaded model", body: `{"serving_context_length":65536,"model_info":{"gemma4.context_length":262144}}`, want: 65536},
		{name: "automatic local GGUF completion", body: `{"details":{"format":"gguf"},"capabilities":["completion"],"model_info":{"gemma4.context_length":262144}}`, format: "gguf"},
		{name: "local MLX completion", body: `{"details":{"format":"safetensors"},"capabilities":["completion"]}`, format: "safetensors"},
		{name: "MLX embedding", body: `{"details":{"format":"safetensors"},"capabilities":["embedding"]}`},
		{name: "automatic GGUF embedding", body: `{"details":{"format":"gguf"},"capabilities":["embedding"]}`},
		{name: "old server default is not model capacity", body: `{"context_length":65536,"model_info":{"gemma4.context_length":262144}}`},
		{name: "negative serving limit", body: `{"serving_context_length":-1}`},
		{name: "contradicts architecture maximum", body: `{"serving_context_length":524288,"model_info":{"gemma4.context_length":262144}}`},
		{name: "remote alias", body: `{"serving_context_length":65536,"remote_host":"https://ollama.com","remote_model":"remote"}`},
		{name: "missing model", status: http.StatusNotFound, body: `{"error":"not found"}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_HOST", "http://different.invalid:11434")
			t.Setenv("OLLAMA_CONTEXT_LENGTH", "999999")
			oldConfirm := DefaultConfirmPrompt
			DefaultConfirmPrompt = func(string, ConfirmOptions) (bool, error) {
				t.Fatal("context discovery must not add a launch confirmation")
				return false, nil
			}
			t.Cleanup(func() { DefaultConfirmPrompt = oldConfirm })
			calls := 0
			transport := contextTestTransport(func(req *http.Request) (*http.Response, error) {
				calls++
				if req.URL.Host != "selected.test:12345" || req.URL.Path != "/api/show" {
					t.Fatalf("unexpected metadata route: %s", req.URL)
				}
				var show api.ShowRequest
				if err := json.NewDecoder(req.Body).Decode(&show); err != nil {
					t.Fatal(err)
				}
				if show.Model != "gemma4:latest" || len(show.Options) != 0 {
					t.Fatalf("show request = %+v", show)
				}
				status := tt.status
				if status == 0 {
					status = http.StatusOK
				}
				return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(tt.body)), Header: make(http.Header)}, nil
			})
			u, _ := url.Parse("http://selected.test:12345")
			apiClient := api.NewClient(u, &http.Client{Transport: transport})
			input := []LaunchModel{{Name: "other", ServingContextLength: 8192}, {Name: "gemma4:latest", ContextLength: 262144, ServingContextLength: 12345}}
			client := &launcherClient{
				apiClient: apiClient, recommendationsLoaded: true,
				inventory: &modelInventory{client: apiClient, loaded: true, models: input},
			}
			got := client.resolveRunModels(t.Context(), "claude", []string{"gemma4"})
			if len(got) != 1 || calls != 1 || got[0].ServingContextLength != tt.want || got[0].ContextLength != 262144 {
				t.Fatalf("models = %+v, calls = %d, want selected serving context %d", got, calls, tt.want)
			}
			if got[0].claudeContextFormat != tt.format {
				t.Fatalf("format for context loading = %q, want %q", got[0].claudeContextFormat, tt.format)
			}
			if input[1].ServingContextLength != 12345 || input[0].ServingContextLength != 8192 {
				t.Fatal("mutated model inventory")
			}
		})
	}
}

func TestClaudeResolveServingContextSkipsRemote(t *testing.T) {
	apiClient := api.NewClient(&url.URL{Scheme: "http", Host: "selected.test"}, &http.Client{Transport: contextTestTransport(func(*http.Request) (*http.Response, error) {
		t.Fatal("remote model should keep existing cloud metadata path")
		return nil, nil
	})})
	for _, model := range []LaunchModel{{Name: "example:cloud"}, {Name: "remote-alias", Remote: true}} {
		client := &launcherClient{
			apiClient: apiClient, recommendationsLoaded: true,
			inventory: &modelInventory{client: apiClient, loaded: true, models: []LaunchModel{model}},
		}
		got := client.resolveRunModels(t.Context(), "claude", []string{model.Name})
		if len(got) != 1 || got[0].ServingContextLength != 0 {
			t.Fatalf("remote models = %+v", got)
		}
	}
}

func TestClaudeLocalContextLeavesCompactionPreferences(t *testing.T) {
	t.Setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "150000")
	for _, length := range []int{65536, 196608} {
		env := (&Claude{}).modelEnvVars("local", []LaunchModel{{Name: "local", ContextLength: 262144, ServingContextLength: length}})
		for _, entry := range env {
			if strings.HasPrefix(entry, "CLAUDE_CODE_AUTO_COMPACT_WINDOW=") {
				t.Fatal("local metadata must not override compaction selection", entry)
			}
		}
	}
}

func TestClaudeResolveAutomaticContext(t *testing.T) {
	for _, tc := range []struct {
		name       string
		format     string
		sameFormat bool
		digest     string
		existing   int32
		fixed      int
		want       int
		wantRoutes []string
	}{
		{name: "fixed", format: "gguf", fixed: 65536, want: 65536},
		{name: "already loaded", format: "gguf", existing: 32768, want: 32768, wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
		{name: "loaded with different settings", format: "gguf", existing: 4096, want: 32768, wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
		{name: "cold", format: "gguf", want: 32768, wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
		{name: "MLX with a GGUF variant already running", format: "safetensors", want: 32768, wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
		{name: "MLX with an old runner using the same format", format: "safetensors", sameFormat: true, digest: "selected", want: 32768, wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
		{name: "ambiguous without a digest", format: "safetensors", sameFormat: true, wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
		{name: "selected digest absent", format: "safetensors", digest: "missing", wantRoutes: []string{"POST /api/generate", "GET /api/ps"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			otherFormat := "safetensors"
			if tc.format == "safetensors" {
				otherFormat = "gguf"
			}
			if tc.sameFormat {
				otherFormat = tc.format
			}
			var allocation atomic.Int32
			allocation.Store(tc.existing)
			requests := make(chan string, 4)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				requests <- req.Method + " " + req.URL.Path
				w.Header().Set("Content-Type", "application/json")
				switch req.URL.Path {
				case "/api/generate":
					var load api.GenerateRequest
					if err := json.NewDecoder(req.Body).Decode(&load); err != nil {
						t.Error(err)
						w.WriteHeader(http.StatusBadRequest)
						return
					}
					if load.Model != "gemma4:latest:local" || load.Prompt != "" || len(load.Options) != 0 {
						t.Errorf("expected a local load with default options, got %+v", load)
					}
					allocation.Store(32768)
					io.WriteString(w, `{"done":true,"done_reason":"load"}`)
				case "/api/ps":
					if n := allocation.Load(); n > 0 {
						fmt.Fprintf(w, `{"models":[{"name":"gemma4:latest","digest":"old","context_length":4096,"details":{"format":%q}},{"name":"gemma4:latest","digest":"selected","context_length":%d,"details":{"format":%q}}]}`, otherFormat, n, tc.format)
					} else {
						io.WriteString(w, `{"models":[{"name":"other","context_length":4096}]}`)
					}
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()
			t.Setenv("OLLAMA_HOST", srv.URL)

			models := []LaunchModel{{Name: "gemma4:latest", ContextLength: 262144, claudeContextFormat: tc.format, manifestDigest: tc.digest, ServingContextLength: tc.fixed}}
			got := claudeResolveAutomaticContext(models[0].Name, models)
			if got[0].ServingContextLength != tc.want || models[0].ServingContextLength != tc.fixed {
				t.Fatalf("serving context = %d, want %d; original = %d, want %d", got[0].ServingContextLength, tc.want, models[0].ServingContextLength, tc.fixed)
			}
			if len(requests) != len(tc.wantRoutes) {
				t.Fatalf("got %d requests, want %d", len(requests), len(tc.wantRoutes))
			}
			for _, want := range tc.wantRoutes {
				if got := <-requests; got != want {
					t.Fatalf("request = %q, want %q", got, want)
				}
			}
		})
	}
}
