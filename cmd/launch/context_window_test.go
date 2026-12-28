package launch

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
)

func TestProcessContextWindowMatchesLatestAlias(t *testing.T) {
	got := processContextWindow(contextModelRef{name: "ornith"}, &api.ProcessResponse{
		Models: []api.ProcessModelResponse{
			{Name: "other:latest", Model: "other:latest", ContextLength: 32768},
			{Name: "ornith:latest", Model: "ornith:latest", ContextLength: 262144},
		},
	})
	if got != 262144 {
		t.Fatalf("context window = %d, want 262144", got)
	}
}

func TestLoadedContextLength(t *testing.T) {
	for _, tt := range []struct {
		name       string
		loadError  bool
		status     int
		processes  string
		wantLength int
	}{
		{"allocated context", false, 200, `{"models":[{"name":"local:latest","context_length":8192}]}`, 8192},
		{"load failure", true, 200, "", 0},
		{"lookup unsupported", false, 404, `{"error":"not found"}`, 0},
		{"lookup unavailable", false, 503, `{"error":"unavailable"}`, 0},
		{"older context metadata", false, 200, `{"models":[{"name":"local:latest"}]}`, 0},
		{"selected model absent", false, 200, `{"models":[{"name":"other:latest","context_length":32768}]}`, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/chat":
					var req api.ChatRequest
					if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != "local" || len(req.Messages) != 0 || len(req.Tools) != 1 || len(req.Options) != 0 {
						t.Errorf("expected load-only request with a tool and no option overrides: %+v, %v", req, err)
					}
					if tt.loadError {
						w.WriteHeader(http.StatusInternalServerError)
						fmt.Fprintln(w, `{"error":"model requires more system memory"}`)
						return
					}
					fmt.Fprintln(w, `{"done":true,"done_reason":"load"}`)
				case "/api/ps":
					if tt.loadError {
						t.Error("looked up context after a failed load")
					}
					w.WriteHeader(tt.status)
					fmt.Fprint(w, tt.processes)
				default:
					t.Errorf("unexpected request: %s", r.URL.Path)
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			t.Setenv("OLLAMA_HOST", srv.URL)
			length, err := loadedContextLength("local")
			if length != tt.wantLength || (err != nil) != tt.loadError {
				t.Fatalf("loadedContextLength = %d, %v; want %d, loadError=%v", length, err, tt.wantLength, tt.loadError)
			}
			if tt.loadError && !strings.Contains(err.Error(), "model requires more system memory") {
				t.Fatalf("load error cause lost: %v", err)
			}
		})
	}
}

func TestLoadedContextLengthWithoutTools(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/chat":
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprintln(w, `{"error":"local does not support tools"}`)
		case "/api/generate":
			fmt.Fprintln(w, `{"done":true,"done_reason":"load"}`)
		case "/api/ps":
			fmt.Fprint(w, `{"models":[{"name":"local:latest","context_length":8192}]}`)
		}
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	if length, err := loadedContextLength("local"); length != 8192 || err != nil {
		t.Fatalf("got %d, %v", length, err)
	}
}

func TestLoadedContextLengthBoundsMetadataWait(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "http://ollama.test")
	synctest.Test(t, func(t *testing.T) {
		transport := contextTestTransport(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Path {
			case "/api/chat":
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(`{"done":true,"done_reason":"load"}`)),
				}, nil
			case "/api/ps":
				<-r.Context().Done()
				return nil, r.Context().Err()
			default:
				t.Fatalf("unexpected request: %s", r.URL)
				return nil, nil
			}
		})
		client := http.DefaultClient
		http.DefaultClient = &http.Client{Transport: transport}
		defer func() { http.DefaultClient = client }()
		started := time.Now()
		length, err := loadedContextLength("local")
		if length != 0 || err != nil {
			t.Fatalf("stalled metadata must allow fallback after successful load: %d, %v", length, err)
		}
		if elapsed := time.Since(started); elapsed != 5*time.Second {
			t.Fatalf("metadata lookup took %v, want 5s", elapsed)
		}
	})
}
