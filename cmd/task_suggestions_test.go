package cmd

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestSuggestionThinking(t *testing.T) {
	for _, tc := range []struct {
		name   string
		cap    bool
		values []any
		want   any
		budget int
	}{
		{"nonthinking", false, []any{false}, nil, 64},
		{"unknown controls", true, nil, nil, 64},
		{"optional", true, []any{true, false}, false, 64},
		{"mandatory effort", true, []any{"high", "low", "medium"}, "low", 512},
		{"mandatory boolean", true, []any{true}, true, 512},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var show api.ShowResponse
			if tc.cap {
				show.Capabilities = []model.Capability{model.CapabilityThinking}
			}
			if len(tc.values) > 0 {
				show.Thinking = &model.Thinking{Values: tc.values, Default: tc.values[0]}
			}
			think, budget := suggestionThinking(&show)
			var value any
			if think != nil {
				value = think.Value
			}
			if value != tc.want || budget != tc.budget {
				t.Fatalf("think=%v, budget=%d", value, budget)
			}
		})
	}
}

func TestSuggestionRequest(t *testing.T) {
	t.Setenv("OLLAMA_NO_CLOUD", "false")
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	dir := t.TempDir()
	for _, path := range []string{dir, home} {
		if err := os.WriteFile(filepath.Join(path, "go.mod"), []byte("PRIVATE-MODULE"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "docs"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "docs", "guide.md"), []byte("PRIVATE-DOC"), 0o600); err != nil {
		t.Fatal(err)
	}
	requests := make(chan api.ChatRequest, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		if r.URL.Path != "/api/chat" {
			t.Errorf("unexpected API %s", r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		requests <- req
		content := "Show me how to run the tests."
		if req.Model == "writer:local" {
			content = `{"suggestion":"Show me how to run the tests."}`
		}
		json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Thinking: "INTERNAL", Content: content}})
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{
		sessionCtx: t.Context(), client: api.NewClient(base, server.Client()), dir: dir, cloudEnabled: true,
		info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools, model.CapabilityThinking}, Thinking: &model.Thinking{Values: []any{"high", "low"}, Default: "high"}},
		opts: runOptions{Model: "writer", System: "HIDDEN-SYSTEM", Options: map[string]any{"temperature": 0.7}}, override: "unrelated:cloud",
	}
	get := func(generate func(context.Context) string, model string, think any, budget int) string {
		t.Helper()
		if got := generate(t.Context()); got != "Show me how to run the tests." {
			t.Fatalf("suggestion %q", got)
		}
		req := <-requests
		wantFormat := ""
		if model == "writer:local" {
			wantFormat = suggestionSchema
		}
		if req.Model != model || req.Think == nil || req.Think.Value != think || req.Options["num_predict"] != float64(budget) || len(req.Options) != 1 ||
			string(req.Format) != wantFormat || len(req.Tools) != 0 || !req.IgnoreModelMessages || len(req.Messages) != 2 ||
			req.Messages[0].Role != "system" || req.Messages[1].Role != "user" {
			t.Fatalf("unexpected suggestion request: %+v", req)
		}
		if !strings.Contains(req.Messages[0].Content, "next task in the current folder") {
			t.Fatalf("suggestion instruction = %q", req.Messages[0].Content)
		}
		body, _ := json.Marshal(req)
		for _, secret := range []string{dir, home, "PRIVATE-MODULE", "PRIVATE-DOC", "HIDDEN-SYSTEM", "OLD-HISTORY", "TOOL-RESULT", "PRIVATE-THINKING", "TAIL-MARKER", "unrelated:cloud"} {
			if strings.Contains(string(body), secret) {
				t.Fatalf("suggestion sent %q", secret)
			}
		}
		return req.Messages[1].Content
	}
	const startupPrompt = "Suggest a useful first request for the current folder."
	startup := func() string {
		t.Helper()
		s.cloud = false
		local := get(s.suggestion("", ""), "writer:local", "low", 512)
		s.cloud = true
		cloud := get(s.suggestion("", ""), suggestionCloudModel, false, 64)
		if local != cloud {
			t.Fatalf("startup user prompts differ\nlocal: %q\ncloud: %q", local, cloud)
		}
		return local
	}
	if text := startup(); text != startupPrompt+"\n\n"+suggestionTreeHeader+"\ndocs/\n  guide.md\ngo.mod" {
		t.Fatal(text)
	}
	for _, change := range []func(){
		func() { s.toolsOff = true },
		func() { s.toolsOff = false; s.homePending = true },
		func() { s.homePending = false; s.dir = home },
		func() { s.dir = filepath.VolumeName(dir) + string(filepath.Separator) },
	} {
		change()
		if text := startup(); text != startupPrompt {
			t.Fatalf("startup prompt without tree = %q", text)
		}
	}
	s.dir = dir
	for i := range 25 {
		name := string(rune('a'+i)) + strings.Repeat("界", 75)
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	text := startup()
	tree, ok := strings.CutPrefix(text, startupPrompt+"\n\n")
	if !ok || len(tree)/4 > 1000 || !strings.HasSuffix(text, "\n[truncated]") || strings.Count(text, "\n[truncated]") != 1 {
		t.Fatalf("unexpected truncated prompt (%d bytes of tree): %q", len(tree), text)
	}
	user := api.Message{Role: "user", Content: "Latest request " + strings.Repeat("界", 240) + "TAIL-MARKER"}
	result := &agent.RunResult{Status: agent.RunStatusDone, Messages: []api.Message{
		{Role: "user", Content: "OLD-HISTORY"},
		{Role: "tool", Content: "TOOL-RESULT"},
		{Role: "assistant", Thinking: "PRIVATE-THINKING", Content: "Visible answer " + strings.Repeat("界", 320) + "TAIL-MARKER"},
	}}
	if text := get(s.followupSuggestion(result, user, ""), suggestionCloudModel, false, 64); text != "User request: Latest request "+strings.Repeat("界", 225)+"\nFinal answer: Visible answer "+strings.Repeat("界", 305) {
		t.Fatal(text)
	}
	if s.followupSuggestion(result, user, "notes") != nil || s.followupSuggestion(result, api.Message{Content: "/clear"}, "") != nil {
		t.Fatal("slash or skill scheduled a follow-up")
	}
	user.Images = []api.ImageData{{0, 1, 2}}
	if s.followupSuggestion(result, user, "") != nil {
		t.Fatal("attachment scheduled follow-up")
	}
	user.Images = nil
	result.Status = agent.RunStatusCanceled
	if s.followupSuggestion(result, user, "") != nil {
		t.Fatal("canceled turn scheduled follow-up")
	}
	result.Status = agent.RunStatusDone
	s.cloudEnabled = false
	if s.suggestion("", "") != nil || s.followupSuggestion(result, user, "") != nil {
		t.Fatal("cloud disabled")
	}
	s.cloud = false
	if s.followupSuggestion(result, user, "") != nil {
		t.Fatal("local follow-up")
	}
	s.sessionCtx = nil
	if s.suggestion("", "") != nil {
		t.Fatal("noninteractive suggestion")
	}
}

func TestSuggestionCancellation(t *testing.T) {
	started, canceled := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		close(started)
		<-r.Context().Done()
		close(canceled)
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{sessionCtx: t.Context(), client: api.NewClient(base, server.Client()), info: &api.ShowResponse{}, opts: runOptions{Model: "writer"}}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan string, 1)
	go func() { done <- s.suggestion("", "")(ctx) }()
	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatal("suggestion did not start")
	}
	cancel()
	select {
	case <-canceled:
	case <-time.After(3 * time.Second):
		t.Fatal("daemon did not observe cancellation")
	}
	if got := <-done; got != "" {
		t.Fatalf("canceled suggestion %q", got)
	}
}

func TestValidSuggestion(t *testing.T) {
	for _, text := range []string{"", " /clear", "\x1b[2JFile", "Check\x00tests", "First\nSecond", "Check\u202etests", "Check\u2028tests", "`/quit`", strings.Repeat("a", 81)} {
		if got := validSuggestion(text); got != "" {
			t.Errorf("accepted %q", got)
		}
	}
	if got := validSuggestion("Explain the failing tests.\n"); got != "Explain the failing tests." {
		t.Fatal(got)
	}
}

func TestCloudSuggestionStopsAtCompleteLine(t *testing.T) {
	t.Setenv("OLLAMA_NO_CLOUD", "false")
	closed := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		for _, message := range []api.Message{{Thinking: "internal"}, {Content: "Explain the "}, {Content: "tests.\n"}} {
			json.NewEncoder(w).Encode(api.ChatResponse{Message: message})
			w.(http.Flusher).Flush()
		}
		<-r.Context().Done()
		close(closed)
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{sessionCtx: t.Context(), client: api.NewClient(base, server.Client()), info: &api.ShowResponse{}, cloud: true, cloudEnabled: true}
	if text := s.suggestion("", "")(t.Context()); text != "Explain the tests." {
		t.Fatalf("got %q", text)
	}
	select {
	case <-closed:
	case <-time.After(3 * time.Second):
		t.Fatal("complete suggestion kept the speculative request alive")
	}
}

func TestLocalSuggestionStructuredResponse(t *testing.T) {
	for _, tc := range []struct {
		name   string
		chunks []string
		want   string
	}{
		{"split JSON", []string{`{"sugge`, "stion\":\n", `"Explain this module."}`}, "Explain this module."},
		{"plain text", []string{"Explain this module."}, ""},
		{"truncated JSON", []string{`{"suggestion":"Explain this module.`}, ""},
		{"invalid content", []string{`{"suggestion":"/quit"}`}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req api.ChatRequest
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				if req.Model != "basic:local" || string(req.Format) != suggestionSchema || len(req.Tools) != 0 ||
					req.Think != nil || req.Options["num_predict"] != float64(64) {
					t.Errorf("unexpected request: %+v", req)
				}
				enc := json.NewEncoder(w)
				for _, chunk := range tc.chunks {
					enc.Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Content: chunk}})
				}
				enc.Encode(api.ChatResponse{Done: true, DoneReason: "stop"})
			}))
			defer server.Close()
			base, _ := url.Parse(server.URL)
			s := taskSession{
				sessionCtx: t.Context(), client: api.NewClient(base, server.Client()),
				info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion}},
				opts: runOptions{Model: "basic"},
			}
			if got := s.suggestion("", "")(t.Context()); got != tc.want {
				t.Fatalf("suggestion = %q, want %q", got, tc.want)
			}
		})
	}
}
