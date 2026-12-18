package cmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/types/model"
)

func TestTaskRunPickerCatalog(t *testing.T) {
	t.Setenv("OLLAMA_NO_CLOUD", "false")
	var tags atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			json.NewEncoder(w).Encode(api.StatusResponse{})
		case "/api/me":
			json.NewEncoder(w).Encode(api.UserResponse{Name: "tester"})
		case "/api/tags":
			tags.Add(1)
			json.NewEncoder(w).Encode(api.ListResponse{Models: []api.ListModelResponse{
				{Name: "installed:latest"}, {Name: "cached:latest", RemoteModel: "remote"},
			}})
		default:
			t.Errorf("unexpected startup request %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	for _, early := range []string{"", "/model", "/list", "/reviewer model", "/load"} {
		t.Run("before discovery"+early, func(t *testing.T) {
			tags.Store(0)
			s := taskSession{sessionCtx: t.Context(), client: api.NewClient(base, server.Client()), info: &api.ShowResponse{}}
			s.opts.picker.Recommendations = []api.ModelRecommendation{{Model: "cached:cloud"}}
			applyAccount := s.discoverAccount()(t.Context())
			if early != "" {
				reply, err := executeTask(t.Context(), &s, early)
				if err != nil {
					t.Fatal(err)
				}
				if early != "/list" {
					picker, ok := reply.Action.(chatui.Picker)
					if !ok {
						t.Fatalf("%s did not open a picker", early)
					}
					if picker.RefreshItems != nil {
						picker.Items, err = picker.RefreshItems()
					}
					if err != nil || len(picker.Items) != 1 || picker.Items[0].Name != "installed" {
						t.Fatalf("before account discovery: %+v, %v", picker.Items, err)
					}
				}
			}
			applyAccount()
			if s.modelRefresh != nil {
				<-s.modelRefresh.ready
			}
			picker, err := s.modelPicker("/model")
			if err != nil || len(picker.Items) != 2 || picker.Items[0].Name != "installed" || picker.Items[1].Name != "cached:cloud" {
				t.Fatalf("startup picker = %+v, %v", picker.Items, err)
			}
			if got := tags.Load(); got != 1 {
				t.Fatalf("got %d tag requests, want one", got)
			}
		})
	}
}

func TestTaskRunSizing(t *testing.T) {
	const tag = "gemma4:e4b-it-q4_K_M"
	requests := make(chan api.ChatRequest, 8)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				http.Error(w, err.Error(), 400)
				return
			}
			requests <- req
			content := "ok"
			if len(req.Format) > 0 {
				content = `{"suggestion":"Explain this project."}`
			}
			json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: content}})
		case "/api/ps":
			json.NewEncoder(w).Encode(api.ProcessResponse{Models: []api.ProcessModelResponse{{Name: tag, ContextLength: 64 << 10}}})
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	ctx := t.Context()
	session := taskSession{sessionCtx: ctx, client: api.NewClient(base, server.Client()), dir: t.TempDir(), opts: runOptions{
		picker: api.RunPickerResponse{Local: &api.LocalModelRecommendation{Model: tag, ContextLength: 128 << 10}},
	}}
	info := &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion}, Details: api.ModelDetails{ContextLength: 256 << 10}}
	session.selectModel(ctx, tag, info, true)
	if state := session.state(); state.Model != tag || state.ModelLabel != "gemma4:e4b" {
		t.Fatalf("model %q, label %q", state.Model, state.ModelLabel)
	}
	if session.state().Context != 128<<10 || session.allocated != 0 || session.reviewer() != "" {
		t.Fatal("pending recommendation treated as allocation")
	}
	check := func(want bool) {
		t.Helper()
		select {
		case req := <-requests:
			if _, explicit := req.Options["num_ctx"]; explicit || req.UseRecommendedContext != want {
				t.Fatalf("model %q, context opt in %t, options %v", req.Model, req.UseRecommendedContext, req.Options)
			}
		default:
			t.Fatal("missing chat request")
		}
	}
	if got := session.suggestion()(ctx); got != "Explain this project." {
		t.Fatalf("suggestion %q", got)
	}
	check(true)
	for _, prompt := range []string{strings.Repeat("inspect the project ", 120), "continue", "/compact"} {
		reply, err := executeTask(ctx, &session, prompt)
		if err != nil {
			t.Fatal(err)
		}
		if reply.RefreshAllocation != nil {
			commit := reply.RefreshAllocation(ctx)
			commit()
		}
		check(true)
	}
	if session.state().Context != 64<<10 || session.reviewer() != "" {
		t.Fatal("did not use effective allocation after load")
	}
	other := api.ChatRequest{Model: "reviewer:cloud"}
	if err := session.chatClient().Chat(ctx, &other, func(api.ChatResponse) error { return nil }); err != nil {
		t.Fatal(err)
	}
	check(false)
	for _, name := range []string{"other", "other:cloud"} {
		session.selectModel(ctx, name, info, false)
		if label := session.state().ModelLabel; label != "" {
			t.Fatalf("switched to %q but kept label %q", name, label)
		}
		if _, err := executeTask(ctx, &session, "message"); err != nil {
			t.Fatal(err)
		}
		check(false)
	}
	session.sessionCtx = nil
	session.selectModel(ctx, tag, info, true)
	if _, err := executeTask(ctx, &session, "one shot"); err != nil {
		t.Fatal(err)
	}
	check(false)

	session.sessionCtx = ctx
	if _, err := session.set("parameter num_ctx 8192"); err != nil {
		t.Fatal(err)
	}
	if session.useLocalPick() || session.allocated != 0 {
		t.Fatal("explicit context retained the pick or a stale allocation")
	}
	if label := session.state().ModelLabel; label != "gemma4:e4b" {
		t.Fatalf("explicit context changed the model label to %q", label)
	}
	if _, err := executeTask(ctx, &session, "after override"); err != nil {
		t.Fatal(err)
	}
	if req := <-requests; req.UseRecommendedContext || req.Options["num_ctx"] != float64(8192) {
		t.Fatalf("context opt in %t, options %v", req.UseRecommendedContext, req.Options)
	}
}
