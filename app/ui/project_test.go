//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/tools"
	"github.com/ollama/ollama/app/ui/responses"
)

func TestDesktopProjectStream(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OLLAMA_SKILLS", filepath.Join(home, ".ollama", "skills"))
	skillDir := filepath.Join(home, ".agents", "skills", "review")
	if err := os.MkdirAll(skillDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte("---\nname: review\ndescription: Check the project\n---\nCheck for regressions"), 0o600); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "example.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	var workspace tools.Workspace
	project, err := workspace.Select(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer workspace.Disconnect(project.ID)
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			fmt.Fprint(w, `{"capabilities":["tools","thinking","completion"]}`)
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			if req.Options["num_ctx"] != float64(8192) {
				t.Errorf("project pass lost the model context: %v", req.Options)
			}
			if req.Think == nil || req.Think.Value != false || len(req.Tools) != 2 {
				t.Errorf("want explicit off and read only, got %v and %d tools", req.Think, len(req.Tools))
			}
			if len(req.Messages) < 2 || req.Messages[0].Role != "system" || !strings.Contains(req.Messages[0].Content, "Check for regressions") {
				t.Error("skill missing from request")
			}
			if !strings.Contains(req.Messages[1].Content, "example.txt") || !strings.Contains(req.Messages[1].Content, project.Name) || strings.Contains(req.Messages[1].Content, project.ID) || strings.Contains(req.Messages[1].Content, dir) {
				t.Error("missing initial project names or leaked folder path/token")
			}
			w.Header().Set("Content-Type", "application/x-ndjson")
			if calls.Add(1) == 1 {
				fmt.Fprintln(w, `{"message":{"role":"assistant","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"example.txt"}}}]},"done":false}`)
				fmt.Fprintln(w, `{"message":{"role":"assistant"},"done":true,"load_duration":1250000000,"prompt_eval_count":24,"eval_count":11}`)
			} else {
				if req.Messages[len(req.Messages)-1].Content != "hello" {
					t.Error("missing tool result")
				}
				fmt.Fprintln(w, `{"message":{"role":"assistant","content":"ok"},"done":false}`)
				fmt.Fprintln(w, `{"message":{"role":"assistant"},"done":true,"load_duration":200000,"prompt_eval_count":88,"eval_count":2}`)
			}
		default:
			t.Errorf("unexpected engine request %s", r.URL.Path)
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "history.db")}
	defer st.Close()
	s := &Server{Dev: true, Workspace: &workspace, Store: st}
	if err := st.SetModelPreferences(preferenceKey("local"), store.ModelPreferences{ContextLength: 8192}); err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	catalog := httptest.NewRecorder()
	s.Handler().ServeHTTP(catalog, httptest.NewRequest("GET", "/api/v1/skills", nil))
	if !strings.Contains(catalog.Body.String(), "Check the project") || strings.Contains(catalog.Body.String(), "regressions") || strings.Contains(catalog.Body.String(), home) {
		t.Fatal(catalog.Body.String())
	}
	req := httptest.NewRequest("POST", "/api/v1/chat/demo", strings.NewReader(fmt.Sprintf(`{"model":"local","prompt":"read example","think":false,"skill":"review","file_tools":true,"projectId":%q}`, project.ID)))
	s.Handler().ServeHTTP(rec, req)
	body := rec.Body.String()
	for _, part := range []string{`"eventName":"loading"`, `"content":"hello"`, `"loadDurationMs":1250`, `"promptTokens":88`, `"outputTokens":2`} {
		if !strings.Contains(body, part) {
			t.Fatalf("missing %s: %s", part, body)
		}
	}
	if calls.Load() != 2 {
		t.Fatal("expected tool call and answer")
	}
	saved, err := st.Chat("demo")
	if err != nil || len(saved.Messages) < 4 || len(saved.Messages[1].ToolCalls) == 0 {
		t.Fatalf("missing stored project tool: %v %v", saved, err)
	}
	last := saved.Messages[len(saved.Messages)-1]
	if last.LoadDurationMs != 1250 || last.PromptTokens != 88 || last.OutputTokens != 2 || saved.Messages[1].LoadDurationMs != 0 {
		t.Fatalf("wrong persisted metrics: %+v", last)
	}
	if saved.Messages[0].ProjectName != project.Name || saved.Messages[0].SkillName != "review" || saved.Messages[0].Content != "read example" {
		t.Fatal("expected context labels only, not the snapshot or skill contents")
	}
}

func TestCloudProjectAccess(t *testing.T) {
	home, dir := t.TempDir(), t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OLLAMA_NO_CLOUD", "0")
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("example content"), 0o600); err != nil {
		t.Fatal(err)
	}
	var workspace tools.Workspace
	project, err := workspace.Select(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer workspace.Disconnect(project.ID)
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			var show api.ShowRequest
			if err := json.NewDecoder(r.Body).Decode(&show); err != nil {
				t.Error(err)
				return
			}
			if show.Model == "remote-alias" {
				fmt.Fprint(w, `{"capabilities":["tools","completion"],"remote_host":"https://ollama.com"}`)
				return
			}
			fmt.Fprint(w, `{"capabilities":["completion","thinking","tools","vision"],"thinking":{"values":[false,true],"default":false}}`)
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			if req.Options["num_ctx"] != nil || req.Think == nil || req.Think.Value != true {
				t.Errorf("wrong cloud options: %+v, think: %+v", req.Options, req.Think)
			}
			if req.Model != "gemma4:31b-cloud" {
				t.Errorf("unexpected model %q", req.Model)
			}
			if len(req.Tools) != 2 || len(req.Messages) < 2 || !strings.Contains(req.Messages[1].Content, "notes.txt") {
				t.Errorf("missing read-only project on cloud turn")
				return
			}
			for _, tool := range req.Tools {
				if tool.Function.Name != "list_files" && tool.Function.Name != "read_file" {
					t.Errorf("unexpected tool: %s", tool.Function.Name)
				}
			}
			w.Header().Set("Content-Type", "application/x-ndjson")
			switch calls.Add(1) {
			case 1:
				if strings.Contains(req.Messages[1].Content, "example content") {
					t.Error("file contents shared without a read request")
				}
				fmt.Fprintln(w, `{"message":{"role":"assistant","tool_calls":[{"id":"call_root","function":{"name":"list_files","arguments":{"path":"."}}},{"id":"call_1","function":{"name":"read_file","arguments":{"path":"./notes.txt"}}}]},"done":true}`)
			case 2:
				listing := req.Messages[len(req.Messages)-2]
				if listing.ToolName != "list_files" || listing.ToolCallID != "call_root" || listing.Content != "notes.txt" {
					t.Error("listing assigned to the wrong call")
				}
				last := req.Messages[len(req.Messages)-1]
				if last.ToolName != "read_file" || last.ToolCallID != "call_1" || last.Content != "example content" {
					t.Error("missing tool response correlation")
				}
				fmt.Fprintln(w, `{"message":{"role":"assistant","content":"finished"},"done":true}`)
			default:
				t.Error("unexpected inference")
			}
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	st := &store.Store{DBPath: filepath.Join(home, "test.db")}
	defer st.Close()
	s := &Server{Dev: true, Workspace: &workspace, Store: st}
	if err := st.SetModelPreferences(preferenceKey("gemma4:31b:cloud"), store.ModelPreferences{
		HistoryLimit: 4096, Think: &api.ThinkValue{Value: true},
	}); err != nil {
		t.Fatal(err)
	}
	handler := s.Handler()
	send := func(id, model string, approved, code bool) string {
		t.Helper()
		body := fmt.Sprintf(`{"model":%q,"prompt":"que contient ce dossier ?","file_tools":%t,"projectId":%q,"shareContext":%t,"web_search":true}`, model, code, project.ID, approved)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest("POST", "/api/v1/chat/"+id, strings.NewReader(body)))
		return rec.Body.String()
	}
	for _, name := range []string{"example:cloud", "gemma4:31b-cloud", "remote-alias"} {
		if got := send("denied", name, false, true); !strings.Contains(got, "confirm sharing") {
			t.Errorf("expected permission prompt for %s: %s", name, got)
		}
	}
	if got := send("new", "gemma4:31b-cloud", false, true); strings.Contains(got, "chat_created") || !strings.Contains(got, "confirm sharing") {
		t.Errorf("a permission failure must not discard a new draft: %s", got)
	}
	t.Setenv("OLLAMA_NO_CLOUD", "1")
	if got := send("denied", "example:cloud", true, true); !strings.Contains(got, "cloud access is disabled") {
		t.Errorf("ignored user's cloud setting: %s", got)
	}
	t.Setenv("OLLAMA_NO_CLOUD", "0")
	if got := send("demo", "gemma4:31b-cloud", true, true); !strings.Contains(got, "finished") || strings.Contains(got, "loading") {
		t.Fatalf("unexpected cloud stream: %s", got)
	}
	chat, err := st.Chat("demo")
	if err != nil || len(chat.Messages) != 5 || len(chat.Messages[1].ToolCalls) != 2 || chat.Messages[1].ToolCalls[1].ID != "call_1" {
		t.Fatalf("tool call not restored: %v %v", chat, err)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/v1/chat/demo", nil))
	var reopened responses.ChatResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &reopened); err != nil || len(reopened.Chat.Messages) != 5 || reopened.Chat.Messages[2].ToolName != "list_files" || reopened.Chat.Messages[3].ToolName != "read_file" {
		t.Fatalf("mislabelled results after reload: %s", rec.Body.String())
	}
	resumed, err := s.buildChatRequest(chat, "gemma4:31b-cloud", nil, nil)
	if err != nil || len(resumed.Messages) != 5 || resumed.Messages[2].ToolCallID != "call_root" || resumed.Messages[3].ToolCallID != "call_1" {
		t.Fatal("resumed chat must retain both tool IDs")
	}
	if got := send("demo", "example:cloud", false, false); !strings.Contains(got, "confirm sharing") {
		t.Error("private history shared after disconnect")
	}
	if calls.Load() != 2 {
		t.Fatalf("expected two authorized requests, got %d", calls.Load())
	}
}

func TestCloudProjectWriteReview(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OLLAMA_NO_CLOUD", "0")
	for _, approve := range []bool{false, true} {
		t.Run(fmt.Sprintf("approve=%v", approve), func(t *testing.T) {
			dir := t.TempDir()
			filename := filepath.Join(dir, "note.txt")
			if err := os.WriteFile(filename, []byte("before"), 0o600); err != nil {
				t.Fatal(err)
			}
			var workspace tools.Workspace
			project, err := workspace.Select(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer workspace.Disconnect(project.ID)

			var passes atomic.Int32
			engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/show":
					fmt.Fprint(w, `{"capabilities":["completion","tools","vision","thinking"]}`)
				case "/api/chat":
					var req api.ChatRequest
					if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != "gemma4:31b-cloud" || len(req.Tools) != 3 {
						t.Errorf("unexpected project request: %v", err)
						http.Error(w, "bad chat request", http.StatusBadRequest)
						return
					}
					w.Header().Set("Content-Type", "application/x-ndjson")
					switch passes.Add(1) {
					case 1:
						fmt.Fprintln(w, `{"message":{"role":"assistant","tool_calls":[{"id":"change","function":{"name":"write_file","arguments":{"path":"note.txt","content":"after"}}}]},"done":true}`)
					case 2:
						last := req.Messages[len(req.Messages)-1]
						if last.ToolCallID != "change" || last.ToolName != "write_file" || strings.HasPrefix(last.Content, "Saved ") != approve || strings.Contains(last.Content, "before") {
							t.Errorf("wrong edit outcome: %v", last)
						}
						fmt.Fprintln(w, `{"message":{"role":"assistant","content":"done"},"done":true}`)
					default:
						t.Error("unexpected extra request")
					}
				default:
					t.Errorf("unexpected engine endpoint %s", r.URL.Path)
				}
			}))
			defer engine.Close()
			t.Setenv("OLLAMA_HOST", engine.URL)
			st := &store.Store{DBPath: filepath.Join(t.TempDir(), "history.db")}
			defer st.Close()
			desktop := httptest.NewServer((&Server{Dev: true, Workspace: &workspace, Store: st}).Handler())
			defer desktop.Close()
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			body := fmt.Sprintf(`{"model":"gemma4:31b-cloud","file_tools":true,"allowEdits":true,"projectId":%q,"shareContext":true,"prompt":"Edit the note"}`, project.ID)
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, desktop.URL+"/api/v1/chat/new", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			res, err := desktop.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer res.Body.Close()
			decoder := json.NewDecoder(res.Body)
			reviews := 0
			for {
				var event struct {
					Name  string     `json:"eventName"`
					Edit  tools.Edit `json:"edit"`
					Error string     `json:"error"`
				}
				if err := decoder.Decode(&event); err != nil {
					t.Fatal(err)
				}
				if event.Name == "done" {
					break
				}
				if event.Error != "" {
					t.Fatal(event.Error)
				}
				if event.Name != "edit_review" {
					continue
				}
				reviews++
				edit := event.Edit
				data, err := os.ReadFile(filename)
				if err != nil || string(data) != "before" || edit.Before != "before" || edit.After != "after" || edit.Path != "note.txt" || edit.Create {
					t.Fatalf("unexpected file or proposed edit before approval: %q %+v", data, edit)
				}
				if !workspace.Decide(edit.ID, approve) || workspace.Decide(edit.ID, true) {
					t.Fatal("an edit must accept exactly one decision")
				}
			}
			want := "before"
			if approve {
				want = "after"
			}
			data, err := os.ReadFile(filename)
			if err != nil || reviews != 1 || passes.Load() != 2 || string(data) != want {
				t.Fatalf("file=%q, want %q after one review, got %d", data, want, reviews)
			}
		})
	}
}

func TestDesktopReportsRequireSessionAndCloud(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OLLAMA_NO_CLOUD", "0")
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/version":
			fmt.Fprint(w, `{"version":"test"}`)
		case "/api/usage", "/api/balance":
			calls.Add(1)
			if r.URL.Path == "/api/usage" {
				if r.URL.RawQuery != "range=7d&group_by=model" || r.Header.Get("Cookie") != "" {
					t.Errorf("unexpected usage request")
				}
				fmt.Fprint(w, `{"totals":{"usage_usd":2}}`)
				return
			}
			if r.Header.Get("Cookie") != "" {
				t.Error("desktop session cookie forwarded to the engine")
			}
			fmt.Fprint(w, `{"included":{"balance_usd":0},"purchased":{"balance_usd":5}}`)
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	st := &store.Store{DBPath: filepath.Join(home, "test.db")}
	defer st.Close()
	handler := (&Server{Token: "desktop-session", Store: st}).Handler()
	check := func(path string, auth bool, want int) *httptest.ResponseRecorder {
		t.Helper()
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, path, nil)
		if auth {
			req.AddCookie(&http.Cookie{Name: "token", Value: "desktop-session"})
		}
		handler.ServeHTTP(rec, req)
		if rec.Code != want {
			t.Fatalf("%s status = %d, want %d", path, rec.Code, want)
		}
		return rec
	}
	for _, path := range []string{"/api/usage?range=7d&scope=team", "/api/usage?range=7d&group_by=account", "/api/usage?range=7d&range=24h", "/api/usage?range=10d", "/api/balance?range=7d"} {
		check(path, true, http.StatusBadRequest)
	}
	for path, field := range map[string]string{"/api/balance": `"balance_usd":0`, "/api/usage?range=7d&group_by=model": `"usage_usd":2`} {
		check(path, false, http.StatusForbidden)
		t.Setenv("OLLAMA_NO_CLOUD", "1")
		check(path, true, http.StatusForbidden)
		t.Setenv("OLLAMA_NO_CLOUD", "0")
		rec := check(path, true, http.StatusOK)
		if rec.Header().Get("Cache-Control") != "no-store" || !strings.Contains(rec.Body.String(), field) {
			t.Fatalf("unexpected report %s: %s", path, rec.Body.String())
		}
	}
	if calls.Load() != 2 {
		t.Fatalf("unexpected number of requests: %d", calls.Load())
	}
}

func TestFolderOverviewWithoutTools(t *testing.T) {
	d := desktopContext{project: tools.ProjectPreview{Name: "books", Entries: []string{"novel.txt"}}}
	req := api.ChatRequest{Messages: []api.Message{{Role: "user", Content: "previous"}, {Role: "assistant", Content: "okay"}, {Role: "user", Content: "que contient ce dossier ?"}}}
	d.apply(&req, false)
	if len(req.Messages) != 4 || !strings.Contains(req.Messages[0].Content, "listing only") || req.Messages[1].Content != "previous" ||
		!strings.Contains(req.Messages[3].Content, "novel.txt") || !strings.HasSuffix(req.Messages[3].Content, "que contient ce dossier ?") {
		t.Fatalf("missing project listing on last turn: %#v", req)
	}
	if !hasPrivateContext([]store.Message{{Role: "user", ProjectName: "books"}}) || !hasPrivateContext([]store.Message{{Role: "user", SkillName: "review"}}) {
		t.Error("no-tool conversation lost its privacy marker")
	}
}

func TestDesktopWAVIsMedia(t *testing.T) {
	msg := store.NewMessage("user", "transcribe", &store.MessageOptions{
		Attachments: []store.File{{Filename: "sample.WAV", Data: []byte("RIFF0000WAVE")}},
	})
	request, err := (&Server{}).buildChatRequest(&store.Chat{Messages: []store.Message{msg}}, "gemma4", nil, nil)
	if err != nil || len(request.Messages[0].Images) != 1 || string(request.Messages[0].Images[0]) != "RIFF0000WAVE" || request.Messages[0].Content != "transcribe" {
		t.Fatalf("audio must travel as media: %v %v", request, err)
	}
}
