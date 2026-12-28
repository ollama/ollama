//go:build windows || darwin

package ui

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
)

func TestModelPreferences(t *testing.T) {
	path := filepath.Join(t.TempDir(), "prefs.db")
	st := &store.Store{DBPath: path}
	defer func() { st.Close() }()
	s := &Server{Dev: true, Store: st}
	handler := s.Handler()
	request := func(model, body string, status int, want string) {
		t.Helper()
		method := http.MethodGet
		if body != "" {
			method = http.MethodPut
		}
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(method, "/api/v1/models/preferences?model="+url.QueryEscape(model), strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		handler.ServeHTTP(rec, req)
		if rec.Code != status || want != "" && strings.TrimSpace(rec.Body.String()) != want {
			t.Fatalf("%s %q: got %d %q, want %d %q", method, model, rec.Code, rec.Body.String(), status, want)
		}
	}

	const local = `{"contextLength":8192,"think":false}`
	const tagged = `{"contextLength":32768,"think":"high"}`
	const cloud = `{"historyLimit":4096,"think":true}`
	request("sample", "", 200, "{}")
	request("sample:latest", local, 200, local)
	request("sample:8b", tagged, 200, tagged)
	request("sample:8b-cloud", cloud, 200, cloud)
	request("sample:8b:cloud", `{"contextLength":4096}`, 400, "")
	request("sample:8b:cloud", `{"historyLimit":-1}`, 400, "")
	request("sample:8b", `{"think":1}`, 400, "")
	request("sample:8b", `{"think":" "}`, 400, "")
	request("sample:8b", `{"contextLength":-1}`, 400, "")
	request("sample:8b", `{"contextLength":999999999}`, 400, "")
	request("sample:8b", `{"contextLength":4096,"unspecified":true}`, 400, "")
	request("sample:local:cloud", "{}", 400, "")
	request("", "{}", 400, "")

	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
	st = &store.Store{DBPath: path}
	s.Store = st
	request("sample:local", "", 200, local)
	request("LIBRARY/Sample", "", 200, local)
	request("sample:8b", "", 200, tagged)
	request("other/sample:8b", "", 200, "{}")
	request("sample:8b:cloud", "", 200, cloud)
	request("sample", `{"think":false}`, 200, `{"think":false}`)
	request("sample", "{}", 200, "{}")
	request("sample:latest", "", 200, "{}")
	request("sample:8b", "", 200, tagged)
}

func TestModelPreferencesInChat(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "chat.db")}
	defer st.Close()
	s := &Server{Dev: true, Store: st}
	handler := s.Handler()

	type result struct{ ctx, think any }
	got := make(chan result, 1)
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			var req api.ShowRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			if req.Model == "alias" {
				fmt.Fprint(w, `{"remote_host":"https://ollama.com","thinking":{"values":[true,false],"default":false}}`)
			} else {
				fmt.Fprint(w, `{"model_info":{"general.architecture":"fake","fake.context_length":128000},"serving_context_length":4096,"thinking":{"values":["low","high"],"default":"low"}}`)
			}
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			res := result{ctx: req.Options["num_ctx"]}
			if req.Think != nil {
				res.think = req.Think.Value
			}
			got <- res
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"ok"},"done":true}`)
		default:
			t.Errorf("unexpected request %q", r.URL.Path)
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	for _, tc := range []struct {
		name, prefs string
		want        result
	}{
		{"sample", `{"contextLength":131072,"think":"high"}`, result{128000.0, "high"}},
		{"sample:8b", `{"contextLength":8192,"think":"obsolete"}`, result{8192.0, nil}},
		{"alias", `{"contextLength":8192,"think":true}`, result{nil, true}},
		{"sample", "{}", result{}},
	} {
		var prefs store.ModelPreferences
		if err := json.Unmarshal([]byte(tc.prefs), &prefs); err != nil {
			t.Fatal(err)
		}
		if err := st.SetModelPreferences(preferenceKey(tc.name), prefs); err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		body := fmt.Sprintf(`{"model":%q,"prompt":"hello"}`, tc.name)
		handler.ServeHTTP(rec, httptest.NewRequest("POST", "/api/v1/chat/new", strings.NewReader(body)))
		select {
		case res := <-got:
			if res != tc.want {
				t.Errorf("%s: got %+v, want %+v", tc.name, res, tc.want)
			}
		default:
			t.Fatalf("no request for %s: %s", tc.name, rec.Body.String())
		}
	}
}

func TestCloudHistoryLimit(t *testing.T) {
	original := []api.Message{
		{Role: "system", Content: "project instructions"},
		{Role: "user", Content: "early", Images: []api.ImageData{[]byte("image")}},
		{Role: "assistant", Content: "earlier"},
		{Role: "user", Content: "recent"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "read"}}},
		{Role: "tool", ToolCallID: "read", Content: "result"},
		{Role: "assistant", Content: "finished"},
		{Role: "user", Content: "now"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "list"}}},
		{Role: "tool", ToolCallID: "list", Content: "files"},
	}
	for _, tc := range []struct{ limit, start int }{
		{0, 1},
		{4096, 1},
		{512, 3}, // the older image cannot fit, keep the recent complete exchange
		{1, 7},   // always keep the active exchange
	} {
		req := api.ChatRequest{Messages: original}
		limitCloudHistory(&req, tc.limit)
		if len(req.Messages) != 1+len(original)-tc.start || req.Messages[0].Role != "system" ||
			req.Messages[1].Content != original[tc.start].Content ||
			req.Messages[len(req.Messages)-1].ToolCallID != "list" {
			t.Errorf("limit %d: unexpected message sequence %+v", tc.limit, req.Messages)
		}
		if original[1].Content != "early" || original[5].ToolCallID != "read" {
			t.Fatal("limiting shared history changed the stored messages")
		}
	}
}
