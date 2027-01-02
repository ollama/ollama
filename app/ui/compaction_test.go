//go:build windows || darwin || linux

package ui

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// TestSummarized checks a chat that fills its model's window is summarized,
// says so, and tells how full it is after: all that's sent, not just the
// messages.
func TestSummarized(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		switch r.URL.Path {
		case "/api/ps":
			fmt.Fprint(w, `{"models":[{"name":"fake:latest","size":1,"context_length":4096}]}`)
			return
		case "/api/chat":
			json.NewDecoder(r.Body).Decode(&req)
		default:
			fake.ServeHTTP(w, r)
			return
		}
		text, used := "Noted.", 100
		for _, m := range req.Messages {
			if strings.Contains(strings.ToLower(m.Content), "summar") && len(req.Tools) == 0 {
				text = `{"goal":"keep notes","progress":["noted"]}`
			}
			used += len(m.Content) / 4
		}
		data, _ := json.Marshal(text)
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":%s},"done":true,"done_reason":"stop","prompt_eval_count":%d,"eval_count":5}`+"\n", data, used)
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	c := handle[Summary](t, s, "chat.new", nil)
	var snap Snapshot
	for i := range 8 {
		handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": fmt.Sprintf("note %d: %s", i, strings.Repeat("remember this ", 130))})
		snap = waitDone(t, s, c.ID)
		for _, b := range snap.Blocks {
			if b.Kind != "notice" {
				continue
			}
			if b.State != "done" || !strings.Contains(b.Output, "keep notes") {
				t.Fatalf("notice = %+v", b)
			}
			if used := snap.Chat.Context.Used; used <= 0 || used >= 4096 {
				t.Errorf("after it, %d of 4096 is used", used)
			}
			return
		}
	}
	t.Fatalf("it's never summarized: %+v", snap.Chat.Context)
}

// TestCompacted checks what's left of a chat the person has summarized is the same
// after the app starts again.
func TestCompacted(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	c := handle[Summary](t, s, "chat.new", nil)
	id := map[string]string{"id": c.ID}
	for range 2 {
		handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "say hello. " + strings.Repeat("Remember this. ", 200)})
		waitDone(t, s, c.ID)
	}
	// A different default for new chats mustn't receive this chat's history.
	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]string{"model": "other:cloud"}})
	handle[any](t, s, "chat.compact", id)
	waitFor(t, s, c.ID, func(b Block) bool { return b.Kind == "notice" && b.State == "done" })
	waitDone(t, s, c.ID)
	var req api.ChatRequest
	if err := json.Unmarshal([]byte(fake.last()), &req); err != nil {
		t.Fatal(err)
	}
	if req.Model != c.Model {
		t.Errorf("summarized with %q, want %q", req.Model, c.Model)
	}
	left := func() string {
		s.chats.mu.Lock()
		defer s.chats.mu.Unlock()
		data, _ := json.Marshal(s.chats.views[c.ID].messages)
		return string(data)
	}
	was := left()
	s.Close()
	s = newServer(t, db)
	defer s.Close()
	handle[Snapshot](t, s, "chat.open", id)
	if now := left(); now != was || strings.Contains(now, "Remember this") {
		t.Errorf("after starting again the model sees %.300s, not %.300s", now, was)
	}
}
