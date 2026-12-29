//go:build windows || darwin

package ui

import (
	"encoding/json"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
)

// TestEachFetch checks every web page asks, and a web search can be always
// allowed.
func TestEachFetch(t *testing.T) {
	var r agent.Registry
	r.Register(&eachFetch{})
	r.Register(&tools.WebSearch{})
	for name, want := range map[string]string{"web_fetch": "", "web_search": "Always allow web searches"} {
		tool, ok := r.Get(name)
		if !ok {
			t.Fatalf("no %s", name)
		}
		args := map[string]any{"url": "https://ollama.com", "query": "ollama"}
		if !tool.RequiresApproval(args, "") {
			t.Errorf("%s doesn't ask", name)
		}
		if got := alwaysLabel(agent.ApprovalToolCall{ToolName: name, ApprovalScope: tool.ApprovalScopeIn(args, "")}); got != want {
			t.Errorf("%s: always = %q, want %q", name, got, want)
		}
	}
}

// With Agent mode turned off partway through a chat, the model hears in words
// what its calls did, as seeing them it makes more.
func TestAgentOff(t *testing.T) {
	fake := &model{command: "echo from-before"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	chat := handle[Summary](t, s, "chat.new", nil)
	p := s.prefs(t.Context())
	p.Mode = "ask"
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	waitDone(t, s, chat.ID)

	p.Agent = false
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "and now?"})
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool text end user text end" {
		t.Errorf("blocks = %s", got)
	}
	var req api.ChatRequest
	json.Unmarshal([]byte(fake.last()), &req)
	var roles []string
	for _, m := range req.Messages {
		roles = append(roles, m.Role)
		if len(m.ToolCalls) > 0 {
			t.Errorf("the model sees a call: %+v", m)
		}
	}
	if got := strings.Join(roles, " "); got != "user assistant user" || !strings.Contains(req.Messages[0].Content, "from-before") {
		t.Errorf("the model sees %s: %q", got, req.Messages[0].Content)
	}

	// Turned off while a reply works, it's off for what's sent from then on,
	// and for what waits. Each message goes to the model it's for.
	p.Agent = true
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	fake.mu.Lock()
	fake.command = "sleep 1"
	fake.mu.Unlock()
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b = waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "sent before"})
	p.Agent = false
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "sent after", "model": "another"})
	waitDone(t, s, chat.ID)
	fake.mu.Lock()
	defer fake.mu.Unlock()
	for text, model := range map[string]string{"sent before": "fake", "sent after": "another"} {
		i := slices.IndexFunc(fake.requests, func(r string) bool { return strings.Contains(r, text) })
		req = api.ChatRequest{}
		json.Unmarshal([]byte(fake.requests[max(i, 0)]), &req)
		if i < 0 || len(req.Tools) > 0 || req.Model != model {
			t.Errorf("%q went to %s with %d tools", text, req.Model, len(req.Tools))
		}
	}
}

// Outside agent mode, a page is read without asking if its address is in the
// chat, from the person or the web, and not if the model made it up.
func TestSeen(t *testing.T) {
	cs := &chats{}
	v := &view{blocks: []Block{
		{Kind: "user", Text: "what's new on ollama.com/blog? and https://example.com/a?b=1"},
		{Kind: "tool", Name: "web_search", State: "done", Output: "1. News\n   URL: https://www.example.org/news/\n"},
		{Kind: "tool", Name: "bash", State: "done", Output: "https://files.example"},
		{Kind: "text", Text: "see https://made.up"},
	}}
	for address, want := range map[string]bool{
		"https://ollama.com/blog":             true,
		"https://www.ollama.com/blog/#latest": true,
		"https://example.com/a?b=1":           true,
		"https://example.com/a?b=secret":      false,
		"https://example.org/news":            true,
		"https://files.example":               false,
		"https://made.up":                     false,
		"https://":                            false,
		"":                                    false,
	} {
		if got := cs.seen(v, address); got != want {
			t.Errorf("seen(%q) = %v, want %v", address, got, want)
		}
	}
}
