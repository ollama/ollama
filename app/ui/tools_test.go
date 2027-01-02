//go:build windows || darwin

package ui

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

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
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	waitDone(t, s, chat.ID)

	p := s.prefs(t.Context())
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

// TestMove checks that when the model moves a chat to another folder, all of it
// moves before the next step: the instructions it goes by, the skills there are, and
// where its calls work. A call it made along with the move doesn't run in either.
func TestMove(t *testing.T) {
	call := func(id, name string, args map[string]any) map[string]any {
		return map[string]any{"id": id, "function": map[string]any{"name": name, "arguments": args}}
	}
	write := map[string]any{"path": "a.txt", "content": "hi"}
	var steps [][]map[string]any
	var asked []api.ChatRequest
	var mu sync.Mutex
	sent := make(chan bool)
	fake := &model{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		if r.URL.Path == "/api/chat" {
			json.NewDecoder(r.Body).Decode(&req)
		}
		if len(req.Messages) == 0 {
			fake.ServeHTTP(w, r)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		msg, used := map[string]any{"role": "assistant", "content": "Done."}, 100
		if req.Messages[0].Content != namePrompt {
			if asked = append(asked, req); len(asked) == 1 {
				<-sent
				// The window's nearly full, which has a chat summarized, though not
				// as it moves.
				used = 7000
			}
			if len(steps) > 0 {
				msg, steps = map[string]any{"role": "assistant", "tool_calls": steps[0]}, steps[1:]
			}
		}
		json.NewEncoder(w).Encode(map[string]any{"message": msg, "done": true, "done_reason": "stop", "prompt_eval_count": used})
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	home, _ := os.UserHomeDir()
	was, shop := inFolder(t), leadsTo(filepath.Join(home, "shop"))
	for folder, has := range map[string][2]string{was: {"Use spaces.", "review"}, shop: {"Use tabs.", "deploy"}} {
		writeFile(t, filepath.Join(folder, "AGENTS.md"), has[0])
		writeFile(t, filepath.Join(folder, ".agents", "skills", has[1], "SKILL.md"), "---\nname: "+has[1]+"\ndescription: How to "+has[1]+"\n---\nTo "+has[1]+", ask Sam.\n")
	}
	steps = [][]map[string]any{{call("1", openFolderName, map[string]any{"path": shop}), call("2", "write", write)}, {call("3", "write", write)}}

	chat := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "work in the shop"})
	// A skill of the folder it's going to, before it's there.
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "/deploy it"})
	sent <- true
	b := waitFor(t, s, chat, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat, "block": b.ID, "allow": true})
	waitFor(t, s, chat, func(b Block) bool { return b.Name == "skill" && b.State == "done" })
	snap := waitDone(t, s, chat)

	var did []string
	for _, b := range snap.Blocks {
		did = append(did, strings.TrimSpace(b.Kind+" "+b.Name+" "+b.State))
	}
	want := []string{"user", "tool open_folder done", "tool write skipped", "tool write done", "text", "end", "user", "tool skill done", "text", "end"}
	if diff := cmp.Diff(want, did); diff != "" {
		t.Errorf("blocks (-want +got):\n%s", diff)
	}
	if c := snap.Blocks[5].Changes; len(c) != 1 || c[0].Folder != shop || snap.Chat.Folder != shop {
		t.Errorf("the chat works in %s, and changed %+v", snap.Chat.Folder, c)
	}
	if _, err := os.Stat(filepath.Join(was, "a.txt")); err == nil {
		t.Error("the file is in the folder it left")
	}
	mu.Lock()
	defer mu.Unlock()
	for i, req := range asked {
		system, in := req.Messages[0].Content, []string{"Use tabs.", "deploy"}
		out := []string{"Use spaces.", "review"}
		if i == 0 {
			in, out = out, in
		}
		for j := range in {
			if !strings.Contains(system, in[j]) || strings.Contains(system, out[j]) {
				t.Errorf("request %d goes by %s", i, system)
			}
		}
	}
	if n := len(asked); n != 4 || !strings.Contains(asked[n-1].Messages[len(asked[n-1].Messages)-1].Content, "To deploy, ask Sam.") {
		t.Errorf("%d requests, the last ending in %+v", n, asked[n-1].Messages)
	}
}

// TestFolderGone checks a chat whose folder is gone can still be talked to, and its
// messages changed, outside agent mode, and says so in it, leaving all as it was.
func TestFolderGone(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	folder := t.TempDir()
	chat := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.folder", map[string]string{"id": chat, "folder": folder})
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "hello"})
	first := waitDone(t, s, chat).Blocks[0].ID
	if err := os.RemoveAll(folder); err != nil {
		t.Fatal(err)
	}
	for _, op := range []string{"chat.send", "chat.edit"} {
		args, _ := json.Marshal(map[string]string{"id": chat, "block": first, "text": "again"})
		if _, err := s.Handle(t.Context(), op, args); err == nil || !strings.Contains(err.Error(), "couldn't find "+folder) {
			t.Errorf("%s in agent mode: %v", op, err)
		}
	}
	if got := blockKinds(handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat}).Blocks); got != "user text end" {
		t.Errorf("blocks = %s", got)
	}

	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]bool{"agent": false}})
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "and now?"})
	waitDone(t, s, chat)
	handle[any](t, s, "chat.edit", map[string]string{"id": chat, "block": first, "text": "hi"})
	if snap := waitDone(t, s, chat); blockKinds(snap.Blocks) != "user text end" || snap.Blocks[0].Text != "hi" {
		t.Errorf("changed, blocks = %+v", snap.Blocks)
	}
}

// Outside agent mode, a page is read without asking if its address is in the
// chat, from the person or the web, and not if the model made it up.
func TestSeen(t *testing.T) {
	cs := &chats{}
	v := &view{blocks: []Block{
		{Kind: "user", Text: "what's new on ollama.com/blog? and https://example.com/a?b=1, or GitHub.com/ollama/Models"},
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
		"https://github.com/ollama/Models":    true,
		"https://GITHUB.com/ollama/Models":    true,
		"https://github.com/ollama/models":    false,
		"https://files.example":               false,
		"https://made.up":                     false,
		"https://ollama.com/blog\xff":         false,
		"https://":                            false,
		"":                                    false,
	} {
		if got := cs.seen(v, address); got != want {
			t.Errorf("seen(%q) = %v, want %v", address, got, want)
		}
	}
}
