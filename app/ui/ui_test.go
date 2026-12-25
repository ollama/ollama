//go:build windows || darwin

package ui

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
)

// model plays Ollama's server: every reply is "Hello from the model.", and
// it keeps what it was asked. Asked to name a conversation, it says "Title:
// Saying hello.", or "None." before anyone has said "again". With command
// set, asked to "run it", it first asks to run the command, then says hello.
// Asked to "read" files, it first asks to read them all at once, and asked to
// "write" a file, to write what follows its name in it. Told to "say nothing", it
// does, and told to "stop short", it runs out of room.
type model struct {
	mu       sync.Mutex
	requests []string
	command  string
	// vision says the model sees images.
	vision atomic.Bool
	// loaded is the context length it's loaded with, or 0 if it isn't.
	loaded atomic.Int64
}

// shell is what the tool that runs commands goes by here.
var shell = (&tools.Bash{}).Name()

func (m *model) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/":
		return
	case "/api/show":
		capabilities := `"completion","tools"`
		if m.vision.Load() {
			capabilities += `,"vision"`
		}
		fmt.Fprintf(w, `{"capabilities":[%s],"model_info":{"general.architecture":"fake","fake.context_length":8192}}`, capabilities)
		return
	case "/api/ps":
		models := []api.ProcessModelResponse{}
		if n := m.loaded.Load(); n > 0 {
			models = append(models, api.ProcessModelResponse{Name: "fake:latest", Model: "fake:latest", ContextLength: int(n), ExpiresAt: time.Now().Add(time.Hour)})
		}
		json.NewEncoder(w).Encode(api.ProcessResponse{Models: models})
		return
	case "/api/chat":
	default:
		http.NotFound(w, r)
		return
	}
	var req api.ChatRequest
	json.NewDecoder(r.Body).Decode(&req)
	switch {
	case len(req.Messages) == 0:
		// Loading the model.
		fmt.Fprintln(w, `{"model":"fake","done":true}`)
		return
	case req.Messages[0].Content == namePrompt:
		name := `\"Title: Saying hello.\"`
		if !strings.Contains(req.Messages[1].Content, "again") {
			name = "None."
		}
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"%s"},"done":true}`+"\n", name)
		return
	}
	data, _ := json.Marshal(req)
	m.mu.Lock()
	m.requests = append(m.requests, string(data))
	command := m.command
	m.mu.Unlock()
	if last := req.Messages[len(req.Messages)-1]; command != "" && last.Role == "user" && strings.Contains(last.Content, "run it") {
		call, _ := json.Marshal(map[string]any{"id": "call_1", "function": map[string]any{"name": shell, "arguments": map[string]any{"command": command}}})
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":[%s]},"done":true,"done_reason":"stop"}`+"\n", call)
		return
	}
	if last := req.Messages[len(req.Messages)-1]; last.Role == "user" && strings.HasPrefix(last.Content, "write ") {
		f := strings.SplitN(last.Content, " ", 3)
		call, _ := json.Marshal(map[string]any{"id": "call_1", "function": map[string]any{"name": "write", "arguments": map[string]any{"path": f[1], "content": f[2]}}})
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":[%s]},"done":true,"done_reason":"stop","prompt_eval_count":100,"eval_count":20}`+"\n", call)
		return
	}
	if last := req.Messages[len(req.Messages)-1]; last.Role == "user" && strings.HasPrefix(last.Content, "read ") {
		var calls []map[string]any
		for i, path := range strings.Fields(last.Content)[1:] {
			calls = append(calls, map[string]any{"id": fmt.Sprintf("call_%d", i), "function": map[string]any{"name": "read", "arguments": map[string]any{"path": path}}})
		}
		data, _ := json.Marshal(calls)
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":%s},"done":true,"done_reason":"stop"}`+"\n", data)
		return
	}
	switch last := req.Messages[len(req.Messages)-1].Content; {
	case strings.Contains(last, "say nothing"):
		fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}`)
		return
	case strings.Contains(last, "stop short"):
		fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":"And then"},"done":true,"done_reason":"length"}`)
		return
	}
	fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":"Hello from the model."},"done":false}`)
	fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}`)
}

func (m *model) last() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.requests) == 0 {
		return ""
	}
	return m.requests[len(m.requests)-1]
}

// newServer starts a Server on the stand-in model, with the app's
// database at path.
func newServer(t *testing.T, path string) *Server {
	t.Helper()
	// Skills come from the home folder.
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	st := &store.Store{DBPath: path}
	t.Cleanup(func() { st.Close() })
	settings, err := st.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.SelectedModel, settings.Agent = "fake", true
	if err := st.SetSettings(settings); err != nil {
		t.Fatal(err)
	}
	client, err := api.ClientFromEnvironment()
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(t.Context(), client, st, Host{})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// inFolder is the folder new chats work in, made before one needs it.
func inFolder(t *testing.T) string {
	t.Helper()
	if err := os.MkdirAll(ownFolder(), 0o755); err != nil {
		t.Fatal(err)
	}
	return ownFolder()
}

func handle[T any](t *testing.T, s *Server, op string, args any) T {
	t.Helper()
	data, _ := json.Marshal(args)
	v, err := s.Handle(context.Background(), op, data)
	if err != nil {
		t.Fatalf("%s: %v", op, err)
	}
	out, _ := json.Marshal(v)
	var r T
	json.Unmarshal(out, &r)
	return r
}

// waitDone waits for a chat's turn to finish.
func waitDone(t *testing.T, s *Server, id string) Snapshot {
	t.Helper()
	for deadline := time.Now().Add(60 * time.Second); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
		snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id})
		switch snap.Chat.Status {
		case "done":
			return snap
		case "failed":
			t.Fatalf("the turn failed: %+v", snap.Blocks)
		}
	}
	t.Fatal("timed out waiting for the reply")
	return Snapshot{}
}

func blockKinds(blocks []Block) string {
	var k []string
	for _, b := range blocks {
		k = append(k, b.Kind)
	}
	return strings.Join(k, " ")
}

// TestChatRoundTrip sends a message through Handle, as the page does, and
// checks the transcript, the events, and that the chat is kept: after the
// app starts again it's listed, opens with what was said, and its next
// message carries on from it.
func TestChatRoundTrip(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")

	s := newServer(t, db)
	_, events, cancel := s.Events.Subscribe(s.Events.Seq())
	defer cancel()
	chat := handle[Summary](t, s, "chat.new", nil)
	if again := handle[Summary](t, s, "chat.new", nil); again.ID != chat.ID {
		t.Errorf("a second new chat = %s, want the empty one %s", again.ID, chat.ID)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "say hello"})
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user text end" {
		t.Errorf("blocks = %s", got)
	}
	if snap.Blocks[1].Text != "Hello from the model." {
		t.Errorf("reply = %q", snap.Blocks[1].Text)
	}

	// The page heard the message, the reply as it was written, and the
	// chat's changes, numbered in order.
	seen := map[string]bool{}
	var last uint64
	for len(events) > 0 {
		e := <-events
		var v struct {
			Seq  uint64 `json:"seq"`
			Type string `json:"type"`
		}
		json.Unmarshal(e.JSON, &v)
		if v.Seq <= last {
			t.Errorf("event %d came after %d", v.Seq, last)
		}
		last = v.Seq
		seen[v.Type] = true
	}
	for _, typ := range []string{"chat.changed", "chat.block", "chat.text"} {
		if !seen[typ] {
			t.Errorf("no %s event", typ)
		}
	}

	handle[any](t, s, "chat.rename", map[string]string{"id": chat.ID, "title": "Greetings"})
	s.Close()

	// The app starts again.
	s = newServer(t, db)
	defer s.Close()
	list := handle[[]Summary](t, s, "chat.list", nil)
	if len(list) != 1 || list[0].ID != chat.ID || list[0].Title != "Greetings" {
		t.Fatalf("list = %+v", list)
	}
	snap = handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	if got := blockKinds(snap.Blocks); got != "user text end" {
		t.Errorf("blocks from history = %s", got)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "and again"})
	snap = waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user text end user text end" {
		t.Errorf("blocks after carrying on = %s", got)
	}
	if req := fake.last(); !strings.Contains(req, "Hello from the model.") || !strings.Contains(req, "and again") {
		t.Errorf("the chat didn't carry on from what was said: %s", req)
	}

	// An archived chat isn't pinned, stays archived when the app starts again,
	// and comes back with a message.
	marks := func(when string, pinned, archived bool) {
		t.Helper()
		list := handle[[]Summary](t, s, "chat.list", nil)
		if len(list) != 1 || list[0].Pinned != pinned || list[0].Archived != archived {
			t.Errorf("%s, list = %+v", when, list)
		}
	}
	handle[any](t, s, "chat.mark", map[string]any{"id": chat.ID, "pinned": true})
	marks("pinned", true, false)
	handle[any](t, s, "chat.mark", map[string]any{"id": chat.ID, "pinned": true, "archived": true})
	s.Close()
	s = newServer(t, db)
	defer s.Close()
	marks("archived, after starting again", false, true)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "one more"})
	waitDone(t, s, chat.ID)
	marks("after a message", false, false)

	handle[any](t, s, "chat.delete", map[string]string{"id": chat.ID})
	if list := handle[[]Summary](t, s, "chat.list", nil); len(list) != 0 {
		t.Errorf("after deleting, list = %+v", list)
	}
}

// TestUnfinished checks a reply with nothing in it, or that stopped for want of
// room, says so, and that asking for it again isn't an edit to undo.
func TestUnfinished(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	id := handle[Summary](t, s, "chat.new", nil).ID
	ended := func(b Block) bool { return b.Kind == "end" }

	handle[any](t, s, "chat.send", map[string]any{"id": id, "text": "say nothing"})
	waitFor(t, s, id, ended)
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id})
	if b := snap.Blocks[1]; blockKinds(snap.Blocks) != "user error end" || b.Problem == nil || b.Problem.Title != "Fake didn't answer" {
		t.Fatalf("a reply with nothing in it is %+v", snap.Blocks)
	}
	handle[PutBack](t, s, "chat.edit", map[string]any{"id": id, "block": snap.Blocks[0].ID, "text": "stop short", "again": true})
	snap = waitDone(t, s, id)
	if snap.Chat.Edited != "" {
		t.Error("asked for again, a message counts as edited")
	}
	if b := snap.Blocks[len(snap.Blocks)-2]; b.Kind != "notice" || !strings.Contains(b.Text, "ran out of room") {
		t.Errorf("a reply that ran out of room ends with %+v", snap.Blocks)
	}
}

// TestIncognito checks an incognito chat answers as any chat does, but
// isn't listed or kept, and that the app starting again finds nothing of
// it.
func TestIncognito(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")

	s := newServer(t, db)
	plain := handle[Summary](t, s, "chat.new", nil)
	ghost := handle[Summary](t, s, "chat.new", map[string]any{"incognito": true})
	if ghost.ID == plain.ID || !ghost.Incognito {
		t.Fatalf("incognito chat = %+v, plain chat = %s", ghost, plain.ID)
	}
	if again := handle[Summary](t, s, "chat.new", map[string]any{"incognito": true}); again.ID != ghost.ID {
		t.Errorf("a second incognito chat = %s, want the empty one %s", again.ID, ghost.ID)
	}
	if again := handle[Summary](t, s, "chat.new", nil); again.ID != plain.ID {
		t.Errorf("a second plain chat = %s, want the empty one %s", again.ID, plain.ID)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": ghost.ID, "text": "say hello"})
	snap := waitDone(t, s, ghost.ID)
	if got := blockKinds(snap.Blocks); got != "user text end" || !snap.Chat.Incognito {
		t.Errorf("blocks = %s, incognito = %v", got, snap.Chat.Incognito)
	}
	if list := handle[[]Summary](t, s, "chat.list", nil); len(list) != 0 {
		t.Errorf("list = %+v", list)
	}
	handle[any](t, s, "chat.rename", map[string]string{"id": ghost.ID, "title": "Secret"})
	s.history.flush()
	if kept, err := s.Store.Chats(); err != nil || len(kept) != 0 {
		t.Errorf("kept = %+v, %v", kept, err)
	}
	handle[any](t, s, "chat.delete", map[string]string{"id": ghost.ID})
	s.Close()

	s = newServer(t, db)
	defer s.Close()
	if list := handle[[]Summary](t, s, "chat.list", nil); len(list) != 0 {
		t.Errorf("after starting again, list = %+v", list)
	}
}

// TestNames checks a chat keeps the person's words while they've only said
// hello, that its model names it once there's more to it, and only once, and
// never once the person has.
func TestNames(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	title := func(id string) string {
		return handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Chat.Title
	}

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hi"})
	waitDone(t, s, chat.ID)
	s.nameChat(chat.ID)
	if got := title(chat.ID); got != "hi" {
		t.Errorf("title = %q, want hi", got)
	}

	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "and again"})
	waitDone(t, s, chat.ID)
	for deadline := time.Now().Add(10 * time.Second); title(chat.ID) != "Saying hello"; time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("title = %q, want Saying hello", title(chat.ID))
		}
	}
	if _, ok := s.chats.nameless(chat.ID); ok {
		t.Error("its model names it again")
	}
	handle[any](t, s, "chat.rename", map[string]string{"id": chat.ID, "title": "Mine"})
	s.chats.rename(chat.ID, "The model's", false)
	if got := title(chat.ID); got != "Mine" {
		t.Errorf("the person's title became %q", got)
	}
}

// TestDelete checks a session deleted is gone, and comes back whole when
// the person wants it back.
func TestDelete(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "say hello"})
	waitDone(t, s, chat.ID)
	s.Close()

	// From history, as after starting again.
	s = newServer(t, db)
	defer s.Close()
	id := map[string]string{"id": chat.ID}
	handle[any](t, s, "chat.delete", id)
	if list := handle[[]Summary](t, s, "chat.list", nil); len(list) != 0 {
		t.Errorf("after deleting, the list is %+v", list)
	}
	handle[any](t, s, "chat.restore", id)
	if got := blockKinds(handle[Snapshot](t, s, "chat.open", id).Blocks); got != "user text end" {
		t.Errorf("brought back, its blocks are %s", got)
	}
	s.history.flush()
	if _, blocks, _, _, err := s.history.read(chat.ID); err != nil || blockKinds(blocks) != "user text end" {
		t.Errorf("brought back, history has %s, %v", blockKinds(blocks), err)
	}
	data, _ := json.Marshal(id)
	if _, err := s.Handle(t.Context(), "chat.restore", data); err == nil {
		t.Error("brought back twice")
	}
}

// waitFor waits for a chat's block that matches.
func waitFor(t *testing.T, s *Server, id string, match func(Block) bool) Block {
	t.Helper()
	for deadline := time.Now().Add(30 * time.Second); time.Now().Before(deadline); time.Sleep(20 * time.Millisecond) {
		for _, b := range handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Blocks {
			if match(b) {
				return b
			}
		}
	}
	t.Fatal("timed out waiting for a block")
	return Block{}
}

// TestApproval checks a command waits for the person: allowed, it runs and
// the model hears what it printed; not allowed, it doesn't run and the
// model hears that the person declined.
func TestApproval(t *testing.T) {
	fake := &model{command: "echo ran-it"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	for _, allow := range []bool{true, false} {
		chat := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
		b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
		if b.Name != shell || b.Args["command"] != "echo ran-it" {
			t.Fatalf("waiting = %+v", b)
		}
		if sum, _ := s.chats.summary(chat.ID); sum.Status != "waiting" || sum.Note != "Run echo ran-it" {
			t.Errorf("while waiting, chat = %s %q", sum.Status, sum.Note)
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": allow})
		snap := waitDone(t, s, chat.ID)
		if got := blockKinds(snap.Blocks); got != "user tool text end" {
			t.Errorf("blocks = %s", got)
		}
		tool, req := snap.Blocks[1], fake.last()
		if allow {
			if tool.State != "done" || !strings.Contains(tool.Output, "ran-it") || !strings.Contains(req, "ran-it") {
				t.Errorf("allowed: tool = %+v, model heard %s", tool, req)
			}
		} else if tool.State != "denied" || !strings.Contains(req, "declined") {
			t.Errorf("declined: tool = %+v, model heard %s", tool, req)
		}
	}

	// A command always allowed runs without asking the next time.
	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	if b.Always != "Always allow this command" {
		t.Errorf("a command can't be always allowed: %+v", b)
	}
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true, "always": true})
	waitDone(t, s, chat.ID)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it again"})
	snap := waitDone(t, s, chat.ID)
	if tool := snap.Blocks[len(snap.Blocks)-3]; tool.Kind != "tool" || tool.State != "done" {
		t.Errorf("the second time, tool = %+v", tool)
	}
}

// TestAlways checks always allowing a call answers the same ones waiting
// with it.
func TestAlways(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	if err := os.WriteFile(filepath.Join(inFolder(t), ".env"), []byte("KEY=1"), 0o644); err != nil {
		t.Fatal(err)
	}

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "read .env .env"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	if b.Always != "Always allow for this file" {
		t.Errorf("always = %q", b.Always)
	}
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true, "always": true})
	for _, b := range waitDone(t, s, chat.ID).Blocks[1:3] {
		if b.State != "done" || !strings.Contains(b.Output, "KEY=1") {
			t.Errorf("read = %+v", b)
		}
	}
}

// TestRedirect checks a message sent while a call waits for the person
// says what to do instead: the call doesn't run, and the model hears the
// message at once, in the same turn.
func TestRedirect(t *testing.T) {
	fake := &model{command: "echo ran-it"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "say hello instead"})
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool end user text end" {
		t.Errorf("blocks = %s", got)
	}
	if b := snap.Blocks[1]; b.State != "denied" {
		t.Errorf("the call that waited is %s, want denied", b.State)
	}
	if req := fake.last(); !strings.Contains(req, "run it") || !strings.Contains(req, "declined") || !strings.Contains(req, "say hello instead") {
		t.Errorf("the model didn't hear both messages: %s", req)
	}
}

// TestOldAppChats checks a chat the Ollama app kept before shows up in the
// list, opens, and carries on: the model hears its files' text, and its
// image unless the model can't see, when it hears there was one. The files
// stay whole when the chat is kept again.
func TestOldAppChats(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	var pic bytes.Buffer
	png.Encode(&pic, image.NewRGBA(image.Rect(0, 0, 4, 4)))
	at := time.Now().Add(-time.Hour)
	files := []store.File{
		{Filename: "itinerary.txt", Data: []byte("Fly to Lisbon")},
		{Filename: "map.png", Data: pic.Bytes()},
		{Filename: "budget.pdf", Data: makePDF("Budget is 4000 euros")},
	}
	if err := s.Store.SetChat(store.Chat{ID: "old", Title: "Trip plans", CreatedAt: at, Messages: []store.Message{
		{Role: "user", Content: "plan my trip", CreatedAt: at, Attachments: files},
		{Role: "assistant", Content: "Here's a plan.", Model: "gpt-oss:20b", CreatedAt: at},
	}}); err != nil {
		t.Fatal(err)
	}

	list := handle[[]Summary](t, s, "chat.list", nil)
	if len(list) != 1 || list[0].ID != "old" || list[0].Title != "Trip plans" {
		t.Fatalf("list = %+v", list)
	}
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": "old"})
	if got := blockKinds(snap.Blocks); got != "user text end" {
		t.Errorf("blocks = %s", got)
	}
	for _, vision := range []bool{false, true} {
		fake.vision.Store(vision)
		handle[any](t, s, "chat.send", map[string]string{"id": "old", "text": "and the hotel?"})
		waitDone(t, s, "old")
		var req api.ChatRequest
		json.Unmarshal([]byte(fake.last()), &req)
		var first api.Message
		for _, m := range req.Messages {
			if m.Role == "user" {
				first = m
				break
			}
		}
		if !strings.Contains(first.Content, "Fly to Lisbon") || !strings.Contains(first.Content, "Budget is 4000 euros") {
			t.Errorf("the model didn't hear the files: %q", first.Content)
		}
		switch {
		case vision && len(first.Images) != 1:
			t.Errorf("a model that sees got %d images", len(first.Images))
		case !vision && (len(first.Images) != 0 || !strings.Contains(first.Content, "omitted")):
			t.Errorf("a model that can't see got %d images: %q", len(first.Images), first.Content)
		}
	}
	s.history.flush()
	kept, err := s.Store.Chat("old")
	if err != nil {
		t.Fatal(err)
	}
	if got := kept.Messages[0].Attachments; len(got) != len(files) {
		t.Errorf("kept %d files, want %d", len(got), len(files))
	} else {
		for i, f := range files {
			if got[i].Filename != f.Filename || !bytes.Equal(got[i].Data, f.Data) {
				t.Errorf("%s was kept as %s, %d bytes, not %d", f.Filename, got[i].Filename, len(got[i].Data), len(f.Data))
			}
		}
	}
}

// TestReset checks resetting puts every setting of how Ollama runs back,
// the context length too.
func TestReset(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	o := handle[Ollama](t, s, "ollama.get", nil)
	o.Expose, o.ContextLength, o.AutoUpdate, o.Models = true, 65536, false, t.TempDir()
	if o = handle[Ollama](t, s, "ollama.set", map[string]any{"ollama": o}); !o.Expose || o.ContextLength != 65536 || o.AutoUpdate || o.ModelsDefault {
		t.Fatalf("set = %+v", o)
	}
	if o = handle[Ollama](t, s, "ollama.reset", nil); o.Expose || o.ContextLength != 0 || !o.AutoUpdate || !o.ModelsDefault {
		t.Errorf("reset = %+v", o)
	}
}

// TestCarryOn checks a reply that quitting cuts off carries on by itself when
// the app starts again, with the model it had and the messages it hadn't got
// to, and that one that gets nowhere isn't tried again.
func TestCarryOn(t *testing.T) {
	fake := &model{command: "echo hi > made.txt"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	inFolder(t)
	settings, err := s.Store.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.SelectedModel = "another"
	if err := s.Store.SetSettings(settings); err != nil {
		t.Fatal(err)
	}
	chat := handle[Summary](t, s, "chat.new", nil)
	open := map[string]string{"id": chat.ID}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	// As if it was sent as the app quit, before the call heard.
	s.chats.mu.Lock()
	v := s.chats.views[chat.ID]
	v.queue = append(v.queue, queued{id: "q", m: message{text: "and be quick"}, p: Prefs{Model: v.info.Model}})
	s.chats.mu.Unlock()
	s.Close()

	s = newServer(t, db)
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "text" })
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool end user notice text end" || snap.Blocks[1].State != "skipped" || snap.Blocks[4].Text != restarted {
		t.Errorf("blocks = %s, %+v", got, snap.Blocks)
	}
	if snap.Chat.Model != "another" {
		t.Errorf("model = %q, want the one it had", snap.Chat.Model)
	}
	if req := fake.last(); !strings.Contains(req, `and be quick\n\n[This is the user's message from before`) || !strings.Contains(req, "Ollama quit before you finished") {
		t.Errorf("the model didn't hear what happened: %s", req)
	}

	// It's cut off just as it carries on.
	s.chats.mu.Lock()
	v = s.chats.views[chat.ID]
	v.blocks, v.info.Status = v.blocks[:5], "working"
	s.chats.dirty(v)
	s.chats.mu.Unlock()
	s.Close()
	s = newServer(t, db)
	defer s.Close()
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Text == cutOff })
	s.carryOn(t.Context())
	snap = handle[Snapshot](t, s, "chat.open", open)
	if got := blockKinds(snap.Blocks); got != "user tool end user notice error end" || snap.Chat.Status != "failed" {
		t.Errorf("blocks = %s, status = %q", got, snap.Chat.Status)
	}
}

// TestAwake checks the computer stays awake while a chat works, and not while
// all it does is wait for the person.
func TestAwake(t *testing.T) {
	ts := httptest.NewServer(&model{command: "echo hi > made.txt"})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	inFolder(t)
	var kept []bool
	s.chats.awake = func(on bool) { kept = append(kept, on) }
	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	waitDone(t, s, chat.ID)
	s.chats.mu.Lock()
	defer s.chats.mu.Unlock()
	if want := []bool{true, false, true, false}; !slices.Equal(kept, want) {
		t.Errorf("kept awake = %v, want %v", kept, want)
	}
}

// TestSearch checks chats are found by what was said in them, as it's written.
func TestSearch(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	var ids []string
	for _, text := range []string{"Which tram goes up\nto the castle in Lisbon?", "Is it 100% wool?"} {
		chat := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": text})
		waitDone(t, s, chat.ID)
		ids = append(ids, chat.ID)
	}
	s.history.flush()
	for _, tt := range []struct {
		text string
		want []store.Found
	}{
		{"LISBON", []store.Found{{ID: ids[0], Text: "Which tram goes up to the castle in Lisbon?"}}},
		{"0% w", []store.Found{{ID: ids[1], Text: "Is it 100% wool?"}}},
		{"hello from", []store.Found{{ID: ids[1], Text: "Hello from the model."}, {ID: ids[0], Text: "Hello from the model."}}},
		{"%", []store.Found{{ID: ids[1], Text: "Is it 100% wool?"}}},
		{"a_model", []store.Found{}},
		{" ", []store.Found{}},
	} {
		got := handle[[]store.Found](t, s, "chat.search", map[string]string{"text": tt.text})
		slices.SortFunc(got, func(a, b store.Found) int { return slices.Index(ids, b.ID) - slices.Index(ids, a.ID) })
		if !slices.Equal(got, tt.want) {
			t.Errorf("search for %q = %+v, want %+v", tt.text, got, tt.want)
		}
	}
}

func TestPullError(t *testing.T) {
	for text, want := range map[string]string{
		"max retries exceeded: dial tcp: lookup registry.ollama.ai: no such host":             "check your internet connection",
		"max retries exceeded: write /models/blobs/sha256-1-partial: no space left on device": "there isn't enough room on the disk",
		"write C:\\models\\blobs\\1: There is not enough space on the disk.":                  "there isn't enough room on the disk",
		"digest mismatch, file must be downloaded again":                                      "digest mismatch, file must be downloaded again",
	} {
		if got := pullError(text); got != want {
			t.Errorf("pullError(%q) = %q, want %q", text, got, want)
		}
	}
}
