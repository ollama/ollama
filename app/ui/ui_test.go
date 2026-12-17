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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
)

// model plays Ollama's server: every reply is "Hello from the model.", and
// it keeps what it was asked. Asked to name a conversation, as the main
// chat's topic is named, it says "Title: Saying hello.". With command set,
// asked to "run it", it first asks to run the command, then says hello.
// Asked to "read" files, it first asks to read them all at once.
type model struct {
	mu       sync.Mutex
	requests []string
	command  string
	// vision says the model sees images.
	vision atomic.Bool
}

func (m *model) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/api/show":
		capabilities := `"completion","tools"`
		if m.vision.Load() {
			capabilities += `,"vision"`
		}
		fmt.Fprintf(w, `{"capabilities":[%s],"model_info":{"general.architecture":"fake","fake.context_length":8192}}`, capabilities)
		return
	case "/api/ps":
		fmt.Fprint(w, `{"models":[]}`)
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
	case req.Messages[0].Content == topicPrompt:
		fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":"\"Title: Saying hello.\""},"done":true}`)
		return
	}
	data, _ := json.Marshal(req)
	m.mu.Lock()
	m.requests = append(m.requests, string(data))
	command := m.command
	m.mu.Unlock()
	if last := req.Messages[len(req.Messages)-1]; command != "" && last.Role == "user" && strings.Contains(last.Content, "run it") {
		call, _ := json.Marshal(map[string]any{"id": "call_1", "function": map[string]any{"name": "bash", "arguments": map[string]any{"command": command}}})
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":[%s]},"done":true,"done_reason":"stop"}`+"\n", call)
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
	settings.SelectedModel, settings.WorkingDir = "fake", t.TempDir()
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

	handle[any](t, s, "chat.delete", map[string]string{"id": chat.ID})
	if list := handle[[]Summary](t, s, "chat.list", nil); len(list) != 0 {
		t.Errorf("after deleting, list = %+v", list)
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

// TestMainChat checks there's one main chat: the same each time the page
// asks, never the side chat a new chat starts, not deleted, and the same
// after the app starts again once something's been said in it.
func TestMainChat(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")

	s := newServer(t, db)
	main := handle[State](t, s, "app.state", nil).Main
	if main == "" {
		t.Fatal("no main chat")
	}
	if again := handle[State](t, s, "app.state", nil).Main; again != main {
		t.Errorf("main chat = %s, then %s", main, again)
	}
	if side := handle[Summary](t, s, "chat.new", nil); side.ID == main {
		t.Errorf("a new chat is the main chat")
	}
	data, _ := json.Marshal(map[string]string{"id": main})
	if _, err := s.Handle(context.Background(), "chat.delete", data); err == nil {
		t.Error("the main chat was deleted")
	}
	handle[any](t, s, "chat.send", map[string]string{"id": main, "text": "say hello"})
	waitDone(t, s, main)
	s.Close()

	s = newServer(t, db)
	defer s.Close()
	if again := handle[State](t, s, "app.state", nil).Main; again != main {
		t.Errorf("after starting again, main chat = %s, want %s", again, main)
	}
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": main})
	if got := blockKinds(snap.Blocks); got != "user text end" {
		t.Errorf("main chat blocks = %s", got)
	}
}

// TestMainTopic checks that after a reply in the main chat, its title is
// what it's about now, as its model names it, and a side chat's title is
// still its first message.
func TestMainTopic(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	main := handle[State](t, s, "app.state", nil).Main
	handle[any](t, s, "chat.send", map[string]string{"id": main, "text": "say hello"})
	waitDone(t, s, main)
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(50 * time.Millisecond) {
		title := handle[Snapshot](t, s, "chat.open", map[string]string{"id": main}).Chat.Title
		if title == "Saying hello" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("main chat's title = %q, want Saying hello", title)
		}
	}

	side := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": side.ID, "text": "say goodbye"})
	waitDone(t, s, side.ID)
	time.Sleep(200 * time.Millisecond)
	if title := handle[Snapshot](t, s, "chat.open", map[string]string{"id": side.ID}).Chat.Title; title != "say goodbye" {
		t.Errorf("side chat's title = %q, want say goodbye", title)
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
		if b.Name != "bash" || b.Args["command"] != "echo ran-it" {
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

// TestReadHome checks a chat in the home folder asks before it reads, that
// always allowing it answers every file waiting and the ones after, and
// that a hidden file still asks.
func TestReadHome(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a.txt", "b.txt", ".token"} {
		if err := os.WriteFile(filepath.Join(home, name), []byte("inside "+name), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	p := s.saved()
	p.Folder = home
	if err := s.setPrefs(p); err != nil {
		t.Fatal(err)
	}

	chat := handle[Summary](t, s, "chat.new", nil)
	waiting := func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" }
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "read a.txt b.txt"})
	b := waitFor(t, s, chat.ID, waiting)
	if b.Always != "Always allow in your home folder" {
		t.Errorf("always = %q", b.Always)
	}
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true, "always": true})
	snap := waitDone(t, s, chat.ID)
	for _, b := range snap.Blocks[1:3] {
		if b.State != "done" || !strings.Contains(b.Output, "inside") {
			t.Errorf("after always allowing, read = %+v", b)
		}
	}

	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "read b.txt"})
	waitDone(t, s, chat.ID)

	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "read .token"})
	b = waitFor(t, s, chat.ID, waiting)
	if b.Always != "Always allow for this file" {
		t.Errorf("a hidden file's always = %q", b.Always)
	}
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": false})
	if b := waitDone(t, s, chat.ID).Blocks; strings.Contains(fmt.Sprint(b), "inside .token") {
		t.Errorf("a declined file was read: %+v", b)
	}
}

// TestRedirect checks a message sent while a call waits for the person
// takes over: the call doesn't run, and the model answers the new message
// knowing what was said before.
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
	if b := snap.Blocks[1]; b.State != "skipped" {
		t.Errorf("the call that waited is %s, want skipped", b.State)
	}
	if req := fake.last(); !strings.Contains(req, "run it") || !strings.Contains(req, "say hello instead") {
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
		case !vision && (len(first.Images) != 0 || !strings.Contains(first.Content, "can't see")):
			t.Errorf("a model that can't see got %d images: %q", len(first.Images), first.Content)
		}
	}
	s.history.flush()
	kept, err := s.Store.ChatWithOptions("old", true)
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
