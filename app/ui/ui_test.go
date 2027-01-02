//go:build windows || darwin

package ui

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/version"
)

// model plays Ollama's server: every reply is "Hello from the model.", and
// it keeps what it was asked. Asked to name a conversation, it says "Title:
// Saying hello.", or "None." before anyone has said "again". With command
// set, asked to "run it", it first asks to run the command and any others
// in the same batch, then says hello.
// Asked to "read" files, it first asks to read them all at once, and asked to
// "write" a file, to write what follows its name in it. Told to "say nothing", it
// does, told to "stop short", it runs out of room, and told to "keep going", it
// doesn't finish.
type model struct {
	mu           sync.Mutex
	requests     []string
	command      string
	moreCommands []string
	// vision says the model sees images.
	vision atomic.Bool
	// loaded is the context length it's loaded with, or 0 if it isn't.
	loaded     atomic.Int64
	parameters atomic.Int64
	// evals is how many tokens it says a reply took, if it does.
	evals int
	// system is its own system prompt.
	system string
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
		fmt.Fprintf(w, `{"capabilities":[%s],"model_info":{"general.architecture":"fake","general.parameter_count":%d,"fake.context_length":8192},"system":%q}`, capabilities, m.parameters.Load(), m.system)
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
		name, why := `\"Title: Saying hello.\"`, "stop"
		if said := req.Messages[1].Content; strings.Contains(said, "ramble") {
			name, why = "I need to respond", "length"
		} else if !strings.Contains(said, "again") {
			name = "None."
		}
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"%s"},"done":true,"done_reason":"%s"}`+"\n", name, why)
		return
	}
	data, _ := json.Marshal(req)
	m.mu.Lock()
	m.requests = append(m.requests, string(data))
	command, more := m.command, m.moreCommands
	m.mu.Unlock()
	if last := req.Messages[len(req.Messages)-1]; command != "" && last.Role == "user" && strings.Contains(last.Content, "run it") {
		var calls []map[string]any
		for i, cmd := range append([]string{command}, more...) {
			calls = append(calls, map[string]any{"id": fmt.Sprintf("call_%d", i+1), "function": map[string]any{"name": shell, "arguments": map[string]any{"command": cmd}}})
		}
		data, _ := json.Marshal(calls)
		fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":%s},"done":true,"done_reason":"stop","eval_count":%d}`+"\n", data, m.evals)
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
	case strings.Contains(last, "keep going"):
		fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":"On and on"},"done":false}`)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		return
	}
	fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":"Hello from the model."},"done":false}`)
	fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","eval_count":%d}`+"\n", m.evals)
}

func (m *model) last() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.requests) == 0 {
		return ""
	}
	return m.requests[len(m.requests)-1]
}

// TestSystemPrompt checks a model gets its own system prompt and none from the
// app, and in agent mode the agent's too.
func TestSystemPrompt(t *testing.T) {
	for _, system := range []string{"", "Talk like a pirate."} {
		for _, on := range []bool{false, true} {
			fake := &model{system: system}
			ts := httptest.NewServer(fake)
			defer ts.Close()
			t.Setenv("OLLAMA_HOST", ts.URL)
			s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
			defer s.Close()
			p := handle[State](t, s, "app.state", nil).Prefs
			p.Agent = on
			handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
			chat := handle[Summary](t, s, "chat.new", nil)
			handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hello"})
			waitDone(t, s, chat.ID)

			var req api.ChatRequest
			json.Unmarshal([]byte(fake.last()), &req)
			got := ""
			if req.Messages[0].Role == "system" {
				got = req.Messages[0].Content
			}
			if on {
				var isAgent bool
				if got, _, isAgent = strings.Cut(got, "You are Ollama, a helpful assistant."); !isAgent {
					t.Errorf("in agent mode, no agent's prompt: %q", req.Messages[0].Content)
				}
				got = strings.TrimSpace(got)
			}
			if got != system {
				t.Errorf("agent mode %v: the system prompt is %q, want %q", on, got, system)
			}
		}
	}
}

// TestMain keeps the tests from what this computer's own Ollama logged.
func TestMain(m *testing.M) {
	logged = func(context.Context) (*server.InferenceInfo, error) { return nil, errors.New("nothing is logged") }
	os.Exit(m.Run())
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
	s, err := New(t.Context(), NewClient(), st, Host{})
	if err != nil {
		t.Fatal(err)
	}
	s.fits.Store(&catalog.Room{Bytes: 64e9})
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

func TestUpdateReady(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	update := func() *Update { return handle[State](t, s, "app.state", nil).Update }
	if got := update(); got != nil {
		t.Fatalf("unexpected update at startup: %+v", got)
	}

	// A staged installer can be found before the version check returns.
	s.UpdateReady("")
	if got := update(); got == nil || got.Version != "" {
		t.Fatalf("expected an update with unknown version, got %+v", got)
	}
	seq := s.Events.Seq()
	s.UpdateReady("v0.40.4")
	events, _, cancel := s.Events.Subscribe(seq)
	defer cancel()
	if len(events) != 1 {
		t.Fatalf("got %d events, want one", len(events))
	}
	var event struct {
		Type   string
		Update Update
	}
	if err := json.Unmarshal(events[0].JSON, &event); err != nil {
		t.Fatal(err)
	}
	want := Update{Current: version.Version, Version: "0.40.4"}
	if event.Type != "app.update" || event.Update != want {
		t.Errorf("unexpected event: %s", events[0].JSON)
	}
	s.UpdateReady("")
	if got := update(); got == nil || *got != want {
		t.Errorf("update after another startup notification = %+v, want %+v", got, want)
	}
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

// TestAnyName checks that a chat with something said in it is listed whatever it's
// named, even without a name, as one that began with a picture was, and that one with
// nothing said isn't.
func TestAnyName(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()
	for id, messages := range map[string][]store.Message{"picture": {{Role: "user"}}, "nothing": nil} {
		if err := s.Store.SetChat(store.Chat{ID: id, CreatedAt: time.Unix(0, 0), Messages: messages}, 0); err != nil {
			t.Fatal(err)
		}
	}
	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "say hello"})
	waitDone(t, s, chat.ID)
	handle[any](t, s, "chat.rename", map[string]string{"id": chat.ID, "title": "New chat"})
	handle[Summary](t, s, "chat.new", nil)
	for _, when := range []string{"at first", "after starting again"} {
		var got []string
		for _, c := range handle[[]Summary](t, s, "chat.list", nil) {
			got = append(got, c.ID+" "+c.Title)
		}
		if want := []string{chat.ID + " New chat", "picture New chat"}; !slices.Equal(got, want) {
			t.Errorf("%s, listed %q, want %q", when, got, want)
		}
		s.Close()
		s = newServer(t, db)
	}
}

// TestUnfinished checks a reply with nothing in it, or that stopped for want of
// room, says so.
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
	if b := snap.Blocks[1]; blockKinds(snap.Blocks) != "user error end" || b.Problem == nil || b.Problem.Title != "fake didn't answer" {
		t.Fatalf("a reply with nothing in it is %+v", snap.Blocks)
	}
	handle[any](t, s, "chat.edit", map[string]any{"id": id, "block": snap.Blocks[0].ID, "text": "stop short"})
	snap = waitDone(t, s, id)
	if b := snap.Blocks[len(snap.Blocks)-2]; b.Kind != "notice" || !strings.Contains(b.Text, "was cut off") {
		t.Errorf("a reply that ran out of room ends with %+v", snap.Blocks)
	}
}

// TestRequest checks the request a message began, or a reply came from, can be
// had from the chat's history as it was sent, but for the calls' IDs and what
// fits it to the model's window, and how the reply went, after the app starts
// again too.
func TestRequest(t *testing.T) {
	fake := &model{command: "echo ran-it", evals: 7}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	path := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, path)
	id := handle[Summary](t, s, "chat.new", nil).ID
	plain := func(request string) string {
		var req api.ChatRequest
		if err := json.Unmarshal([]byte(request), &req); err != nil {
			t.Fatal(err)
		}
		// These fit it to the model's window.
		req.Options, req.Truncate, req.Shift = nil, nil, nil
		req.Stream = nil
		data, _ := json.MarshalIndent(req, "", "  ")
		// Output is kept as it shows, without Windows's line ends.
		text := strings.ReplaceAll(string(data), `\r\n`, `\n`)
		return regexp.MustCompile(`"(call|kept)_\d+"`).ReplaceAllString(text, `"id"`)
	}
	sent := map[string]string{}
	for i, text := range []string{"first", "run it"} {
		requests := i + 1
		handle[any](t, s, "chat.send", map[string]any{"id": id, "text": text})
		if requests == 2 {
			b := waitFor(t, s, id, func(b Block) bool { return b.State == "waiting" })
			handle[any](t, s, "chat.approve", map[string]any{"id": id, "block": b.ID, "allow": true})
		}
		snap := waitDone(t, s, id)
		end := snap.Blocks[len(snap.Blocks)-1]
		if end.Stats == nil || end.Stats.Requests != requests || end.Stats.Reply != 7*requests || end.Stats.Reason != "stop" {
			t.Errorf("%s: stats = %+v", text, end.Stats)
		}
		sent[end.ID] = plain(fake.last())
		// The person's message has the first one.
		asked := slices.IndexFunc(snap.Blocks, func(b Block) bool { return b.Kind == "user" && b.Text == text })
		sent[snap.Blocks[asked].ID] = plain(fake.requests[len(fake.requests)-requests])
	}
	check := func() {
		t.Helper()
		for block, want := range sent {
			got := plain(handle[Code](t, s, "chat.request", map[string]string{"id": id, "block": block}).Body)
			if diff := cmp.Diff(strings.Split(want, "\n"), strings.Split(got, "\n")); diff != "" {
				t.Errorf("request (-want +got):\n%s", diff)
			}
		}
	}
	check()
	was := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Blocks
	s.Close()
	s = newServer(t, path)
	defer s.Close()
	now := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Blocks
	for i, b := range now {
		if b.Kind == "end" && !reflect.DeepEqual(b.Stats, was[i].Stats) {
			t.Errorf("stats = %+v, want %+v", b.Stats, was[i].Stats)
		}
	}
	check()

	// Without its tools, a request still ends with what it's for.
	p := s.prefs(t.Context())
	p.Agent = false
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	var req api.ChatRequest
	json.Unmarshal([]byte(handle[Code](t, s, "chat.request", map[string]string{"id": id, "block": now[len(now)-1].ID}).Body), &req)
	if last := req.Messages[len(req.Messages)-1]; last.Role != "user" || !strings.Contains(last.Content, "ran-it") || len(req.Tools) != 0 {
		t.Errorf("without tools, it ends with %+v", last)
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
// hello, or its model was cut off naming it, that its model names it once
// there's more to it, and only once, and never once the person has.
func TestNames(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	title := func(id string) string {
		return handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Chat.Title
	}

	var chat Summary
	for _, said := range []string{"ramble", "hi"} {
		chat = handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": said})
		waitDone(t, s, chat.ID)
		s.nameChat(chat.ID)
		if got := title(chat.ID); got != said {
			t.Errorf("title = %q, want %s", got, said)
		}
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
	// A name that comes once the message it's for has been changed is late.
	late := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.send", map[string]string{"id": late, "text": "hi"})
	snap := waitDone(t, s, late)
	handle[any](t, s, "chat.edit", map[string]string{"id": late, "block": snap.Blocks[0].ID, "text": "hello"})
	waitDone(t, s, late)
	s.chats.rename(late, "Saying hi", snap.Blocks[2].ID)
	if got := title(late); got != "hello" {
		t.Errorf("title = %q, want hello", got)
	}

	handle[any](t, s, "chat.rename", map[string]string{"id": chat.ID, "title": "Mine"})
	s.chats.rename(chat.ID, "The model's", "b1")
	if got := title(chat.ID); got != "Mine" {
		t.Errorf("the person's title became %q", got)
	}
}

func TestEarlyNameAfterStop(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	for _, name := range []string{"fake:cloud", "fake"} {
		t.Run(name, func(t *testing.T) {
			s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
			defer s.Close()
			id := handle[Summary](t, s, "chat.new", nil).ID
			chat := map[string]string{"id": id}
			send := func(text string) {
				handle[any](t, s, "chat.send", map[string]string{"id": id, "model": name, "text": text})
			}

			send("keep going")
			first := waitFor(t, s, id, func(b Block) bool { return b.Text == "On and on" })
			handle[any](t, s, "chat.stop", chat)
			waitFor(t, s, id, func(b Block) bool { return b.Kind == "end" })

			send("keep going again")
			waitFor(t, s, id, func(b Block) bool { return b.Text == "On and on" && b.ID != first.ID })
			if c := handle[Snapshot](t, s, "chat.open", chat).Chat; c.Naming || c.Title != "keep going" {
				t.Fatalf("follow-up hid the first message: %+v", c)
			}
			// Fire the timer's callback while the second reply is still streaming.
			s.chats.mu.Lock()
			v := s.chats.views[id]
			turn := v.turn
			s.chats.mu.Unlock()
			s.chats.nameEarly(v, turn)
			want := "keep going"
			if name == "fake:cloud" {
				want = "Saying hello"
			}
			if c := handle[Snapshot](t, s, "chat.open", chat).Chat; c.Status != "working" || c.Title != want {
				t.Errorf("during follow-up got status %q, title %q, want working and %q", c.Status, c.Title, want)
			}
		})
	}
}

// TestDelete checks a session deleted is gone, and comes back whole when
// the person wants it back.
func TestDelete(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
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
	if _, blocks, _, err := s.history.read(chat.ID); err != nil || blockKinds(blocks) != "user text end" {
		t.Errorf("brought back, history has %s, %v", blockKinds(blocks), err)
	}
	data, _ := json.Marshal(id)
	if _, err := s.Handle(t.Context(), "chat.restore", data); err == nil {
		t.Error("brought back twice")
	}

	// One that's working is brought back stopped, and can go on.
	fake.command = "echo hi"
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.delete", id)
	handle[any](t, s, "chat.restore", id)
	if snap := handle[Snapshot](t, s, "chat.open", id); snap.Chat.Status != "stopped" || blockKinds(snap.Blocks) != "user text end user tool end" {
		t.Errorf("brought back, it's %s with %s", snap.Chat.Status, blockKinds(snap.Blocks))
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "say hello"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); !strings.Contains(req, "run it") {
		t.Errorf("the model lost what was said before: %s", req)
	}

	// All of it is kept, even if some was saved as the model replied, and what the
	// model hadn't got to is given back.
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "keep going"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Text == "On and on" })
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "and this"})
	s.history.flush()
	handle[any](t, s, "chat.delete", id)
	if back := handle[[]Queued](t, s, "chat.restore", id); len(back) != 1 || back[0].Text != "and this" {
		t.Errorf("given back %+v", back)
	}
	if snap := handle[Snapshot](t, s, "chat.open", id); len(snap.Queued) != 0 {
		t.Errorf("brought back, %+v still waits", snap.Queued)
	}
	want := "user text end user tool end user text end user text end"
	for _, when := range []string{"brought back", "after starting again"} {
		snap := handle[Snapshot](t, s, "chat.open", id)
		if got := blockKinds(snap.Blocks); got != want {
			t.Errorf("%s, its blocks are %q, not %q", when, got, want)
		}
		s.Close()
		s = newServer(t, db)
		defer s.Close()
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

// TestChatApprovalMode checks both what the menu shows and how the agent
// reviews calls while the chat is open and after it comes back from history.
func TestChatApprovalMode(t *testing.T) {
	ts := httptest.NewServer(&model{command: "echo hello"})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()

	choose := func(id, mode string) {
		t.Helper()
		handle[any](t, s, "chat.mode", map[string]string{"id": id, "mode": mode})
	}
	check := func(id, want string) {
		t.Helper()
		snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id})
		s.chats.mu.Lock()
		v := s.chats.views[id]
		s.chats.mu.Unlock()
		if got := v.approvals.EffectiveMode(true).String(); got != want || snap.Chat.Mode != want {
			t.Fatalf("chat %s: agent %q, menu %q, want %q", id, got, snap.Chat.Mode, want)
		}
		if got := v.approvals.EffectiveMode(false).String(); got != "ask" {
			t.Errorf("without a reviewer, got %q", got)
		}
	}

	a := handle[Summary](t, s, "chat.new", nil).ID
	check(a, "ask")
	handle[any](t, s, "chat.send", map[string]string{"id": a, "text": "run it"})
	call := waitFor(t, s, a, func(b Block) bool { return b.State == "waiting" })
	b := handle[Summary](t, s, "chat.new", nil).ID
	choose(b, "auto")
	handle[any](t, s, "chat.send", map[string]string{"id": b, "text": "hi"})
	waitDone(t, s, b)
	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]bool{"developer": true}})
	check(a, "ask")
	check(b, "auto")

	// Changing this turn's mode doesn't approve the pending command.
	choose(a, "auto")
	check(a, "auto")
	handle[any](t, s, "chat.approve", map[string]any{"id": a, "block": call.ID, "allow": false})
	waitDone(t, s, a)
	choose(a, "ask")
	check(b, "auto")
	if _, err := s.Handle(t.Context(), "chat.mode", *raw(map[string]string{"id": a, "mode": "full"})); err == nil {
		t.Error("accepted an invalid approval mode")
	}
	if _, err := s.Handle(t.Context(), "prefs.set", json.RawMessage(`{"prefs":{"mode":"auto"}}`)); err == nil {
		t.Error("accepted a global approval mode")
	}
	s.Close()
	s = newServer(t, db)
	check(a, "ask")
	check(b, "auto")
	choose(b, "ask")
	s.Close()
	s = newServer(t, db)
	check(b, "ask")
}

func TestNewChatStartsInAsk(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, incognito := range []bool{false, true} {
		args := map[string]bool{"incognito": incognito}
		first := handle[Summary](t, s, "chat.new", args)
		handle[any](t, s, "chat.mode", map[string]string{"id": first.ID, "mode": "auto"})
		again := handle[Summary](t, s, "chat.new", args)
		if first.Mode != "ask" || again.Mode != "ask" || again.ID != first.ID {
			t.Errorf("first %+v, reused %+v", first, again)
		}
	}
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

// TestAskEach checks the person is asked about one command at a time, and that
// declining one keeps what the command before it did.
func TestAskEach(t *testing.T) {
	fake := &model{command: "echo one", moreCommands: []string{"echo two", "echo three"}}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	id := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.send", map[string]string{"id": id, "text": "run it"})
	for i, allow := range []bool{true, false} {
		b := waitFor(t, s, id, func(b Block) bool { return b.State == "waiting" })
		blocks := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Blocks
		if len(blocks) != i+2 || i > 0 && blocks[i].State != "done" {
			t.Errorf("asked about command %d with %+v", i+1, blocks)
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": id, "block": b.ID, "allow": allow})
	}
	blocks := waitDone(t, s, id).Blocks
	if got := blockKinds(blocks); got != "user tool tool tool text end" {
		t.Fatalf("blocks = %s", got)
	}
	if blocks[1].State != "done" || !strings.Contains(blocks[1].Output, "one") || blocks[2].State != "denied" || blocks[3].State != "skipped" {
		t.Errorf("after declining the second: %+v", blocks[1:4])
	}
}

// TestAlways checks always allowing a call covers the same ones after it.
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
	}}, 0); err != nil {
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

// TestQuit checks a reply that quitting cuts off stays stopped, however often the
// app starts and whatever the person says next, and that what its model hadn't got
// to goes to no model.
func TestQuit(t *testing.T) {
	fake := &model{command: "echo hi"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()
	chat := handle[Summary](t, s, "chat.new", nil)
	open := map[string]string{"id": chat.ID}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
	// As if it was sent as the app quit, before the call heard.
	s.chats.mu.Lock()
	v := s.chats.views[chat.ID]
	v.queue = append(v.queue, queued{id: "q", m: message{"not sent", []Attached{{Name: "a.txt", text: "not sent"}}}, p: Prefs{Model: "fake"}})
	s.chats.mu.Unlock()

	asked := fake.last()
	for range 2 {
		s.Close()
		s = newServer(t, db)
		if list := handle[[]Summary](t, s, "chat.list", nil); len(list) != 1 || list[0].Status != "" {
			t.Fatalf("list = %+v", list)
		}
		snap := handle[Snapshot](t, s, "chat.open", open)
		if got := blockKinds(snap.Blocks); got != "user tool end" || snap.Blocks[1].State != "skipped" || snap.Chat.Status != "" {
			t.Fatalf("blocks = %s, %+v", got, snap)
		}
		if len(snap.Queued) != 0 {
			t.Errorf("queued = %+v", snap.Queued)
		}
	}
	if fake.last() != asked {
		t.Error("it went on by itself")
	}

	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hello"})
	if got := blockKinds(waitDone(t, s, chat.ID).Blocks); got != "user tool end user text end" {
		t.Errorf("blocks = %s", got)
	}
	var req api.ChatRequest
	json.Unmarshal([]byte(fake.last()), &req)
	if last := req.Messages[len(req.Messages)-1]; last.Content != "hello" || !strings.Contains(fake.last(), "run it") || strings.Contains(fake.last(), "not sent") {
		t.Errorf("the model heard %s", fake.last())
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
		"max retries exceeded: read tcp 10.0.0.2:5000->1.2.3.4:443: connection reset by peer": "check your internet connection",
		"max retries exceeded: unexpected EOF":                                                "check your internet connection",
		"max retries exceeded: dial tcp 1.2.3.4:443: i/o timeout":                             "check your internet connection",
		"max retries exceeded: write /models/blobs/sha256-1-partial: no space left on device": "there isn't enough disk space",
		"write C:\\models\\blobs\\1: There is not enough space on the disk.":                  "there isn't enough disk space",
		"digest mismatch, file must be downloaded again":                                      "digest mismatch, file must be downloaded again",
	} {
		if got := pullError(text); got != want {
			t.Errorf("pullError(%q) = %q, want %q", text, got, want)
		}
	}
}
