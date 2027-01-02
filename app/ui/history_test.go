//go:build windows || darwin

package ui

import (
	"bytes"
	"database/sql"
	"encoding/json"
	"image"
	"image/png"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/store"
)

func TestReopenKeepsChatEffort(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	path := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, path)
	wants := make(map[string]string)
	for _, level := range []string{"high", "off", ""} {
		c := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "hello", "model": "fake", "effort": level})
		waitDone(t, s, c.ID)
		wants[c.ID] = level
	}
	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]string{"effort": "low"}})
	s.Close()
	again := newServer(t, path)
	defer again.Close()
	for id, want := range wants {
		p, err := again.messagePrefs(t.Context(), id, "", "")
		if err != nil || p.Model != "fake" || p.Effort != want {
			t.Errorf("reopened model %q effort %q, want fake %q: %v", p.Model, p.Effort, want, err)
		}
	}
}

// TestHistoryKeepsBlocks checks that every kind of block comes back from
// the database as it went in.
func TestHistoryKeepsBlocks(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	h := newHistory(st)

	at := time.Now().Truncate(time.Millisecond).UnixMilli()
	blocks := []Block{
		{Kind: "user", Text: "clean up the cart", Time: at},
		{Kind: "thinking", Text: "Look first.", Time: at},
		{Kind: "text", Text: "On it.", Time: at},
		{Kind: "tool", Name: "bash", Args: map[string]any{"command": "ls"}, State: "denied", Output: "declined", Time: at},
		{Kind: "tool", Name: "edit", Args: map[string]any{"path": "cart.js", "id": json.Number("9007199254740993")}, State: "done", Output: "Updated cart.js (1 edit, 1 replacement).", Patch: "--- a/cart.js\n+++ b/cart.js\n", Time: at},
		{Kind: "notice", Text: "Summarized earlier messages", State: "done", Output: "So far…", Time: at},
		{Kind: "text", Text: "Found **2** bugs.", Time: at},
		{Kind: "error", Text: "The model stopped.", Time: at},
		{Kind: "error", Text: "Sign in to use GLM 5.3.", Time: at, Problem: &Problem{Kind: "signin", Notice: catalog.Notice{Title: "Sign in to use GLM 5.3", Link: "Sign in"}}},
		{Kind: "end", Model: "glm-5.3:cloud", Time: at},
		{Kind: "user", Text: "and this", Files: []Attached{{Name: "a.pdf", Path: filepath.Join(t.TempDir(), "a.pdf"), text: "buy milk"}}, Time: at},
		{Kind: "end", Model: "glm-5.3:cloud", Time: at, Stats: &Stats{Requests: 2}, Changes: []Changed{{Folder: "/work", Path: "a.txt", Added: 1, State: "new", Patch: "@@ -0,0 +1 @@\n+hi\n"}}},
	}
	c := chat{ID: "c1", Title: "The cart", Folder: "/work", Created: time.UnixMilli(at)}
	if err := st.SetChat(toChat(c, blocks), 0); err != nil {
		t.Fatal(err)
	}
	got, back, said, err := h.read("c1")
	if err != nil {
		t.Fatal(err)
	}
	if got.Title != "The cart" || got.Folder != "/work" || got.Model != "glm-5.3:cloud" {
		t.Errorf("chat = %+v", got)
	}
	if !reflect.DeepEqual(back, blocks) {
		a, _ := json.MarshalIndent(back, "", " ")
		b, _ := json.MarshalIndent(blocks, "", " ")
		t.Errorf("blocks came back as\n%s\nnot\n%s", a, b)
	}
	if list := h.list(); len(list) != 1 || list[0].Title != "The cart" || list[0].Folder != "/work" {
		t.Errorf("list = %+v", list)
	}
	var sees []string
	for _, m := range said {
		what := m.Role + ": " + m.Content
		if len(m.ToolCalls) > 0 {
			what = m.Role + " calls " + m.ToolCalls[0].Function.Name
		}
		sees = append(sees, what)
	}
	if want := []string{
		"assistant calls summary", "tool: Conversation summary:\nSo far…",
		"user: clean up the cart", "assistant: On it.",
		"assistant calls bash", "tool: declined",
		"assistant calls edit", "tool: Updated cart.js (1 edit, 1 replacement).",
		"assistant: Found **2** bugs.",
		// Outside agent mode, it isn't told where a file is.
		"user: " + strings.TrimSpace(inline("a.pdf", "buy milk")) + "\n\nand this",
	}; !slices.Equal(sees, want) {
		t.Errorf("the model sees %q, want %q", sees, want)
	}
}

// TestHistorySettlesSteps checks that a step that was waiting or running as
// the app went doesn't come back as if it still were, and that what builds before
// this one kept of a message that was never sent doesn't at all.
func TestHistorySettlesSteps(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	blocks := []Block{
		{Kind: "user", Text: "save it"},
		{Kind: "tool", Name: "write", State: "waiting"},
		{Kind: "tool", Name: "bash", State: "running"},
		{Kind: "tool", Name: "bash", State: "queued"},
	}
	kept := toChat(chat{ID: "c1", Created: time.Now()}, blocks)
	kept.Messages = append(kept.Messages, store.Message{Role: "cut"}, store.Message{
		Role: "unsent", Content: "not sent", Attachments: []store.File{{Filename: "a.txt", Data: []byte("not sent")}},
	})
	if err := st.SetChat(kept, 0); err != nil {
		t.Fatal(err)
	}
	_, back, said, err := newHistory(st).read("c1")
	if err != nil {
		t.Fatal(err)
	}
	if got := blockKinds(back); got != "user tool tool tool end" {
		t.Errorf("blocks = %s", got)
	}
	for _, b := range back {
		if b.Kind == "tool" && b.State != "skipped" {
			t.Errorf("%s came back %s", b.Name, b.State)
		}
	}
	for _, m := range said {
		if m.Role == "tool" && m.Content != "skipped" {
			t.Errorf("the model sees that %s is %q", m.ToolName, m.Content)
		}
		if strings.Contains(m.Content, "not sent") {
			t.Errorf("the model sees %+v", m)
		}
	}
}

// TestHistoryReadsOldChats checks that a chat the Ollama app kept before
// opens with its messages, their files, and tool calls, each turn closed
// with the model that answered, and that the model carrying it on sees what
// the Ollama app sent: the files' text and the images.
func TestHistoryReadsOldChats(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	var pic bytes.Buffer
	png.Encode(&pic, image.NewRGBA(image.Rect(0, 0, 4, 4)))
	result := json.RawMessage(`{"results":["a"]}`)
	at := time.Now().Truncate(time.Millisecond)
	old := store.Chat{ID: "old", Title: "Search", CreatedAt: at, Messages: []store.Message{
		{Role: "user", Content: "search the web", Attachments: []store.File{{Filename: "notes.txt", Data: []byte("x")}}},
		{Role: "assistant", Thinking: "I should search.", Model: "gpt-oss:20b", ToolCalls: []store.ToolCall{{Type: "function", Function: store.ToolFunction{Name: "web_search", Arguments: `{"query":"ollama"}`}}}},
		{Role: "tool", ToolName: "web_search", ToolResult: &result},
		{Role: "assistant", Content: "Here's what I found.", Model: "gpt-oss:20b", UpdatedAt: at.Add(time.Minute)},
		{Role: "user", Content: "what's this?", Attachments: []store.File{{Filename: "photo.png", Data: pic.Bytes()}}},
		{Role: "assistant", Content: "A black square.", Model: "gemma4"},
	}}
	if err := st.SetChat(old, 0); err != nil {
		t.Fatal(err)
	}
	_, blocks, said, err := newHistory(st).read("old")
	if err != nil {
		t.Fatal(err)
	}
	var kinds []string
	for _, b := range blocks {
		kinds = append(kinds, b.Kind)
	}
	if want := []string{"user", "thinking", "tool", "text", "end", "user", "text", "end"}; !reflect.DeepEqual(kinds, want) {
		t.Fatalf("kinds = %v, want %v", kinds, want)
	}
	if e := blocks[4]; e.Model != "gpt-oss:20b" || !e.Local || e.Time != at.Add(time.Minute).UnixMilli() {
		t.Errorf("first turn's end = %+v", e)
	}
	if e := blocks[7]; e.Model != "gemma4" {
		t.Errorf("second turn's end = %+v", e)
	}
	if len(said) != 4 || said[0].Content != "--- File: notes.txt ---\nx\n--- End of notes.txt ---\n\nsearch the web" ||
		said[1].Content != "Here's what I found." || said[2].Content != "what's this?" || len(said[2].Images) != 1 {
		t.Errorf("the model sees %+v", said)
	}
	if u := blocks[0]; u.Text != "search the web" || len(u.Files) != 1 || u.Files[0].Name != "notes.txt" || u.Files[0].Thumb != "" {
		t.Errorf("user = %q, files %+v", u.Text, u.Files)
	}
	if b := blocks[2]; b.Name != "web_search" || b.Args["query"] != "ollama" || b.Output != `{"results":["a"]}` || b.State != "done" {
		t.Errorf("tool = %+v", b)
	}
}

func TestHistoryKeepsTextBeforeToolCall(t *testing.T) {
	// The old app could save a reply's text and tool calls in the same message.
	messages := earlier([]store.Message{
		{Role: "user", Content: "Plan a weekend."},
		{Role: "assistant", Content: "First stop: Lisbon.", ToolCalls: []store.ToolCall{
			{Type: "function", Function: store.ToolFunction{Name: "web_search", Arguments: `{"query":"Lisbon"}`}},
		}},
		{Role: "tool", ToolName: "web_search", Content: "results"},
		{Role: "assistant", Content: "Then visit Porto."},
	})
	if len(messages) != 2 || messages[1].Content != "First stop: Lisbon.\n\nThen visit Porto." {
		t.Errorf("the model sees %+v", messages)
	}
}

func TestChatMetadataKeepsMessages(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	output := raw(map[string]string{"content": strings.Repeat("x", 80<<10) + "the end"})
	c := store.Chat{ID: "old", Title: "Search", CreatedAt: time.Now(), Messages: []store.Message{
		{Role: "user", Content: "search", Attachments: []store.File{{Filename: "notes.txt", Data: []byte("notes")}}},
		{Role: "assistant", ToolCalls: []store.ToolCall{{Type: "function", Function: store.ToolFunction{Name: "web_fetch", Arguments: "{}"}}}},
		{Role: "tool", ToolName: "web_fetch", Content: string(*output), ToolResult: output},
	}}
	if err := s.Store.SetChat(c, 0); err != nil {
		t.Fatal(err)
	}
	read := func() *store.Chat {
		t.Helper()
		if !s.history.flush() {
			t.Fatal("save failed")
		}
		got, err := s.Store.Chat(c.ID)
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	before := read()
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": c.ID})
	if snap.Blocks[1].Output != clip(string(*output)) {
		t.Fatal("expected a shortened result on the page")
	}
	folder := t.TempDir()
	handle[any](t, s, "chat.folder", map[string]string{"id": c.ID, "folder": folder})
	if got := read(); got.Folder != folder || !reflect.DeepEqual(got.Messages, before.Messages) {
		t.Error("folder change did not preserve the original messages")
	}
	handle[any](t, s, "chat.mode", map[string]string{"id": c.ID, "mode": "auto"})
	if got := read(); got.ApprovalMode != "auto" || !reflect.DeepEqual(got.Messages, before.Messages) {
		t.Error("approval mode change did not preserve the original messages")
	}
	for _, change := range []struct {
		op               string
		args             map[string]any
		pinned, archived bool
	}{
		{"chat.rename", map[string]any{"id": c.ID, "title": "New"}, false, false},
		{"chat.mark", map[string]any{"id": c.ID, "pinned": true}, true, false},
		{"chat.mark", map[string]any{"id": c.ID, "archived": true}, false, true},
	} {
		handle[any](t, s, change.op, change.args)
		got := read()
		if got.Title != "New" || got.Pinned != change.pinned || got.Archived != change.archived {
			t.Errorf("metadata after %v = %q, %v, %v", change.args, got.Title, got.Pinned, got.Archived)
		}
		if got.Folder != folder || got.ApprovalMode != "auto" {
			t.Errorf("lost folder or approval mode after %v", change.args)
		}
		if !reflect.DeepEqual(got.Messages, before.Messages) {
			t.Errorf("messages changed after %v", change.args)
		}
	}

	// A title change must not suppress a queued transcript save, either.
	s.chats.mu.Lock()
	s.chats.add(s.chats.views[c.ID], Block{Kind: "user", Text: "more"})
	s.chats.mu.Unlock()
	s.chats.rename(c.ID, "Latest", "")
	got := read()
	if got.Title != "Latest" || got.Messages[len(got.Messages)-1].Content != "more" {
		t.Fatal("lost a pending change")
	}
	_, blocks, _, err := s.history.read(c.ID)
	if err != nil || blocks[1].Output != string(*output) {
		t.Fatalf("lost full tool result after continuing chat: %v", err)
	}
}

func TestLiveToolResult(t *testing.T) {
	cs := newChats(&Events{}, nil, nil, nil)
	v := &view{calls: make(map[string]string)}
	var reg agent.Registry
	reg.Register(&tools.Read{})
	cs.tool(v, "call", "read", nil, "running", nil, "")
	seq := cs.events.Seq()
	output := strings.Repeat("x", 80<<10) + "the end"
	cs.event(v, &turn{tools: &reg}, agent.Event{Payload: &agent.ToolFinished{
		ToolCallID: "call", ToolName: "read", ToolStatus: agent.ToolStatusDone, Content: output,
	}})
	events, _, cancel := cs.events.Subscribe(seq)
	defer cancel()
	var msg struct{ Block Block }
	if len(events) != 1 || json.Unmarshal(events[0].JSON, &msg) != nil || msg.Block.Output != clip(output) {
		t.Error("expected a shortened live tool result on the page")
	}
	if v.blocks[0].Output != output {
		t.Error("lost the end of a live tool result before saving")
	}
}

// Editing a later message sends the earlier blocks to the page again.
// A long tool result stays complete in history and short on the page.
func TestEditKeepsToolResult(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	output := strings.Repeat("x", 80<<10) + "the end"
	c := store.Chat{ID: "old", Title: "Search", CreatedAt: time.Now(), Messages: []store.Message{
		{Role: "user", Content: "first"},
		{Role: "assistant", ToolCalls: []store.ToolCall{{Type: "function", Function: store.ToolFunction{Name: "bash", Arguments: "{}"}}}},
		{Role: "tool", ToolName: "bash", Content: output},
		{Role: "assistant", Content: "done", Model: "fake"},
		{Role: "user", Content: "second"},
		{Role: "assistant", Content: "done", Model: "fake"},
	}}
	if err := s.Store.SetChat(c, 0); err != nil {
		t.Fatal(err)
	}
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": c.ID})
	if got := blockKinds(snap.Blocks); got != "user tool text end user text end" {
		t.Fatalf("blocks = %s", got)
	}
	handle[any](t, s, "chat.edit", map[string]string{"id": c.ID, "block": snap.Blocks[4].ID, "text": "instead"})
	waitDone(t, s, c.ID)
	if !s.history.flush() {
		t.Fatal("save failed")
	}
	_, blocks, _, err := s.history.read(c.ID)
	if err != nil || len(blocks) < 2 || blocks[1].Output != output {
		t.Fatalf("lost full tool result after edit: %v", err)
	}
	events, _, cancel := s.Events.Subscribe(snap.Seq)
	defer cancel()
	for _, e := range events {
		var msg struct {
			Type   string
			Blocks []Block
		}
		if err := json.Unmarshal(e.JSON, &msg); err != nil {
			t.Fatal(err)
		}
		if msg.Type == "chat.replaced" {
			if len(msg.Blocks) < 2 || msg.Blocks[1].Output != clip(output) {
				t.Error("expected a shortened result on the page after edit")
			}
			return
		}
	}
	t.Fatal("no replacement event")
}

// TestHistoryReadsBrowsing checks what gpt-oss did on the web in a chat the
// Ollama app kept: each call is this app's own, with what it gave, and what
// the reply cites is a link.
func TestHistoryReadsBrowsing(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	calls := func(name string, args ...string) store.Message {
		m := store.Message{Role: "assistant", Model: "gpt-oss:20b"}
		for _, a := range args {
			m.ToolCalls = append(m.ToolCalls, store.ToolCall{Type: "function", Function: store.ToolFunction{Name: name, Arguments: a}})
		}
		return m
	}
	null := json.RawMessage("null")
	gave := func(text string) store.Message { return store.Message{Role: "tool", Content: text, ToolResult: &null} }
	const state = `{"page_stack": ["search_results_a", "https://a.com/1_(x)", "find_results_b"], "url_to_page": {
		"search_results_a": {"title": "a", "links": {"0": "https://a.com/1_(x)", "1": "https://b.com"}},
		"https://a.com/1_(x)": {"title": "One (1)"}}}`
	if err := st.SetChat(store.Chat{ID: "old", CreatedAt: time.Now(), BrowserState: json.RawMessage(state), Messages: []store.Message{
		{Role: "user", Content: "look"},
		calls("browser.search", `{"query":"a"}`, `{"query":"none"}`), gave("[0] a(search_results_a)"), gave("nothing"),
		calls("browser.open", `{"id":0}`), gave("[1] One (1)(https://a.com/1_(x))\n**viewing**"),
		calls("browser.find", `{"cursor":1,"pattern":"b"}`), gave("[2] b"),
		calls("browser.open", `{"id":9}`),
		{Role: "tool", Content: "Error: no such link"},
		{Role: "assistant", Content: "So it is 【1†L1】【1†L2-L3】【2†L1】, I think【0†a】."},
	}}, 0); err != nil {
		t.Fatal(err)
	}
	_, blocks, _, err := newHistory(st).read("old")
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, b := range blocks[1 : len(blocks)-1] {
		url, _ := b.Args["url"].(string)
		got = append(got, strings.Join([]string{b.Name, b.State, url, b.Output, b.Text}, "|"))
	}
	if want := []string{
		"web_search|done||1. One (1)\n   URL: https://a.com/1_(x)\n2. https://b.com\n   URL: https://b.com\n|",
		"web_search|done||nothing|",
		"web_fetch|done|https://a.com/1_(x)|Title: One (1)\n\n**viewing**|",
		"web_fetch|done|https://a.com/1_(x)|[2] b|",
		"web_fetch|failed||Error: no such link|",
		`||||So it is [[1]](<https://a.com/1_(x)>), I think.`,
	}; !slices.Equal(got, want) {
		t.Errorf("got  %q\nwant %q", got, want)
	}
}

func TestMixedCitationLinks(t *testing.T) {
	p := pages{Stack: []string{"search_results", "https://example.com/a", "https://example.com/b"}}
	got := p.link("See 【1†L3】 and 【2†L4-L9】.")
	want := "See [[1]](<https://example.com/a>) and [[2]](<https://example.com/b>)."
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestHistoryNamesOldChats checks a chat that was kept without a name has the
// same one in the list and once it's open: its first message.
func TestHistoryNamesOldChats(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	if err := st.SetChat(store.Chat{ID: "old", CreatedAt: time.Now(), Messages: []store.Message{{Role: "user", Content: "What is **pi**?\nBriefly."}}}, 0); err != nil {
		t.Fatal(err)
	}
	h := newHistory(st)
	c, _, _, err := h.read("old")
	if err != nil {
		t.Fatal(err)
	}
	if list := h.list(); len(list) != 1 || list[0].Title != "What is pi?" || title(c) != list[0].Title {
		t.Errorf("listed as %+v, open as %q", list, title(c))
	}
}

// TestEarlierSummarized checks a chat that was summarized carries on from the
// summary and the messages kept beside it, rather than from all of it.
func TestEarlierSummarized(t *testing.T) {
	said := func(role, text string) store.Message { return store.Message{Role: role, Content: text} }
	note := func(state string, kept *int) store.Message {
		return store.Message{Role: "notice", ToolResult: raw(toolResult{State: state, Output: "THE SUMMARY", Kept: kept})}
	}
	none, two := 0, 2
	chat := []store.Message{said("user", "one"), said("assistant", "1"), said("user", "two"), said("assistant", "2"), said("user", "three")}
	for _, tt := range []struct {
		name string
		note store.Message
		want string
	}{
		{"kept two", note("done", &two), "SUMMARY two 2 three 3"},
		{"kept none", note("done", &none), "three SUMMARY 3"},
		{"from before kept was kept", note("done", nil), "SUMMARY three 3"},
		{"failed", note("failed", nil), "one 1 two 2 three 3"},
	} {
		var got []string
		for _, m := range earlier(append(slices.Clone(chat), tt.note, said("assistant", "3"))) {
			switch {
			case strings.Contains(m.Content, "THE SUMMARY"):
				got = append(got, "SUMMARY")
			case m.Content != "":
				got = append(got, m.Content)
			}
		}
		if s := strings.Join(got, " "); s != tt.want {
			t.Errorf("%s: the model sees %q, want %q", tt.name, s, tt.want)
		}
	}
}

// TestHistoryTriesAgain checks a chat that couldn't be saved, with the files it
// changed, is once there's another save, or as the app quits.
func TestHistoryTriesAgain(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	c := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "hello"})
	waitDone(t, s, c.ID)
	s.history.flush()

	conn, err := sql.Open("sqlite3", db)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	rename := func(from, to string) {
		if _, err := conn.Exec("ALTER TABLE " + from + " RENAME TO " + to); err != nil {
			t.Fatal(err)
		}
	}
	rename("messages", "away")
	handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "write a.txt one"})
	waitDone(t, s, c.ID)
	s.history.flush()
	rename("away", "messages")
	s.Close()

	s = newServer(t, db)
	defer s.Close()
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": c.ID})
	if got := blockKinds(snap.Blocks); got != "user text end user tool text end" || snap.Blocks[len(snap.Blocks)-1].Changes == nil {
		t.Errorf("after starting again, its blocks are %q, %+v", got, snap.Blocks[len(snap.Blocks)-1].Changes)
	}
}

// Quit starts while an autosave is waiting for SQLite. The failed save puts
// the chat back in pending just as the writer lets go of the database.
func TestQuitDuringAutosave(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "chat.db")
	st := &store.Store{DBPath: path}
	defer st.Close()
	s, err := New(t.Context(), NewClient(), st, Host{})
	if err != nil {
		t.Fatal(err)
	}
	s.chats.load(chat{ID: "one", Folder: t.TempDir()}, []Block{
		{Kind: "user", Text: "hello"}, {Kind: "text", Text: "hi"}, {Kind: "end"},
	}, nil)

	writer, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Close()
	writer.SetMaxOpenConns(1)
	if _, err := writer.Exec("BEGIN IMMEDIATE"); err != nil {
		t.Fatal(err)
	}
	s.history.pending["one"] = true
	released := make(chan error, 1)
	go func() {
		s.history.flush()
		_, err := writer.Exec("ROLLBACK")
		released <- err
	}()
	for deadline := time.Now().Add(3 * time.Second); s.history.saving.TryLock(); {
		s.history.saving.Unlock()
		if time.Now().After(deadline) {
			t.Fatal("autosave did not start")
		}
		time.Sleep(5 * time.Millisecond)
	}
	s.Close()
	if err := <-released; err != nil {
		t.Fatal(err)
	}
	reopened := &store.Store{DBPath: path}
	defer reopened.Close()
	c, err := reopened.Chat("one")
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Messages) != 3 || c.Messages[1].Content != "hi" {
		t.Fatalf("got %+v after quitting", c.Messages)
	}
}

// TestHistoryOrder checks a chat that began with only a photo is listed by when
// it last changed.
func TestHistoryOrder(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	at := time.Now().Add(-time.Hour).Truncate(time.Second)
	if err := st.SetChat(store.Chat{ID: "photo", Title: "a.jpg", CreatedAt: at, Messages: []store.Message{
		{Role: "user", Attachments: []store.File{{Filename: "a.jpg", Data: []byte("a")}}, CreatedAt: at, UpdatedAt: at},
		{Role: "user", Content: "and this", CreatedAt: at.Add(time.Minute), UpdatedAt: at.Add(time.Minute)},
	}}, 0); err != nil {
		t.Fatal(err)
	}
	if list := newHistory(st).list(); len(list) != 1 || !list[0].Updated.Equal(at.Add(time.Minute)) {
		t.Errorf("the list is %+v", list)
	}
}

// TestListOpenAndSaved checks that an open chat appears once, with its
// current title, alongside chats that are only on disk.
func TestListOpenAndSaved(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	start := time.Unix(1700000000, 0).UTC()
	for i, id := range []string{"one", "two"} {
		at := start.Add(time.Duration(i) * 2 * time.Minute)
		if err := s.Store.SetChat(store.Chat{ID: id, Title: id, CreatedAt: at, Messages: []store.Message{
			{Role: "user", Content: "hello", CreatedAt: at, UpdatedAt: at},
		}}, 0); err != nil {
			t.Fatal(err)
		}
	}

	// The latest change to the first chat hasn't been saved yet.
	s.chats.load(chat{ID: "one", Title: "Revised", Updated: start.Add(time.Minute)}, []Block{{Kind: "user", Text: "hello"}}, nil)
	list := handle[[]Summary](t, s, "chat.list", nil)
	if len(list) != 2 || list[0].ID != "two" || list[1].ID != "one" || list[1].Title != "Revised" {
		t.Fatalf("got %+v, want the newer saved chat followed by the revised open chat", list)
	}
}
