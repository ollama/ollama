//go:build windows || darwin

package ui

import (
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/agent"
)

// write has the model write a file in a chat, which doesn't ask, and returns
// the chat once it's done.
func write(t *testing.T, s *Server, id, file, text string) Snapshot {
	t.Helper()
	handle[any](t, s, "chat.send", map[string]string{"id": id, "text": "write " + file + " " + text})
	return waitDone(t, s, id)
}

func content(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return "(none)"
	}
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestAsk checks files in the chat's folder change without asking, in Ask and
// where Auto has nothing to review for it, but not those that change how other
// programs run.
func TestAsk(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	dir := inFolder(t)
	for _, mode := range []string{"ask", "auto"} {
		p := s.prefs(t.Context())
		p.Mode = mode
		handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
		chat := handle[Summary](t, s, "chat.new", nil)
		write(t, s, chat.ID, "a.txt", mode)
		if got := content(t, filepath.Join(dir, "a.txt")); got != mode {
			t.Errorf("in %s, the file is %q", mode, got)
		}
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "write AGENTS.md hi"})
		b := waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": false})
		waitDone(t, s, chat.ID)
		if got := content(t, filepath.Join(dir, "AGENTS.md")); got != "(none)" {
			t.Errorf("in %s, not allowed, the file is %q", mode, got)
		}
	}
}

// TestChanges checks a reply says which files it changed and how, that the chat
// has what all of its replies did, and that it's all there once the app has quit.
func TestChanges(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()
	dir := inFolder(t)
	put(t, filepath.Join(dir, "old.txt"), "one\ntwo\n")

	chat := handle[Summary](t, s, "chat.new", nil)
	id := map[string]string{"id": chat.ID}
	var replies []Changed
	for _, w := range [][2]string{{"old.txt", "one\nthree\nfour\n"}, {"new/made.txt", "hi"}, {"old.txt", "one\nthree\nfive\n"}, {"old.txt", "one\nthree\nfive\n"}} {
		snap := write(t, s, chat.ID, w[0], w[1])
		replies = append(replies, snap.Blocks[len(snap.Blocks)-1].Changes...)
	}
	want := []Changed{
		{Folder: dir, Path: "old.txt", Added: 2, Removed: 1, Patch: "@@ -1,2 +1,3 @@\n one\n-two\n+three\n+four\n"},
		{Folder: dir, Path: "new/made.txt", Added: 1, State: "new", Patch: "@@ -0,0 +1 @@\n+hi\n"},
		// The last reply wrote it as it was, which changed nothing.
		{Folder: dir, Path: "old.txt", Added: 1, Removed: 1, Patch: "@@ -1,3 +1,3 @@\n one\n three\n-four\n+five\n"},
	}
	if diff := cmp.Diff(want, replies); diff != "" {
		t.Errorf("the replies' changes (-want +got):\n%s", diff)
	}
	all := []Changed{{Folder: dir, Path: "old.txt", Added: 3, Removed: 2, Patch: want[0].Patch + want[2].Patch}, want[1]}
	for _, when := range []string{"at first", "after starting again"} {
		if diff := cmp.Diff(all, handle[[]Changed](t, s, "chat.changes", id)); diff != "" {
			t.Errorf("%s, the chat's changes (-want +got):\n%s", when, diff)
		}
		snap := handle[Snapshot](t, s, "chat.open", id)
		if snap.Chat.Changed != 2 || len(snap.Blocks[3].Changes) != 1 || snap.Blocks[3].Changes[0] != want[0] {
			t.Errorf("%s, %d files changed, the first reply %+v", when, snap.Chat.Changed, snap.Blocks[3].Changes)
		}
		s.Close()
		s = newServer(t, db)
		handle[Snapshot](t, s, "chat.open", id)
	}
}

// TestTogether checks what several replies did to a file is told once.
func TestTogether(t *testing.T) {
	f := func(state, patch string) Changed {
		return Changed{Folder: "/a", Path: "f", State: state, Added: 1, Patch: patch}
	}
	for _, tt := range []struct {
		name    string
		replies []Changed
		want    []Changed
	}{
		{"edited twice", []Changed{f("", "@@1"), f("", "@@2")}, []Changed{{Folder: "/a", Path: "f", Added: 2, Patch: "@@1@@2"}}},
		{"made, then edited", []Changed{f("new", ""), f("", "@@2")}, []Changed{{Folder: "/a", Path: "f", State: "new", Added: 2, Patch: "@@2"}}},
		{"made, then deleted", []Changed{f("new", "@@1"), f("deleted", "@@2")}, []Changed{}},
		{"deleted, then made", []Changed{f("deleted", "@@1"), f("new", "@@2")}, []Changed{{Folder: "/a", Path: "f", Added: 2, Patch: "@@1@@2"}}},
		{"edited, then deleted", []Changed{f("", "@@1"), f("deleted", "@@2")}, []Changed{{Folder: "/a", Path: "f", State: "deleted", Added: 2, Patch: "@@1@@2"}}},
		{"isn't text", []Changed{f("", "@@1"), f("", "It isn't text.")}, []Changed{{Folder: "/a", Path: "f", Added: 2, Patch: "It isn't text."}}},
		{"another folder's", []Changed{f("", "@@1"), {Folder: "/b", Path: "f"}}, []Changed{f("", "@@1"), {Folder: "/b", Path: "f"}}},
	} {
		v := &view{}
		for _, c := range tt.replies {
			v.blocks = append(v.blocks, Block{Kind: "end", Changes: []Changed{c}})
		}
		if diff := cmp.Diff(tt.want, v.together()); diff != "" {
			t.Errorf("%s (-want +got):\n%s", tt.name, diff)
		}
	}
}

// TestEdit checks an edited message carries on from where it was, without what
// came after, and that the files changed since stay as they are.
func TestEdit(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	file := filepath.Join(inFolder(t), "a.txt")

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "my name is Sam"})
	waitDone(t, s, chat.ID)
	write(t, s, chat.ID, "a.txt", "1")
	before := write(t, s, chat.ID, "a.txt", "2")

	handle[any](t, s, "chat.edit", map[string]any{"id": chat.ID, "block": before.Blocks[3].ID, "text": "never mind"})
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user text end user text end" || snap.Blocks[3].Text != "never mind" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if got := content(t, file); got != "2" {
		t.Errorf("the file is %q", got)
	}
	if req := fake.last(); !strings.Contains(req, "my name is Sam") || strings.Contains(req, "write a.txt") {
		t.Errorf("the model heard %s", req)
	}
}

// TestEditFromHistory checks a message can be edited in a chat opened again,
// where what the model saw is read back.
func TestEditFromHistory(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	chat := handle[Summary](t, s, "chat.new", nil)
	for _, text := range []string{"first", "second", "third"} {
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": text})
		waitDone(t, s, chat.ID)
	}
	s.Close()
	s = newServer(t, db)
	defer s.Close()
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	handle[any](t, s, "chat.edit", map[string]any{"id": chat.ID, "block": snap.Blocks[3].ID, "text": "instead"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); !strings.Contains(req, "first") || strings.Contains(req, "second") || strings.Contains(req, "third") || !strings.Contains(req, "instead") {
		t.Errorf("the model heard %s", req)
	}
}

// TestQueue checks a message sent while a command runs waits for it without
// stopping it, can be taken back, and is heard next. What the command writes
// shows while it runs.
func TestQueue(t *testing.T) {
	fake := &model{command: "echo started; sleep 1; echo finished"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "running" && strings.Contains(b.Output, "started") })
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "not this"})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "and this"})
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	if len(snap.Queued) != 2 || snap.Queued[1].Text != "and this" {
		t.Fatalf("queued = %+v", snap.Queued)
	}
	if back := handle[[]Queued](t, s, "chat.unqueue", map[string]string{"id": chat.ID, "item": snap.Queued[0].ID}); len(back) != 1 || back[0].Text != "not this" {
		t.Errorf("taken back = %+v", back)
	}
	snap = waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool end user text end" || snap.Blocks[3].Text != "and this" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if out := snap.Blocks[1].Output; !strings.Contains(out, "finished") || len(snap.Queued) != 0 {
		t.Errorf("the command was cut short: %q, queued %+v", out, snap.Queued)
	}
	if req := fake.last(); !strings.Contains(req, "finished") || !strings.Contains(req, "and this") || strings.Contains(req, "not this") {
		t.Errorf("the model heard %s", req)
	}

	// Stopping gives back what the model hadn't got to.
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	b = waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "later"})
	if back := handle[[]Queued](t, s, "chat.stop", map[string]string{"id": chat.ID}); len(back) != 1 || back[0].Text != "later" {
		t.Errorf("stopping gave back %+v", back)
	}
}

// TestNotices checks the person hears when a chat needs them and when it
// finishes, and that an incognito chat says nothing of what's in it.
func TestNotices(t *testing.T) {
	ts := httptest.NewServer(&model{command: "echo ran-it"})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	told := make(chan Notice, 10)
	s.chats.tell = func(n Notice) { told <- n }
	for _, incognito := range []bool{false, true} {
		want := []string{"Wants to run echo ran-it", "Hello from the model."}
		if incognito {
			want = []string{"Needs you", "Finished"}
		}
		chat := handle[Summary](t, s, "chat.new", map[string]bool{"incognito": incognito})
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
		b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
		if n := <-told; n.Body != want[0] || n.Chat != chat.ID || incognito && n.Title != "Incognito chat" {
			t.Errorf("waiting, the person heard %+v", n)
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
		if n := <-told; n.Body != want[1] {
			t.Errorf("finished, the person heard %+v", n)
		}
		waitDone(t, s, chat.ID)
	}
}

// TestFolder checks every new chat works in a folder of Ollama's own, made
// with its first message rather than before; that choosing another is for that
// chat only; and that one that's gone isn't swapped for another.
func TestFolder(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	// A folder the app before kept for every chat no longer counts.
	settings, err := s.Store.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.WorkingDir = t.TempDir()
	if err := s.Store.SetSettings(settings); err != nil {
		t.Fatal(err)
	}
	home, _ := os.UserHomeDir()
	own := filepath.Join(home, "Ollama")

	if got := handle[State](t, s, "app.state", nil).Folder; got != own {
		t.Errorf("the folder = %q, want %q", got, own)
	}
	chat := handle[Summary](t, s, "chat.new", nil)
	if chat.Folder != own || isFolder(own) {
		t.Errorf("a new chat works in %q, made: %v", chat.Folder, isFolder(own))
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hello"})
	waitDone(t, s, chat.ID)
	if !isFolder(own) {
		t.Error("the folder wasn't made")
	}

	other := t.TempDir()
	handle[any](t, s, "chat.folder", map[string]string{"id": chat.ID, "folder": other})
	if got := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID}).Chat.Folder; got != other {
		t.Errorf("the chat works in %q, want %q", got, other)
	}
	if got := handle[Summary](t, s, "chat.new", nil).Folder; got != own {
		t.Errorf("the next chat works in %q, want %q", got, own)
	}
	os.RemoveAll(other)
	if err := s.chats.send(chat.ID, message{text: "hi"}, s.saved()); err == nil || !strings.Contains(err.Error(), "couldn't find") {
		t.Errorf("sending with the folder gone: %v", err)
	}
}

func TestPlain(t *testing.T) {
	for in, want := range map[string]string{
		"same":                                  "same",
		"\x1b[32mok\x1b[0m done\r\n":            "ok done\n",
		"10%\r50%\r100%\nnext":                  "100%\nnext",
		"\x1b]0;title\x07text\x1b[2K\rreplaced": "replaced",
	} {
		if got := plain(in); got != want {
			t.Errorf("plain(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestBranch(t *testing.T) {
	dir := t.TempDir()
	repo, tree := filepath.Join(dir, "repo"), filepath.Join(dir, "tree")
	for path, text := range map[string]string{
		"repo/.git/HEAD":                "ref: refs/heads/fix/cart\n",
		"repo/.git/worktrees/tree/HEAD": "0123456789abcdef\n",
		"tree/.git":                     "gitdir: ../repo/.git/worktrees/tree\n",
		"repo/src/a.txt":                "",
		"plain/a.txt":                   "",
	} {
		path = filepath.Join(dir, filepath.FromSlash(path))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for at, want := range map[string]string{repo: "fix/cart", filepath.Join(repo, "src"): "fix/cart", tree: "0123456", filepath.Join(dir, "plain"): "", "plain": ""} {
		if got := branch(at); got != want {
			t.Errorf("branch(%s) = %q, want %q", at, got, want)
		}
	}
}

// TestOpenFolder checks a chat moves to the folder its model names, which is
// made if it isn't there, and that whole homes, keys and files are refused.
func TestOpenFolder(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	if err := os.WriteFile(filepath.Join(home, "note.txt"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	cs := newChats(&Events{}, func(string) {}, nil, nil)
	turn := &turn{leave: func() {}}
	v := &view{info: chat{ID: "a", Folder: ownFolder()}, conversation: conversation{turn: turn}}
	cs.views["a"] = v
	for _, path := range []string{"~", "~/", filepath.VolumeName(home) + string(filepath.Separator), filepath.Dir(home), "~/.ssh", "~/work/.git", "~/note.txt"} {
		if _, err := (&openFolder{cs, v, turn}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"path": path}); err == nil {
			t.Errorf("moved to %s", path)
		}
	}
	want := filepath.Join(home, "git", "notes")
	r, err := (&openFolder{cs, v, turn}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"path": "~/git/notes"})
	if err != nil || !strings.Contains(r.Content, want) || v.info.Folder != want || !isFolder(want) {
		t.Errorf("moved to %q, %q, %v", v.info.Folder, r.Content, err)
	}
}

// TestEditScopeFollowsLinks checks always allowing edits doesn't cover Git's
// files, secrets or other folders when a link leads to them.
func TestEditScopeFollowsLinks(t *testing.T) {
	folder := t.TempDir()
	os.MkdirAll(filepath.Join(folder, ".git"), 0o755)
	os.MkdirAll(filepath.Join(folder, "src"), 0o755)
	for name, to := range map[string]string{"docs": ".git", "notes": ".env", "out": t.TempDir(), "lib": "src"} {
		if err := os.Symlink(to, filepath.Join(folder, name)); err != nil {
			t.Skip(err)
		}
	}
	put(t, filepath.Join(folder, ".env"), "KEY=1\n")
	for path, covered := range map[string]bool{
		"a.txt": true, "src/new/b.go": true, "lib/c.go": true,
		"docs/hooks/pre-commit": false, "notes": false, "out/x": false, ".git/config": false, "../x": false,
	} {
		scope := (&writeTool{}).ApprovalScopeIn(map[string]any{"path": path, "content": "x"}, folder)
		if got := scope == editsScope+folder; got != covered {
			t.Errorf("%s covered = %v, want %v", path, got, covered)
		}
	}
}
