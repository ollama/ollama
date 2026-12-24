//go:build windows || darwin

package ui

import (
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
)

// write has the model write a file in a chat, allowing it, and returns the
// chat once it's done.
func write(t *testing.T, s *Server, id, file, text string) Snapshot {
	t.Helper()
	handle[any](t, s, "chat.send", map[string]string{"id": id, "text": "write " + file + " " + text})
	b := waitFor(t, s, id, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": id, "block": b.ID, "allow": true})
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

// TestUndo checks a reply says which files it changed, that they can be put
// back and changed again, that a file changed since is left alone, and that
// all of it still works once the app has quit.
func TestUndo(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	dir := inFolder(t)
	old, made := filepath.Join(dir, "old.txt"), filepath.Join(dir, "new", "made.txt")
	if err := os.WriteFile(old, []byte("one\ntwo\n"), 0o640); err != nil {
		t.Fatal(err)
	}

	chat := handle[Summary](t, s, "chat.new", nil)
	snap := write(t, s, chat.ID, "old.txt", "one\nthree\nfour\n")
	first := snap.Blocks[len(snap.Blocks)-1]
	if c := first.Changes; c == nil || len(c.Files) != 1 || c.Files[0].Path != "old.txt" || c.Files[0].Added != 2 || c.Files[0].Removed != 1 {
		t.Fatalf("changes = %+v", first.Changes)
	}
	snap = write(t, s, chat.ID, "new/made.txt", "hi")
	second := snap.Blocks[len(snap.Blocks)-1]
	if c := second.Changes; c == nil || len(c.Files) != 1 || c.Files[0].State != "new" {
		t.Fatalf("changes = %+v", second.Changes)
	}
	all := handle[Changes](t, s, "chat.changes", map[string]string{"id": chat.ID})
	if len(all.Files) != 2 || !strings.Contains(all.Files[0].Patch, "-two\n+three\n+four") || snap.Chat.Changed != 2 {
		t.Errorf("every change = %+v, changed %d", all, snap.Chat.Changed)
	}

	// The app quits, and opens again.
	s.Close()
	s = newServer(t, db)
	defer s.Close()
	snap = handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	if snap.Chat.Folder != dir {
		t.Errorf("the chat's folder = %q, want %q", snap.Chat.Folder, dir)
	}
	first, second = snap.Blocks[3], snap.Blocks[7]
	undo := func(b Block, redo bool) PutBack {
		return handle[PutBack](t, s, "chat.undo", map[string]any{"id": chat.ID, "block": b.ID, "redo": redo})
	}
	if r := undo(second, false); r.Files != 1 || content(t, made) != "(none)" {
		t.Errorf("undoing a new file: %+v, the file is %q", r, content(t, made))
	}
	if r := undo(second, true); r.Files != 1 || content(t, made) != "hi" {
		t.Errorf("redoing a new file: %+v, the file is %q", r, content(t, made))
	}
	if r := undo(first, false); r.Files != 1 || content(t, old) != "one\ntwo\n" {
		t.Errorf("undoing an edit: %+v, the file is %q", r, content(t, old))
	}
	// Windows has no such permissions.
	if info, err := os.Stat(old); err != nil || runtime.GOOS != "windows" && info.Mode().Perm() != 0o640 {
		t.Errorf("undoing changed the file's permissions: %v, %v", info.Mode(), err)
	}
	snap = handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	if !snap.Blocks[3].Changes.Undone || snap.Chat.Changed != 1 {
		t.Errorf("after undoing, changes = %+v, changed %d", snap.Blocks[3].Changes, snap.Chat.Changed)
	}

	// The model hears about it.
	settings, _ := s.Store.Settings()
	settings.SelectedModel = "fake"
	s.Store.SetSettings(settings)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hello"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); !strings.Contains(req, "The user undid your changes to old.txt.") {
		t.Errorf("the model didn't hear about the undo: %s", req)
	}

	// A file changed since is the person's.
	os.WriteFile(made, []byte("mine"), 0o600)
	if r := undo(second, false); r.Files != 0 || len(r.Skipped) != 1 || content(t, made) != "mine" {
		t.Errorf("undoing a file changed since: %+v, the file is %q", r, content(t, made))
	}
}

// TestEdit checks an edited message carries on from where it was, without
// what came after, with the files changed since put back, and that undoing
// the edit brings it all back.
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

	message := before.Blocks[3]
	if n := handle[int](t, s, "chat.since", map[string]string{"id": chat.ID, "block": message.ID}); n != 1 {
		t.Errorf("files changed since = %d, want 1", n)
	}
	r := handle[PutBack](t, s, "chat.edit", map[string]any{"id": chat.ID, "block": message.ID, "text": "never mind", "restore": true})
	if r.Files != 1 || content(t, file) != "(none)" {
		t.Errorf("put back %+v, the file is %q", r, content(t, file))
	}
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user text end user text end" || snap.Blocks[3].Text != "never mind" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if snap.Chat.Edited != snap.Blocks[3].ID || snap.Chat.Changed != 0 {
		t.Errorf("chat = %+v", snap.Chat)
	}
	if req := fake.last(); !strings.Contains(req, "my name is Sam") || strings.Contains(req, "write a.txt") {
		t.Errorf("the model heard %s", req)
	}

	handle[any](t, s, "chat.unedit", map[string]string{"id": chat.ID})
	snap = handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	if got, want := blockKinds(snap.Blocks), blockKinds(before.Blocks); got != want || snap.Chat.Edited != "" {
		t.Errorf("undone, blocks = %s, want %s", got, want)
	}
	if content(t, file) != "2" || snap.Chat.Changed != 1 {
		t.Errorf("undone, the file is %q, changed %d", content(t, file), snap.Chat.Changed)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hello"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); !strings.Contains(req, "write a.txt 2") || strings.Contains(req, "never mind") {
		t.Errorf("undone, the model heard %s", req)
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

	// Changing a message and then adding one leaves nothing to undo: the
	// added one would go too.
	first := snap.Blocks[0].ID
	handle[any](t, s, "chat.edit", map[string]any{"id": chat.ID, "block": first, "text": "run it"})
	b = waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	if sum, _ := s.chats.summary(chat.ID); sum.Edited == "" {
		t.Error("the edit can't be undone")
	}
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "added"})
	if snap = waitDone(t, s, chat.ID); snap.Chat.Edited != "" {
		t.Error("undoing the edit would lose the message added after it")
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
	if err := s.chats.send(chat.ID, message{text: "hi"}, s.saved()); err == nil || !strings.Contains(err.Error(), "isn't there anymore") {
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
	cs := newChats(&Events{}, func(string) {}, nil, "", nil)
	turn := &turn{}
	v := &view{info: chat{ID: "a", Folder: ownFolder()}, conversation: conversation{turn: turn}}
	cs.views["a"] = v
	for _, path := range []string{"~", "~/", filepath.VolumeName(home) + string(filepath.Separator), filepath.Dir(home), "~/.ssh", "~/work/.git", "~/note.txt"} {
		if _, err := (&openFolder{cs, v, turn}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"path": path}); err == nil {
			t.Errorf("moved to %s", path)
		}
	}
	want := filepath.Join(home, "git", "notes")
	r, err := (&openFolder{cs, v, turn}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"path": "~/git/notes"})
	if err != nil || r.WorkingDir != want || v.info.Folder != want || !isFolder(want) {
		t.Errorf("moved to %q, %q, %v", r.WorkingDir, v.info.Folder, err)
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
