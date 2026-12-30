//go:build windows || darwin

package ui

import (
	"database/sql"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestWorktreesUsesOllamaHome(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OLLAMA_HOME", dir)
	if got, want := worktrees(), filepath.Join(dir, "worktrees"); got != want {
		t.Fatalf("worktrees() = %q, want %q", got, want)
	}
}

// TestWorktree checks a new chat can work in a worktree of its folder: what
// it does stays there, on a branch of its own, and the panel shows it, even
// once it's committed.
func TestWorktree(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	root, sub := repo(t)
	put(t, filepath.Join(sub, "a.txt"), "not committed\n")

	c := handle[Summary](t, s, "chat.new", nil)
	if _, err := s.Handle(t.Context(), "chat.worktree", []byte(`{"id":"`+c.ID+`","worktree":true}`)); err == nil {
		t.Error("a folder that isn't in a repository got a worktree")
	}
	empty := t.TempDir()
	if _, err := git(t.Context(), empty, "init", "--quiet"); err != nil {
		t.Fatal(err)
	}
	handle[any](t, s, "chat.folder", map[string]string{"id": c.ID, "folder": empty})
	if _, err := s.Handle(t.Context(), "chat.worktree", []byte(`{"id":"`+c.ID+`","worktree":true}`)); err == nil || err.Error() != "this repository has no commits yet" {
		t.Errorf("in a repository with no commits: %v", err)
	}
	handle[any](t, s, "chat.folder", map[string]string{"id": c.ID, "folder": sub})
	handle[any](t, s, "chat.worktree", map[string]any{"id": c.ID, "worktree": true})
	if made, _ := filepath.Glob(worktrees() + "/*"); len(made) > 0 {
		t.Errorf("it's made before the chat begins: %v", made)
	}
	// Nor is it made outside agent mode.
	p := s.prefs(t.Context())
	p.Agent = false
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "hello"})
	if chat := waitDone(t, s, c.ID).Chat; chat.From != "" {
		t.Errorf("the chat = %+v", chat)
	}
	p.Agent = true
	handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
	handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "write fix.txt done, the cart total is wrong"})
	// Files in it change without asking, as in any other folder.
	chat := waitDone(t, s, c.ID).Chat

	if !strings.HasPrefix(chat.Folder, worktrees()) || filepath.Base(chat.Folder) != "app" || chat.From != sub || chat.Worktree {
		t.Fatalf("the chat = %+v", chat)
	}
	on := branch(chat.Folder)
	if on != "ollama/hello" || branch(root) == on {
		t.Errorf("on %q, and the folder on %q", on, branch(root))
	}
	if _, err := os.Stat(filepath.Join(sub, "fix.txt")); err == nil {
		t.Error("the file is in the person's folder")
	}
	if b, _ := os.ReadFile(filepath.Join(chat.Folder, "a.txt")); string(b) != "one\ntwo\n" {
		t.Errorf("a.txt = %q, not as it was committed", b)
	}
	for _, when := range []string{"before", "after"} {
		files := handle[[]Changed](t, s, "chat.changes", map[string]string{"id": c.ID})
		if len(files) != 1 || files[0].Path != "fix.txt" {
			t.Errorf("%s it's committed, changes = %+v", when, files)
		}
		git(t.Context(), chat.Folder, "add", "--all")
		git(t.Context(), chat.Folder, "commit", "--quiet", "-m", "fix")
	}
	if _, err := s.Handle(t.Context(), "chat.worktree", []byte(`{"id":"`+c.ID+`","worktree":true}`)); err == nil {
		t.Error("a chat that's begun got a worktree")
	}

	id := map[string]string{"id": c.ID}
	handle[any](t, s, "chat.delete", id)
	handle[any](t, s, "chat.restore", id)
	handle[any](t, s, "chat.forget", id)
	if !isFolder(chat.Folder) {
		t.Fatal("Undo lost the worktree")
	}
	handle[any](t, s, "chat.delete", id)
	handle[any](t, s, "chat.forget", id)
	if isFolder(chat.Folder) {
		t.Error("the clean worktree stayed")
	}
	if _, err := git(t.Context(), root, "show-ref", "--verify", "refs/heads/"+on); err != nil {
		t.Errorf("lost the branch with its own commit: %v", err)
	}
}

// TestDeleteWorktree checks deletion only removes a chat's own clean worktree.
func TestDeleteWorktree(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "chat.db"))
	defer s.Close()
	root, sub := repo(t)
	makeTree := func(id, title string) string {
		t.Helper()
		folder, err := newWorktree(t.Context(), chat{ID: id, Folder: sub, Title: title})
		if err != nil {
			t.Error(err)
		}
		return folder
	}
	used, dirty, ignored := makeTree("a", "Used"), makeTree("b", "Dirty"), makeTree("c", "Ignored")
	// Two chats that begin together with the same words don't share one.
	var clean, again string
	var both sync.WaitGroup
	both.Go(func() { clean = makeTree("d", "Clean") })
	both.Go(func() { again = makeTree("e", "Clean") })
	both.Wait()
	if clean == again || !isFolder(clean) || !isFolder(again) {
		t.Fatalf("made %q and %q", clean, again)
	}
	put(t, filepath.Join(dirty, "new.txt"), "not committed\n")
	put(t, filepath.Join(ignored, "report.log"), "ignored\n")
	remove := func(id, folder string) {
		t.Helper()
		s.chats.load(chat{ID: id, Folder: folder}, nil, nil)
		args := map[string]string{"id": id}
		handle[any](t, s, "chat.delete", args)
		handle[any](t, s, "chat.forget", args)
	}

	// An unrelated worktree is offline. Pruning the repository would
	// erase its Git index, even though its working files are safe.
	drive := filepath.Join(t.TempDir(), "drive")
	other := filepath.Join(drive, "personal")
	if _, err := git(t.Context(), root, "worktree", "add", "--quiet", "-b", "personal", other); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(drive, drive+"-offline"); err != nil {
		t.Fatal(err)
	}
	on := branch(clean)
	remove("d", clean)
	if err := os.Rename(drive+"-offline", drive); err != nil {
		t.Fatal(err)
	}
	if _, err := git(t.Context(), other, "status", "--porcelain"); err != nil {
		t.Errorf("the unrelated checkout no longer works: %v", err)
	}
	if _, err := git(t.Context(), root, "show-ref", "--verify", "refs/heads/"+on); err == nil {
		t.Errorf("merged branch %q stayed", on)
	}
	if isFolder(clean) || !isFolder(again) {
		t.Fatal("expected only the deleted chat's worktree to go")
	}
	remove("visitor", again)
	// An open chat can be using the worktree before its first save.
	s.chats.load(chat{ID: "other", Folder: filepath.Dir(used)}, nil, nil)
	remove("a", used)
	remove("b", dirty)
	remove("c", ignored)
	if !isFolder(again) || !isFolder(used) || !isFolder(dirty) || !isFolder(ignored) {
		t.Fatal("lost an unrelated, shared, dirty or ignored worktree")
	}
}

func TestWorktreeDeletionFromHistory(t *testing.T) {
	db := filepath.Join(t.TempDir(), "chat.db")
	s := newServer(t, db)
	_, sub := repo(t)
	makeTree := func(id string) string {
		t.Helper()
		folder, err := newWorktree(t.Context(), chat{ID: id, Folder: sub, Title: id})
		if err != nil {
			t.Fatal(err)
		}
		return folder
	}
	orphan, first, second := makeTree("orphan"), makeTree("first"), makeTree("second")
	for _, c := range []chat{
		{ID: "first", Folder: first},
		{ID: "second", Folder: second},
		{ID: "archived", Folder: filepath.Dir(second), Archived: true},
	} {
		if err := s.Store.SetChat(toChat(c, []Block{{Kind: "user", Text: "hello"}}), 0); err != nil {
			t.Fatal(err)
		}
	}
	s.Close()
	s, err := New(t.Context(), NewClient(), s.Store, Host{})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	// A failed delete keeps the chat open and never enables cleanup.
	conn, err := sql.Open("sqlite3", db)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := conn.Exec("CREATE TRIGGER refuse BEFORE DELETE ON chats BEGIN SELECT RAISE(ABORT, 'blocked'); END"); err != nil {
		t.Fatal(err)
	}
	a, b := map[string]string{"id": "first"}, map[string]string{"id": "second"}
	if _, err := s.Handle(t.Context(), "chat.delete", []byte(`{"id":"first"}`)); err == nil {
		t.Fatal("delete succeeded")
	}
	handle[any](t, s, "chat.forget", a)
	if _, ok := s.chats.snapshot("first"); !ok || !isFolder(first) {
		t.Fatal("a failed delete lost the chat or its worktree")
	}
	if _, err := conn.Exec("DROP TRIGGER refuse"); err != nil {
		t.Fatal(err)
	}

	// The two requests may reach Go before the first Undo is dismissed.
	handle[any](t, s, "chat.delete", a)
	handle[any](t, s, "chat.delete", b)
	if !isFolder(first) || !isFolder(second) {
		t.Fatal("worktree removed before Undo expired")
	}
	handle[any](t, s, "chat.forget", a)
	handle[any](t, s, "chat.forget", b)
	if isFolder(first) || !isFolder(second) || !isFolder(orphan) {
		t.Fatal("only the first worktree should go, leaving the archived chat's and the orphan")
	}
}

// TestWorktreeFails checks a worktree that can't be made leaves nothing, and
// says why.
func TestWorktreeFails(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", os.Getenv("HOME"))
	if gitPath() == "" {
		t.Skip("git isn't here")
	}
	empty := t.TempDir()
	git(t.Context(), empty, "init", "--quiet")
	if _, err := newWorktree(t.Context(), chat{Folder: empty, Title: "x"}); err == nil || !strings.Contains(err.Error(), "no commits yet") {
		t.Errorf("with no commits: %v", err)
	}
	if left, _ := filepath.Glob(worktrees() + "/*"); len(left) > 0 {
		t.Errorf("it left %v", left)
	}
}
