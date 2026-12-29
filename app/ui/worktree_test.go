//go:build windows || darwin

package ui

import (
	"errors"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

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
}

// TestSweep checks the worktrees of chats that are gone go, but not with
// work in them that's nowhere else.
func TestSweep(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USERPROFILE", os.Getenv("HOME"))
	root, sub := repo(t)
	make := func(title string) string {
		t.Helper()
		folder, err := newWorktree(t.Context(), sub, title)
		if err != nil {
			t.Error(err)
		}
		return folder
	}
	used, dirty, ahead := make("Used"), make("Dirty"), make("Ahead")
	// Two chats that begin together with the same words don't share one.
	var clean, again string
	var both sync.WaitGroup
	both.Go(func() { clean = make("Clean") })
	both.Go(func() { again = make("Clean") })
	both.Wait()
	if clean == again || !isFolder(clean) || !isFolder(again) {
		t.Fatalf("made %q and %q", clean, again)
	}
	put(t, filepath.Join(dirty, "new.txt"), "not committed\n")
	put(t, filepath.Join(ahead, "a.txt"), "committed\n")
	if _, err := git(t.Context(), ahead, "commit", "--quiet", "-am", "ahead"); err != nil {
		t.Fatal(err)
	}

	sweep(t.Context(), func() ([]string, error) { return nil, errors.New("can't tell") })
	if !isFolder(clean) {
		t.Fatal("a worktree went without knowing which chats there are")
	}
	sweep(t.Context(), func() ([]string, error) { return []string{used}, nil })
	for folder, stays := range map[string]bool{used: true, clean: false, again: false, dirty: true, ahead: false} {
		if isFolder(folder) != stays {
			t.Errorf("%s stays = %v", folder, !stays)
		}
	}
	branches, _ := git(t.Context(), root, "branch", "--format=%(refname:short)")
	for name, stays := range map[string]bool{"ollama/used": true, "ollama/clean": false, "ollama/clean-2": false, "ollama/dirty": true, "ollama/ahead": true} {
		if strings.Contains(branches+"\n", name+"\n") != stays {
			t.Errorf("branch %s stays = %v", name, !stays)
		}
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
	if _, err := newWorktree(t.Context(), empty, "x"); err == nil || !strings.Contains(err.Error(), "no commits yet") {
		t.Errorf("with no commits: %v", err)
	}
	if left, _ := filepath.Glob(worktrees() + "/*"); len(left) > 0 {
		t.Errorf("it left %v", left)
	}
}
