//go:build windows || darwin

package ui

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// repo makes a repository with a committed file, and a folder in it.
func repo(t *testing.T) (root, sub string) {
	t.Helper()
	if gitPath() == "" {
		t.Skip("git isn't here")
	}
	root = t.TempDir()
	run := func(args ...string) {
		t.Helper()
		if _, err := git(t.Context(), root, args...); err != nil {
			t.Fatal(args, err)
		}
	}
	run("init", "--quiet")
	// Git on Windows is often set to change line endings.
	run("config", "core.autocrlf", "false")
	run("config", "user.name", "Test")
	run("config", "user.email", "test@example.com")
	sub = filepath.Join(root, "app")
	os.MkdirAll(sub, 0o755)
	put(t, filepath.Join(sub, "a.txt"), "one\ntwo\n")
	put(t, filepath.Join(sub, "gone.txt"), "bye\n")
	put(t, filepath.Join(root, "top.txt"), "top\n")
	put(t, filepath.Join(sub, ".gitignore"), "*.log\n")
	run("add", ".")
	run("commit", "--quiet", "-m", "first")
	return root, sub
}

func put(t *testing.T, path, text string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestUncommitted checks a folder in a repository shows what changed since
// the last commit, whatever changed it, and only in that folder.
func TestUncommitted(t *testing.T) {
	root, sub := repo(t)
	put(t, filepath.Join(sub, "a.txt"), "one\n2\n")
	put(t, filepath.Join(sub, "new.txt"), "hello\n")
	put(t, filepath.Join(sub, "noise.log"), "ignored\n")
	os.Remove(filepath.Join(sub, "gone.txt"))
	put(t, filepath.Join(root, "top.txt"), "elsewhere\n")

	files, total, err := uncommitted(t.Context(), sub, true)
	if err != nil {
		t.Fatal(err)
	}
	if total != 3 || len(files) != 3 {
		t.Fatalf("got %d of %d files, want 3: %+v", len(files), total, files)
	}
	byPath := map[string]Changed{}
	for _, f := range files {
		byPath[f.Path] = f
	}
	if f := byPath["a.txt"]; f.Added != 1 || f.Removed != 1 || f.State != "" || !strings.HasPrefix(f.Patch, "@@") || !strings.Contains(f.Patch, "+2") {
		t.Errorf("a.txt = %+v", f)
	}
	if f := byPath["new.txt"]; f.State != "new" || f.Added != 1 || !strings.Contains(f.Patch, "+hello") {
		t.Errorf("new.txt = %+v", f)
	}
	if f := byPath["gone.txt"]; f.State != "deleted" || f.Removed != 1 {
		t.Errorf("gone.txt = %+v", f)
	}
	if _, total, _ := uncommitted(t.Context(), root, false); total != 4 {
		t.Errorf("the repository's top has %d changed files, want 4", total)
	}
}

// TestNoCommits checks a repository with no commits yet shows its files as
// new.
func TestNoCommits(t *testing.T) {
	if gitPath() == "" {
		t.Skip("git isn't here")
	}
	root := t.TempDir()
	if _, err := git(t.Context(), root, "init", "--quiet"); err != nil {
		t.Fatal(err)
	}
	put(t, filepath.Join(root, "x.go"), "package x\n")
	files, total, err := uncommitted(t.Context(), root, true)
	if err != nil || total != 1 || !slices.ContainsFunc(files, func(f Changed) bool { return f.Path == "x.go" && f.State == "new" }) {
		t.Fatalf("got %+v, %d, %v", files, total, err)
	}
}
