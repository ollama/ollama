//go:build windows || darwin || linux

package ui

import (
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func writeFile(t *testing.T, path, text string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestFindFiles checks files are found by part of their names, in a repository
// without those Git ignores, and that the home folder isn't looked through.
func TestFindFiles(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	plain := filepath.Join(home, "plain")
	for _, name := range []string{"cart.js", "src/cart_test.go", "src/shopping-cart.ts", "carts/list.go", ".secret", "node_modules/cart/index.js", "README.md"} {
		writeFile(t, filepath.Join(plain, name), name)
	}
	for _, tt := range []struct {
		text string
		want []string
	}{
		{"cart", []string{"cart.js", "carts/", "carts/list.go", "src/cart_test.go", "src/shopping-cart.ts"}},
		{"SRC/", []string{"src/", "src/cart_test.go", "src/shopping-cart.ts"}},
		{"secret", nil},
		{"", []string{"cart.js", "carts/", "README.md", "src/", "carts/list.go", "src/cart_test.go", "src/shopping-cart.ts"}},
	} {
		if got := findFiles(t.Context(), plain, tt.text); !slices.Equal(got, tt.want) {
			t.Errorf("%q finds %q, want %q", tt.text, got, tt.want)
		}
	}
	if got := findFiles(t.Context(), home, "cart"); len(got) != 0 {
		t.Errorf("the home folder was looked through: %q", got)
	}

	if gitPath() == "" {
		t.Skip("no git")
	}
	repo := filepath.Join(home, "repo")
	for _, name := range []string{".gitignore", ".github/ci.yml", "main.go", "build/main.o"} {
		writeFile(t, filepath.Join(repo, name), "build\n")
	}
	if out, err := exec.Command(gitPath(), "-C", repo, "init", "-q").CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	if got, want := findFiles(t.Context(), repo, ""), []string{"main.go", ".github/", ".gitignore", ".github/ci.yml"}; !slices.Equal(got, want) {
		t.Errorf("in a repository = %q, want %q", got, want)
	}
}

// TestSkill checks a message that names a skill has the model get it, without
// asking, and that a path isn't taken for one.
func TestSkill(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	folder := inFolder(t)
	writeFile(t, filepath.Join(folder, ".agents", "skills", "review", "SKILL.md"), "---\nname: review\ndescription: Reviews\n  changes.\n---\nLook for bugs first.\n")
	chat := handle[Summary](t, s, "chat.new", nil)
	id := map[string]string{"id": chat.ID}
	if got := handle[[]skill](t, s, "skills.list", id); !slices.Equal(got, []skill{{"review", "Reviews changes."}}) {
		t.Errorf("skills = %+v", got)
	}

	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "/review the last commit"})
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool text end" || snap.Blocks[1].Name != "skill" || snap.Blocks[1].State != "done" {
		t.Errorf("blocks = %s, %+v", got, snap.Blocks)
	}
	if req := fake.last(); !strings.Contains(req, "Look for bugs first.") {
		t.Errorf("the model didn't get the skill: %s", req)
	}

	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "what's in /etc/review and /tmp"})
	snap = waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool text end user text end" {
		t.Errorf("blocks = %s", got)
	}
}

// TestCompact checks a chat is summarized when the person asks, that the model
// sees the summary from then on, also once it's read back, and that there has
// to be something to summarize.
func TestCompact(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	chat := handle[Summary](t, s, "chat.new", nil)
	id := map[string]string{"id": chat.ID}
	if _, err := s.Handle(t.Context(), "chat.compact", []byte(`{"id":"`+chat.ID+`"}`)); err == nil {
		t.Error("an empty chat was summarized")
	}
	long := strings.Repeat("remember this ", 300)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": long})
	waitDone(t, s, chat.ID)
	handle[any](t, s, "chat.compact", id)
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "notice" && b.State != "running" })
	if b.State != "done" || !strings.Contains(b.Output, "Hello from the model.") {
		t.Fatalf("notice = %+v", b)
	}
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user text end notice" {
		t.Errorf("blocks = %s", got)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "go on"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); strings.Contains(req, long) || !strings.Contains(req, "go on") {
		t.Errorf("the model still sees it all: %d bytes", len(req))
	}
	s.Close()

	s = newServer(t, db)
	defer s.Close()
	if got := blockKinds(handle[Snapshot](t, s, "chat.open", id).Blocks); got != "user text end notice user text end" {
		t.Errorf("read back, blocks = %s", got)
	}
}
