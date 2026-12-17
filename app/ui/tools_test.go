//go:build windows || darwin

package ui

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
)

// TestHomeRead checks reading in the home folder asks, that allowing it
// for the chat leaves out private files, and which folders it's for.
func TestHomeRead(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	for _, name := range []string{"notes.txt", ".zsh_history", ".config/gh/hosts.yml", "Library/Cookies", "work/plan.txt", "work/.env"} {
		path := filepath.Join(home, name)
		os.MkdirAll(filepath.Dir(path), 0o755)
		if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(filepath.Join(home, ".config/gh/hosts.yml"), filepath.Join(home, "innocent.txt")); err != nil {
		t.Logf("no symlinks here: %v", err)
	}

	read := &homeRead{}
	for name, chat := range map[string]bool{
		"notes.txt":                         true,
		"work/plan.txt":                     true,
		filepath.Join(home, "notes.txt"):    true,
		".zsh_history":                      false,
		".config/gh/hosts.yml":              false,
		"work/../.config/gh/hosts.yml":      false,
		filepath.Join(home, ".zsh_history"): false,
		"Library/Cookies":                   false,
		"library/Cookies":                   false,
		"work/.env":                         false,
		"innocent.txt":                      false,
		"missing.txt":                       false,
		"../elsewhere.txt":                  false,
		"":                                  false,
	} {
		args := map[string]any{"path": name}
		if !read.RequiresApproval(args, home) {
			t.Errorf("%s: reads without asking", name)
		}
		if got := read.ApprovalScopeIn(args, home) == homeScope; got != chat {
			t.Errorf("%s: allowed for the whole chat = %v, want %v", name, got, chat)
		}
	}

	for dir, want := range map[string]bool{home: true, filepath.Dir(home): true, filepath.Join(home, "work"): false, t.TempDir(): false} {
		if got := holdsHome(dir); got != want {
			t.Errorf("holdsHome(%s) = %v, want %v", dir, got, want)
		}
	}
}

// TestEachFetch checks every web page asks, and a web search can be always
// allowed.
func TestEachFetch(t *testing.T) {
	var r agent.Registry
	r.Register(&eachFetch{})
	r.Register(&tools.WebSearch{})
	for name, want := range map[string]string{"web_fetch": "", "web_search": "Always allow web searches"} {
		tool, ok := r.Get(name)
		if !ok {
			t.Fatalf("no %s", name)
		}
		args := map[string]any{"url": "https://ollama.com", "query": "ollama"}
		if !tool.RequiresApproval(args, "") {
			t.Errorf("%s doesn't ask", name)
		}
		if got := alwaysLabel(agent.ApprovalToolCall{ToolName: name, ApprovalScope: tool.ApprovalScopeIn(args, "")}, ""); got != want {
			t.Errorf("%s: always = %q, want %q", name, got, want)
		}
	}
}
