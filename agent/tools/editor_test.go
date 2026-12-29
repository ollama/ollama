package tools

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
)

func TestEditorPreviewBoundaries(t *testing.T) {
	dir := t.TempDir()
	editor := &Editor{
		ReadText:  func(context.Context, string) (string, error) { t.Fatal("unexpected client read"); return "", nil },
		WriteText: func(context.Context, string, string) error { t.Fatal("unexpected client write"); return nil },
	}
	if err := os.WriteFile(filepath.Join(dir, ".env"), []byte("private"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{".env", "../other", filepath.Join(dir, "absolute")} {
		if _, err := editor.Preview(t.Context(), dir, "write", map[string]any{"path": path, "content": "new"}); err == nil {
			t.Errorf("preview allowed %s", path)
		}
	}
	if err := os.Symlink(t.TempDir(), filepath.Join(dir, "link")); err != nil {
		t.Skip(err)
	}
	for _, path := range []string{"link", "link/missing"} {
		args := map[string]any{"path": path, "content": "new"}
		if _, err := (&Write{projectEdit{Editor: editor}}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, args); err == nil {
			t.Errorf("write allowed %s", path)
		}
		if _, err := (&Read{Editor: editor}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, args); err == nil {
			t.Errorf("read allowed %s", path)
		}
	}
}

func TestEditorReadOnlyBuffer(t *testing.T) {
	dir := t.TempDir()
	tc := agent.ToolContext{WorkingDir: dir}
	path := filepath.Join(dir, "sample")
	if err := os.WriteFile(path, []byte("disk"), 0o600); err != nil {
		t.Fatal(err)
	}
	editor := &Editor{ReadText: func(_ context.Context, name string) (string, error) {
		if !filepath.IsAbs(name) {
			t.Fatal(name)
		}
		return "first\nbuffer\n", nil
	}}
	for _, name := range []string{"sample", "named-unsaved"} {
		result, err := (&Read{Editor: editor}).Execute(t.Context(), tc, map[string]any{"path": name, "start": 2, "end": 2})
		if err != nil || strings.TrimSpace(result.Content) != "buffer" {
			t.Fatalf("read: %q, %v", result.Content, err)
		}
	}
	args := map[string]any{"path": "sample", "old_text": "buffer", "new_text": "changed"}
	if _, err := (&Edit{projectEdit{Editor: editor}}).Execute(t.Context(), tc, args); err == nil {
		t.Fatal("edited a divergent buffer without write capability")
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "disk" {
		t.Fatalf("disk content %q, %v", data, err)
	}
}

func TestTerminalUsesCommandChecks(t *testing.T) {
	b := &Bash{Terminal: func(context.Context, agent.ToolContext, []string) (string, error) {
		t.Fatal("unsafe or invalid command reached terminal")
		return "", nil
	}}
	for _, args := range []map[string]any{{"command": "rm -rf /"}, {"command": "echo ok", "timeout": 0}} {
		if _, err := b.Execute(t.Context(), agent.ToolContext{}, args); err == nil {
			t.Fatal("expected error")
		}
	}
}
