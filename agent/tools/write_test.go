package tools

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
)

func TestWriteCreatesReplacesAndConfines(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	write := func(path, content string) error {
		_, err := (&Write{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{"path": path, "content": content})
		return err
	}
	for _, s := range []string{"first", "second", ""} {
		if err := write("sub/note", s); err != nil {
			t.Fatal(err)
		}
		if got, err := os.ReadFile(filepath.Join(dir, "sub", "note")); err != nil || string(got) != s {
			t.Fatalf("file content %q, err %v", got, err)
		}
	}
	for _, path := range []string{"../escape", filepath.Join(outside, "outside"), "sub"} {
		if err := write(path, "no"); err == nil {
			t.Fatalf("accepted %q", path)
		}
	}
	if runtime.GOOS != "windows" {
		if err := os.Symlink(outside, filepath.Join(dir, "escape")); err != nil {
			t.Fatal(err)
		}
		if err := write("escape/pwn", "no"); err == nil {
			t.Fatal("followed a symlink outside the working root")
		}
	}
}

func TestShellStreamsBeforeReturning(t *testing.T) {
	var chunks strings.Builder
	result, err := (&Bash{}).Execute(context.Background(), agent.ToolContext{WorkingDir: t.TempDir(), Output: func(s string) { chunks.WriteString(s) }}, map[string]any{"command": shellTestCommand("printf hello", "Write-Output hello")})
	if err != nil || !strings.Contains(chunks.String(), "hello") || !strings.Contains(result.Content, "hello") {
		t.Fatalf("output %q, result %+v, error %v", chunks.String(), result, err)
	}
}

func TestWriteReportsReplacementDiff(t *testing.T) {
	tc := agent.ToolContext{WorkingDir: t.TempDir()}
	write := func(name, content string) string {
		t.Helper()
		result, err := (&Write{}).Execute(t.Context(), tc, map[string]any{"path": name, "content": content})
		if err != nil {
			t.Fatal(err)
		}
		return result.Content
	}
	if got := write("note", "first\n"); got != "Wrote 6 bytes to note" {
		t.Fatalf("creation = %q", got)
	}
	if got := write("note", "second\n"); !strings.Contains(got, "--- a/note\n+++ b/note\n") || !strings.Contains(got, "-first\n+second\n") {
		t.Fatalf("replacement = %q", got)
	}
	if got := write("note", "second\n"); strings.Contains(got, "@@") {
		t.Fatalf("unchanged diff = %q", got)
	}
	if got := write("note", "second"); !strings.Contains(got, "-second\n+second\n\\ No newline at end of file\n") {
		t.Fatalf("missing newline-only change in %q", got)
	}
	if got := write("note", strings.Repeat("change\n", 500)); !strings.Contains(got, "diff lines elided") {
		t.Fatal("expected a bounded diff")
	}
	for _, tt := range []struct{ name, old string }{
		{".env", "private"}, {"binary", "a\x00b"}, {"large", strings.Repeat("x", editDiffMaxBytes+1)},
	} {
		write(tt.name, tt.old)
		if got := write(tt.name, "new"); got != "Wrote 3 bytes to "+tt.name {
			t.Errorf("unexpected diff for %s", tt.name)
		}
	}
}

func TestWriteRechecksBeforeRename(t *testing.T) {
	dir := t.TempDir()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	path := filepath.Join(dir, "file")
	if err := os.WriteFile(path, []byte("one"), 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := root.Stat("file")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path, path+".bak"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("two"), 0o644); err != nil {
		t.Fatal(err)
	}
	versions := make(FileVersions)
	for _, original := range []os.FileInfo{nil, info} {
		if err := versions.writeAtomic(root, "file", []byte("three"), original); err == nil || !strings.Contains(err.Error(), "changed") {
			t.Fatalf("write error %v", err)
		}
	}
	if got, err := os.ReadFile(path); err != nil || string(got) != "two" {
		t.Fatalf("concurrent change was lost: %q, %v", got, err)
	}
	if entries, err := os.ReadDir(dir); err != nil || len(entries) != 2 {
		t.Fatalf("unexpected files %v, %v", entries, err)
	}
}
