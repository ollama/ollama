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
