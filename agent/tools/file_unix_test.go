//go:build !windows

package tools

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/agent"
)

func TestOpenRegularFileRejectsFIFO(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "pipe")
	if err := syscall.Mkfifo(path, 0o600); err != nil {
		t.Skipf("mkfifo unavailable: %v", err)
	}

	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	done := make(chan error, 1)
	go func() {
		file, _, err := openRegularFile(root, "pipe", "pipe")
		if file != nil {
			file.Close()
		}
		done <- err
	}()

	select {
	case err := <-done:
		if err == nil {
			t.Fatal("expected FIFO to be rejected")
		}
		if !strings.Contains(err.Error(), "not a regular file") {
			t.Fatalf("err = %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("openRegularFile blocked on FIFO")
	}
}

func TestEditPreservesModeDespiteUmask(t *testing.T) {
	oldUmask := syscall.Umask(0o077)
	defer syscall.Umask(oldUmask)

	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o666); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o666); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "note.txt",
		"old_text": "hello",
		"new_text": "hi",
	})
	if err != nil {
		t.Fatal(err)
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o666 {
		t.Fatalf("mode = %#o, want 0666", got)
	}
}

func TestReadRejectsSymlinkEscapingWorkingDir(t *testing.T) {
	root := t.TempDir()
	secret := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(secret, []byte("top secret\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(root, "notes")
	if err := os.Symlink(secret, link); err != nil {
		t.Fatal(err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: root}, map[string]any{
		"path": "notes",
	})
	if err == nil {
		t.Fatal("expected symlink escaping working dir to be rejected")
	}
	if !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("err = %v, want symlink rejection", err)
	}
}

func TestReadRejectsSymlinkInsideWorkingDirToOutside(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "real.txt")
	if err := os.WriteFile(target, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Even a symlink that stays inside the root requires the caller to name its target.
	link := filepath.Join(root, "alias")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: root}, map[string]any{
		"path": "alias",
	})
	if err == nil {
		t.Fatal("expected symlink to be rejected even when target is inside root")
	}
	if !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("err = %v, want symlink rejection", err)
	}
}

func TestFileToolsPreservePathWhitespace(t *testing.T) {
	for _, name := range []string{" report", "report "} {
		dir := t.TempDir()
		tc := agent.ToolContext{WorkingDir: dir}
		target := filepath.Join(dir, name)
		neighbor := filepath.Join(dir, "report")
		for _, path := range []string{target, neighbor} {
			if err := os.WriteFile(path, []byte("before"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		args := map[string]any{"path": name, "content": "written", "old_text": "written", "new_text": "edited"}
		for _, tool := range []agent.Tool{&Write{}, &Edit{}, &Read{}} {
			scope := tool.ApprovalScopeIn(args, dir)
			if scope == "" || scope == tool.ApprovalScopeIn(map[string]any{"path": "report"}, dir) {
				t.Fatalf("%s: indistinguishable scopes for %q and report", tool.Name(), name)
			}
			r, err := tool.Execute(t.Context(), tc, args)
			if err != nil {
				t.Fatal(err)
			}
			if tool.Name() == "read" && r.Content != "edited" {
				t.Fatalf("read %q: %q", name, r.Content)
			}
		}
		for path, want := range map[string]string{target: "edited", neighbor: "before"} {
			data, err := os.ReadFile(path)
			if err != nil || string(data) != want {
				t.Fatalf("%q = %q, %v, want %q", path, data, err, want)
			}
		}
	}
}

func TestWriteFileModes(t *testing.T) {
	old := syscall.Umask(0o022)
	defer syscall.Umask(old)
	tc := agent.ToolContext{WorkingDir: t.TempDir()}
	write := func(name string, want os.FileMode) {
		t.Helper()
		if _, err := (&Write{}).Execute(t.Context(), tc, map[string]any{"path": name, "content": "example"}); err != nil {
			t.Fatal(err)
		}
		info, err := os.Stat(filepath.Join(tc.WorkingDir, name))
		if err != nil {
			t.Fatal(err)
		}
		if got := info.Mode().Perm(); got != want {
			t.Errorf("mode for %s = %#o, want %#o", name, got, want)
		}
	}
	write("code.go", 0o644)
	write(".env.local", 0o600)
	write("secrets.json", 0o600)
	write("secrets/config.json", 0o600)
	write("config/app.env", 0o600)
	write("tls/private.key", 0o600)
	write(".ssh/config", 0o600)
	syscall.Umask(0o077)
	write("private.go", 0o600)
	if err := os.Chmod(filepath.Join(tc.WorkingDir, "code.go"), 0o751); err != nil {
		t.Fatal(err)
	}
	write("code.go", 0o751)
}

func TestWriteReplacesWriteOnlyFile(t *testing.T) {
	tc := agent.ToolContext{WorkingDir: t.TempDir()}
	path := filepath.Join(tc.WorkingDir, "note")
	if err := os.WriteFile(path, []byte("old"), 0o200); err != nil {
		t.Fatal(err)
	}
	if _, err := os.ReadFile(path); err == nil {
		t.Skip("process can read write-only files")
	} else if !os.IsPermission(err) {
		t.Fatal(err)
	}
	result, err := (&Write{}).Execute(t.Context(), tc, map[string]any{"path": "note", "content": "new"})
	if err != nil || result.Content != "Wrote 3 bytes to note" {
		t.Fatalf("write = %q, %v", result.Content, err)
	}
	if err := os.Chmod(path, 0o600); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "new" {
		t.Fatalf("content = %q, %v", data, err)
	}
}
