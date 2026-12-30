package server

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// The path of an account whose name has a space has one too.
func TestOllamaServeProcess(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "A Person")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	// findstr goes on until its input ends, whatever it's to find.
	b, err := os.ReadFile(filepath.Join(os.Getenv("SystemRoot"), "System32", "findstr.exe"))
	if err != nil {
		t.Fatal(err)
	}
	exe := filepath.Join(dir, "Ollama.exe")
	if err := os.WriteFile(exe, b, 0o755); err != nil {
		t.Fatal(err)
	}
	for arg, want := range map[string]bool{"serve": true, "run": false} {
		cmd := exec.Command(exe, arg)
		in, err := cmd.StdinPipe()
		if err != nil {
			t.Fatal(err)
		}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		if got := ollamaServeProcess(cmd.Process.Pid); got != want {
			t.Errorf("ollama %s: got %v, want %v", arg, got, want)
		}
		in.Close()
		cmd.Wait()
	}
}
