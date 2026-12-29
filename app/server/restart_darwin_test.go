package server

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
)

func TestFailedStartDoesNotSearchForOtherServers(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", dir)
	oldPID, oldLog := pidFile, serverLogPath
	pidFile, serverLogPath = filepath.Join(dir, "ollama.pid"), filepath.Join(dir, "server.log")
	defer func() { pidFile, serverLogPath = oldPID, oldLog }()

	// Stand in for an independently started server. grep waits for stdin.
	other := exec.CommandContext(t.Context(), "/usr/bin/grep", "serve")
	other.Args[0] = "ollama"
	other.Env = append(os.Environ(), "OLLAMA_HOST=127.0.0.1:41235")
	input, err := other.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := other.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		input.Close()
		if err := other.Wait(); err != nil {
			t.Errorf("independent server stopped: %v", err)
		}
	}()

	// Restrict process discovery to our stand-in, even if the sweep comes back.
	t.Setenv("PATH", dir)
	t.Setenv("OLLAMA_HOST", "127.0.0.1:41234")
	if err := os.Symlink("/bin/ps", filepath.Join(dir, "ps")); err != nil {
		t.Fatal(err)
	}
	pid := other.Process.Pid
	if !ollamaServeProcess(pid) {
		t.Fatal("stand-in wasn't recognized as ollama serve")
	}
	pgrep := "#!/bin/sh\necho called > \"$HOME/searched\"\necho " + strconv.Itoa(pid) + "\n"
	if err := os.WriteFile(filepath.Join(dir, "pgrep"), []byte(pgrep), 0o700); err != nil {
		t.Fatal(err)
	}
	// Move the failing executable so the next launch ends the restart loop.
	bin := filepath.Join(dir, "ollama")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\n/bin/mv \"$0\" \"$HOME/ran\"\nexit 1\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	st := &store.Store{DBPath: filepath.Join(dir, "db.sqlite")}
	defer st.Close()
	s := &Server{store: st, bin: bin}
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	if err := s.Run(ctx); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected a retry of the managed server, got %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "ran")); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "searched")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("looked for unrelated servers after exit 1: %v", err)
	}
	if _, err := input.Write([]byte("serve\n")); err != nil {
		t.Error(err)
	}
}
