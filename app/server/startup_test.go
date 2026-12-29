//go:build windows || darwin

package server

import (
	"context"
	"database/sql"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
)

func setupServerPaths(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	oldPID, oldLog := pidFile, serverLogPath
	pidFile = filepath.Join(root, "ollama.pid")
	serverLogPath = filepath.Join(root, "server.log")
	t.Cleanup(func() { pidFile, serverLogPath = oldPID, oldLog })
	return root
}

func TestCleanupLeavesUnrelatedProcessRunning(t *testing.T) {
	if os.Getenv("OLLAMA_TEST_IDLE_CHILD") == "1" {
		var b [1]byte
		if _, err := os.Stdin.Read(b[:]); err != nil {
			t.Fatal(err)
		}
		return
	}

	setupServerPaths(t)
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestCleanupLeavesUnrelatedProcessRunning$")
	cmd.Env = append(os.Environ(), "OLLAMA_TEST_IDLE_CHILD=1")
	in, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pidFile, []byte(strconv.Itoa(cmd.Process.Pid)), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := cleanup(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(pidFile); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stale PID file remains: %v", err)
	}
	if _, err := in.Write([]byte("x")); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("startup stopped another process: %v", err)
	}
}

func TestRemovePIDFile(t *testing.T) {
	setupServerPaths(t)
	if err := os.WriteFile(pidFile, []byte("123"), 0o600); err != nil {
		t.Fatal(err)
	}
	removePIDFile("456")
	if data, err := os.ReadFile(pidFile); err != nil || string(data) != "123" {
		t.Fatalf("removed a replacement server's PID file: %q, %v", data, err)
	}
	removePIDFile("123")
	if _, err := os.Stat(pidFile); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("PID file remains after exit: %v", err)
	}
}

func TestServerReturnsPermanentSettingsError(t *testing.T) {
	root := setupServerPaths(t)
	profile := filepath.Join(root, "profile")
	if err := os.WriteFile(profile, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	st := &store.Store{DBPath: filepath.Join(profile, "db.sqlite")}
	defer st.Close()
	s := &Server{store: st, dev: true}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	var pathErr *os.PathError
	if err := s.Run(ctx); !errors.As(err, &pathErr) || pathErr.Path != profile {
		t.Fatalf("expected a profile directory error, got %v", err)
	}
}

func TestServerRetriesBusySettings(t *testing.T) {
	root := setupServerPaths(t)
	dbPath := filepath.Join(root, "db.sqlite")
	initial := &store.Store{DBPath: dbPath}
	if _, err := initial.Settings(); err != nil {
		t.Fatal(err)
	}
	initial.Close()

	writer, err := sql.Open("sqlite3", dbPath+"?_txlock=immediate")
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Close()
	tx, err := writer.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()

	// Hold the writer past SQLite's five-second busy timeout. A missing
	// executable lets us observe the launch attempt without running Ollama.
	st := &store.Store{DBPath: dbPath}
	defer st.Close()
	s := &Server{store: st, bin: filepath.Join(root, "missing.exe"), dev: true}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- s.Run(ctx) }()
	select {
	case err := <-done:
		t.Fatalf("server stopped while settings were locked: %v", err)
	case <-time.After(restartDelay + 6*time.Second):
	}
	if err := tx.Rollback(); err != nil {
		t.Error(err)
		cancel()
	}
	if err := <-done; !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected launch attempt after lock release, got %v", err)
	}
}
