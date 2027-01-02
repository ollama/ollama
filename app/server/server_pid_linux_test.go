//go:build linux

package server

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func startSleep(t *testing.T) *exec.Cmd {
	t.Helper()
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatalf("start sleep: %v", err)
	}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	return cmd
}

func processAlive(pid int) bool {
	if syscall.Kill(pid, 0) != nil {
		return false
	}
	// A killed child stays visible to kill(0) until it is reaped; treat a
	// zombie as exited.
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return false
	}
	end := strings.LastIndexByte(string(data), ')')
	if end < 0 {
		return true
	}
	fields := strings.Fields(string(data[end+1:]))
	if len(fields) > 0 && fields[0] == "Z" {
		return false
	}
	return true
}

func waitGone(t *testing.T, pid int, timeout time.Duration) bool {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if !processAlive(pid) {
			return true
		}
		time.Sleep(10 * time.Millisecond)
	}
	return !processAlive(pid)
}

func TestWritePIDFileRecordsIdentity(t *testing.T) {
	orig, origLegacy := pidFile, legacyPIDFile
	pidFile = filepath.Join(t.TempDir(), "ollama.pid")
	legacyPIDFile = filepath.Join(t.TempDir(), "legacy.pid")
	t.Cleanup(func() { pidFile, legacyPIDFile = orig, origLegacy })

	cmd := startSleep(t)
	if err := writePIDFile(cmd.Process.Pid); err != nil {
		t.Fatalf("writePIDFile: %v", err)
	}

	data, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("read pid file: %v", err)
	}
	fields := strings.Fields(string(data))
	if len(fields) != 2 {
		t.Fatalf("pid file = %q, want pid and identity", data)
	}
	if fields[0] != strconv.Itoa(cmd.Process.Pid) {
		t.Errorf("pid = %q, want %d", fields[0], cmd.Process.Pid)
	}
	if id := processIdentity(cmd.Process.Pid); id == "" || fields[1] != id {
		t.Errorf("identity = %q, want %q", fields[1], id)
	}

	clearPIDFile(cmd.Process.Pid)
	if _, err := os.Stat(pidFile); !os.IsNotExist(err) {
		t.Errorf("pid file still exists after clearPIDFile: %v", err)
	}
}

func TestClearPIDFileKeepsForeignFile(t *testing.T) {
	orig, origLegacy := pidFile, legacyPIDFile
	pidFile = filepath.Join(t.TempDir(), "ollama.pid")
	legacyPIDFile = filepath.Join(t.TempDir(), "legacy.pid")
	t.Cleanup(func() { pidFile, legacyPIDFile = orig, origLegacy })

	pidFile = filepath.Join(t.TempDir(), "ollama.pid")
	if err := os.WriteFile(pidFile, []byte("12345 99"), 0o644); err != nil {
		t.Fatal(err)
	}
	clearPIDFile(4242)
	if _, err := os.Stat(pidFile); err != nil {
		t.Errorf("clearPIDFile removed a file for another pid: %v", err)
	}
}

func TestCleanupSkipsReusedPID(t *testing.T) {
	orig, origLegacy := pidFile, legacyPIDFile
	pidFile = filepath.Join(t.TempDir(), "ollama.pid")
	legacyPIDFile = filepath.Join(t.TempDir(), "legacy.pid")
	t.Cleanup(func() { pidFile, legacyPIDFile = orig, origLegacy })

	cmd := startSleep(t)
	if err := writePIDFile(cmd.Process.Pid); err != nil {
		t.Fatalf("writePIDFile: %v", err)
	}
	// Simulate PID reuse: the stored identity no longer matches the process.
	if err := os.WriteFile(pidFile, []byte(strconv.Itoa(cmd.Process.Pid)+" 1"), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := cleanup(); err != nil {
		t.Fatalf("cleanup: %v", err)
	}
	if !processAlive(cmd.Process.Pid) {
		t.Fatal("cleanup stopped a process with a mismatched identity")
	}
}

func TestCleanupStopsOwnedPID(t *testing.T) {
	orig, origLegacy := pidFile, legacyPIDFile
	pidFile = filepath.Join(t.TempDir(), "ollama.pid")
	legacyPIDFile = filepath.Join(t.TempDir(), "legacy.pid")
	t.Cleanup(func() { pidFile, legacyPIDFile = orig, origLegacy })

	cmd := startSleep(t)
	if err := writePIDFile(cmd.Process.Pid); err != nil {
		t.Fatalf("writePIDFile: %v", err)
	}

	if err := cleanup(); err != nil {
		t.Fatalf("cleanup: %v", err)
	}
	if !waitGone(t, cmd.Process.Pid, 5*time.Second) {
		t.Fatal("cleanup did not stop the owned process")
	}
	if _, err := os.Stat(pidFile); !os.IsNotExist(err) {
		t.Errorf("pid file still exists after cleanup: %v", err)
	}
}
