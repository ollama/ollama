//go:build unix

package mlxrunner

import (
	"errors"
	"flag"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"
)

// TestClientCloseUnixHelper models a runner wedged in a native call: it
// ignores the polite stop signals and never finishes shutting down. The ready
// file tells the test the helper is running and has installed its handlers.
func TestClientCloseUnixHelper(t *testing.T) {
	args := flag.Args()
	if len(args) != 2 {
		return
	}
	mode, readyFile := args[0], args[1]

	signal.Ignore(syscall.SIGTERM)
	if mode == "spawn" {
		leaf := exec.Command("sleep", "60")
		leaf.Stdout = io.Discard
		leaf.Stderr = io.Discard
		if err := leaf.Start(); err != nil {
			os.Exit(2)
		}
		_ = os.WriteFile(readyFile+".leaf", []byte(strconv.Itoa(leaf.Process.Pid)), 0o600)
	}
	_ = os.WriteFile(readyFile, []byte(strconv.Itoa(os.Getpid())), 0o600)

	_, _ = io.Copy(io.Discard, os.Stdin)
	time.Sleep(time.Minute)
}

// startCloseTestClient starts a helper runner and waits until it is ready to
// ignore stop signals. It returns the client, the command and the ready file
// path, which also names the leaf pid file when mode is "spawn".
func startCloseTestClient(t *testing.T, mode string) (*Client, *exec.Cmd, string) {
	t.Helper()

	ready := filepath.Join(t.TempDir(), "ready")
	cmd := exec.Command(os.Args[0], "-test.run=^TestClientCloseUnixHelper$", "--", mode, ready)
	cmd.Stdout = io.Discard
	cmd.Stderr = io.Discard
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	group := prepareRunner(cmd)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}

	c := &Client{cmd: cmd, stdin: stdin, group: group, done: make(chan struct{})}
	go func() {
		c.doneErr = cmd.Wait()
		close(c.done)
	}()
	t.Cleanup(func() {
		_ = runnerKillSignal(cmd, group)
		select {
		case <-c.done:
		case <-time.After(2 * time.Second):
		}
	})

	deadline := time.Now().Add(10 * time.Second)
	for {
		if _, err := os.Stat(ready); err == nil {
			break
		}
		if c.HasExited() {
			t.Fatal("runner exited before it was ready")
		}
		if time.Now().After(deadline) {
			t.Fatal("timed out waiting for the runner to start")
		}
		time.Sleep(5 * time.Millisecond)
	}

	return c, cmd, ready
}

func readPidFile(t *testing.T, path string) int {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(string(b))
	if err != nil {
		t.Fatal(err)
	}
	return pid
}

// processGone waits for pid to disappear and reports whether it did.
func processGone(pid int) bool {
	deadline := time.Now().Add(3 * time.Second)
	for {
		if err := syscall.Kill(pid, 0); errors.Is(err, syscall.ESRCH) {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestClientCloseTerminatesStuckRunner(t *testing.T) {
	restore := withShortRunnerDeadlines()
	defer restore()

	for _, mode := range []string{"ignore", "spawn"} {
		t.Run(mode, func(t *testing.T) {
			c, cmd, ready := startCloseTestClient(t, mode)
			pid := cmd.Process.Pid

			start := time.Now()
			if err := c.Close(); err != nil {
				t.Fatalf("close: %v", err)
			}
			if elapsed := time.Since(start); elapsed > 5*time.Second {
				t.Fatalf("close took %v, want a bounded shutdown", elapsed)
			}
			if cmd.ProcessState == nil || !cmd.ProcessState.Sys().(syscall.WaitStatus).Signaled() {
				t.Fatalf("runner was not killed: %v", cmd.ProcessState)
			}
			if !processGone(pid) {
				t.Fatalf("runner %d is still running", pid)
			}
			if c.cmd != nil || c.stdin != nil {
				t.Fatalf("close kept state: command=%v, stdin=%v", c.cmd, c.stdin)
			}
			if err := c.Close(); err != nil {
				t.Fatalf("repeat close: %v", err)
			}

			if mode == "spawn" {
				leaf := readPidFile(t, ready+".leaf")
				if !processGone(leaf) {
					t.Fatalf("runner descendant %d is still running", leaf)
				}
			}
		})
	}
}

// TestClientCloseBoundsUnreapableRunner covers a runner that the OS does not
// reap. Close must return instead of blocking, must keep the pid for a retry,
// and must still have killed the process.
func TestClientCloseBoundsUnreapableRunner(t *testing.T) {
	restore := withShortRunnerDeadlines()
	defer restore()

	cmd := exec.Command(os.Args[0], "-test.run=^TestClientCloseUnixHelper$", "--", "ignore", filepath.Join(t.TempDir(), "ready"))
	cmd.Stdout = io.Discard
	cmd.Stderr = io.Discard
	group := prepareRunner(cmd)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid

	// No reaper and no control pipe: Close can never observe an exit.
	c := &Client{cmd: cmd, group: group, done: make(chan struct{})}

	start := time.Now()
	err := c.Close()
	if err == nil {
		t.Fatal("expected an error for an unreapable runner")
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("close blocked for %v", elapsed)
	}
	if c.cmd != cmd {
		t.Fatal("close dropped the runner while it was still alive")
	}
	if got := c.Pid(); got != pid {
		t.Fatalf("Pid() = %d, want %d", got, pid)
	}
	if err := cmd.Wait(); err == nil {
		t.Fatal("expected the runner to be killed")
	}
}
