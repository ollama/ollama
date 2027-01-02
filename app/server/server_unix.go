//go:build darwin || linux

package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/ollama/ollama/envconfig"
)

var (
	pidDir = func() string {
		if runtime.GOOS == "linux" {
			return filepath.Join(os.Getenv("HOME"), ".ollama")
		}
		return filepath.Join(os.Getenv("HOME"), "Library", "Application Support", "Ollama")
	}()
	// Scope the pid record to the endpoint so two app instances on different
	// ports do not stop each other's child.
	pidFile = func() string {
		if port := envconfig.ConnectableHost().Port(); port != "" {
			return filepath.Join(pidDir, "ollama-"+port+".pid")
		}
		return filepath.Join(pidDir, "ollama.pid")
	}()
	legacyPIDFile = filepath.Join(pidDir, "ollama.pid")
	serverLogPath = filepath.Join(os.Getenv("HOME"), ".ollama", "logs", "server.log")
)

func commandContext(ctx context.Context, name string, arg ...string) *exec.Cmd {
	return exec.CommandContext(ctx, name, arg...)
}

func terminate(proc *os.Process) error {
	return proc.Signal(os.Interrupt)
}

func terminated(pid int) (bool, error) {
	proc, err := os.FindProcess(pid)
	if err != nil {
		return false, fmt.Errorf("failed to find process: %v", err)
	}

	err = proc.Signal(syscall.Signal(0))
	if err != nil {
		if errors.Is(err, os.ErrProcessDone) || errors.Is(err, syscall.ESRCH) {
			return true, nil
		}

		return false, fmt.Errorf("error signaling process: %v", err)
	}

	return false, nil
}

func ollamaServeProcess(pid int) bool {
	output, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "args=").Output()
	if err != nil {
		slog.Debug("failed to inspect ollama process", "pid", pid, "err", err)
		return false
	}
	line := strings.TrimSpace(string(output))

	if runtime.GOOS == "darwin" {
		// ps joins argv without quoting, so a path containing spaces cannot be
		// split reliably. Use the executable path and look for the subcommand.
		comm, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=").Output()
		if err != nil {
			return false
		}
		exe := strings.TrimSpace(string(comm))
		if filepath.Base(strings.Trim(exe, `"`)) != "ollama" {
			return false
		}
		return strings.HasSuffix(line, " serve") || strings.HasSuffix(line, " start")
	}

	return ollamaServeArgs(splitCommandLine(line))
}

// legacyProcessMatch reports whether a pid file written before identities were
// recorded still describes an Ollama server. Linux cannot prove that, so it
// refuses to signal the process.
func legacyProcessMatch(pid int) bool {
	if runtime.GOOS == "linux" {
		return false
	}
	return ollamaServeProcess(pid)
}

// processIdentity returns a value that changes when a PID is reused so a
// retained pid file cannot target an unrelated process. Linux exposes the
// process start time in /proc/<pid>/stat; other platforms return an empty
// identity and fall back to inspecting the command line.
func processIdentity(pid int) string {
	if runtime.GOOS == "darwin" {
		out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "lstart=").Output()
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(out))
	}
	if runtime.GOOS != "linux" {
		return ""
	}
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return ""
	}
	// The comm field is wrapped in parentheses and may contain spaces, so
	// parse from the closing parenthesis: state is field 3, starttime is 22.
	end := bytes.LastIndexByte(data, ')')
	if end < 0 {
		return ""
	}
	fields := strings.Fields(string(data[end+1:]))
	if len(fields) <= 19 {
		return ""
	}
	return fields[19]
}
