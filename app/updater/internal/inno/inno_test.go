package inno

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestCommand(t *testing.T) {
	for _, tt := range []struct {
		name                                       string
		interactive, helperProgress, setupProgress bool
	}{
		{"login", false, false, false},
		{"manual", true, true, false},
		{"manual fallback", true, false, true},
	} {
		log := filepath.Join(t.TempDir(), "upgrade.log")
		cmd := Command(filepath.Join(t.TempDir(), "OllamaSetup.exe"), log, tt.interactive, tt.helperProgress)
		if cmd.Dir != filepath.Dir(log) || !slices.Contains(cmd.Args, "/LOG=upgrade.log") ||
			!slices.Contains(cmd.Args, "/OLLAMAUPDATE=1") || !slices.Contains(cmd.Args, "/NORESTART") ||
			slices.Contains(cmd.Args, "/SILENT") != tt.setupProgress ||
			slices.Contains(cmd.Args, "/VERYSILENT") == tt.setupProgress ||
			slices.Contains(cmd.Args, "/SUPPRESSMSGBOXES") == tt.interactive {
			t.Fatalf("%s: dir %s, args %v", tt.name, cmd.Dir, cmd.Args)
		}
	}
}

func TestInstallerProcess(t *testing.T) {
	if code := os.Getenv("OLLAMA_TEST_SETUP_EXIT"); code != "" {
		status, err := strconv.Atoi(code)
		if err != nil {
			t.Fatal(err)
		}
		os.Exit(status)
	}
}

func TestRunWaitsForExit(t *testing.T) {
	for status, reason := range map[int]string{
		0: "", 1: "initialization", 2: "cancelled", 4: "installation failed", 7: "preparation", 8: "restart required", 99: "unexpected",
	} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestInstallerProcess$")
		cmd.Env = append(os.Environ(), "OLLAMA_TEST_SETUP_EXIT="+strconv.Itoa(status))
		err := Run(cmd)
		if status == 0 {
			if err != nil || !cmd.ProcessState.Success() {
				t.Fatalf("successful installer: %v", err)
			}
			continue
		}
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != status || !strings.Contains(err.Error(), reason) {
			t.Fatalf("exit %d: %v", status, err)
		}
	}
	cmd := Command(filepath.Join(t.TempDir(), "missing.exe"), filepath.Join(t.TempDir(), "upgrade.log"), false, false)
	if err := Run(cmd); err == nil || cmd.ProcessState != nil {
		t.Fatalf("failed start: %v", err)
	}
}
