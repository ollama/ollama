// Package inno runs an Ollama Inno Setup installer and interprets its result.
package inno

import (
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
)

func Command(installer, log string, interactive, helperProgress bool) *exec.Cmd {
	args := []string{
		"/SP-", "/NOCANCEL", "/NORESTART", "/NORESTARTAPPLICATIONS",
		"/LOG=" + filepath.Base(log),
		"/OLLAMAUPDATE=1", // The updater owns relaunch, including on failure.
	}
	// Keep Setup's progress window as a fallback. Only login updates
	// suppress prompts, even when the helper shows progress itself.
	if interactive && !helperProgress {
		args = append(args, "/SILENT")
	} else {
		args = append(args, "/VERYSILENT")
	}
	if !interactive {
		args = append(args, "/SUPPRESSMSGBOXES")
	}
	cmd := exec.Command(installer, args...)
	cmd.Dir = filepath.Dir(log)
	return cmd
}

// Run waits for completion. See https://jrsoftware.org/ishelp/topic_setupexitcodes.htm.
func Run(cmd *exec.Cmd) error {
	err := cmd.Run()
	if err == nil {
		return nil
	}
	var exit *exec.ExitError
	if !errors.As(err, &exit) {
		return fmt.Errorf("run Inno Setup: %w", err)
	}
	reason := "unexpected failure"
	switch exit.ExitCode() {
	case 1:
		reason = "initialization failed"
	case 2, 5:
		reason = "cancelled"
	case 3, 7:
		reason = "preparation failed"
	case 4:
		reason = "installation failed"
	case 6:
		reason = "terminated"
	case 8:
		reason = "restart required before installation"
	}
	return fmt.Errorf("Inno Setup %s: %w", reason, err)
}
