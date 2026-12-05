//go:build unix

package mlxrunner

import (
	"errors"
	"os/exec"
	"syscall"
)

// prepareRunner starts the subprocess in its own process group so stop signals
// reach every process the runner spawns, not only the direct child. It reports
// whether the runner owns its process group.
func prepareRunner(cmd *exec.Cmd) bool {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	return true
}

// runnerStopSignal asks the runner's process group to shut down.
func runnerStopSignal(cmd *exec.Cmd, group bool) error {
	return signalRunner(cmd, syscall.SIGTERM, group)
}

// runnerKillSignal forcibly terminates the runner's process group.
func runnerKillSignal(cmd *exec.Cmd, group bool) error {
	return signalRunner(cmd, syscall.SIGKILL, group)
}

func signalRunner(cmd *exec.Cmd, sig syscall.Signal, group bool) error {
	if group {
		// Setpgid made the runner a group leader, so its pid is also the
		// process group id and a negative pid signals the whole group.
		err := syscall.Kill(-cmd.Process.Pid, sig)
		if err == nil || !errors.Is(err, syscall.ESRCH) {
			return err
		}
	}

	err := syscall.Kill(cmd.Process.Pid, sig)
	if errors.Is(err, syscall.ESRCH) {
		// The runner is already gone.
		return nil
	}
	return err
}
