//go:build !unix

package mlxrunner

import "os/exec"

// prepareRunner does not create a process group. Windows runners are tracked
// by Ollama's Job Object instead (see llm.AddRunnerToJob), which terminates
// them and their children when Ollama exits.
func prepareRunner(*exec.Cmd) bool {
	return false
}

// runnerStopSignal is a no-op here: closing the control pipe is the graceful
// stop signal on these platforms, and they have no SIGTERM to deliver.
func runnerStopSignal(*exec.Cmd, bool) error {
	return nil
}

// runnerKillSignal force-terminates the runner.
func runnerKillSignal(cmd *exec.Cmd, _ bool) error {
	return cmd.Process.Kill()
}
