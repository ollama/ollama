//go:build !windows

package launch

import "os/exec"

func hideConsoleWindow(cmd *exec.Cmd) *exec.Cmd {
	return cmd
}
