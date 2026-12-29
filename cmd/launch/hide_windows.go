package launch

import (
	"os/exec"
	"syscall"
)

// hideWindow keeps a command from opening a window, as it would from the
// desktop app, which has no terminal.
func hideWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
}
