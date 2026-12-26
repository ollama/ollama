package ui

import (
	"os/exec"
	"syscall"
)

// quiet keeps a command the app runs out of sight: no console window
// flashes up for it.
func quiet(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
}
