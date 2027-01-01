package ui

import "os/exec"

// quiet keeps a command the app runs out of sight.
func quiet(*exec.Cmd) {}
