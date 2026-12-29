//go:build windows

package launch

import (
	"os/exec"
	"syscall"
	"testing"
)

func TestHideConsoleWindow(t *testing.T) {
	cmd := hideConsoleWindow(exec.Command("powershell.exe", "-NoProfile", "-Command", "exit 0"))
	if cmd.SysProcAttr == nil {
		t.Fatal("SysProcAttr is nil")
	}
	if !cmd.SysProcAttr.HideWindow {
		t.Fatal("HideWindow = false, want true")
	}
	if cmd.SysProcAttr.CreationFlags&createNoWindow == 0 {
		t.Fatalf("CreationFlags = 0x%x, want CREATE_NO_WINDOW (0x%x) set", cmd.SysProcAttr.CreationFlags, createNoWindow)
	}

	existing := exec.Command("powershell.exe")
	existing.SysProcAttr = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}
	hideConsoleWindow(existing)
	if existing.SysProcAttr.CreationFlags&syscall.CREATE_NEW_PROCESS_GROUP == 0 {
		t.Fatal("existing CreationFlags bit was cleared")
	}
	if existing.SysProcAttr.CreationFlags&createNoWindow == 0 {
		t.Fatal("CREATE_NO_WINDOW bit was not added")
	}
}
