//go:build windows

package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

func shellLogHint(start, end int64) string {
	return fmt.Sprintf("Get-Content FILE | Select-Object -Skip %d -First %d or Select-String -Path FILE -Pattern 'pattern'", start-1, end-start+1)
}

var bashJobHandles sync.Map

func shellToolName() string {
	return "powershell"
}

func shellToolDescription() string {
	return "Execute a PowerShell command on the system. Use this to inspect files, run tests, and perform development tasks."
}

func shellCommandDescription() string {
	return "The PowerShell command to execute."
}

func newBashCommand(ctx context.Context, command string) *exec.Cmd {
	cmd := exec.CommandContext(
		ctx,
		"powershell.exe",
		"-NoLogo",
		"-NoProfile",
		"-NonInteractive",
		"-ExecutionPolicy",
		"Bypass",
		"-Command",
		powerShellCommandScript(command),
	)
	// A console of its own with no window: the desktop app has none to share,
	// and a terminal's would keep the encoding set below.
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: windows.CREATE_NO_WINDOW}
	// Python writes to a pipe in the system's code page, and fails on what that
	// doesn't have.
	cmd.Env = append([]string{"PYTHONIOENCODING=utf-8"}, os.Environ()...)
	return cmd
}

// powerShellCommandScript runs a command in UTF-8 both ways, and exits as it
// did. The command is a block of its own, so errors are about it alone. Windows
// PowerShell pads tables to the full width, which is trimmed.
func powerShellCommandScript(command string) string {
	// PowerShell takes curly quotes as straight ones.
	quoted := strings.NewReplacer("'", "''", "‘", "‘‘", "’", "’’", "‚", "‚‚", "‛", "‛‛").Replace(command)
	return `try { [Console]::OutputEncoding = $OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch {}
foreach ($n in '*-Content', '*-Csv', 'Out-File', 'Select-String') { $PSDefaultParameterValues["${n}:Encoding"] = 'utf8' }
$__ollama_status = 1
try {
  $__ollama_command = [ScriptBlock]::Create('` + quoted + `
$__ollama_success = $?')
} catch {
  [Console]::Error.WriteLine($_.Exception.InnerException.Message)
  exit 1
}
. {
  try {
    . $__ollama_command
    if ($__ollama_success) {
      $__ollama_status = 0
    } elseif ($global:LASTEXITCODE) {
      $__ollama_status = $global:LASTEXITCODE
    }
  } catch {
    [Console]::Error.WriteLine(($_ | Out-String).TrimEnd())
  }
} | Out-String -Stream -Width 4096 | & { process { $_.TrimEnd() } }
exit $__ollama_status`
}

func runBashCommand(cmd *exec.Cmd) error {
	if err := cmd.Start(); err != nil {
		return err
	}
	if job, err := createBashJob(cmd.Process.Pid); err == nil {
		bashJobHandles.Store(cmd.Process.Pid, job)
	}
	err := cmd.Wait()
	// What it started stays, unless that holds up the output.
	releaseBashJob(cmd.Process.Pid, errors.Is(err, exec.ErrWaitDelay))
	return err
}

func killBashCommand(cmd *exec.Cmd) error {
	if cmd == nil || cmd.Process == nil {
		return nil
	}
	releaseBashJob(cmd.Process.Pid, true)
	_ = cmd.Process.Kill()
	return nil
}

func createBashJob(pid int) (windows.Handle, error) {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return 0, err
	}
	if err := setKillOnClose(job, true); err != nil {
		_ = windows.CloseHandle(job)
		return 0, err
	}

	process, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, uint32(pid))
	if err != nil {
		_ = windows.CloseHandle(job)
		return 0, err
	}
	defer windows.CloseHandle(process)

	if err := windows.AssignProcessToJobObject(job, process); err != nil {
		_ = windows.CloseHandle(job)
		return 0, err
	}
	return job, nil
}

// setKillOnClose has everything in a job end when its handle closes, or not.
func setKillOnClose(job windows.Handle, on bool) error {
	info := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	if on {
		info.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	}
	_, err := windows.SetInformationJobObject(
		job,
		windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)),
		uint32(unsafe.Sizeof(info)),
	)
	return err
}

func releaseBashJob(pid int, kill bool) {
	value, ok := bashJobHandles.LoadAndDelete(pid)
	if !ok {
		return
	}
	if job, ok := value.(windows.Handle); ok {
		if !kill {
			_ = setKillOnClose(job, false)
		}
		_ = windows.CloseHandle(job)
	}
}
