package updater

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/updater/internal/inno"
	"golang.org/x/sys/windows"
)

const (
	HelperFlag = "--ollama-update-helper"
	helperName = "update-helper.exe"

	installErrorEnv      = "OLLAMA_UPDATE_ERROR"
	relaunchTrayClass    = "OllamaClass"
	relaunchReadyTimeout = 5 * time.Second
	relaunchReadyPoll    = 50 * time.Millisecond
	relaunchWindowSettle = 200 * time.Millisecond
)

var (
	user32          = windows.NewLazySystemDLL("user32.dll")
	procFindWindowW = user32.NewProc("FindWindowW")
)

type installRequest struct {
	interactive bool
}

// Setup replaces the app and terminates its process tree. A separate copy,
// outside the install directory, can wait for both the app and Setup to exit.
func (u *Updater) startInstall(interactive bool) error {
	original, err := os.Executable()
	if err != nil {
		return err
	}
	helper := filepath.Join(u.stageDir, helperName)
	if err := copyHelper(original, helper); err != nil {
		return fmt.Errorf("prepare update helper: %w", err)
	}
	cmd := exec.Command(helper, HelperFlag, strconv.FormatBool(interactive))
	cmd.Dir = u.stageDir
	// Large installers can take several minutes to hash and verify on a slow disk.
	return u.startHelper(cmd, 5*time.Minute, interactive)
}

func (u *Updater) startHelper(cmd *exec.Cmd, timeout time.Duration, interactive bool) error {
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	defer pipe.Close()
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start update helper: %w", err)
	}
	// Only bound preparation. After acknowledging readiness the helper
	// must outlive the desktop and wait for Setup to finish.
	timer := time.AfterFunc(timeout, func() { _ = cmd.Process.Kill() })
	line, err := bufio.NewReader(pipe).ReadString('\n')
	if err == nil && strings.TrimSpace(line) == "ready" && timer.Stop() {
		if !interactive && !u.beginStartupRestart() {
			// The helper is waiting for us to exit. Stop it before offering
			// the staged update so a later Quit cannot trigger Setup.
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
			return errWindowOpened
		}
		_ = cmd.Process.Release()
		return nil
	}

	// Keep the timeout active while waiting for a failed helper to exit.
	waitErr := cmd.Wait()
	if !timer.Stop() {
		return fmt.Errorf("waiting for update helper: %w", context.DeadlineExceeded)
	}
	if err != nil {
		return fmt.Errorf("update helper exited before handoff: %w", errors.Join(err, waitErr))
	}
	return fmt.Errorf("update helper could not prepare installation: %s", strings.TrimSpace(line))
}

func copyHelper(original, helper string) error {
	src, err := os.Open(original)
	if err != nil {
		return err
	}
	defer src.Close()
	// Windows prevents removing a helper that is still running.
	if err := os.Remove(helper); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	dst, err := os.OpenFile(helper, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o700)
	if err != nil {
		return err
	}
	_, err = io.Copy(dst, src)
	closeErr := dst.Close()
	if err != nil {
		return err
	}
	return closeErr
}

func (u *Updater) upgradeLogFile() string {
	return filepath.Join(filepath.Dir(u.stageDir), "upgrade.log")
}

// RunHelper runs before normal desktop startup. The helper holds the stage
// lock from selection through verification, installation and relaunch.
func RunHelper(mode string) error {
	st := &store.Store{}
	defer st.Close()
	u := New(st)
	interactive, err := strconv.ParseBool(mode)
	if err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil || !strings.EqualFold(exe, filepath.Join(u.stageDir, helperName)) {
		return errors.New("unexpected update helper path")
	}
	log, err := os.OpenFile(filepath.Join(filepath.Dir(u.stageDir), "upgrade-result.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer log.Close()
	slog.SetDefault(slog.New(slog.NewTextHandler(log, nil)))
	if err := u.installPending(&installRequest{interactive: interactive}); err != nil {
		slog.Error("update failed", "error", err)
		return err
	}
	return nil
}

func (u *Updater) installPlatform(stage *stagedUpdate, req *installRequest) error {
	// Resolve the original path from the live parent, including custom
	// installation locations. Never accept an executable path on the CLI.
	parent, err := windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(os.Getppid()))
	if err != nil {
		return err
	}
	defer windows.CloseHandle(parent)
	buf := make([]uint16, 32768)
	size := uint32(len(buf))
	if err := windows.QueryFullProcessImageName(parent, 0, &buf[0], &size); err != nil {
		return err
	}
	app := windows.UTF16ToString(buf[:size])

	exited, result := u.runInstaller(stage, req.interactive, parent)
	if !exited {
		if errors.Is(result, errRejectedInstaller) {
			stage.discard()
		}
		return result
	}
	if result != nil && inno.CheckRunning() != nil {
		// Another installer owns relaunch.
		return result
	}
	return u.finishInstall(stage, result, func() error {
		// Fast startup avoids immediately retrying a failed update.
		relaunch := exec.Command(app, "hidden", "--fast-startup")
		relaunch.Dir = filepath.Dir(app)
		relaunch.Env = append(relaunch.Environ(), relaunchEnv(req.interactive, result)...)
		if err := relaunch.Start(); err != nil {
			return fmt.Errorf("relaunch desktop: %w", err)
		}
		defer func() { _ = relaunch.Process.Release() }()
		pid := uint32(relaunch.Process.Pid)
		return waitForRelaunch(pid, func() relaunchState {
			if probeWindow(relaunchTrayClass, pid, false) != 0 {
				return relaunchReady
			}
			return relaunchPending
		})
	})
}

// relaunchEnv tells the restarted desktop what to report after a failed
// manual update.
func relaunchEnv(interactive bool, result error) []string {
	switch {
	case !interactive || result == nil:
		return nil
	case errors.Is(result, ErrShutdownTimeout):
		return []string{installErrorEnv + "=" + ErrShutdownTimeout.Error()}
	default:
		return []string{installErrorEnv + "=" + ErrSetupFailed.Error()}
	}
}

// TakeInstallError returns why the manual update before this launch failed.
// The desktop reports it rather than the helper, so Ollama is already running
// while the message is open and nothing blocks another attempt.
func TakeInstallError() error {
	reason := os.Getenv(installErrorEnv)
	_ = os.Unsetenv(installErrorEnv)
	for _, err := range []error{ErrShutdownTimeout, ErrSetupFailed} {
		if reason == err.Error() {
			return err
		}
	}
	return nil
}

var (
	errRejectedInstaller = errors.New("staged update verification failed")
	errRelaunchExited    = errors.New("relaunched desktop exited before starting")
	// These failures happen after the helper has acknowledged readiness.
	// The original desktop process is gone, so the restarted one reports
	// them. The helper only reports that it couldn't restart Ollama.
	ErrSetupFailed     = errors.New("setup failed")
	ErrShutdownTimeout = errors.New("timed out waiting for desktop shutdown")
	ErrRelaunchFailed  = errors.New("could not restart Ollama")
)

type relaunchState uint8

const (
	relaunchPending relaunchState = iota
	relaunchReady
	relaunchSettling
)

func probeWindow(className string, pid uint32, requireVisible bool) windows.HWND {
	class, err := windows.UTF16PtrFromString(className)
	if err != nil {
		return 0
	}
	hwndPtr, _, _ := procFindWindowW.Call(uintptr(unsafe.Pointer(class)), 0)
	hwnd := windows.HWND(hwndPtr)
	if hwnd == 0 || (requireVisible && !windows.IsWindowVisible(hwnd)) {
		return 0
	}
	var windowPID uint32
	if _, err := windows.GetWindowThreadProcessId(hwnd, &windowPID); err != nil || windowPID != pid {
		return 0
	}
	return hwnd
}

func probeProcessExited(handle windows.Handle) (bool, uint32) {
	event, err := windows.WaitForSingleObject(handle, 0)
	if err != nil {
		return true, 1
	}
	if event != windows.WAIT_OBJECT_0 {
		return false, 0
	}
	var code uint32
	if err := windows.GetExitCodeProcess(handle, &code); err != nil {
		return true, 1
	}
	return true, code
}

func waitForRelaunch(pid uint32, probe func() relaunchState) error {
	child, err := windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, pid)
	if err != nil {
		return errRelaunchExited
	}
	defer windows.CloseHandle(child)
	return waitForRelaunchLoop(
		relaunchReadyTimeout,
		relaunchReadyPoll,
		relaunchWindowSettle,
		probe,
		func() (bool, uint32) { return probeProcessExited(child) },
	)
}

func waitForRelaunchLoop(
	timeout, poll, settle time.Duration,
	probe func() relaunchState,
	exited func() (bool, uint32),
) error {
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	ticker := time.NewTicker(poll)
	defer ticker.Stop()
	var settlingSince time.Time
	for {
		if dead, code := exited(); dead {
			return fmt.Errorf("%w (exit %d)", errRelaunchExited, code)
		}
		switch probe() {
		case relaunchReady:
			return nil
		case relaunchSettling:
			if settlingSince.IsZero() {
				settlingSince = time.Now()
			} else if time.Since(settlingSince) >= settle {
				return nil
			}
		default:
			settlingSince = time.Time{}
		}
		select {
		case <-deadline.C:
			return nil
		case <-ticker.C:
		}
	}
}

// runInstaller reports whether the app was told to exit and needs recovery/relaunch.
func (u *Updater) runInstaller(stage *stagedUpdate, interactive bool, parent windows.Handle) (bool, error) {
	path, err := windows.UTF16PtrFromString(stage.path())
	if err != nil {
		return false, err
	}
	// Deny writes and deletion between WinVerifyTrust and CreateProcess.
	h, err := windows.CreateFile(path, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil, windows.OPEN_EXISTING, 0, 0)
	if err != nil {
		return false, err
	}
	defer windows.CloseHandle(h)
	if err := u.verify(context.Background(), stage.path()); err != nil {
		if errors.Is(err, errTransientVerify) {
			return false, err
		}
		return false, fmt.Errorf("%w: %w", errRejectedInstaller, err)
	}
	if err := inno.CheckRunning(); err != nil {
		return false, err
	}
	if !interactive && !u.automaticUpdatesEnabled() {
		return false, errAutomaticUpdatesDisabled
	}
	cmd := inno.Command(stage.path(), u.upgradeLogFile(), interactive)
	if _, err := fmt.Fprintln(os.Stdout, "ready"); err != nil {
		return false, err
	}
	os.Stdout.Close()
	event, err := windows.WaitForSingleObject(parent, 60000)
	if err != nil {
		return true, fmt.Errorf("%w: %w", ErrShutdownTimeout, err)
	}
	if event != windows.WAIT_OBJECT_0 {
		return true, ErrShutdownTimeout
	}

	slog.Info("starting installer", "version", stage.Version, "log", u.upgradeLogFile())
	return true, inno.Run(cmd)
}

func (u *Updater) finishInstall(stage *stagedUpdate, result error, relaunch func() error) error {
	if result == nil {
		slog.Info("installation completed", "exit", 0)
		u.markUpgraded()
		stage.discard()
	} else {
		if !errors.Is(result, ErrShutdownTimeout) {
			result = errors.Join(ErrSetupFailed, result)
		}
	}
	if err := relaunch(); err != nil {
		if result == nil {
			// Leave the next explicit launch visible.
			_ = os.Remove(u.markerFile())
		}
		return errors.Join(ErrRelaunchFailed, result, err)
	}
	return result
}
