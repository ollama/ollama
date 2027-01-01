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
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/updater/internal/inno"
	"golang.org/x/sys/windows"
)

const (
	HelperFlag = "--ollama-update-helper"
	helperName = "update-helper.exe"

	// The helper's replies to the app on standard output.
	helperProgress = "progress" // its progress window is on screen
	helperReady    = "ready"    // the app can exit for Setup to start

	installMutexName     = `Local\OllamaUpdateInProgress`
	updateRelaunchEnv    = "OLLAMA_UPDATE_RELAUNCH"
	installErrorEnv      = "OLLAMA_UPDATE_ERROR"
	installWaitTimeout   = 5 * time.Minute
	relaunchTrayClass    = "OllamaClass"
	relaunchReadyTimeout = 5 * time.Second
	relaunchReadyPoll    = 50 * time.Millisecond
	relaunchWindowSettle = 200 * time.Millisecond
	restoredWindowClass  = "OllamaWindow"
)

var (
	user32                       = windows.NewLazySystemDLL("user32.dll")
	procAllowSetForegroundWindow = user32.NewProc("AllowSetForegroundWindow")
	procFindWindowW              = user32.NewProc("FindWindowW")
)

type installRequest struct {
	interactive     bool
	showingProgress bool
	reopen          string
}

// installMutex holds a per-session named mutex for the duration of a Windows
// update installation so new desktop launches wait until replacement finishes.
type installMutex struct {
	release chan struct{}
	done    chan struct{}
	once    sync.Once
}

func acquireInstallMutex() (*installMutex, error) {
	mutexName, err := windows.UTF16PtrFromString(installMutexName)
	if err != nil {
		return nil, err
	}
	acquired := make(chan error, 1)
	release := make(chan struct{})
	done := make(chan struct{})
	go func() {
		// Win32 mutex ownership belongs to the acquiring OS thread.
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		defer close(done)

		h, err := windows.CreateMutex(nil, false, mutexName)
		if err != nil {
			acquired <- fmt.Errorf("create update mutex: %w", err)
			return
		}
		defer windows.CloseHandle(h)

		wait, err := windows.WaitForSingleObject(h, 0)
		if err != nil {
			acquired <- fmt.Errorf("acquire update mutex: %w", err)
			return
		}
		if wait != windows.WAIT_OBJECT_0 && wait != windows.WAIT_ABANDONED {
			acquired <- errUpdateBusy
			return
		}
		acquired <- nil
		<-release
		_ = windows.ReleaseMutex(h)
	}()
	if err := <-acquired; err != nil {
		<-done
		return nil, err
	}
	return &installMutex{release: release, done: done}, nil
}

func (m *installMutex) Close() {
	if m == nil {
		return
	}
	m.once.Do(func() {
		close(m.release)
		<-m.done
	})
}

// WaitForInstall defers new desktop launches while the update helper is
// replacing the installation. On error, the caller must exit because Setup
// may still be replacing files.
func WaitForInstall() error {
	return waitForInstall(installWaitTimeout)
}

func waitForInstall(timeout time.Duration) error {
	if os.Getenv(updateRelaunchEnv) != "" {
		_ = os.Unsetenv(updateRelaunchEnv)
		return nil
	}
	mutexName, err := windows.UTF16PtrFromString(installMutexName)
	if err != nil {
		return err
	}
	h, err := windows.OpenMutex(windows.SYNCHRONIZE, false, mutexName)
	if errors.Is(err, windows.ERROR_FILE_NOT_FOUND) {
		return nil
	}
	if err != nil {
		return err
	}
	defer windows.CloseHandle(h)
	slog.Info("waiting for in-progress update installation to finish")
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	wait, err := windows.WaitForSingleObject(h, uint32(timeout/time.Millisecond))
	if err != nil {
		return err
	}
	switch wait {
	case windows.WAIT_OBJECT_0, windows.WAIT_ABANDONED:
		return windows.ReleaseMutex(h)
	case uint32(windows.WAIT_TIMEOUT):
		return context.DeadlineExceeded
	default:
		return fmt.Errorf("unexpected update mutex wait result: %d", wait)
	}
}

// Setup replaces the app and terminates its process tree. A separate copy,
// outside the install directory, can wait for both the app and Setup to exit.
func (u *Updater) startInstall(interactive bool, opts InstallOptions) error {
	helper, err := u.prepareHelper()
	if err != nil {
		return fmt.Errorf("prepare update helper: %w", err)
	}
	cmd := exec.Command(helper, HelperFlag, strconv.FormatBool(interactive))
	cmd.Dir = u.stageDir
	if opts.RestoreWindow != "" {
		cmd.Env = append(cmd.Environ(), RestartWindowEnv+"="+opts.RestoreWindow)
	}
	// Large installers can take several minutes to hash and verify on a slow disk.
	return u.startHelper(cmd, 5*time.Minute, interactive, opts.ProgressShown)
}

func (u *Updater) startHelper(cmd *exec.Cmd, timeout time.Duration, interactive bool, progressShown func()) error {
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
	replies := bufio.NewReader(pipe)
	line, err := replies.ReadString('\n')
	if err == nil && strings.TrimSpace(line) == helperProgress {
		if progressShown != nil {
			progressShown()
		}
		line, err = replies.ReadString('\n')
	}
	if err == nil && strings.TrimSpace(line) == helperReady && timer.Stop() {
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

// preparedHelper is the helper this process copied. One left by an earlier
// process may be another version.
var preparedHelper struct {
	sync.Mutex
	path string
}

// PrepareInstall copies the helper before it's needed, and runs it once since
// Windows scans a program the first time. That can take seconds while the disk
// is busy with a new download, and the progress window waits for it.
func (u *Updater) PrepareInstall() {
	helper, err := u.prepareHelper()
	if err == nil {
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		err = exec.CommandContext(ctx, helper, "--version").Run()
	}
	if err != nil {
		slog.Warn("prepare update helper", "error", err)
	}
}

func (u *Updater) prepareHelper() (string, error) {
	helper := filepath.Join(u.stageDir, helperName)
	preparedHelper.Lock()
	defer preparedHelper.Unlock()
	if preparedHelper.path == helper {
		if _, err := os.Stat(helper); err == nil {
			return helper, nil
		}
	}
	original, err := os.Executable()
	if err != nil {
		return "", err
	}
	preparedHelper.path = ""
	if err := copyHelper(original, helper); err != nil {
		return "", err
	}
	preparedHelper.path = helper
	return helper, nil
}

// removeInstallFile keeps the helper copied for the next update.
func removeInstallFile(path string) error {
	preparedHelper.Lock()
	defer preparedHelper.Unlock()
	if path == preparedHelper.path {
		return nil
	}
	return os.Remove(path)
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
// For manual updates, showProgress returns a function to close the window
// or nil to use Setup's progress window instead.
func RunHelper(mode string, showProgress func() func()) error {
	st := &store.Store{}
	defer st.Close()
	u := New(st)
	interactive, err := strconv.ParseBool(mode)
	if err != nil {
		return err
	}
	req := &installRequest{interactive: interactive}
	if state := TakeRestartWindow(); interactive {
		req.reopen = state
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
	if err := u.installWithProgress(req, showProgress); err != nil {
		slog.Error("update failed", "error", err)
		return err
	}
	return nil
}

func (u *Updater) installWithProgress(req *installRequest, showProgress func() func()) error {
	if req.interactive {
		if closeWindow := showProgress(); closeWindow != nil {
			req.showingProgress = true
			fmt.Fprintln(os.Stdout, helperProgress)
			defer func() {
				req.showingProgress = false
				closeWindow()
			}()
		}
	}
	return u.installPending(req)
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

	guard, exited, result := u.runInstaller(stage, req, parent)
	if guard != nil {
		defer guard.Close()
	}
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
		relaunch := restartCommand(app, req.reopen, relaunchEnv(req.interactive, result))
		if err := relaunch.Start(); err != nil {
			return fmt.Errorf("relaunch desktop: %w", err)
		}
		defer func() { _ = relaunch.Process.Release() }()
		pid := uint32(relaunch.Process.Pid)
		var foregroundPID uint32
		_, err := windows.GetWindowThreadProcessId(windows.GetForegroundWindow(), &foregroundPID)
		if err == nil && req.shouldPassFocus(foregroundPID) {
			procAllowSetForegroundWindow.Call(uintptr(pid))
			// Keep the progress dialog alive until the restored window appears
			// so the foreground transfer succeeds before the helper exits.
			return waitForRelaunch(pid, func() relaunchState {
				hwnd := probeWindow(restoredWindowClass, pid, true)
				if hwnd == 0 {
					return relaunchPending
				}
				if windows.GetForegroundWindow() == hwnd {
					return relaunchReady
				}
				return relaunchSettling
			})
		}
		return waitForRelaunch(pid, func() relaunchState {
			if probeWindow(relaunchTrayClass, pid, false) != 0 {
				return relaunchReady
			}
			return relaunchPending
		})
	})
}

// Pass the progress dialog's foreground permission to the relaunched desktop
// only if the user hasn't switched away.
func (req *installRequest) shouldPassFocus(foregroundPID uint32) bool {
	return req.reopen != "" && req.showingProgress && foregroundPID == windows.GetCurrentProcessId()
}

func restartCommand(app, reopen string, env []string) *exec.Cmd {
	// Fast startup avoids immediately retrying a failed update.
	cmd := exec.Command(app, "--fast-startup")
	cmd.Dir = filepath.Dir(app)
	cmd.Env = append(cmd.Environ(), env...)
	if reopen == "" {
		cmd.Args = append(cmd.Args, "hidden")
	} else {
		cmd.Env = append(cmd.Environ(), RestartWindowEnv+"="+reopen)
	}
	return cmd
}

// relaunchEnv lets the restarted desktop past the install mutex and tells it
// what to report after a failed manual update.
func relaunchEnv(interactive bool, result error) []string {
	env := []string{updateRelaunchEnv + "=1"}
	switch {
	case !interactive || result == nil:
	case errors.Is(result, ErrShutdownTimeout):
		env = append(env, installErrorEnv+"="+ErrShutdownTimeout.Error())
	default:
		env = append(env, installErrorEnv+"="+ErrSetupFailed.Error())
	}
	return env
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
func (u *Updater) runInstaller(stage *stagedUpdate, req *installRequest, parent windows.Handle) (*installMutex, bool, error) {
	path, err := windows.UTF16PtrFromString(stage.path())
	if err != nil {
		return nil, false, err
	}
	// Deny writes and deletion between WinVerifyTrust and CreateProcess.
	h, err := windows.CreateFile(path, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil, windows.OPEN_EXISTING, 0, 0)
	if err != nil {
		return nil, false, err
	}
	defer windows.CloseHandle(h)
	if err := u.verify(context.Background(), stage.path()); err != nil {
		if errors.Is(err, errTransientVerify) {
			return nil, false, err
		}
		return nil, false, fmt.Errorf("%w: %w", errRejectedInstaller, err)
	}
	if err := inno.CheckRunning(); err != nil {
		return nil, false, err
	}
	if !req.interactive && !u.automaticUpdatesEnabled() {
		return nil, false, errAutomaticUpdatesDisabled
	}
	cmd := inno.Command(stage.path(), u.upgradeLogFile(), req.interactive, req.showingProgress)
	guard, err := acquireInstallMutex()
	if err != nil {
		return nil, false, err
	}
	if _, err := fmt.Fprintln(os.Stdout, helperReady); err != nil {
		guard.Close()
		return nil, false, err
	}
	os.Stdout.Close()
	event, err := windows.WaitForSingleObject(parent, 60000)
	if err != nil {
		return guard, true, fmt.Errorf("%w: %w", ErrShutdownTimeout, err)
	}
	if event != windows.WAIT_OBJECT_0 {
		return guard, true, ErrShutdownTimeout
	}

	slog.Info("starting installer", "version", stage.Version, "log", u.upgradeLogFile())
	return guard, true, inno.Run(cmd)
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
