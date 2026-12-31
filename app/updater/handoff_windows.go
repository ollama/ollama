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

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/updater/internal/inno"
	"golang.org/x/sys/windows"
)

const (
	HelperFlag = "--ollama-update-helper"
	helperName = "update-helper.exe"
)

// Setup replaces the app and terminates its process tree. A separate copy,
// outside the install directory, can wait for both the app and Setup to exit.
func (u *Updater) startInstall(interactive bool) error {
	original, err := os.Executable()
	if err != nil {
		return err
	}
	helper := filepath.Join(UpdateStageDir, helperName)
	if err := copyHelper(original, helper); err != nil {
		return fmt.Errorf("prepare update helper: %w", err)
	}
	cmd := exec.Command(helper, HelperFlag, strconv.FormatBool(interactive))
	cmd.Dir = UpdateStageDir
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

// RunHelper runs before normal desktop startup. The helper holds the stage
// lock from selection through verification, installation and relaunch.
// For manual updates, reportError surfaces post-handoff failures before the
// desktop relaunches so the dialog is not buried and does not keep the helper
// executable locked during a retry.
func RunHelper(mode string, reportError func(error)) error {
	interactive, err := strconv.ParseBool(mode)
	if err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil || !strings.EqualFold(exe, filepath.Join(UpdateStageDir, helperName)) {
		return errors.New("unexpected update helper path")
	}
	log, err := os.OpenFile(filepath.Join(filepath.Dir(UpgradeLogFile), "upgrade-result.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer log.Close()
	slog.SetDefault(slog.New(slog.NewTextHandler(log, nil)))
	st := &store.Store{}
	defer st.Close()
	u := &Updater{Store: st}
	if interactive {
		u.reportError = reportError
	}
	if err := u.installPending(interactive); err != nil {
		slog.Error("update failed", "error", err)
		return err
	}
	return nil
}

func (u *Updater) installPlatform(stage *stagedUpdate, interactive bool) error {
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

	exited, result := u.runInstaller(stage, interactive, parent)
	if !exited {
		if errors.Is(result, errRejectedInstaller) {
			stage.discard()
		}
		return result
	}
	return finishInstall(stage, result, u.reportError, func() error {
		// Fast startup avoids immediately retrying a failed update.
		relaunch := exec.Command(app, "hidden", "--fast-startup")
		relaunch.Dir = filepath.Dir(app)
		if err := relaunch.Start(); err != nil {
			return fmt.Errorf("relaunch desktop: %w", err)
		}
		return relaunch.Process.Release()
	})
}

var (
	errRejectedInstaller = errors.New("staged update verification failed")
	// These failures happen after the helper has acknowledged readiness.
	// The original desktop process is gone and cannot report them.
	ErrSetupFailed     = errors.New("setup failed")
	ErrShutdownTimeout = errors.New("timed out waiting for desktop shutdown")
	ErrRelaunchFailed  = errors.New("could not restart Ollama")
)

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
	if err := VerifyDownload(stage.path()); err != nil {
		return false, fmt.Errorf("%w: %w", errRejectedInstaller, err)
	}
	if err := inno.CheckRunning(); err != nil {
		return false, err
	}
	if !interactive && !u.automaticUpdatesEnabled() {
		return false, errAutomaticUpdatesDisabled
	}
	cmd := inno.Command(stage.path(), UpgradeLogFile, interactive)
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

	slog.Info("starting installer", "version", stage.UpdateVersion, "log", UpgradeLogFile)
	return true, inno.Run(cmd)
}

func finishInstall(stage *stagedUpdate, result error, beforeRelaunch func(error), relaunch func() error) error {
	if result == nil {
		slog.Info("installation completed", "exit", 0)
		if err := os.WriteFile(UpgradeMarkerFile, nil, 0o600); err != nil {
			slog.Warn("write upgrade marker", "error", err)
		}
		stage.discard()
	} else {
		if err := inno.CheckRunning(); err != nil {
			// Another installer owns relaunch.
			return result
		}
		if !errors.Is(result, ErrShutdownTimeout) {
			result = errors.Join(ErrSetupFailed, result)
		}
		if beforeRelaunch != nil {
			beforeRelaunch(result)
		}
	}
	if err := relaunch(); err != nil {
		if result == nil {
			// Leave the next explicit launch visible.
			_ = os.Remove(UpgradeMarkerFile)
		}
		return errors.Join(ErrRelaunchFailed, result, err)
	}
	return result
}
