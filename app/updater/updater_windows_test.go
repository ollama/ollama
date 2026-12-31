//go:build windows

package updater

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"golang.org/x/sys/windows"
)

func TestVerifyDownloadRejectsUnsignedWindowsInstaller(t *testing.T) {
	u := testUpdater(t)
	bundle := filepath.Join(u.stageDir, "update-1", "OllamaSetup.exe")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle, []byte("not a signed installer"), 0o755); err != nil {
		t.Fatal(err)
	}

	err := u.verifyDownload(t.Context(), bundle)
	if err == nil || !strings.Contains(err.Error(), "signature verification failed") {
		t.Fatalf("expected signature verification failure, got %v", err)
	}
}

func TestInstallAtStartupRejectsUnsignedWindowsInstaller(t *testing.T) {
	u := testUpdater(t)
	bundle := filepath.Join(u.stageDir, "update-1", "OllamaSetup.exe")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle, []byte("not a signed installer"), 0o755); err != nil {
		t.Fatal(err)
	}

	publishFixture(t, u, bundle)
	err := u.installPending(&installRequest{})
	if err == nil || !strings.Contains(err.Error(), "signature verification failed") {
		t.Fatalf("expected signature verification failure, got %v", err)
	}
	if _, err := os.Stat(bundle); !os.IsNotExist(err) {
		t.Fatalf("unsigned staged installer was not removed after verification failure: %v", err)
	}
}

func TestTransientWindowsVerifyErrors(t *testing.T) {
	for _, err := range []error{
		syscall.Errno(0x80092012),
		syscall.Errno(0x80092013),
		syscall.Errno(0x800B010E),
	} {
		if !isTransientWindowsVerifyError(err) {
			t.Errorf("expected %v to be transient", err)
		}
	}
	if isTransientWindowsVerifyError(syscall.Errno(0x800B0100)) {
		t.Error("TRUST_E_NOSIGNATURE should not be treated as transient")
	}
}

// Lock the download for real: Windows has its own error for a locked file.
func TestLockedDownloadRetries(t *testing.T) {
	u := testUpdater(t)
	gets := 0
	u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		resp := response(200, "not a signed installer")
		resp.Header.Set("ETag", `"same"`)
		return resp, nil
	})
	locked := true
	u.verify = func(ctx context.Context, path string) error {
		if locked {
			name, err := windows.UTF16PtrFromString(path)
			if err != nil {
				return err
			}
			h, err := windows.CreateFile(name, windows.GENERIC_READ, 0, nil, windows.OPEN_EXISTING, 0, 0)
			if err != nil {
				return err
			}
			defer windows.CloseHandle(h)
		}
		return u.verifyDownload(ctx, path)
	}
	for want := 1; want <= 2; want++ {
		err := u.Download(t.Context(), testRelease())
		if !errors.Is(err, errTransientVerify) || !errors.Is(err, windows.ERROR_SHARING_VIOLATION) || gets != want {
			t.Fatalf("locked check %d: gets=%d err=%v", want, gets, err)
		}
	}
	// Once the lock is gone, the bad signature is remembered.
	locked = false
	for range 2 {
		err := u.Download(t.Context(), testRelease())
		if err == nil || errors.Is(err, errTransientVerify) || gets != 3 {
			t.Fatalf("unlocked check: gets=%d err=%v", gets, err)
		}
	}
}

func TestTransientVerifyKeepsStageOnInstall(t *testing.T) {
	u := testUpdater(t)
	bundle := filepath.Join(u.stageDir, "update-1", "OllamaSetup.exe")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle, []byte("signed installer"), 0o755); err != nil {
		t.Fatal(err)
	}
	publishFixture(t, u, bundle)

	u.verify = func(context.Context, string) error {
		return fmt.Errorf("signature verification failed: %w: revocation offline", errTransientVerify)
	}
	err := u.installPending(&installRequest{})
	if !errors.Is(err, errTransientVerify) {
		t.Fatalf("expected transient verify error, got %v", err)
	}
	if errors.Is(err, errRejectedInstaller) {
		t.Fatalf("transient verify error wrapped as permanent rejection: %v", err)
	}
	if _, statErr := os.Stat(bundle); statErr != nil {
		t.Fatalf("transient verification failure discarded staged installer: %v", statErr)
	}
	if !hasPending(t, u) {
		t.Fatal("transient verification failure discarded ready.json")
	}
}

func TestWaitForRelaunch(t *testing.T) {
	t.Run("ready", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			start := time.Now()
			err := waitForRelaunchLoop(5*time.Second, 50*time.Millisecond, 200*time.Millisecond, func() relaunchState {
				switch {
				case time.Since(start) >= 150*time.Millisecond:
					return relaunchReady
				case time.Since(start) >= 100*time.Millisecond:
					return relaunchSettling
				default:
					return relaunchPending
				}
			}, func() (bool, uint32) { return false, 0 })
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got := time.Since(start); got != 150*time.Millisecond {
				t.Fatalf("waited %v, want 150ms", got)
			}
		})
	})
	t.Run("settling completes without focus", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			start := time.Now()
			err := waitForRelaunchLoop(5*time.Second, 50*time.Millisecond, 200*time.Millisecond, func() relaunchState {
				if time.Since(start) >= 100*time.Millisecond {
					return relaunchSettling
				}
				return relaunchPending
			}, func() (bool, uint32) { return false, 0 })
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got := time.Since(start); got != 300*time.Millisecond {
				t.Fatalf("waited %v, want 300ms", got)
			}
		})
	})
	t.Run("early exit fails", func(t *testing.T) {
		// A clean exit means another copy is running, so nobody took over.
		for _, code := range []uint32{0, 1} {
			synctest.Test(t, func(t *testing.T) {
				start := time.Now()
				err := waitForRelaunchLoop(5*time.Second, 50*time.Millisecond, 200*time.Millisecond, func() relaunchState {
					return relaunchPending
				}, func() (bool, uint32) {
					return time.Since(start) >= 100*time.Millisecond, code
				})
				if !errors.Is(err, errRelaunchExited) {
					t.Fatalf("exit %d: expected errRelaunchExited, got %v", code, err)
				}
			})
		}
	})
	t.Run("timeout succeeds while running", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			start := time.Now()
			err := waitForRelaunchLoop(time.Second, 50*time.Millisecond, 200*time.Millisecond, func() relaunchState {
				return relaunchPending
			}, func() (bool, uint32) {
				return false, 0
			})
			if err != nil {
				t.Fatalf("unexpected error on timeout: %v", err)
			}
			if got := time.Since(start); got != time.Second {
				t.Fatalf("waited %v, want 1s", got)
			}
		})
	})
}

func TestInstallWaitTimeout(t *testing.T) {
	guard, err := acquireInstallMutex()
	if err != nil {
		t.Fatal(err)
	}
	defer guard.Close()

	// Poll the held mutex without waiting out the five-minute startup limit.
	if err := waitForInstall(0); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("launch during update: %v, want deadline exceeded", err)
	}
	guard.Close()
	if err := waitForInstall(0); err != nil {
		t.Fatalf("launch after update: %v", err)
	}
}

func TestInstallMutexAndWait(t *testing.T) {
	guard, err := acquireInstallMutex()
	if err != nil {
		t.Fatal(err)
	}
	defer guard.Close()

	// The helper's own relaunched child must bypass the mutex.
	t.Setenv(updateRelaunchEnv, "1")
	if err := WaitForInstall(); err != nil {
		t.Fatal(err)
	}
	if os.Getenv(updateRelaunchEnv) != "" {
		t.Fatal("relaunch bypass did not consume env")
	}

	// Concurrent launches wait until the install mutex is released.
	done := make(chan error, 1)
	go func() { done <- WaitForInstall() }()
	time.Sleep(50 * time.Millisecond)
	select {
	case <-done:
		t.Fatal("WaitForInstall returned while install mutex was still held")
	default:
	}
	guard.Close()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("WaitForInstall did not unblock after install mutex closed")
	}
}

func stageTestInstaller(t *testing.T, u *Updater) {
	t.Helper()
	path := filepath.Join(u.stageDir, "update-1", installerName)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("installer"), 0o600); err != nil {
		t.Fatal(err)
	}
	publishFixture(t, u, path)
}

func TestHelperProgress(t *testing.T) {
	for _, tt := range []struct {
		name                string
		interactive, window bool
	}{
		{"login", false, false},
		{"manual", true, true},
		{"window unavailable", true, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			u := testUpdater(t)
			stageTestInstaller(t, u)
			req := &installRequest{interactive: tt.interactive}
			opened, closed := false, false
			u.verify = func(context.Context, string) error {
				if req.showingProgress != tt.window || closed {
					t.Fatal("wrong progress state during verification")
				}
				return errors.New("verification failed")
			}
			err := u.installWithProgress(req, func() func() {
				opened = true
				if !tt.window {
					return nil
				}
				return func() { closed = true }
			})
			if !errors.Is(err, errRejectedInstaller) || opened != tt.interactive || closed != tt.window || req.showingProgress {
				t.Fatalf("opened=%v closed=%v showing=%v err=%v", opened, closed, req.showingProgress, err)
			}
		})
	}
}

func TestRestartedAppReportsFailure(t *testing.T) {
	setup := errors.New("exit status 4")
	for _, tt := range []struct {
		name        string
		interactive bool
		result      error
		want        error
	}{
		{"manual success", true, nil, nil},
		{"manual setup failure", true, setup, ErrSetupFailed},
		{"manual shutdown timeout", true, fmt.Errorf("%w: %w", ErrShutdownTimeout, setup), ErrShutdownTimeout},
		{"login setup failure", false, setup, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv(updateRelaunchEnv, "")
			t.Setenv(installErrorEnv, "")
			for _, env := range relaunchEnv(tt.interactive, tt.result) {
				name, value, _ := strings.Cut(env, "=")
				t.Setenv(name, value)
			}
			if os.Getenv(updateRelaunchEnv) == "" {
				t.Fatal("restarted app would wait for its own update")
			}
			if err := TakeInstallError(); err != tt.want {
				t.Fatalf("reported %v, want %v", err, tt.want)
			}
			// The next update must not inherit this one's failure.
			if _, ok := os.LookupEnv(installErrorEnv); ok {
				t.Fatal("failure outlived the launch that reports it")
			}
		})
	}
}

func TestRestartFocus(t *testing.T) {
	helper := windows.GetCurrentProcessId()
	const state = `{"Page":"chat/second"}`
	for _, tt := range []struct {
		name       string
		reopen     string
		progress   bool
		foreground uint32
		want       bool
	}{
		{"active dialog", state, true, helper, true},
		{"switched away", state, true, helper + 1, false},
		{"no foreground", state, true, 0, false},
		{"tray only", "", true, helper, false},
		{"no dialog", state, false, helper, false},
		{"login", "", false, helper, false},
	} {
		req := installRequest{reopen: tt.reopen, showingProgress: tt.progress}
		if got := req.shouldPassFocus(tt.foreground); got != tt.want {
			t.Errorf("%s: pass focus = %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestRestartCommand(t *testing.T) {
	const app = `D:\Custom Folder\ollama app.exe`
	const state = `{"Page":"chat/second"}`
	t.Setenv(RestartWindowEnv, state)
	if TakeRestartWindow() != state || TakeRestartWindow() != "" {
		t.Fatal("restart state must only survive one handoff")
	}
	for _, reopen := range []string{"", state} {
		cmd := restartCommand(app, reopen, relaunchEnv(true, nil))
		if cmd.Path != app || cmd.Dir != filepath.Dir(app) || !slices.Contains(cmd.Args, "--fast-startup") {
			t.Fatalf("wrong restart command: %v", cmd.Args)
		}
		if slices.Contains(cmd.Args, "hidden") != (reopen == "") {
			t.Fatalf("wrong visibility for %q: %v", reopen, cmd.Args)
		}
		if !slices.Contains(cmd.Environ(), updateRelaunchEnv+"=1") {
			t.Fatal("relaunch command must bypass the in-progress install mutex")
		}
		if slices.Contains(cmd.Environ(), RestartWindowEnv+"="+state) != (reopen != "") || strings.Contains(cmd.String(), "chat/") {
			t.Fatal("restart state should only be in the foreground child's environment")
		}
	}
}

func TestFinishInstall(t *testing.T) {
	for _, outcome := range []string{"success", "setup error", "shutdown timeout", "relaunch error"} {
		t.Run(outcome, func(t *testing.T) {
			u := testUpdater(t)
			stageTestInstaller(t, u)

			var result error
			switch outcome {
			case "setup error":
				result = errors.New("exit status 4")
			case "shutdown timeout":
				result = ErrShutdownTimeout
			}
			relaunched := false
			err := u.finishInstall(mustPending(t, u), result, func() error {
				relaunched = true
				if _, err := os.Stat(u.markerFile()); (err == nil) != (result == nil) {
					t.Fatalf("success marker: %v, setup result: %v", err, result)
				}
				if outcome == "relaunch error" {
					return errors.New("launch failed")
				}
				return nil
			})
			if errors.Is(err, ErrSetupFailed) != (outcome == "setup error") ||
				errors.Is(err, ErrShutdownTimeout) != (outcome == "shutdown timeout") ||
				errors.Is(err, ErrRelaunchFailed) != (outcome == "relaunch error") {
				t.Fatalf("unexpected result for %s: %v", outcome, err)
			}
			if _, markerErr := os.Stat(u.markerFile()); (markerErr == nil) != (outcome == "success") {
				t.Fatalf("unexpected upgrade marker after %s: %v", outcome, markerErr)
			}
			if !relaunched || (err == nil) != (outcome == "success") || hasPending(t, u) != (result != nil) {
				t.Fatalf("relaunched=%v, pending=%v, error=%v", relaunched, hasPending(t, u), err)
			}
		})
	}
}

// Keep Setup open without delete sharing, as a running installer would.
func runningInstaller(t *testing.T, u *Updater) *os.File {
	t.Helper()
	path := filepath.Join(filepath.Dir(u.stageDir), installerName)
	if err := os.WriteFile(path, []byte("setup"), 0o600); err != nil {
		t.Fatal(err)
	}
	setup, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { setup.Close() })
	return setup
}

func TestCleanupRunningInstaller(t *testing.T) {
	u := testUpdater(t)
	setup := runningInstaller(t, u)
	legacy := setup.Name()
	helper := filepath.Join(u.stageDir, helperName)
	if err := os.WriteFile(helper, []byte("helper"), 0o600); err != nil {
		t.Fatal(err)
	}
	helperFile, err := os.Open(helper)
	if err != nil {
		t.Fatal(err)
	}
	defer helperFile.Close()
	synctest.Test(t, func(t *testing.T) {
		go u.cleanupInstallFiles(t.Context())
		synctest.Wait()
		for _, path := range []string{legacy, helper} {
			if _, err := os.Stat(path); err != nil {
				t.Fatal(err)
			}
		}
		if err := setup.Close(); err != nil {
			t.Fatal(err)
		}
		if err := helperFile.Close(); err != nil {
			t.Fatal(err)
		}
		time.Sleep(5 * time.Second)
		synctest.Wait()
		for _, path := range []string{legacy, helper} {
			if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("previous installer file %s still present after exit: %v", path, err)
			}
		}
	})
}

func TestPrepareInstall(t *testing.T) {
	u := testUpdater(t)
	helper := filepath.Join(u.stageDir, helperName)
	// An earlier version's helper must not be used.
	if err := os.WriteFile(helper, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	u.PrepareInstall()
	prepared, err := os.Stat(helper)
	if err != nil || prepared.Size() < 1000 {
		t.Fatalf("helper not copied: %v", err)
	}
	// Starting the update, and cleaning up after the last one, leave it alone.
	u.cleanupInstallFiles(t.Context())
	if path, err := u.prepareHelper(); err != nil || path != helper {
		t.Fatalf("prepared %q: %v", path, err)
	}
	if again, err := os.Stat(helper); err != nil || !os.SameFile(prepared, again) {
		t.Fatalf("helper was copied again: %v", err)
	}
	// Copy it again if something removed it.
	if err := os.Remove(helper); err != nil {
		t.Fatal(err)
	}
	if _, err := u.prepareHelper(); err != nil {
		t.Fatal(err)
	}
	if again, err := os.Stat(helper); err != nil || again.Size() != prepared.Size() {
		t.Fatalf("missing helper wasn't replaced: %v", err)
	}
}

func TestCleanupLockedInstallerOnNextLaunch(t *testing.T) {
	for _, when := range []string{"app quit", "retry limit"} {
		t.Run(when, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				u := testUpdater(t)
				setup := runningInstaller(t, u)
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				start := time.Now()
				done := make(chan struct{})
				go func() {
					defer close(done)
					u.cleanupInstallFiles(ctx)
				}()
				synctest.Wait()
				want := 50 * time.Second
				if when == "app quit" {
					cancel()
					want = 0
				}
				<-done
				if elapsed := time.Since(start); elapsed != want {
					t.Fatalf("cleanup took %v, want %v", elapsed, want)
				}
				if err := setup.Close(); err != nil {
					t.Fatal(err)
				}
				if _, err := os.Stat(setup.Name()); err != nil {
					t.Fatal(err)
				}
				restarted := testUpdater(t)
				restarted.stageDir = u.stageDir
				restarted.cleanupInstallFiles(t.Context())
				if _, err := os.Stat(setup.Name()); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("installer after restart: %v", err)
				}
			})
		})
	}
}

func TestHelperAcknowledgment(t *testing.T) {
	if reply := os.Getenv("OLLAMA_TEST_HELPER_REPLY"); reply != "" {
		switch reply {
		case "waiting":
			fmt.Fprintln(os.Stdout, "ready")
			_, _ = os.Stdin.Read(make([]byte, 1))
		case "hang":
			// The parent keeps stdin open. Only the handshake timeout can stop us.
			_, _ = os.Stdin.Read(make([]byte, 1))
		case "eof":
		default:
			fmt.Fprintln(os.Stdout, reply)
		}
		os.Exit(0)
	}
	for _, tt := range []struct {
		reply           string
		ready, progress bool
	}{
		{"eof", false, false},
		{"verification failed", false, false},
		{"ready", true, false},
		{"progress", false, true},
		{"progress\nverification failed", false, true},
		{"progress\nready", true, true},
	} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestHelperAcknowledgment$")
		cmd.Env = append(os.Environ(), "OLLAMA_TEST_HELPER_REPLY="+tt.reply)
		progress := false
		err := new(Updater).startHelper(cmd, time.Minute, true, func() { progress = true })
		if (err == nil) != tt.ready || progress != tt.progress {
			t.Errorf("reply=%q, progress=%v, err=%v", tt.reply, progress, err)
		}
	}
	if err := new(Updater).startHelper(exec.Command(filepath.Join(t.TempDir(), "missing.exe")), time.Minute, false, nil); err == nil {
		t.Fatal("missing helper permitted shutdown")
	}
}

func TestHelperDefersToWindow(t *testing.T) {
	u := new(Updater)
	u.WindowOpening()
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperAcknowledgment$")
	cmd.Env = append(os.Environ(), "OLLAMA_TEST_HELPER_REPLY=waiting")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	if err := u.startHelper(cmd, time.Minute, false, nil); !errors.Is(err, errWindowOpened) {
		t.Fatalf("startup handed off despite window opening: %v", err)
	}
	if cmd.ProcessState == nil || cmd.ProcessState.Success() {
		t.Fatal("deferred helper was not stopped and reaped")
	}
	manual := exec.Command(os.Args[0], "-test.run=^TestHelperAcknowledgment$")
	manual.Env = append(os.Environ(), "OLLAMA_TEST_HELPER_REPLY=ready")
	if err := u.startHelper(manual, time.Minute, true, nil); err != nil {
		t.Fatalf("manual handoff failed: %v", err)
	}
}

func TestHelperTimeout(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperAcknowledgment$")
	cmd.Env = append(os.Environ(), "OLLAMA_TEST_HELPER_REPLY=hang")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	if err := new(Updater).startHelper(cmd, 100*time.Millisecond, false, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected helper timeout, got %v", err)
	}
	if cmd.ProcessState == nil || cmd.ProcessState.Success() {
		t.Fatal("timed out helper was not terminated and reaped")
	}
}
