//go:build windows

package updater

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"golang.org/x/sys/windows"
)

func TestVerifyDownloadRejectsUnsignedWindowsInstaller(t *testing.T) {
	oldUpdateStageDir := UpdateStageDir
	defer func() {
		UpdateStageDir = oldUpdateStageDir
	}()

	t.Setenv("LOCALAPPDATA", t.TempDir())
	UpdateStageDir = t.TempDir()
	bundle := filepath.Join(UpdateStageDir, "update-1", "OllamaSetup.exe")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle, []byte("not a signed installer"), 0o755); err != nil {
		t.Fatal(err)
	}

	err := verifyDownload(bundle)
	if err == nil || !strings.Contains(err.Error(), "signature verification failed") {
		t.Fatalf("expected signature verification failure, got %v", err)
	}
}

func TestDoUpgradeAtStartupRejectsUnsignedWindowsInstaller(t *testing.T) {
	setupUpdateTest(t)
	bundle := filepath.Join(UpdateStageDir, "update-1", "OllamaSetup.exe")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle, []byte("not a signed installer"), 0o755); err != nil {
		t.Fatal(err)
	}

	publishFixture(t, bundle)
	err := preferenceUpdater(t, true).installPending(false)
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
		windows.ERROR_SHARING_VIOLATION,
		windows.ERROR_LOCK_VIOLATION,
	} {
		if !isTransientWindowsVerifyError(err) {
			t.Errorf("expected %v to be transient", err)
		}
	}
	if isTransientWindowsVerifyError(syscall.Errno(0x800B0100)) {
		t.Error("TRUST_E_NOSIGNATURE should not be treated as transient")
	}
}

func TestFinishInstall(t *testing.T) {
	for _, outcome := range []string{"success", "setup error", "relaunch error"} {
		t.Run(outcome, func(t *testing.T) {
			setupUpdateTest(t)
			oldMarker := UpgradeMarkerFile
			t.Cleanup(func() { UpgradeMarkerFile = oldMarker })
			UpgradeMarkerFile = filepath.Join(t.TempDir(), "upgraded")
			path := filepath.Join(UpdateStageDir, "update-1", Installer)
			if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte("installer"), 0o600); err != nil {
				t.Fatal(err)
			}
			publishFixture(t, path)

			var result error
			if outcome == "setup error" {
				result = errors.New("exit status 4")
			}
			relaunched := false
			err := finishInstall(mustPending(t), result, func() error {
				relaunched = true
				if _, err := os.Stat(UpgradeMarkerFile); (err == nil) != (result == nil) {
					t.Fatalf("success marker: %v, setup result: %v", err, result)
				}
				if outcome == "relaunch error" {
					return errors.New("launch failed")
				}
				return nil
			})
			if errors.Is(err, ErrSetupFailed) != (outcome == "setup error") || errors.Is(err, ErrRelaunchFailed) != (outcome == "relaunch error") {
				t.Fatalf("unexpected result for %s: %v", outcome, err)
			}
			if _, markerErr := os.Stat(UpgradeMarkerFile); (markerErr == nil) != (outcome == "success") {
				t.Fatalf("unexpected upgrade marker after %s: %v", outcome, markerErr)
			}
			if !relaunched || (err == nil) != (outcome == "success") || IsUpdatePending() != (result != nil) {
				t.Fatalf("relaunched=%v, pending=%v, error=%v", relaunched, IsUpdatePending(), err)
			}
		})
	}
}

func TestCleanupRunningInstaller(t *testing.T) {
	setupUpdateTest(t)
	path := filepath.Join(filepath.Dir(UpdateStageDir), Installer)
	if err := os.WriteFile(path, []byte("setup"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Hold the file open without delete sharing, as a running Setup would.
	setup, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer setup.Close()
	synctest.Test(t, func(t *testing.T) {
		go cleanupInstallFiles(t.Context())
		synctest.Wait()
		if _, err := os.Stat(path); err != nil {
			t.Fatal(err)
		}
		if err := setup.Close(); err != nil {
			t.Fatal(err)
		}
		time.Sleep(5 * time.Second)
		synctest.Wait()
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("previous installer still present after Setup exited: %v", err)
		}
	})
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
	for _, reply := range []string{"eof", "verification failed", "ready"} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestHelperAcknowledgment$")
		cmd.Env = append(os.Environ(), "OLLAMA_TEST_HELPER_REPLY="+reply)
		if err := new(Updater).startHelper(cmd, time.Minute, true); (err == nil) != (reply == "ready") {
			t.Errorf("reply=%s, err=%v", reply, err)
		}
	}
	if err := new(Updater).startHelper(exec.Command(filepath.Join(t.TempDir(), "missing.exe")), time.Minute, false); err == nil {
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
	if err := u.startHelper(cmd, time.Minute, false); !errors.Is(err, errWindowOpened) {
		t.Fatalf("startup handed off despite window opening: %v", err)
	}
	if cmd.ProcessState == nil || cmd.ProcessState.Success() {
		t.Fatal("deferred helper was not stopped and reaped")
	}
	manual := exec.Command(os.Args[0], "-test.run=^TestHelperAcknowledgment$")
	manual.Env = append(os.Environ(), "OLLAMA_TEST_HELPER_REPLY=ready")
	if err := u.startHelper(manual, time.Minute, true); err != nil {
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
	if err := new(Updater).startHelper(cmd, 100*time.Millisecond, false); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected helper timeout, got %v", err)
	}
	if cmd.ProcessState == nil || cmd.ProcessState.Success() {
		t.Fatal("timed out helper was not terminated and reaped")
	}
}
