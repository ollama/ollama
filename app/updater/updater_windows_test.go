//go:build windows

package updater

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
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
	path := setup.Name()
	synctest.Test(t, func(t *testing.T) {
		go u.cleanupInstallFiles(t.Context())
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
			t.Fatalf("previous installer file %s still present after exit: %v", path, err)
		}
	})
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
