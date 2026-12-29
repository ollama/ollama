//go:build windows

package updater

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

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
	oldUpdateStageDir := UpdateStageDir
	oldRunningInstaller := runningInstaller
	oldUpgradeLogFile := UpgradeLogFile
	oldUpgradeMarkerFile := UpgradeMarkerFile
	oldVerifyDownload := VerifyDownload
	defer func() {
		UpdateStageDir = oldUpdateStageDir
		runningInstaller = oldRunningInstaller
		UpgradeLogFile = oldUpgradeLogFile
		UpgradeMarkerFile = oldUpgradeMarkerFile
		VerifyDownload = oldVerifyDownload
	}()

	t.Setenv("LOCALAPPDATA", t.TempDir())
	UpdateStageDir = t.TempDir()
	runDir := t.TempDir()
	runningInstaller = filepath.Join(runDir, "OllamaSetup.exe")
	UpgradeLogFile = filepath.Join(runDir, "upgrade.log")
	UpgradeMarkerFile = filepath.Join(runDir, "upgraded")
	VerifyDownload = verifyDownload

	bundle := filepath.Join(UpdateStageDir, "update-1", "OllamaSetup.exe")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle, []byte("not a signed installer"), 0o755); err != nil {
		t.Fatal(err)
	}

	publishFixture(t, bundle)
	_, err := preferenceUpdater(t, true).InstallAtStartup(false)
	if err == nil || !strings.Contains(err.Error(), "signature verification failed") {
		t.Fatalf("expected signature verification failure, got %v", err)
	}
	if _, err := os.Stat(runningInstaller); !os.IsNotExist(err) {
		t.Fatalf("unsigned installer was moved before verification failed: %v", err)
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
