package updater

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Cocoa -framework Security -framework ServiceManagement
// #include "updater_darwin.h"
// typedef const char cchar_t;
import "C"

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/ollama/ollama/app/internal/macupdate"
	"golang.org/x/sys/unix"
)

var (
	appBackupDir   string
	SystemWidePath = macupdate.SystemWidePath
)

// ErrUpdateObsolete means the installed copy changed or already includes this update.
var ErrUpdateObsolete = errors.New("this update no longer applies to the installed app")

var errInvalidBundle = macupdate.ErrInvalidBundle

func mapBundleError(err error) error {
	if errors.Is(err, macupdate.ErrObsolete) {
		return ErrUpdateObsolete
	}
	return err
}

var BundlePath = func() string {
	if bundle := alreadyMoved(); bundle != "" {
		return bundle
	}

	exe, err := os.Executable()
	if err != nil {
		return ""
	}

	// Make sure we're in a proper macOS app bundle structure (Contents/MacOS)
	if filepath.Base(filepath.Dir(exe)) != "MacOS" ||
		filepath.Base(filepath.Dir(filepath.Dir(exe))) != "Contents" {
		return ""
	}

	return filepath.Dir(filepath.Dir(filepath.Dir(exe)))
}()

// Remember the resolved directory before a manual install can replace it.
var runningBundle, _ = os.Stat(BundlePath)

func init() {
	VerifyDownload = verifyDownload
	Installer = "Ollama-darwin.zip"
	home, err := os.UserHomeDir()
	if err != nil {
		panic(err)
	}

	var uts unix.Utsname
	if err := unix.Uname(&uts); err == nil {
		sysname := unix.ByteSliceToString(uts.Sysname[:])
		release := unix.ByteSliceToString(uts.Release[:])
		UserAgentOS = fmt.Sprintf("%s/%s", sysname, release)
	} else {
		slog.Warn("unable to determine OS version", "error", err)
		UserAgentOS = "Darwin"
	}

	// TODO handle failure modes here, and developer mode better...

	// Executable = Ollama.app/Contents/MacOS/Ollama

	UpgradeLogFile = filepath.Join(home, ".ollama", "logs", "upgrade.log")

	cacheDir, err := os.UserCacheDir()
	if err != nil {
		slog.Warn("unable to determine user cache dir, falling back to tmpdir", "error", err)
		cacheDir = os.TempDir()
	}
	appDataDir := filepath.Join(cacheDir, "ollama")
	UpgradeMarkerFile = filepath.Join(appDataDir, "upgraded")
	appBackupDir = filepath.Join(appDataDir, "backup")
	UpdateStageDir = filepath.Join(appDataDir, "updates")
}

func DoUpgrade(interactive bool) error {
	bundle := getStagedUpdate()
	if bundle == "" {
		return errors.New("failed to lookup downloads")
	}
	if err := installBundle(bundle, BundlePath, interactive, macupdate.Verify); err != nil {
		if errors.Is(err, errInvalidBundle) || errors.Is(err, ErrUpdateObsolete) {
			_ = os.Remove(bundle)
		}
		return err
	}
	if err := os.WriteFile(UpgradeMarkerFile, nil, 0o600); err != nil {
		slog.Warn("unable to create marker file", "file", UpgradeMarkerFile, "error", err)
	}
	cleanupOldDownloads(UpdateStageDir)
	return nil
}

func installBundle(archive, installed string, interactive bool, verify func(string) error) error {
	installed, err := macupdate.ResolveBundlePath(installed)
	if err != nil {
		return err
	}

	original, err := os.Lstat(installed)
	if err != nil || !original.IsDir() {
		return fmt.Errorf("invalid installation path %s", installed)
	}
	if runningBundle != nil && !os.SameFile(runningBundle, original) {
		return ErrUpdateObsolete
	}
	file, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer file.Close()

	if installed == SystemWidePath && original.Sys().(*syscall.Stat_t).Uid != uint32(os.Geteuid()) {
		// Only the installer can preserve the owner of a managed copy.
		err = os.ErrPermission
	} else {
		err = mapBundleError(macupdate.WithPreparedBundle(file, installed, verify, func(candidate string) error {
			// A writable parent can allow a swap even when cleanup would fail.
			if err := unix.Access(filepath.Join(installed, "Contents"), unix.W_OK); errors.Is(err, os.ErrPermission) {
				return err
			}
			return macupdate.Swap(candidate, installed, original)
		}))
	}
	if mayAuthorizeReplacement(installed, interactive, err) {
		return requestAuthorizedInstall(file, original, submitUpdateHelper)
	}
	return err
}

func cleanupInstallFiles() {
	macupdate.CleanupBundleDirs(BundlePath)
}

func mayAuthorizeReplacement(installed string, interactive bool, err error) bool {
	return interactive && installed == SystemWidePath && errors.Is(err, os.ErrPermission) && !errors.Is(err, errInvalidBundle)
}

func DoPostUpgradeCleanup() error {
	slog.Debug("post upgrade cleanup", "backup", appBackupDir)
	err := os.RemoveAll(appBackupDir)
	if err != nil {
		return err
	}
	slog.Debug("post upgrade cleanup", "old", UpgradeMarkerFile)
	return os.Remove(UpgradeMarkerFile)
}

func verifyDownload() error {
	bundle := getStagedUpdate()
	if bundle == "" {
		return errors.New("failed to lookup downloads")
	}
	dir, err := os.MkdirTemp("", "ollama_update_verify")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	if err := mapBundleError(macupdate.ExtractAndVerify(context.Background(), bundle, dir, macupdate.Verify)); err != nil {
		return err
	}
	if BundlePath != "" {
		return mapBundleError(macupdate.CheckVersion(filepath.Join(dir, macupdate.ArchiveRoot), BundlePath))
	}
	return nil
}

func DoUpgradeAtStartup() error {
	return DoUpgrade(false)
}

func getStagedUpdate() string {
	files, err := filepath.Glob(filepath.Join(UpdateStageDir, "*", "*.zip"))
	if err != nil {
		slog.Debug("failed to lookup downloads", "error", err)
		return ""
	}
	if len(files) == 0 {
		return ""
	} else if len(files) > 1 {
		// Shouldn't happen
		slog.Warn("multiple update downloads found, using first one", "bundles", files)
	}
	return files[0]
}

func IsUpdatePending() bool {
	return getStagedUpdate() != ""
}

//export verifySystemBundleForHelper
func verifySystemBundleForHelper(path *C.cchar_t) C.OSStatus {
	return C.OSStatus(macupdate.VerifyStatus(C.GoString(path)))
}

//export goLogInfo
func goLogInfo(msg *C.cchar_t) {
	slog.Info(C.GoString(msg))
}

//export goLogDebug
func goLogDebug(msg *C.cchar_t) {
	slog.Debug(C.GoString(msg))
}

func alreadyMoved() string {
	// Respect users intent if they chose "keep" vs. "replace" when dragging to Applications
	installedAppPaths, err := filepath.Glob(filepath.Join(
		strings.TrimSuffix(SystemWidePath, filepath.Ext(SystemWidePath))+"*"+filepath.Ext(SystemWidePath),
		"Contents", "MacOS", "Ollama"))
	if err != nil {
		slog.Warn("failed to lookup installed app paths", "error", err)
		return ""
	}
	exe, err := os.Executable()
	if err != nil {
		slog.Warn("failed to resolve executable", "error", err)
		return ""
	}
	self, err := os.Stat(exe)
	if err != nil {
		slog.Warn("failed to stat running executable", "path", exe, "error", err)
		return ""
	}

	for _, installedAppPath := range installedAppPaths {
		app, err := os.Stat(installedAppPath)
		if err != nil {
			slog.Debug("failed to stat installed app path", "path", installedAppPath, "error", err)
			continue
		}

		bundle := filepath.Dir(filepath.Dir(filepath.Dir(installedAppPath)))
		if os.SameFile(self, app) {
			return bundle
		}

		// App Translocation preserves the inode but changes the device ID.
		// Inodes can repeat on unrelated volumes, so check the mount source.
		if self.Sys().(*syscall.Stat_t).Ino != app.Sys().(*syscall.Stat_t).Ino {
			continue
		}
		var mount unix.Statfs_t
		if unix.Statfs(exe, &mount) == nil && translocatedFrom(exe, bundle, &mount) {
			return bundle
		}
	}
	return ""
}

// TranslocatedSource returns the original bundle path when bundle is running
// from a read-only macOS App Translocation nullfs mount.
func TranslocatedSource(bundle string, mount *unix.Statfs_t) (string, bool) {
	if mount.Flags&unix.MNT_RDONLY == 0 ||
		unix.ByteSliceToString(mount.Fstypename[:]) != "nullfs" {
		return "", false
	}
	root := unix.ByteSliceToString(mount.Mntonname[:])
	source := unix.ByteSliceToString(mount.Mntfromname[:])
	if filepath.Base(filepath.Dir(root)) != "AppTranslocation" ||
		!filepath.IsAbs(source) ||
		bundle != filepath.Join(root, "d", filepath.Base(source)) {
		return "", false
	}
	return source, true
}

func translocatedFrom(exe, bundle string, mount *unix.Statfs_t) bool {
	running := filepath.Dir(filepath.Dir(filepath.Dir(exe)))
	source, ok := TranslocatedSource(running, mount)
	return ok && source == bundle &&
		exe == filepath.Join(running, "Contents", "MacOS", "Ollama")
}
