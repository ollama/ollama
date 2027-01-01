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
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/ollama/ollama/app/internal/macupdate"
	"golang.org/x/sys/unix"
)

const (
	SystemWidePath = macupdate.SystemWidePath
	installerName  = "Ollama-darwin.zip"
)

var errInvalidBundle = macupdate.ErrInvalidBundle

// The Mac swaps bundles atomically and doesn't need a separate Setup process.
func WaitForInstall() error { return nil }

type installRequest struct {
	interactive bool
}

func mapBundleError(err error) error {
	if errors.Is(err, macupdate.ErrObsolete) {
		return ErrUpdateObsolete
	}
	return err
}

type paths struct {
	stageDir      string
	bundlePath    string
	runningBundle os.FileInfo
}

func defaultPaths() paths {
	cache, err := os.UserCacheDir()
	if err != nil {
		slog.Warn("unable to determine user cache dir, falling back to tmpdir", "error", err)
		cache = os.TempDir()
	}
	bundle := findBundle()
	// Remember the resolved directory before a manual install can replace it.
	original, _ := os.Stat(bundle)
	return paths{stageDir: filepath.Join(cache, "ollama", "updates"), bundlePath: bundle, runningBundle: original}
}

func (u *Updater) BundlePath() string { return u.bundlePath }

// RelaunchFailed keeps this copy usable and the next explicit launch visible.
func (u *Updater) RelaunchFailed() {
	u.AfterUpgrade()
	u.startup.CompareAndSwap(startupRestarting, startupHidden)
}

func findBundle() string {
	if bundle := alreadyMoved(SystemWidePath); bundle != "" {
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
}

func UserAgentOS() string {
	var uts unix.Utsname
	if err := unix.Uname(&uts); err != nil {
		return "Darwin"
	}
	return fmt.Sprintf("%s/%s", unix.ByteSliceToString(uts.Sysname[:]), unix.ByteSliceToString(uts.Release[:]))
}

func lockFile(f *os.File) error {
	err := unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB)
	if errors.Is(err, unix.EWOULDBLOCK) {
		return errUpdateBusy
	}
	return err
}

func (u *Updater) startInstall(interactive bool, _ InstallOptions) error {
	return u.installPending(&installRequest{interactive: interactive})
}

func (u *Updater) installPlatform(stage *stagedUpdate, req *installRequest) error {
	bundle := stage.path()
	if err := u.installBundle(bundle, u.bundlePath, req.interactive, macupdate.Verify); err != nil {
		if errors.Is(err, errInvalidBundle) || errors.Is(err, ErrUpdateObsolete) {
			stage.discard()
		}
		return err
	}
	u.markUpgraded()
	stage.discard()
	return nil
}

func (u *Updater) installBundle(archive, installed string, interactive bool, verify func(string) error) error {
	installed, err := macupdate.ResolveBundlePath(installed)
	if err != nil {
		return err
	}

	original, err := os.Lstat(installed)
	if err != nil || !original.IsDir() {
		return fmt.Errorf("invalid installation path %s", installed)
	}
	if u.runningBundle != nil && !os.SameFile(u.runningBundle, original) {
		return ErrUpdateObsolete
	}
	file, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer file.Close()

	replace := func(candidate string) error {
		if !interactive && !u.automaticUpdatesEnabled() {
			return errAutomaticUpdatesDisabled
		}
		// A writable parent can allow a swap even when cleanup would fail.
		if err := unix.Access(filepath.Join(installed, "Contents"), unix.W_OK); errors.Is(err, os.ErrPermission) {
			return err
		}
		if !interactive && !u.beginStartupRestart() {
			return errWindowOpened
		}
		err := macupdate.Swap(candidate, installed, original)
		if err != nil && !interactive {
			u.startup.Store(startupHidden)
		}
		return err
	}
	swap := func() error {
		// The download was unpacked when it was checked. Unpack it again only
		// if that copy is gone or changed, or is on another volume.
		unpacked := filepath.Join(filepath.Dir(archive), macupdate.ArchiveRoot)
		if _, err := os.Lstat(unpacked); err == nil && verify(unpacked) == nil {
			if err := replace(unpacked); !errors.Is(err, unix.EXDEV) {
				return err
			}
		}
		return macupdate.WithPreparedBundle(file, installed, verify, replace)
	}
	if installed == SystemWidePath && original.Sys().(*syscall.Stat_t).Uid != uint32(os.Geteuid()) {
		// Only the installer can preserve the owner of a managed copy.
		err = os.ErrPermission
	} else {
		err = mapBundleError(swap())
	}
	if mayAuthorizeReplacement(installed, interactive, err) {
		return requestAuthorizedInstall(file, original, submitUpdateHelper)
	}
	return err
}

func (u *Updater) cleanupInstallFiles(_ context.Context) {
	macupdate.CleanupBundleDirs(u.bundlePath)
	// Older updaters kept the previous app here. Try again on every launch.
	if err := os.RemoveAll(filepath.Join(filepath.Dir(u.stageDir), "backup")); err != nil {
		slog.Warn("clean up previous installation", "error", err)
	}
}

func mayAuthorizeReplacement(installed string, interactive bool, err error) bool {
	return interactive && installed == SystemWidePath && errors.Is(err, os.ErrPermission) && !errors.Is(err, errInvalidBundle)
}

// verifyDownload leaves the app unpacked next to its archive, so installing it
// only takes a signature check and a swap.
func (p paths) verifyDownload(ctx context.Context, bundle string) error {
	dir := filepath.Dir(bundle)
	if err := mapBundleError(macupdate.ExtractAndVerify(ctx, bundle, dir, macupdate.Verify)); err != nil {
		return err
	}
	app := filepath.Join(dir, macupdate.ArchiveRoot)
	if p.bundlePath != "" {
		if err := mapBundleError(macupdate.CheckVersion(app, p.bundlePath)); err != nil {
			return err
		}
	}
	// macOS scans an app the first time it runs. Do that now rather than
	// while the person waits for Ollama to reopen.
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	if err := exec.CommandContext(ctx, filepath.Join(app, "Contents", "MacOS", "Ollama"), "--version").Run(); err != nil {
		slog.Debug("start unpacked update", "error", err)
	}
	return nil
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

func alreadyMoved(systemPath string) string {
	// Respect users intent if they chose "keep" vs. "replace" when dragging to Applications
	installedAppPaths, err := filepath.Glob(filepath.Join(
		strings.TrimSuffix(systemPath, filepath.Ext(systemPath))+"*"+filepath.Ext(systemPath),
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
