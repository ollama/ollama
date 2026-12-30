package updater

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Webkit -framework Cocoa -framework LocalAuthentication -framework ServiceManagement
// #include "updater_darwin.h"
// typedef const char cchar_t;
import "C"

import (
	"archive/zip"
	"compress/flate"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/user"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	updateArchiveRoot = "Ollama.app"
	bundleTempPrefix  = ".ollama-update-"
)

var (
	appBackupDir   string
	SystemWidePath = "/Applications/Ollama.app"
)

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
	if err := installBundle(bundle, BundlePath, interactive, verifyExtractedBundle); err != nil {
		if errors.Is(err, errInvalidBundle) {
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

// Keep a link in /Applications intact. Both the swap and cleanup must
// operate alongside the actual bundle, which may be on another volume.
func resolveBundlePath(path string) (string, error) {
	if !filepath.IsAbs(path) || filepath.Ext(path) != ".app" {
		return "", errors.New("not running from an application bundle")
	}
	installed, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", err
	}
	info, err := os.Lstat(installed)
	if err != nil {
		return "", err
	}
	if !info.IsDir() || filepath.Ext(installed) != ".app" {
		return "", fmt.Errorf("invalid installation path %s", installed)
	}
	return installed, nil
}

func installBundle(archive, installed string, interactive bool, verify func(string) error) error {
	installed, err := resolveBundlePath(installed)
	if err != nil {
		return err
	}

	// Stage on the destination volume. A failed exchange leaves the running
	// app in place. After success the private directory holds the old app.
	dir, err := os.MkdirTemp(filepath.Dir(installed), bundleTempPrefix)
	if err != nil {
		return fmt.Errorf("prepare update next to %s: %w", installed, err)
	}
	lock, err := lockBundleDir(dir)
	if err != nil {
		_ = os.Remove(dir)
		return err
	}
	defer lock.Close()
	defer func() {
		if err := os.RemoveAll(dir); err != nil {
			slog.Warn("unable to clean up update", "path", dir, "error", err)
		}
	}()
	if err := extractAndVerify(archive, dir, verify); err != nil {
		// Corruption can surface while reading an entry long after the ZIP
		// was opened. Keep the download for retry on local filesystem errors.
		var corrupt flate.CorruptInputError
		if errors.Is(err, zip.ErrFormat) || errors.Is(err, zip.ErrChecksum) ||
			errors.Is(err, io.ErrUnexpectedEOF) || errors.As(err, &corrupt) {
			return fmt.Errorf("%w: %w", errInvalidBundle, err)
		}
		return err
	}
	candidate := filepath.Join(dir, updateArchiveRoot)
	// A writable parent may allow the swap even when we cannot remove
	// the other user's bundle afterwards.
	swap := func() error {
		if err := unix.Access(filepath.Join(installed, "Contents"), unix.W_OK); errors.Is(err, os.ErrPermission) {
			return err
		}
		return unix.RenamexNp(candidate, installed, unix.RENAME_SWAP)
	}
	err = swap()
	// The authorization helper only operates on /Applications/Ollama.app.
	if mayAuthorizeReplacement(installed, interactive, err) {
		u, userErr := user.Current()
		if userErr != nil {
			return userErr
		}
		if chownWithAuthorization(u.Username) {
			err = swap()
		}
	}
	if err != nil {
		return fmt.Errorf("replace %s: %w", installed, err)
	}
	return nil
}

func lockBundleDir(path string) (*os.File, error) {
	return os.OpenFile(path, unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_EXLOCK|unix.O_NONBLOCK, 0)
}

func cleanupInstallFiles() {
	cleanupBundleDirs(BundlePath)
}

// An interrupted swap can leave either copy in the temporary directory.
// Only remove private, inactive staging directories belonging to this user.
func cleanupBundleDirs(installed string) {
	installed, err := resolveBundlePath(installed)
	if err != nil {
		return
	}
	parent := filepath.Dir(installed)
	entries, err := os.ReadDir(parent)
	if err != nil {
		return
	}
	for _, entry := range entries {
		id, ok := strings.CutPrefix(entry.Name(), bundleTempPrefix)
		if !ok || !entry.IsDir() {
			continue
		}
		if _, err := strconv.ParseUint(id, 10, 32); err != nil {
			continue
		}
		path := filepath.Join(parent, entry.Name())
		dir, err := lockBundleDir(path)
		if err != nil {
			continue
		}
		if isBundleTempDir(dir) {
			if err := os.RemoveAll(path); err != nil {
				slog.Warn("remove interrupted app update", "path", path, "error", err)
			}
		}
		dir.Close()
	}
}

func isBundleTempDir(dir *os.File) bool {
	var stat unix.Stat_t
	if unix.Fstat(int(dir.Fd()), &stat) != nil || int(stat.Uid) != os.Geteuid() || stat.Mode&0o077 != 0 {
		return false
	}
	files, err := dir.ReadDir(-1)
	return err == nil && len(files) == 1 && files[0].IsDir() && files[0].Name() == updateArchiveRoot
}

func mayAuthorizeReplacement(installed string, interactive bool, err error) bool {
	return interactive && installed == SystemWidePath && errors.Is(err, os.ErrPermission)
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

var errInvalidBundle = errors.New("invalid update bundle")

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
	return extractAndVerify(bundle, dir, verifyExtractedBundle)
}

func extractAndVerify(bundle, dir string, verify func(string) error) error {
	r, err := zip.OpenReader(bundle)
	if err != nil {
		return fmt.Errorf("open upgrade bundle: %w", err)
	}
	defer r.Close()
	app := filepath.Join(dir, updateArchiveRoot)
	if err := os.Mkdir(app, 0o755); err != nil {
		return err
	}
	root, err := os.OpenRoot(app)
	if err != nil {
		return err
	}
	defer root.Close()

	var links []*zip.File
	for _, f := range r.File {
		if f.Name == updateArchiveRoot+"/" {
			continue
		}
		name, ok := strings.CutPrefix(strings.TrimSuffix(f.Name, "/"), updateArchiveRoot+"/")
		if !ok || name == "." || !filepath.IsLocal(name) || filepath.Clean(name) != name {
			return fmt.Errorf("%w: bundle contains invalid path: %s", errInvalidBundle, f.Name)
		}
		if err := root.MkdirAll(filepath.Dir(name), 0o755); err != nil {
			return err
		}
		switch {
		case f.Mode().IsDir():
			if err := root.MkdirAll(name, 0o755); err != nil {
				return err
			}
		case f.Mode()&os.ModeSymlink != 0:
			// Never write regular files through archive-provided links.
			links = append(links, f)
		case f.Mode().IsRegular():
			if err := extractBundleFile(root, f, name); err != nil {
				return err
			}
		default:
			return fmt.Errorf("%w: unsupported entry %s", errInvalidBundle, f.Name)
		}
	}
	for _, f := range links {
		src, err := f.Open()
		if err != nil {
			return err
		}
		buf, err := io.ReadAll(io.LimitReader(src, 4097))
		src.Close()
		if err != nil {
			return err
		}
		link := string(buf)
		if filepath.IsAbs(link) {
			return fmt.Errorf("%w: bundle contains absolute symlink %s", errInvalidBundle, f.Name)
		}
		name := strings.TrimPrefix(f.Name, updateArchiveRoot+"/")
		if link == "" || len(buf) > 4096 || !filepath.IsLocal(filepath.Join(filepath.Dir(name), link)) {
			return fmt.Errorf("%w: bundle contains invalid symlink %s", errInvalidBundle, f.Name)
		}
		if err := root.Symlink(link, name); err != nil {
			return err
		}
	}
	// Resolve entire chains within the candidate, including framework links.
	for _, f := range links {
		if _, err := root.Stat(strings.TrimPrefix(f.Name, updateArchiveRoot+"/")); err != nil {
			return fmt.Errorf("%w: bundle contains invalid symlink: %w", errInvalidBundle, err)
		}
	}
	if err := verify(app); err != nil {
		return fmt.Errorf("%w: signature verification failed: %w", errInvalidBundle, err)
	}
	return nil
}

func extractBundleFile(root *os.Root, f *zip.File, name string) error {
	src, err := f.Open()
	if err != nil {
		return fmt.Errorf("failed to open bundle file %s: %w", name, err)
	}
	defer src.Close()

	// Preserve executable bits without allowing group or world writes.
	destFile, err := root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644|f.Mode().Perm()&0o111)
	if err != nil {
		return fmt.Errorf("failed to open output file %s: %w", name, err)
	}

	if _, err := io.Copy(destFile, src); err != nil {
		destFile.Close()
		return fmt.Errorf("failed to extract file %s: %w", name, err)
	}
	return destFile.Close()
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

func chownWithAuthorization(user string) bool {
	u := C.CString(user)
	defer C.free(unsafe.Pointer(u))
	return bool(C.chownWithAuthorization(u))
}

func verifyExtractedBundle(path string) error {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	if status := C.verifyExtractedBundle(p); status != 0 {
		return fmt.Errorf("invalid Ollama code signature (OSStatus %d)", status)
	}
	return nil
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

func translocatedFrom(exe, bundle string, mount *unix.Statfs_t) bool {
	if mount.Flags&unix.MNT_RDONLY == 0 ||
		unix.ByteSliceToString(mount.Fstypename[:]) != "nullfs" ||
		unix.ByteSliceToString(mount.Mntfromname[:]) != bundle {
		return false
	}
	root := unix.ByteSliceToString(mount.Mntonname[:])
	return filepath.Base(filepath.Dir(root)) == "AppTranslocation" &&
		exe == filepath.Join(root, "d", filepath.Base(bundle), "Contents", "MacOS", "Ollama")
}
