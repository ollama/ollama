package macupdate

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Foundation -framework Security
// #include <stdlib.h>
// #include "verify_darwin.h"
import "C"

import (
	"archive/zip"
	"compress/flate"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unsafe"

	"golang.org/x/mod/semver"
	"golang.org/x/sys/unix"
)

const (
	ArchiveRoot    = "Ollama.app"
	TempPrefix     = ".ollama-update-"
	SystemWidePath = "/Applications/Ollama.app"
)

var (
	// ErrObsolete means the installed copy changed or already includes this update.
	ErrObsolete      = errors.New("this update no longer applies to the installed app")
	ErrInvalidBundle = errors.New("invalid update bundle")
)

// VerifyStatus checks the Developer ID code signature of an extracted app bundle
// and returns the raw macOS Security OSStatus (0 on success).
func VerifyStatus(path string) int32 {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	return int32(C.verifyExtractedBundle(p))
}

// Verify checks that path is a validly signed Ollama.app bundle.
func Verify(path string) error {
	if status := VerifyStatus(path); status != 0 {
		return fmt.Errorf("invalid Ollama code signature (OSStatus %d)", status)
	}
	return nil
}

// Keep a link in /Applications intact. Both the swap and cleanup must
// operate alongside the actual bundle, which may be on another volume.
func ResolveBundlePath(path string) (string, error) {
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

// The helper and the ordinary update share extraction, verification, cleanup
// and the atomic exchange. Only the helper changes the new bundle's owner.
func WithPreparedBundle(archive *os.File, installed string, verify, replace func(string) error) error {
	// Stage on the destination volume. A failed exchange leaves the running
	// app in place. After success the private directory holds the old app.
	dir, err := os.MkdirTemp(filepath.Dir(installed), TempPrefix)
	if err != nil {
		return fmt.Errorf("prepare update next to %s: %w", installed, err)
	}
	lock, err := LockBundleDir(dir)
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
	if err := ExtractAndVerifyFile(context.Background(), archive, dir, verify); err != nil {
		// Corruption can surface while reading an entry long after the ZIP
		// was opened. Keep the download for retry on local filesystem errors.
		var corrupt flate.CorruptInputError
		if errors.Is(err, zip.ErrFormat) || errors.Is(err, zip.ErrChecksum) ||
			errors.Is(err, io.ErrUnexpectedEOF) || errors.As(err, &corrupt) {
			return fmt.Errorf("%w: %w", ErrInvalidBundle, err)
		}
		return err
	}
	return replace(filepath.Join(dir, ArchiveRoot))
}

// Ollama tags release candidates as rc2 and rc10. Make the number a separate
// semver identifier so it compares numerically.
func ReleaseVersion(v string) string {
	v = "v" + strings.TrimPrefix(v, "v")
	if base, rc, ok := strings.Cut(v, "-rc"); ok && len(rc) > 0 && rc[0] >= '0' && rc[0] <= '9' {
		v = base + "-rc." + rc
	}
	return semver.Canonical(v)
}

func BundleVersion(bundle string) string {
	path := C.CString(filepath.Join(bundle, "Contents", "Info.plist"))
	defer C.free(unsafe.Pointer(path))
	v := C.readBundleVersion(path)
	if v == nil {
		return ""
	}
	defer C.free(unsafe.Pointer(v))
	return ReleaseVersion(C.GoString(v))
}

func CheckVersion(candidate, installed string) error {
	next := BundleVersion(candidate)
	if next == "" {
		if _, err := os.Lstat(candidate); err != nil {
			return err
		}
		return fmt.Errorf("%w: missing or invalid update version", ErrInvalidBundle)
	}
	current := BundleVersion(installed)
	if current == "" {
		return errors.New("cannot read installed application version")
	}
	if semver.Compare(next, current) <= 0 {
		return ErrObsolete
	}
	return nil
}

func Swap(candidate, installed string, original os.FileInfo) error {
	// Both installers compare the verified candidate against the current
	// on-disk version. The running process can predate a manual upgrade.
	if err := CheckVersion(candidate, installed); err != nil {
		return err
	}
	// A manual install may have replaced the app while the prompt was open.
	current, err := os.Lstat(installed)
	if err != nil {
		return err
	}
	if !os.SameFile(current, original) {
		return ErrObsolete
	}
	if err := unix.RenamexNp(candidate, installed, unix.RENAME_SWAP); err != nil {
		return fmt.Errorf("replace %s: %w", installed, err)
	}
	return nil
}

func LockBundleDir(path string) (*os.File, error) {
	return os.OpenFile(path, unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_EXLOCK|unix.O_NONBLOCK, 0)
}

// An interrupted swap can leave either copy in the temporary directory.
// Only remove private, inactive staging directories belonging to this user.
func CleanupBundleDirs(installed string) {
	installed, err := ResolveBundlePath(installed)
	if err != nil {
		return
	}
	parent := filepath.Dir(installed)
	entries, err := os.ReadDir(parent)
	if err != nil {
		return
	}
	for _, entry := range entries {
		id, ok := strings.CutPrefix(entry.Name(), TempPrefix)
		if !ok || !entry.IsDir() {
			continue
		}
		if _, err := strconv.ParseUint(id, 10, 32); err != nil {
			continue
		}
		path := filepath.Join(parent, entry.Name())
		dir, err := LockBundleDir(path)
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
	return err == nil && len(files) == 1 && files[0].IsDir() && files[0].Name() == ArchiveRoot
}

func ExtractAndVerify(ctx context.Context, bundle, dir string, verify func(string) error) error {
	f, err := os.Open(bundle)
	if err != nil {
		return err
	}
	defer f.Close()
	return ExtractAndVerifyFile(ctx, f, dir, verify)
}

type ctxReader struct {
	check func() error
	r     io.Reader
}

func (r ctxReader) Read(p []byte) (int, error) {
	if err := r.check(); err != nil {
		return 0, err
	}
	return r.r.Read(p)
}

func ExtractAndVerifyFile(ctx context.Context, f *os.File, dir string, verify func(string) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%w: expected a regular archive", ErrInvalidBundle)
	}
	r, err := zip.NewReader(f, info.Size())
	if err != nil {
		return fmt.Errorf("open upgrade bundle: %w", err)
	}
	app := filepath.Join(dir, ArchiveRoot)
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
		if err := ctx.Err(); err != nil {
			return err
		}
		if f.Name == ArchiveRoot+"/" {
			continue
		}
		name, ok := strings.CutPrefix(strings.TrimSuffix(f.Name, "/"), ArchiveRoot+"/")
		if !ok || name == "." || !filepath.IsLocal(name) || filepath.Clean(name) != name {
			return fmt.Errorf("%w: bundle contains invalid path: %s", ErrInvalidBundle, f.Name)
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
			if err := extractBundleFile(ctx, root, f, name); err != nil {
				return err
			}
		default:
			return fmt.Errorf("%w: unsupported entry %s", ErrInvalidBundle, f.Name)
		}
	}
	for _, f := range links {
		if err := ctx.Err(); err != nil {
			return err
		}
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
			return fmt.Errorf("%w: bundle contains absolute symlink %s", ErrInvalidBundle, f.Name)
		}
		name := strings.TrimPrefix(f.Name, ArchiveRoot+"/")
		if link == "" || len(buf) > 4096 || !filepath.IsLocal(filepath.Join(filepath.Dir(name), link)) {
			return fmt.Errorf("%w: bundle contains invalid symlink %s", ErrInvalidBundle, f.Name)
		}
		if err := root.Symlink(link, name); err != nil {
			return err
		}
	}
	// Resolve entire chains within the candidate, including framework links.
	for _, f := range links {
		if _, err := root.Stat(strings.TrimPrefix(f.Name, ArchiveRoot+"/")); err != nil {
			return fmt.Errorf("%w: bundle contains invalid symlink: %w", ErrInvalidBundle, err)
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := verify(app); err != nil {
		return fmt.Errorf("%w: signature verification failed: %w", ErrInvalidBundle, err)
	}
	return nil
}

func extractBundleFile(ctx context.Context, root *os.Root, f *zip.File, name string) error {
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

	if _, err := io.Copy(destFile, ctxReader{check: ctx.Err, r: src}); err != nil {
		destFile.Close()
		return fmt.Errorf("failed to extract file %s: %w", name, err)
	}
	return destFile.Close()
}
