//go:build darwin

package manifest

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

const darwinIncompatibleCloneFlags = unix.UF_IMMUTABLE | unix.SF_IMMUTABLE | unix.UF_APPEND | unix.SF_APPEND

func platformCloneFileToTemp(src *os.File, dir string) (string, error) {
	var st unix.Stat_t
	if err := unix.Fstat(int(src.Fd()), &st); err != nil {
		return "", err
	}
	if st.Flags&darwinIncompatibleCloneFlags != 0 {
		return "", fmt.Errorf("%w: source has immutable or append flags", errReflinkUnavailable)
	}

	// Stage in a 0700 dir until mode is normalized to 0644, then move to a plain
	// file in blobs/ so PruneLayers can clean up orphans after a crash or Ctrl-C.
	stageDir, err := os.MkdirTemp(dir, "sha256-clone-")
	if err != nil {
		return "", err
	}
	staged := filepath.Join(stageDir, "blob")
	defer func() {
		var st unix.Stat_t
		if unix.Stat(staged, &st) == nil && st.Flags&darwinIncompatibleCloneFlags != 0 {
			_ = unix.Chflags(staged, int(st.Flags&^darwinIncompatibleCloneFlags))
		}
		_ = os.RemoveAll(stageDir)
	}()

	dirFile, err := os.Open(stageDir)
	if err != nil {
		return "", err
	}
	// CLONE_NOOWNERCOPY (without CLONE_ACL) keeps normal openat ownership and target ACLs.
	cloneErr := unix.Fclonefileat(int(src.Fd()), int(dirFile.Fd()), "blob", unix.CLONE_NOOWNERCOPY)
	_ = dirFile.Close()
	if cloneErr != nil {
		if isDarwinReflinkUnavailable(cloneErr) {
			return "", fmt.Errorf("%w: %w", errReflinkUnavailable, cloneErr)
		}
		return "", cloneErr
	}

	var dstSt unix.Stat_t
	if err := unix.Stat(staged, &dstSt); err != nil {
		return "", err
	}
	if dstSt.Flags&darwinIncompatibleCloneFlags != 0 {
		if err := unix.Chflags(staged, int(dstSt.Flags&^darwinIncompatibleCloneFlags)); err != nil {
			return "", fmt.Errorf("%w: %w", errReflinkUnavailable, err)
		}
	}
	if err := os.Chmod(staged, 0o644); err != nil {
		return "", err
	}
	// Refresh mtime so PruneLayers' grace period protects the in-flight clone while hashing.
	if err := touchLayer(staged); err != nil {
		return "", err
	}

	tmpPath := stageDir + "-file"
	if err := os.Rename(staged, tmpPath); err != nil {
		return "", err
	}
	return tmpPath, nil
}

func isDarwinReflinkUnavailable(err error) bool {
	return errors.Is(err, unix.EXDEV) ||
		errors.Is(err, unix.ENOTSUP) ||
		errors.Is(err, unix.EOPNOTSUPP) ||
		errors.Is(err, unix.EINVAL) ||
		errors.Is(err, unix.EPERM)
}
