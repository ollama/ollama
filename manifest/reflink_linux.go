//go:build linux

package manifest

import (
	"errors"
	"fmt"
	"os"

	"golang.org/x/sys/unix"
)

func platformCloneFileToTemp(src *os.File, dir string) (string, error) {
	dstFile, err := os.CreateTemp(dir, "sha256-clone-")
	if err != nil {
		return "", err
	}
	dstPath := dstFile.Name()

	if err := unix.IoctlFileClone(int(dstFile.Fd()), int(src.Fd())); err != nil {
		_ = dstFile.Close()
		_ = os.Remove(dstPath)
		if isLinuxReflinkUnavailable(err) {
			return "", fmt.Errorf("%w: %w", errReflinkUnavailable, err)
		}
		return "", err
	}
	if err := dstFile.Close(); err != nil {
		_ = os.Remove(dstPath)
		return "", err
	}
	return dstPath, nil
}

func isLinuxReflinkUnavailable(err error) bool {
	return errors.Is(err, unix.EXDEV) ||
		errors.Is(err, unix.EOPNOTSUPP) ||
		errors.Is(err, unix.ENOTSUP) ||
		errors.Is(err, unix.EINVAL) ||
		errors.Is(err, unix.ENOSYS) ||
		errors.Is(err, unix.ENOTTY) ||
		errors.Is(err, unix.EPERM)
}
