//go:build windows

package transfer

import (
	"fmt"
	"os"

	"golang.org/x/sys/windows"
)

const canRenameOpen = false

func tryLockFile(f *os.File) bool {
	raw, err := f.SyscallConn()
	if err != nil {
		return false
	}
	var locked bool
	err = raw.Control(func(fd uintptr) {
		var ol windows.Overlapped
		locked = windows.LockFileEx(
			windows.Handle(fd),
			windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY,
			0, 1, 0, &ol,
		) == nil
	})
	return err == nil && locked
}

func openNoFollow(path string, flag int) (*os.File, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("file %s is not a regular file", path)
	}
	return os.OpenFile(path, flag, 0)
}
