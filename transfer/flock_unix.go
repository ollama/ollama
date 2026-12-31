//go:build unix

package transfer

import (
	"os"

	"golang.org/x/sys/unix"
)

// canRenameOpen reports whether an open, locked file can be renamed into place
// before closing so there is no unlocked window between verification and publish.
const canRenameOpen = true

func tryLockFile(f *os.File) bool {
	raw, err := f.SyscallConn()
	if err != nil {
		return false
	}
	var locked bool
	err = raw.Control(func(fd uintptr) {
		locked = unix.Flock(int(fd), unix.LOCK_EX|unix.LOCK_NB) == nil
	})
	return err == nil && locked
}

func openNoFollow(path string, flag int) (*os.File, error) {
	return os.OpenFile(path, flag|unix.O_NOFOLLOW, 0)
}
