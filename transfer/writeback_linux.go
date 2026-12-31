package transfer

import (
	"os"

	"golang.org/x/sys/unix"
)

// Start writeback while the download is in progress. An unsupported hint
// is harmless. Report storage failures and still sync before publishing.
func startWriteback(f *os.File, off, size int64) error {
	raw, err := f.SyscallConn()
	if err != nil {
		return nil
	}
	var syncErr error
	if err := raw.Control(func(fd uintptr) {
		syncErr = unix.SyncFileRange(int(fd), off, size, unix.SYNC_FILE_RANGE_WRITE)
	}); err != nil {
		return nil
	}
	switch syncErr {
	case unix.EIO, unix.ENOSPC, unix.EDQUOT:
		return &os.PathError{Op: "writeback", Path: f.Name(), Err: syncErr}
	}
	return nil
}
