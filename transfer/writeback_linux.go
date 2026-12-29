package transfer

import (
	"os"

	"golang.org/x/sys/unix"
)

// Start writeback while the download is in progress. An unsupported hint
// is harmless. Report storage failures and still sync before publishing.
func startWriteback(f *os.File, off, size int64) error {
	err := unix.SyncFileRange(int(f.Fd()), off, size, unix.SYNC_FILE_RANGE_WRITE)
	switch err {
	case unix.EIO, unix.ENOSPC, unix.EDQUOT:
		return &os.PathError{Op: "writeback", Path: f.Name(), Err: err}
	}
	return nil
}
