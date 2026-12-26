package llm

import (
	"os"

	"golang.org/x/sys/windows"
)

// The mmap tests stat model files up to 13 GiB. Avoid reserving disk space
// for the empty ranges on Windows filesystems that support sparse files.
func markModelFileSparse(f *os.File) {
	var returned uint32
	_ = windows.DeviceIoControl(windows.Handle(f.Fd()), windows.FSCTL_SET_SPARSE,
		nil, 0, nil, 0, &returned, nil)
}
