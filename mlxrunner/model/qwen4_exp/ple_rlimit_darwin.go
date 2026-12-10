package qwen4_exp

import "golang.org/x/sys/unix"

// openFileCeiling caps the soft limit at kern.maxfilesperproc, since macOS
// rejects a soft open-file limit above it even when the hard limit is higher.
func openFileCeiling(hard uint64) uint64 {
	if perProc, err := unix.SysctlUint32("kern.maxfilesperproc"); err == nil {
		return min(hard, uint64(perProc))
	}
	return hard
}
