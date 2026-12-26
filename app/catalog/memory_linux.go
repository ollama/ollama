package catalog

import "golang.org/x/sys/unix"

// Memory returns this computer's memory.
func Memory() uint64 {
	var info unix.Sysinfo_t
	if unix.Sysinfo(&info) != nil {
		return 0
	}
	return uint64(info.Totalram) * uint64(info.Unit) //nolint:unconvert // Totalram is a uint32 on 32-bit Linux
}
