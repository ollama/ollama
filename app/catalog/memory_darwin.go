package catalog

import "golang.org/x/sys/unix"

// Memory returns this computer's memory, which on a Mac the GPU shares.
func Memory() uint64 {
	n, _ := unix.SysctlUint64("hw.memsize")
	return n
}

// Machine names this computer's chip, such as "Apple M5 Max".
func Machine() string {
	name, _ := unix.Sysctl("machdep.cpu.brand_string")
	return name
}
