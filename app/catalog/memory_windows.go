package catalog

import (
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows/registry"
)

var globalMemoryStatusEx = syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")

// Memory returns this computer's memory.
func Memory() uint64 {
	var status struct {
		length               uint32
		load                 uint32
		total, avail         uint64
		pageTotal, pageAvail uint64
		virtTotal, virtAvail uint64
		availExtendedVirtual uint64
	}
	status.length = uint32(unsafe.Sizeof(status))
	if r, _, _ := globalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&status))); r == 0 {
		return 0
	}
	return status.total
}

// Machine names this computer's processor.
func Machine() string {
	k, err := registry.OpenKey(registry.LOCAL_MACHINE, `HARDWARE\DESCRIPTION\System\CentralProcessor\0`, registry.QUERY_VALUE)
	if err != nil {
		return ""
	}
	defer k.Close()
	name, _, _ := k.GetStringValue("ProcessorNameString")
	return strings.TrimSpace(name)
}
