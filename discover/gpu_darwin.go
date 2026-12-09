package discover

/*
#cgo CFLAGS: -x objective-c
#cgo LDFLAGS: -framework Foundation -framework CoreGraphics -framework Metal
#include "gpu_info_darwin.h"
*/
import "C"

import (
	"github.com/ollama/ollama/format"
)

const (
	metalMinimumMemory = 512 * format.MebiByte
)

func GetCPUMem() (memInfo, error) {
	physical := uint64(C.getPhysicalMemory())
	return memInfo{
		TotalMemory:    physical,
		PhysicalMemory: physical,
		FreeMemory:     uint64(C.getFreeMemory()),
		// FreeSwap omitted as Darwin uses dynamic paging
	}, nil
}

func IsNUMA() bool {
	// numa support in ggml is linux only
	return false
}
