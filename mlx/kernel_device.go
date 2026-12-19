package mlx

// #include "generated.h"
import "C"

import (
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

// kernelArchitecture is the backend architecture MLX tunes its native kernels
// on, such as "applegpu_g17s"; see appleGPU.
var kernelArchitecture = sync.OnceValue(func() string {
	// Without the library there is no device to ask, and no function to call.
	if initLoadedPath == "" {
		return ""
	}
	info := C.mlx_device_info_new()
	if mlxError(info) != nil {
		return ""
	}
	defer freeDeviceInfo(info)
	if mlxError(C.mlx_device_info_get(&info, DefaultDevice().ctx)) != nil {
		return ""
	}
	arch, err := deviceInfoString(info, "architecture")
	if err != nil {
		return ""
	}
	return arch
})

// MLX JITs custom shaders as Metal 4 on macOS 26 and later, with either
// bundled dylib. Earlier drivers cannot compile the TensorOps header.
var metalTensorOpsRuntime = sync.OnceValue(func() bool {
	return macOSMajorVersion() >= 26 && isAppleGPU()
})

// tensorOpsFailed latches once a tensor-op kernel fails to build on this
// device (see gpuKernel.verifyTensorOps). Every tensor-op kernel then
// declines, so each one does not wait out the compiler's retries in turn.
var tensorOpsFailed atomic.Bool

func hasMetalTensorOps() bool {
	return metalTensorOpsRuntime() && !tensorOpsFailed.Load()
}

func isAppleGPU() bool {
	generation, _ := appleGPU(kernelArchitecture())
	return generation > 0
}

// appleGPU returns the two device facts MLX's Metal backend tunes on, read from
// an architecture such as "applegpu_g17s": the generation (M2 14 through M5 17)
// and the size class ('g' or 'p' base, 's' Pro and Max, 'd' Ultra). Other
// devices return zeros.
func appleGPU(architecture string) (generation int, size byte) {
	rest, ok := strings.CutPrefix(architecture, "applegpu_g")
	if !ok || len(rest) < 2 {
		return 0, 0
	}
	generation, err := strconv.Atoi(rest[:len(rest)-1])
	if err != nil {
		return 0, 0
	}
	return generation, rest[len(rest)-1]
}
