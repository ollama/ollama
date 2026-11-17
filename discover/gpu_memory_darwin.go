package discover

// #include "gpu_info_darwin.h"
import "C"

import (
	"errors"
	"fmt"
	"math"

	"github.com/ollama/ollama/ml"
)

func newGPUMemoryMonitor(device ml.DeviceID) (gpuMemoryReader, error) {
	if device.Library != "Metal" || device.ID != "0" {
		return nil, fmt.Errorf("%w: GPU memory monitoring for %v", errors.ErrUnsupported, device)
	}
	var recommended C.uint64_t
	supported := C.getUnifiedGPUMemory(&recommended)
	if supported < 0 {
		return nil, fmt.Errorf("%w: Metal memory monitoring requires one unified-memory device", errors.ErrUnsupported)
	}
	if supported == 0 || uint64(recommended) > math.MaxInt64 {
		return nil, fmt.Errorf("selected Metal device memory unavailable")
	}
	limit := int64(recommended)
	return &sharedGPUMemory{memory: ml.DeviceInfo{DeviceID: device, Integrated: true, RecommendedMemory: &limit}}, nil
}
