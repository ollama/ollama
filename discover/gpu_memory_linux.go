//go:build linux && cgo

package discover

import (
	"errors"
	"fmt"

	"github.com/ollama/ollama/ml"
)

func newGPUMemoryMonitor(device ml.DeviceID) (gpuMemoryReader, error) {
	if device.Library != "CUDA" {
		return nil, fmt.Errorf("%w: GPU memory monitoring for %s", errors.ErrUnsupported, device.Library)
	}
	devices, err := probeCUDADriverLinux()
	if err != nil {
		return nil, err
	}
	info, err := cudaMemoryDevice(devices, device)
	if err != nil {
		return nil, err
	}
	return &sharedGPUMemory{memory: info}, nil
}
