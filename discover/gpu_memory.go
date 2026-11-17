package discover

import (
	"errors"
	"fmt"
	"strconv"

	"github.com/ollama/ollama/ml"
)

type gpuMemoryReader interface {
	Read() (ml.DeviceInfo, error)
	Close()
}

func cudaMemoryDevice(devices []nativeProbeDevice, id ml.DeviceID) (ml.DeviceInfo, error) {
	index, err := strconv.Atoi(id.ID)
	if err != nil || index < 0 || id.Library != "CUDA" {
		return ml.DeviceInfo{}, fmt.Errorf("invalid CUDA memory-monitor device: %v", id)
	}
	// Multi-device allocators and discrete VRAM need their own physical memory
	// observations. Keep qualification here, rather than in runner algorithms.
	if len(devices) != 1 {
		return ml.DeviceInfo{}, fmt.Errorf("%w: GPU memory monitoring requires one visible CUDA device", errors.ErrUnsupported)
	}
	device := devices[0]
	if device.Index != index || !device.IntegratedKnown {
		return ml.DeviceInfo{}, fmt.Errorf("CUDA device %s memory topology unavailable", id.ID)
	}
	if !device.Integrated {
		return ml.DeviceInfo{}, fmt.Errorf("%w: discrete CUDA memory monitoring is not implemented", errors.ErrUnsupported)
	}
	info := ml.DeviceInfo{DeviceID: id, Name: device.Name, Description: device.Description}
	enrichDeviceInfo(&info, device)
	return info, nil
}
