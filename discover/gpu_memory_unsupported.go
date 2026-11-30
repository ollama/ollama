//go:build (!darwin && !linux && !windows) || (linux && !cgo)

package discover

import (
	"errors"
	"fmt"

	"github.com/ollama/ollama/ml"
)

func newGPUMemoryMonitor(device ml.DeviceID) (gpuMemoryReader, error) {
	return nil, fmt.Errorf("%w: GPU memory monitoring for %v", errors.ErrUnsupported, device)
}
