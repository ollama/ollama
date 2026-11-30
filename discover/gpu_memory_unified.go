//go:build darwin || (linux && cgo)

package discover

import "github.com/ollama/ollama/ml"

// Platforms with no per-process GPU budget only need device classification.
// Their changing physical RAM observations come from the host monitor.
type sharedGPUMemory struct{ memory ml.DeviceInfo }

func (m *sharedGPUMemory) Read() (ml.DeviceInfo, error) {
	memory := m.memory
	if memory.RecommendedMemory != nil {
		memory.RecommendedMemory = new(*memory.RecommendedMemory)
	}
	return memory, nil
}

func (m *sharedGPUMemory) Close() {}
