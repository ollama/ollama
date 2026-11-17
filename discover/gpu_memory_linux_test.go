//go:build linux && cgo

package discover

import (
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestGPUMemorySurvivesHostQueryFailure(t *testing.T) {
	m, err := NewMemoryMonitor(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.memoryPlatform.proc = t.TempDir() // No proc files: a real host-query error.
	m.gpu = &sharedGPUMemory{memory: ml.DeviceInfo{TotalMemory: 8 << 30, FreeMemory: 4 << 30}}
	memory, err := m.Read()
	if err == nil || memory.GPU == nil || memory.GPU.FreeMemory != 4<<30 || memory.SampledAt.IsZero() || memory.AvailableRAM != 0 {
		t.Fatalf("lost valid VRAM or fabricated host capacity: %+v, %v", memory, err)
	}
}
