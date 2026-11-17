package discover

import (
	"errors"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestWindowsGPUMemoryMonitor(t *testing.T) {
	devices, err := probeCUDADriverWindows()
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	id := ml.DeviceID{Library: "CUDA", ID: "0"}
	if _, err := cudaMemoryDevice(devices, id); err != nil {
		if errors.Is(err, errors.ErrUnsupported) {
			t.Skip(err)
		}
		t.Fatal(err)
	}
	m, err := NewMemoryMonitor(&id)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for range 3 {
		memory, err := m.Read()
		if err != nil {
			t.Fatal(err)
		}
		if memory.GPU == nil || !memory.GPU.Integrated || memory.GPU.TotalMemory != uint64(memory.RAMLimit) || memory.GPU.FreeMemory != uint64(memory.AvailableRAM) || memory.GPU.DeviceID != id || memory.GPU.MemoryBudget == nil {
			t.Fatalf("invalid shared GPU observation: %+v", memory.GPU)
		}
		t.Logf("GPU budget=%d usage=%d RAM available=%d", memory.GPU.MemoryBudget.Limit, memory.GPU.MemoryBudget.Used, memory.AvailableRAM)
	}
	m.Close() // Both DXGI and the existing host watcher have idempotent shutdown.
}
