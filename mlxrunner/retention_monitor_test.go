package mlxrunner

import (
	"math"
	"testing"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/ml"
)

func TestAllocationObservationUsesBackingPool(t *testing.T) {
	const gib int64 = 1 << 30
	host := discover.MemoryHeadroom{
		SampledAt: time.Now(), RAMLimit: 64 * gib, AvailableRAM: 0,
		AvailableCommit: new(int64(0)), FreeMemoryAboveTarget: new(-gib),
		Pressure: discover.PressureCritical, ReclaimBytes: gib,
		GPU: &ml.DeviceInfo{TotalMemory: uint64(20 * gib), FreeMemory: uint64(8 * gib)},
	}
	memory, err := allocationObservation(host, 19*gib)
	if err != nil {
		t.Fatal(err)
	}
	if memory.pressure != discover.PressureNormal || memory.reclaimBytes != 0 || memory.capacity(0) != 7*gib || memory.available.commit != math.MaxInt64 || memory.available.freeTarget != math.MaxInt64 {
		t.Fatalf("host paging or commitment contaminated VRAM: %+v", memory)
	}
	host.GPU.MemoryBudget = &ml.DeviceMemoryBudget{Limit: 10 * gib, Used: 9 * gib}
	memory, err = allocationObservation(host, 19*gib)
	if err != nil || memory.capacity(0) != gib/2 {
		t.Fatalf("process residency budget lost: %+v, %v", memory, err)
	}
	host.GPU.Integrated = true
	host.GPU.TotalMemory = 0
	host.GPU.FreeMemory = 0
	memory, err = allocationObservation(host, 19*gib)
	if err != nil || memory.pressure != host.Pressure || memory.reclaimBytes != gib || memory.capacity(0) != -gib {
		t.Fatalf("shared-memory pressure lost: %+v, %v", memory, err)
	}
	host.GPU.Integrated = false
	if _, err := allocationObservation(host, 19*gib); err == nil {
		t.Fatal("missing VRAM silently used host RAM")
	}
	host.GPU = nil
	if _, err := allocationObservation(host, 19*gib); err == nil {
		t.Fatal("host-only observation enabled GPU capacity policy")
	}
}
