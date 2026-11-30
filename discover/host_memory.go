package discover

import (
	"fmt"
	"math"
	"time"

	"github.com/ollama/ollama/ml"
)

// MemoryHeadroom describes host memory available to the calling process and,
// when requested, the selected GPU. All memory quantities are bytes.
type MemoryHeadroom struct {
	SampledAt time.Time // When the OS query completed; its counters may update less often.

	// RAM ceiling available to the process: system RAM,
	// capped by OS-imposed process or service allowances. This is the total
	// allowance before considering current usage.
	RAMLimit int64

	// Estimated additional RAM we can use now, accounting for system use and
	// remaining room under those same allowances. Includes reclaimable RAM,
	// but not swap. The runner still subtracts safety and workspace reserves.
	AvailableRAM int64

	// Additional memory the process can commit before reaching an enforced
	// allocation limit. This may include page-file backing, so it is separate
	// from AvailableRAM. Nil means no applicable commitment limit is exposed.
	AvailableCommit *int64

	// Signed margin above the OS's target for immediately available RAM.
	// Negative means a shortfall even if AvailableRAM includes reclaimable
	// pages. Nil means the OS does not expose an equivalent target.
	FreeMemoryAboveTarget *int64

	// Estimated memory relief suggested by new compression or paging pressure
	// since the previous successful Read. Each nonnegative amount is reported
	// once. Zero means no new byte-sized estimate. The runner decides how much
	// of its own cold history to yield.
	ReclaimBytes int64

	// OS pressure after interpreting notifications, compression and paging.
	// GPU budgets and the runner's workspace requirements remain separate.
	Pressure PressureLevel

	// GPU is the selected device with current total and free memory, before
	// caller reserves. Nil for a host-only monitor. Integrated devices share
	// RAMLimit/AvailableRAM; these are overlapping bounds, not separate pools.
	// Resident recommendations and process budgets remain separate constraints.
	GPU *ml.DeviceInfo
}

type PressureLevel uint8

const (
	PressureUnknown  PressureLevel = iota // No reliable pressure observation.
	PressureNormal                        // No current pressure signal.
	PressureElevated                      // The OS is reclaiming memory.
	PressureCritical                      // The OS reports an urgent shortage.
)

// MemoryMonitor owns host observations for one consumer. Create it with
// NewMemoryMonitor. Read calls must be serialized and complete before Close.
// Failed reads preserve the last successful baseline. Platform state is private.
type MemoryMonitor struct {
	memoryPlatform
	gpu gpuMemoryReader
}

// NewMemoryMonitor initializes OS resources without consuming a sample.
// The first successful Read establishes the pressure baseline.
// Pass nil for host observations alone. A device ID identifies the device in
// this process's visible-device order. Unsupported devices return an error;
// they never silently fall back to host memory as a substitute for VRAM.
// errors.Is(err, errors.ErrUnsupported) distinguishes unsupported devices from
// failures to obtain required observations on a supported device.
func NewMemoryMonitor(device *ml.DeviceID) (*MemoryMonitor, error) {
	var gpu gpuMemoryReader
	if device != nil {
		var err error
		gpu, err = newGPUMemoryMonitor(*device)
		if err != nil {
			return nil, err
		}
	}
	m, err := newMemoryMonitor()
	if err != nil {
		if gpu != nil {
			gpu.Close()
		}
		return nil, err
	}
	m.gpu = gpu
	return m, nil
}

// Read samples the selected GPU before consuming host pressure feedback. On a
// host-query failure, only GPU and its SampledAt are returned alongside the
// error. A consumer using discrete VRAM can still use those device facts;
// shared-RAM consumers need a successful host query. GPU-query failures return
// no observation. Failed host queries preserve their last successful baseline.
func (m *MemoryMonitor) Read() (MemoryHeadroom, error) {
	var gpu *ml.DeviceInfo
	var sampledAt time.Time
	if m.gpu != nil {
		// Query the stateless GPU counters first: a failed required query must
		// not consume the host's compression/paging baseline.
		observation, err := m.gpu.Read()
		if err != nil {
			return MemoryHeadroom{}, err
		}
		// A discrete provider must supply current device capacity. Zero free
		// bytes is valid; missing capacity must not fall back to host RAM.
		if !observation.Integrated && (observation.TotalMemory == 0 || observation.TotalMemory > math.MaxInt64 || observation.FreeMemory > observation.TotalMemory) {
			return MemoryHeadroom{}, fmt.Errorf("invalid device memory capacity for %v", observation.DeviceID)
		}
		gpu = &observation
		sampledAt = time.Now()
	}
	memory, err := m.memoryPlatform.Read()
	if err != nil {
		return MemoryHeadroom{GPU: gpu, SampledAt: sampledAt}, err
	}
	if gpu != nil && gpu.Integrated {
		gpu.TotalMemory = uint64(max(0, memory.RAMLimit))
		gpu.FreeMemory = uint64(max(0, memory.AvailableRAM))
	}
	memory.GPU = gpu
	return memory, nil
}

func (m *MemoryMonitor) Close() {
	if m.gpu != nil {
		m.gpu.Close()
	}
	m.memoryPlatform.Close()
}
