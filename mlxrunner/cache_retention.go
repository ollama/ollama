package mlxrunner

import (
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
)

// Check while batches are active and briefly afterward. Admissions and native
// pressure notifications also trigger checks. Reclamation still waits for GPU
// completion; the timer never grants permission to release in-flight storage.
const snapshotCheckInterval = time.Second

// Stop periodic checks after this much idle time. New requests restart them.
const snapshotIdleTimeout = 30 * time.Second

// cacheRetention controls how much prefix history a scheduler keeps in memory.
// It owns the memory monitor, retention policy, and polling timer; the scheduler
// owns the caches and calls trim when GPU work can safely be synchronized.
// Construct it once when the first prefix cache exists and close it when the
// scheduler exits. A nil policy disables adaptive retention for that lifetime.
// Metal can keep its fallback policy while retrying a failed monitor constructor.
type cacheRetention struct {
	device    ml.DeviceID
	monitor   *discover.MemoryMonitor
	policy    historyRetention
	timer     *time.Timer
	idleSince time.Time
	workspace int64
}

func newCacheRetention(parallel int) *cacheRetention {
	m := &cacheRetention{}
	device, err := mlx.DefaultDevice().ID()
	if err == nil {
		m.device = device
		switch device.Library {
		case "Metal":
			m.policy = &metalRetention{memory: m, parallel: parallel}
		case "CUDA":
			m.monitor, err = discover.NewMemoryMonitor(&device)
			if err == nil {
				observer := &retentionMonitor{memory: m.monitor}
				if _, err = observer.Read(); err == nil {
					m.policy = &cudaRetention{memory: observer}
				}
			}
		default:
			err = fmt.Errorf("%w: MLX history retention for %s", errors.ErrUnsupported, device.Library)
		}
	}
	if err != nil {
		m.close()
		slog.Debug("adaptive GPU history unavailable", "error", err)
	}
	return m
}

func (m *cacheRetention) enabled() bool { return m != nil && m.policy != nil }

// Metal opens lazily so failed construction can retry without replacing the
// policy. CUDA borrows its already validated monitor directly instead.
// Read failures retain an open monitor and its existing pressure baseline.
func (m *cacheRetention) read() (discover.MemoryHeadroom, error) {
	if m.monitor == nil {
		var err error
		m.monitor, err = discover.NewMemoryMonitor(&m.device)
		if err != nil {
			return discover.MemoryHeadroom{}, err
		}
	}
	return readGPUMemory(m.monitor)
}

func (m *cacheRetention) trim(h retainedHistory) int64 {
	if !m.enabled() {
		return 0
	}
	if h.admitting {
		m.idleSince = time.Time{}
	}
	if m.timer == nil {
		m.timer = time.NewTimer(snapshotCheckInterval)
	} else {
		m.timer.Reset(snapshotCheckInterval)
	}
	h.workspace = m.workspace
	return m.policy.trim(h)
}

// checkTimer returns the channel that schedules a retention check. It stops
// polling after the idle grace period; a new admission restarts it. This method
// does not sample memory or evict history.
func (m *cacheRetention) checkTimer(active bool) <-chan time.Time {
	if m == nil || m.timer == nil {
		return nil
	}
	if active {
		m.idleSince = time.Time{}
	} else if m.idleSince.IsZero() {
		m.idleSince = time.Now()
	} else if time.Since(m.idleSince) >= snapshotIdleTimeout {
		m.timer.Stop()
		return nil
	}
	return m.timer.C
}

func (m *cacheRetention) pressureChanges() <-chan struct{} {
	if m != nil && m.monitor != nil {
		// Only platforms with native pressure notifications expose Changes.
		if monitor, ok := any(m.monitor).(interface{ Changes() <-chan struct{} }); ok {
			return monitor.Changes()
		}
	}
	return nil
}

func (m *cacheRetention) measureWorkspace(step func()) {
	if m == nil || m.monitor == nil {
		step()
		return
	}
	before := mlx.ActiveMemory()
	peak := mlx.MeasurePeakMemory(step)
	// Reserve transient workspace and growth of live cache buffers. Prefill
	// buffers can be larger than their decode-time state.
	m.workspace = max(m.workspace, int64(peak-before))
}

func (m *cacheRetention) close() {
	if m == nil {
		return
	}
	if m.timer != nil {
		m.timer.Stop()
		m.timer = nil
	}
	if m.monitor != nil {
		m.monitor.Close()
		m.monitor = nil
	}
	m.policy = nil
}

// Call after the round's temporaries are freed and all responses have drained.
// Scratch reuse also serves cacheless scoring, independently of history retention.
func releaseBatchScratch(keepScratch bool) {
	if keepScratch && mlx.MetalIsAvailable() {
		mlx.DefaultStream().Synchronize()
		if mlx.CacheMemory() <= scoreScratchLimit {
			return
		}
	}
	mlx.ClearCache()
}

// A host-query failure does not invalidate separately sampled discrete VRAM.
// Shared allocations still require both host and device constraints.
func readGPUMemory(monitor *discover.MemoryMonitor) (discover.MemoryHeadroom, error) {
	memory, err := monitor.Read()
	if memory.GPU != nil && !memory.GPU.Integrated && memory.GPU.TotalMemory > 0 {
		err = nil
	}
	return memory, err
}
