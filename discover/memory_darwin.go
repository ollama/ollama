package discover

type memoryPlatform struct {
	compressed int64
	swappedOut int64
	observed   bool
}

func newMemoryMonitor() (*MemoryMonitor, error) { return &MemoryMonitor{}, nil }

// Read reports capacity and new pressure feedback. Failed reads preserve the
// last successful baseline; existing compression and swap-outs are not new pressure.
func (m *memoryPlatform) Read() (MemoryHeadroom, error) {
	observation, compressed, swappedOut, err := readMemoryHeadroom()
	if err != nil {
		return MemoryHeadroom{}, err
	}
	observation.ReclaimBytes = m.observePressure(compressed, swappedOut, observation.Pressure)
	return observation, nil
}

func (m *memoryPlatform) observePressure(compressed, swappedOut int64, pressure PressureLevel) int64 {
	var growth int64
	if m.observed && pressure >= PressureElevated {
		// Compression and swap-outs can reflect the same memory pressure.
		growth = max(0, compressed-m.compressed, swappedOut-m.swappedOut)
	}
	// Advance both baselines even when pressure is normal so a later warning
	// does not charge the runner for earlier activity.
	m.compressed, m.swappedOut, m.observed = compressed, swappedOut, true
	return growth
}

// Close releases observation resources. Periodic observers own no resources.
func (m *memoryPlatform) Close() {}
