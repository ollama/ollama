package discover

type memoryPlatform struct {
	compressed int64
	observed   bool
}

func newMemoryMonitor() (*MemoryMonitor, error) { return &MemoryMonitor{}, nil }

// Read reports capacity and new pressure feedback. Failed reads preserve the
// last successful baseline; pre-existing compression is not new pressure.
func (m *memoryPlatform) Read() (MemoryHeadroom, error) {
	observation, compressed, err := readMemoryHeadroom()
	if err != nil {
		return MemoryHeadroom{}, err
	}
	observation.ReclaimBytes = m.observeCompression(compressed, observation.Pressure)
	return observation, nil
}

func (m *memoryPlatform) observeCompression(current int64, pressure PressureLevel) int64 {
	var growth int64
	if m.observed && pressure >= PressureElevated {
		growth = max(0, current-m.compressed)
	}
	// Advance even during normal pressure, so a later warning does not charge
	// the runner for compression accumulated while the system was healthy.
	m.compressed, m.observed = current, true
	return growth
}

// Close releases observation resources. Periodic observers own no resources.
func (m *memoryPlatform) Close() {}
