package mlxrunner

import (
	"context"
	"fmt"
	"log/slog"
	"math"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
)

// metalRetention budgets retained history from shared physical-memory headroom
// and compression feedback. If observation fails, it uses a fixed per-cache cap.
type metalRetention struct {
	memory   *cacheRetention
	parallel int
}

func (p *metalRetention) trim(h retainedHistory) int64 {
	if p.memory != nil {
		if memory, err := p.memory.read(); err == nil {
			setHistoryLimit(h.caches, math.MaxInt64)
			trimMetalHistory(h.caches, h.idle, h.preferredHistory(), memory, h.workspace+h.working)
			return math.MaxInt64
		}
	}
	limit := maxPagedOutBytes / int64(max(1, p.parallel))
	setHistoryLimit(h.caches, limit)
	overLimit := false
	for _, c := range h.caches {
		overLimit = overLimit || c.pagedOutBytes > limit
	}
	if overLimit {
		mlx.DefaultStream().Synchronize()
		preferred := h.preferredHistory()
		for _, c := range h.caches {
			for c.pagedOutBytes > limit && evictColdHistory([]*prefixCache{c}, nil, preferred, false) {
			}
		}
		mlx.ClearCache()
	}
	return limit
}

func metalParallelHeadroom(memory discover.MemoryHeadroom) (int64, error) {
	if memory.Pressure >= discover.PressureElevated || memory.FreeMemoryAboveTarget != nil && *memory.FreeMemoryAboveTarget < 0 {
		return 0, nil
	}
	if memory.GPU == nil || memory.GPU.RecommendedMemory == nil {
		return 0, fmt.Errorf("resident GPU recommendation unavailable")
	}
	return min(*memory.GPU.RecommendedMemory-int64(mlx.ActiveMemory()), memory.AvailableRAM), nil
}

func trimMetalHistory(caches, idle []*prefixCache, preferred map[*trieNode]int, memory discover.MemoryHeadroom, reserve int64) {
	active, pool := int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
	storageBefore := active + pool
	copyBytes := idleCopyBytes(idle)
	target := physicalHistoryLimit(memory, storageBefore, active, pool, reserve+copyBytes)
	shortfall := memory.FreeMemoryAboveTarget != nil && *memory.FreeMemoryAboveTarget < 0
	if memory.ReclaimBytes == 0 && !shortfall {
		if active <= target {
			return
		}
		// Do not stall the GPU when the reserve has nothing it may take.
		if _, n, _ := oldestColdHistory(caches, idle, preferred, true); n == nil {
			return
		}
	}
	// The scheduler serializes host operations, but GPU work can still be in
	// flight. Finish submitted work before dropping storage or reading allocator
	// counters for eviction. Lazy, unsubmitted graphs retain their own array refs.
	mlx.DefaultStream().Synchronize()
	pressure := memory.ReclaimBytes
	pool = int64(mlx.CacheMemory())
	if (pressure > 0 || shortfall) && pool > 0 {
		mlx.ClearCache()
		pressure = max(0, pressure-pool)
	}
	// Rising host compression asks each runner to yield cold owned history.
	// This is bounded feedback, not a prediction of which process caused pressure.
	reclaimed := reclaimColdHistory(caches, idle, pressure, preferred, true, func() int64 { return int64(mlx.ActiveMemory()) })
	active, pool = int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
	// Keep this physical-headroom baseline fixed: evicted buffers enter the
	// allocator pool until ClearCache below. Only usage and the copy reserve vary.
	short := shortfallLimit(memory, storageBefore, active, pool)
	target = trimHistoryToTarget(caches, idle, preferred, func(idleBytes int64) (limit int64, exceeded, soft bool) {
		copyBytes = idleBytes
		limit = physicalHistoryLimit(memory, storageBefore, active, pool, reserve+copyBytes)
		usage := int64(mlx.ActiveMemory())
		return limit, usage > limit, usage <= short
	})
	slog.Log(context.Background(), logutil.LevelTrace, "MLX cache memory", "available", memory.AvailableRAM, "compression_growth", memory.ReclaimBytes, "compression_reclaimed", reclaimed, "reusable", pool, "reserve", reserve+copyBytes, "target", target, "active_before", active, "active_after", mlx.ActiveMemory())
}

// physicalHistoryLimit accounts for native storage changes against the same
// host observation, including allocations completed while synchronizing.
// Re-reading Mach counters can return a cached sample
// and charge a physical shortfall twice, unnecessarily discarding the frontier.
func physicalHistoryLimit(memory discover.MemoryHeadroom, before, active, reusable, reserve int64) int64 {
	return min(max(1, before+memory.AvailableRAM-reserve), shortfallLimit(memory, before, active, reusable))
}

// shortfallLimit is the usage that leaves free memory at the host's target.
func shortfallLimit(memory discover.MemoryHeadroom, before, active, reusable int64) int64 {
	if memory.FreeMemoryAboveTarget != nil {
		if immediate := *memory.FreeMemoryAboveTarget + before - active - reusable; immediate < 0 {
			return max(1, active+immediate)
		}
	}
	return math.MaxInt64
}
