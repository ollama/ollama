package mlxrunner

import (
	"sync/atomic"
	"time"
)

// Summing cache sizes walks every slot, so do it at most this often while
// requests run.
const cacheStatsInterval = 500 * time.Millisecond

// cacheStats holds the cache size last published by the scheduler, so status
// requests can read it without touching MLX state.
type cacheStats struct {
	bytes     atomic.Uint64
	published time.Time // scheduler goroutine only
}

// publishCacheStats sums the live KV caches and saved prefix snapshots of
// every slot. force skips the throttle so the size settles once the
// scheduler goes idle.
func (s *batchScheduler) publishCacheStats(force bool) {
	stats := &s.r.cacheStats
	if !force && time.Since(stats.published) < cacheStatsInterval {
		return
	}
	stats.published = time.Now()

	var total uint64
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		for _, c := range []*prefixCache{slot.cache, slot.scoreCache} {
			if c != nil {
				total += uint64(c.liveBytes()) + uint64(c.pagedOutBytes)
			}
		}
	}
	stats.bytes.Store(total)
}
