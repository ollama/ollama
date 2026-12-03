package mlxrunner

import (
	"sync/atomic"
	"time"
)

// Publishing walks every slot's caches, so throttle it while requests run.
const cacheStatsInterval = 500 * time.Millisecond

// cacheStats holds the KV storage totals last published by the scheduler, so
// status requests can read them without touching scheduler or MLX state.
type cacheStats struct {
	kvCache     atomic.Int64
	kvSnapshots atomic.Int64
	published   time.Time // scheduler goroutine only
}

// publishCacheStats records live KV bytes and saved snapshot bytes across all
// slots. It runs on the MLX worker; force skips the throttle so the totals
// settle once the scheduler goes idle.
func (s *batchScheduler) publishCacheStats(force bool) {
	stats := &s.r.cacheStats
	if !force && time.Since(stats.published) < cacheStatsInterval {
		return
	}
	stats.published = time.Now()

	var live, snapshots int64
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		for _, c := range []*prefixCache{slot.cache, slot.scoreCache} {
			if c == nil {
				continue
			}
			live += int64(c.liveBytes())
			snapshots += c.pagedOutBytes
		}
	}
	stats.kvCache.Store(live)
	stats.kvSnapshots.Store(snapshots)
}
