package mlxrunner

import (
	"context"
	"log/slog"
	"math"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
)

// Check memory at most once per interval during inference or idle time.
// Admission requests an immediate check. Reclamation waits for GPU completion;
// elapsed time never grants permission to free in-flight storage.
const snapshotCheckInterval = time.Second

// Keep reclamation local to this runner. Revisit cross-runner pruning after
// disk paging, with headroom for each model's active KV and workspace;
// fitting both sets of weights alone need not improve throughput.
func (s *batchScheduler) trimSnapshots(incoming queuedRequest, destination int) {
	if !s.hasPrefixCache() || !mlx.MetalIsAvailable() {
		return
	}
	if s.snapshotTimer == nil {
		s.snapshotTimer = time.NewTimer(snapshotCheckInterval)
	} else {
		s.snapshotTimer.Reset(snapshotCheckInterval)
	}
	caches := s.cacheSlots()
	var idle []*prefixCache
	var working int64
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		for _, c := range []*prefixCache{slot.cache, slot.scoreCache} {
			if c == nil {
				continue
			}
			if c == slot.activeCache() {
				working += int64(c.liveBytes())
			} else {
				idle = append(idle, c)
			}
		}
	}
	s.limitArrays(caches, idle, incoming, destination)
	var observation discover.MemoryHeadroom
	var err error
	if s.memory == nil {
		s.memory, err = discover.NewMemoryMonitor()
	}
	if err == nil {
		observation, err = s.memory.Read()
	}
	if err != nil {
		s.r.snapshotLimitBytes = maxPagedOutBytes / int64(max(1, s.r.parallel))
		overLimit := false
		for _, c := range caches {
			if c == nil {
				continue
			}
			c.limitBytes = s.r.snapshotLimitBytes
			overLimit = overLimit || c.pagedOutBytes > c.limitBytes
		}
		if overLimit {
			mlx.DefaultStream().Synchronize()
			preferred := s.matchingHistory(incoming, destination)
			// Keep scheduler slot numbers even while enforcing one cache's
			// fallback limit, so a peer can replay the same eviction.
			candidates := make([]*prefixCache, len(caches))
			for i, c := range caches {
				if c == nil {
					continue
				}
				candidates[i] = c
				for c.pagedOutBytes > c.limitBytes && evictColdHistory(candidates, nil, preferred, false) {
				}
				candidates[i] = nil
			}
			mlx.ClearCache()
		}
		return
	}
	s.r.snapshotLimitBytes = math.MaxInt64
	for _, c := range caches {
		if c == nil {
			continue
		}
		c.limitBytes = math.MaxInt64
	}
	// Active rows may need a copy before writing shared buffers. The idle-row
	// allowance is measured during trimming because eviction can release it.
	trimHistory(s.r.checkpoints, caches, idle, s.matchingHistory(incoming, destination), observation, s.snapshotWorkspace+working)
}

// limitArrays evicts cold history while live arrays exceed half of MLX's
// resource limit, leaving the rest for weights and in-flight work. Each trie
// node holds buffers for every cache layer, so short requests can hit the
// limit long before memory runs low.
func (s *batchScheduler) limitArrays(caches, idle []*prefixCache, incoming queuedRequest, destination int) {
	if s.arrayLimit == 0 {
		s.arrayLimit = -1
		if limit, err := mlx.ResourceLimit(); err == nil && limit > 0 {
			s.arrayLimit = limit / 2
		}
	}
	if s.arrayLimit < 0 || mlx.LiveArrays() <= s.arrayLimit {
		return
	}
	before := mlx.LiveArrays()
	trimArrays(caches, idle, s.matchingHistory(incoming, destination), s.arrayLimit)
	logutil.Trace("MLX array limit", "limit", s.arrayLimit, "before", before, "after", mlx.LiveArrays())
}

// trimArrays evicts cold history until at most limit arrays are live.
func trimArrays(caches, idle []*prefixCache, preferred map[*trieNode]int, limit int) {
	for mlx.LiveArrays() > limit && evictColdHistory(caches, idle, preferred, false) {
	}
}

// Prefer the arriving request's matching paths, including peer-slot donors.
// This is an eviction preference, not a reservation: severe pressure can still
// discard them. Longer matches take precedence over a shared system prefix.
// Only the destination may reuse local state; donors must have complete saved
// checkpoints. Match media identities and draft lookahead just as lookup does.
func (s *batchScheduler) matchingHistory(incoming queuedRequest, destination int) map[*trieNode]int {
	var tokens []int32
	var items []mediaItem
	score := false
	switch req := incoming.(type) {
	case request:
		tokens, items = req.Tokens, req.MediaItems
	case *evaluationRequest:
		tokens, items, score = req.tokens, req.items, true
	default:
		if s.r == nil {
			return nil
		}
		return s.r.checkpoints.pendingPreference(nil, s.cacheSlots())
	}
	keys := effectiveKeyTokens(tokens, items)
	maxReuse := len(tokens)
	if !score {
		maxReuse = max(0, maxReuse-1) // Generation needs a decode seed.
	}
	preferred := make(map[*trieNode]int)
	for i, slot := range s.slots {
		if slot == nil {
			continue
		}
		c := slot.cache
		if score {
			c = slot.scoreCache
		}
		if c == nil || c.root == nil {
			continue
		}
		plan := c.prefillPlan(len(tokens), items)
		cacheKeys := plan.tag(c.key(keys))
		var path []*trieNode
		var matched int
		if i == destination {
			path, matched = findBestMatch(c.root, cacheKeys[:min(maxReuse, len(cacheKeys))])
			reuse := matched
			if item := insideAtomicItem(items, reuse); item != nil {
				reuse = item.pos
			}
			if reuse = plan.restoreOffset(reuse); reuse < matched {
				path, matched = findBestMatch(c.root, cacheKeys[:reuse])
			}
		} else {
			path, matched = c.sharedPrefix(cacheKeys, min(maxReuse, len(cacheKeys)), items, plan)
		}
		for _, n := range path {
			preferred[n] = matched
		}
	}
	if s.r == nil {
		return preferred
	}
	return s.r.checkpoints.pendingPreference(preferred, s.cacheSlots())
}

// pendingPreference keeps unsaved idle history out of soft eviction until its
// checkpoint is written. Unsupported requests keep the default frontier guard
// when pending work turns the preference map non-nil.
func (p *runnerCheckpoints) pendingPreference(preferred map[*trieNode]int, caches []*prefixCache) map[*trieNode]int {
	if p == nil {
		return preferred
	}
	var pending []*trieNode
	for _, q := range p.pending {
		if q == nil || q.cache == nil || q.err != nil {
			continue
		}
		writing := q.store != nil && q.store.job != nil && q.store.job.pending == q
		if len(q.nodes) == 0 && !writing {
			continue
		}
		pending = append(pending, q.nodes...)
		pending = append(pending, q.tip)
		if writing {
			pending = append(pending, q.store.job.node)
		}
	}
	if len(pending) == 0 {
		return preferred
	}
	out := make(map[*trieNode]int, len(preferred)+len(pending))
	for n, score := range preferred {
		out[n] = score
	}
	protect := func(n *trieNode) {
		if n != nil && n.parent != nil && out[n] <= 0 {
			out[n] = 1
		}
	}
	if preferred == nil {
		for _, c := range caches {
			if c == nil || len(c.activePath) == 0 {
				continue
			}
			last := len(c.activePath) - 1
			protect(c.activePath[last])
			if last > 0 {
				protect(c.activePath[last-1])
			}
		}
	}
	for _, node := range pending {
		for n := node; n != nil && n.parent != nil; n = n.parent {
			protect(n)
		}
	}
	return out
}

func trimHistory(checkpoints *runnerCheckpoints, caches, idle []*prefixCache, preferred map[*trieNode]int, memory discover.MemoryHeadroom, reserve int64) {
	preferred = checkpoints.pendingPreference(preferred, caches)
	active, pool := int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
	storageBefore := active + pool
	copyBytes := idleCopyBytes(idle)
	target := physicalHistoryLimit(memory, storageBefore, active, pool, reserve+copyBytes)
	shortfall := memory.FreeMemoryAboveTarget != nil && *memory.FreeMemoryAboveTarget < 0
	critical := memory.Pressure == discover.PressureCritical
	urgent := shortfall || critical
	if memory.ReclaimBytes == 0 && !urgent {
		if active <= target {
			return
		}
		// Do not stall the GPU when the reserve has nothing it may take.
		if _, n, _ := oldestColdHistory(caches, idle, preferred, true); n == nil && len(checkpoints.savedVictims(caches, idle, preferred)) == 0 {
			return
		}
	}
	// The scheduler serializes host operations, but GPU work can still be in
	// flight. Finish submitted work before dropping storage or reading allocator
	// counters for eviction. Lazy, unsubmitted graphs retain their own array refs.
	mlx.DefaultStream().Synchronize()
	pressure := memory.ReclaimBytes
	pool = int64(mlx.CacheMemory())
	if (pressure > 0 || urgent) && pool > 0 {
		mlx.ClearCache()
		pressure = max(0, pressure-pool)
	}
	// Mild compression feedback may prune old checkpoints, but a disk copy
	// does not make the latest resume point disposable. Whole saved rows yield
	// only to urgent pressure or the headroom budget below.
	var reclaimed int64
	if critical {
		reclaimed = checkpoints.reclaimSaved(caches, idle, preferred, pressure)
	}
	reclaimed += reclaimColdHistory(caches, idle, max(0, pressure-reclaimed), preferred)
	active, pool = int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
	// Keep this physical-headroom baseline fixed: evicted buffers enter the
	// allocator pool until ClearCache below. Only usage and the copy reserve vary.
	short := shortfallLimit(memory, storageBefore, active, pool)
	changed := false
	waited := false
	for {
		// Evicting an idle slot's last history also releases its live buffers.
		// Stop reserving room to copy those buffers before choosing another victim.
		copyBytes = idleCopyBytes(idle)
		target = physicalHistoryLimit(memory, storageBefore, active, pool, reserve+copyBytes)
		usage := int64(mlx.ActiveMemory())
		if usage <= target && !critical {
			break
		}
		// Release one saved row, then recalculate its copy allowance before
		// choosing another. A large row can remove the entire shortfall.
		if victims := checkpoints.savedVictims(caches, idle, preferred); len(victims) > 0 {
			checkpoints.release(caches, victims[:1])
			changed = true
			continue
		}
		if urgent && !waited {
			waited = true
			ctx, cancel := context.WithTimeout(context.Background(), checkpointPressureTimeout)
			ready := checkpoints.finishPending(ctx, caches, idle, preferred)
			cancel()
			if ready {
				continue
			}
		}
		// A physical shortfall or critical OS pressure overrides protection of
		// the next resume point; active working state is never a candidate.
		if !evictColdHistory(caches, idle, preferred, usage <= short && !critical) {
			break
		}
		changed = true
	}
	if changed {
		// Return the evicted buffers from MLX's allocator pool to the OS.
		mlx.ClearCache()
	}
	slog.Log(context.Background(), logutil.LevelTrace, "MLX cache memory", "available", memory.AvailableRAM, "pressure", memory.Pressure, "compression_growth", memory.ReclaimBytes, "compression_reclaimed", reclaimed, "reusable", pool, "reserve", reserve+copyBytes, "target", target, "active_before", active, "active_after", mlx.ActiveMemory())
}

// Allow one idle row to restore history or copy shared buffers on admission.
func idleCopyBytes(idle []*prefixCache) int64 {
	var bytes int64
	for _, c := range idle {
		bytes = max(bytes, int64(c.liveBytes()))
	}
	return bytes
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
