package mlxrunner

import "github.com/ollama/ollama/mlx"

// historyRetention chooses budgets and eviction behavior. Observation lifetime,
// periodic checks and workspace measurement belong to cacheRetention.
type historyRetention interface {
	// trim returns the per-cache allowance to apply to newly created slots.
	trim(retainedHistory) int64
}

// Keep reclamation local to this runner. Revisit cross-runner pruning after
// disk paging, with headroom for each model's active KV and workspace;
// fitting both sets of weights alone need not improve throughput.
func (s *batchScheduler) trimSnapshots(incoming queuedRequest, destination int) {
	if !s.hasPrefixCache() {
		return
	}
	if s.retention == nil {
		s.retention = newCacheRetention(s.r.parallel)
	}
	if !s.retention.enabled() {
		return
	}
	var caches, idle []*prefixCache
	var working int64
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		for _, c := range []*prefixCache{slot.cache, slot.scoreCache} {
			if c == nil {
				continue
			}
			caches = append(caches, c)
			if c == slot.activeCache() {
				working += int64(c.liveBytes())
			} else {
				idle = append(idle, c)
			}
		}
	}
	s.r.snapshotLimitBytes = s.retention.trim(retainedHistory{
		caches: caches, idle: idle,
		matchingHistory: func() map[*trieNode]int { return s.matchingHistory(incoming, destination) },
		working:         working, admitting: incoming != nil,
	})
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
		return nil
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
	return preferred
}

// Allow one idle row to restore history or copy shared buffers on admission.
func idleCopyBytes(idle []*prefixCache) int64 {
	var bytes int64
	for _, c := range idle {
		bytes = max(bytes, int64(c.liveBytes()))
	}
	return bytes
}

// retainedHistory is the cache state for one maintenance pass. Policies borrow
// these caches; the scheduler owns their lifetime and chooses admission preference.
type retainedHistory struct {
	caches, idle       []*prefixCache
	matchingHistory    func() map[*trieNode]int
	workspace, working int64
	admitting          bool
}

// Resolve admission preference only when the policy needs it. In particular,
// Metal's bounded fallback does no matching work while caches remain within it.
func (h retainedHistory) preferredHistory() map[*trieNode]int {
	if h.matchingHistory != nil {
		return h.matchingHistory()
	}
	return nil
}

func setHistoryLimit(caches []*prefixCache, limit int64) {
	for _, c := range caches {
		c.limitBytes = limit
	}
}

// trimHistoryToTarget owns the eviction loop for both policies. The caller must
// synchronize submitted GPU work first. Recompute the idle-copy allowance after
// each eviction: losing an idle frontier can also release its live buffers.
// budget supplies the target, whether usage exceeds it, and whether to protect
// the next request's restore points. Victim selection stays in evictColdHistory.
func trimHistoryToTarget(caches, idle []*prefixCache, preferred map[*trieNode]int, budget func(idleBytes int64) (limit int64, exceeded, soft bool)) int64 {
	var limit int64
	changed := false
	for {
		var exceeded, soft bool
		limit, exceeded, soft = budget(idleCopyBytes(idle))
		if !exceeded || !evictColdHistory(caches, idle, preferred, soft) {
			break
		}
		changed = true
	}
	if changed {
		mlx.ClearCache()
	}
	return limit
}
