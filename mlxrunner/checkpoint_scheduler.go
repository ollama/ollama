// Completed turns replace their conversation's pending checkpoints, saved after a quiet interval
// or sooner on shutdown or urgent pressure. Between inference steps, the MLX
// thread stages bounded, owned chunks; a file worker writes and
// closes them before publishing a complete checkpoint. Saved idle state can then
// be released from RAM. Restore uses read-only mappings to copy checked tensor
// bytes into independent MLX arrays, yielding between layers. Missing or invalid
// checkpoints fall back to prompt processing.
package mlxrunner

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
)

// runnerCheckpoints shares one disk index per cache layout across all slots.
// The scheduler is its sole owner; only bounded file operations run elsewhere.
type runnerCheckpoints struct {
	manifest  *manifest.Manifest
	layout    cacheLayout
	dir       string
	ready     chan struct{}
	stores    map[checkpointStoreKey]*checkpointCache
	pending   []*pendingCheckpoint
	idleAge   time.Duration
	diskLimit int64
	diskTTL   time.Duration
}

type checkpointStoreKey struct {
	adapter manifest.AdapterRef
	layout  string
}

type pendingCheckpoint struct {
	store      *checkpointCache
	cache      *prefixCache
	epoch      uint64
	tip        *trieNode
	end        int
	edges      [][]trieKey // borrowed immutable token edges, from tip to root
	nodes      []*trieNode
	media      []checkpointMedia
	used       time.Time
	writeAfter time.Time
	err        error  // A failed save stays stopped until the next completed request.
	saved      string // file covering the complete live state, if one was saved
}

func newRunnerCheckpoints(m *manifest.Manifest) *runnerCheckpoints {
	policy, enabled, err := loadCachePolicy()
	if err != nil {
		slog.Warn("Persistent KV cache unavailable", "error", err)
		return nil
	}
	if !enabled {
		return nil
	}
	if err := os.MkdirAll(policy.dir, 0o700); err != nil {
		slog.Warn("Persistent KV cache unavailable", "error", err)
		return nil
	}
	total, _, err := cacheDiskSpace(policy.dir)
	if err != nil {
		slog.Warn("Persistent KV cache unavailable", "error", err)
		return nil
	}
	limit := policy.diskBudget(total)
	if limit < cacheMinDiskSize {
		slog.Warn("Persistent KV cache disabled: too little space to enable disk paging", "limit", limit, "minimum", cacheMinDiskSize)
		return nil
	}
	return &runnerCheckpoints{
		manifest:  m,
		dir:       policy.dir,
		ready:     make(chan struct{}, 1),
		stores:    make(map[checkpointStoreKey]*checkpointCache),
		idleAge:   policy.idleAge,
		diskLimit: limit,
		diskTTL:   policy.diskTTL,
	}
}

func (p *runnerCheckpoints) open(c *prefixCache) *checkpointCache {
	if p == nil || c == nil || len(c.caches) == 0 {
		return nil
	}
	var layout strings.Builder
	fmt.Fprintln(&layout, c.draftLookahead)
	p.layout.writeTo(&layout)
	for _, layer := range c.caches {
		fmt.Fprintf(&layout, "%T\n", layer)
	}
	key := checkpointStoreKey{adapter: c.adapter, layout: layout.String()}
	if d, exists := p.stores[key]; exists {
		return d
	}
	p.stores[key] = nil // An unavailable store never fails the model load.
	runtimeID, modelID, err := cacheIdentity(p.manifest, c, p.layout)
	if err != nil {
		slog.Warn("Persistent KV identity unavailable", "error", err)
		return nil
	}
	identity := runtimeID + "-" + modelID
	ctx, cancel := context.WithTimeout(context.Background(), checkpointOpenTimeout)
	defer cancel()
	store, err := openCacheDiskStore(ctx, p.dir, identity, p.diskLimit, p.diskTTL)
	if err != nil {
		slog.Warn("Persistent KV store unavailable", "error", err)
		return nil
	}
	d, err := openCheckpointCache(ctx, store, identity, c.caches, p.ready)
	if err != nil {
		store.close()
		slog.Warn("Persistent KV recovery unavailable", "error", err)
		return nil
	}
	p.stores[key] = d
	logutil.Trace("KV disk cache opened", "directory", store.dir, "checkpoints", len(d.saved), "bytes", d.bytes, "configured_limit", store.limit, "free_reserve", store.reserve)
	return d
}

func (p *runnerCheckpoints) completed(s *cacheSession) {
	if p == nil || s == nil || len(s.cache.activePath) < 2 {
		return
	}
	c := s.cache
	tip := c.activePath[len(c.activePath)-1]
	if tip.endOffset > maxCheckpointTokens {
		return
	}
	d := p.open(c)
	if d == nil {
		return
	}
	// Keep a prompt restore point as well as the latest reply. Recurrent and
	// wrapped sliding state cannot rewind a reply checkpoint to the prompt.
	var nodes []*trieNode
	for i := len(c.activePath) - 2; i > 0; i-- {
		if c.activePath[i].user {
			nodes = append(nodes, c.activePath[i])
			break
		}
	}
	nodes = append(nodes, c.activePath[len(c.activePath)-1])
	// Coalesce only continuations. A different conversation can use the same
	// slot while the old one waits to be written from its retained snapshots.
	p.pending = slices.DeleteFunc(p.pending, func(q *pendingCheckpoint) bool {
		return q.cache == c && (!q.refreshTip() || slices.Contains(c.activePath, q.tip))
	})
	q := &pendingCheckpoint{store: d, cache: c, epoch: c.epoch, tip: tip, end: tip.endOffset, nodes: nodes, used: time.Now()}
	for n := tip; n.parent != nil; n = n.parent {
		q.edges = append(q.edges, n.tokens)
	}
	q.writeAfter = q.used.Add(checkpointWriteDelay)
	for _, item := range s.items {
		q.media = append(q.media, checkpointMedia{item.pos, item.length, item.digest})
	}
	p.pending = append(p.pending, q)
	select {
	case p.ready <- struct{}{}:
	default:
	}
}

// refreshTip follows trie compaction and reports whether the saved endpoint remains.
func (q *pendingCheckpoint) refreshTip() bool {
	if checkpointRetained(q.cache, q.tip) && q.tip.endOffset == q.end {
		return true
	}
	// Merging a prompt and reply detaches the reply node without losing its
	// state. Locate that exact endpoint; an interior match cannot restore a
	// recurrent cache and is not a replacement for the completed conversation.
	keys := make([]trieKey, q.end)
	at := q.end
	for _, edge := range q.edges {
		at -= len(edge)
		copy(keys[at:], edge)
	}
	path, matched := findBestMatch(q.cache.root, keys)
	if matched == 0 || matched != q.end || path[len(path)-1].endOffset != matched {
		return false
	}
	q.tip = path[len(path)-1]
	if !slices.Contains(q.nodes, q.tip) {
		q.nodes = append(q.nodes, q.tip)
	}
	return true
}

// maintain advances local writes and selects idle slots whose durable state can
// leave RAM. The caller applies that decision separately; peers must not repeat
// the local timer or disk-existence checks.
func (p *runnerCheckpoints) maintain(slots []*prefixCache) []int {
	if p == nil {
		return nil
	}
	var release []int
	for _, d := range p.stores {
		if d == nil || d.job == nil {
			continue
		}
		job := d.job
		_, err := d.step()
		if d.job != nil {
			continue
		}
		q := job.pending
		if q != nil && slices.Contains(p.pending, q) {
			if err != nil && !errors.Is(err, context.Canceled) {
				q.err = err
				slog.Debug("KV checkpoint write failed", "error", err)
			} else if err == nil && q.epoch == q.cache.epoch && len(job.record.Keys) >= q.cache.minCacheOffset() {
				q.saved = job.file.Path()
			}
			// An idle slot can be compacted while its file is being written
			// or published. Save the surviving reply without a disk-error delay.
			compacted := job.node.endOffset != len(job.record.Keys) || !checkpointRetained(q.cache, job.node)
			if errors.Is(err, context.Canceled) || compacted {
				node := job.node
				if !checkpointRetained(q.cache, node) && q.epoch == q.cache.epoch && len(q.cache.activePath) > 1 {
					node = q.cache.activePath[len(q.cache.activePath)-1]
				}
				if checkpointRetained(q.cache, node) && !slices.Contains(q.nodes, node) {
					q.nodes = append(q.nodes, node)
				}
			}
		}
	}
	p.pending = slices.DeleteFunc(p.pending, func(q *pendingCheckpoint) bool { return !q.refreshTip() })
	for _, q := range p.pending {
		c := q.cache
		if q.store.job != nil || q.err != nil {
			continue
		}
		// Skip obsolete or already-saved nodes in this round. Only an actual
		// write needs a later I/O completion to advance the queue.
		for len(q.nodes) > 0 {
			node := q.nodes[0]
			if !checkpointRetained(c, node) {
				q.nodes = q.nodes[1:]
				continue
			}
			var media []checkpointMedia
			for _, m := range q.media {
				if m.Position < node.endOffset+c.draftLookahead {
					media = append(media, m)
				}
			}
			alreadySaved := false
			for _, saved := range q.store.saved {
				if !saved.record.matchesNode(node) || !slices.Equal(saved.record.Media, media) {
					continue
				}
				if saved.touch() {
					if q.epoch == c.epoch && node.endOffset >= c.minCacheOffset() {
						q.saved = saved.file.Path()
					}
					alreadySaved = true
					break
				}
			}
			if alreadySaved {
				q.nodes = q.nodes[1:]
				continue
			}
			if time.Now().Before(q.writeAfter) {
				break
			}
			q.nodes = q.nodes[1:]
			if err := q.store.start(c, node, media); err != nil {
				if errors.Is(err, context.Canceled) {
					continue
				}
				q.err = err
				slog.Debug("KV checkpoint admission failed", "error", err)
			} else {
				q.store.job.pending = q
			}
			break
		}
		if len(q.nodes) > 0 || q.store.job != nil || q.err != nil {
			continue
		}
		if index := slices.Index(slots, c); index >= 0 && q.epoch == c.epoch && p.idleAge >= 0 && time.Since(q.used) >= p.idleAge {
			if p.canRelease(c) {
				release = append(release, index)
			}
		}
	}
	// Historical entries need no idle-release timer once their writes finish.
	p.pending = slices.DeleteFunc(p.pending, func(q *pendingCheckpoint) bool {
		return q.epoch != q.cache.epoch && len(q.nodes) == 0 && (q.store.job == nil || q.store.job.pending != q)
	})
	slices.Sort(release)
	return release
}

func (p *runnerCheckpoints) current(c *prefixCache) *pendingCheckpoint {
	for _, q := range p.pending {
		if q.cache == c && q.epoch == c.epoch {
			return q
		}
	}
	return nil
}

func (p *runnerCheckpoints) canRelease(c *prefixCache) bool {
	q := p.current(c)
	if q == nil || !q.canRelease() {
		return false
	}
	// Releasing a slot closes its whole trie, including other conversations.
	for _, other := range p.pending {
		if other.cache == c && other.err == nil && (len(other.nodes) > 0 || other.store.job != nil && other.store.job.pending == other) {
			return false
		}
	}
	// Historical saves leave the pending queue. Check the disk index for every
	// branch endpoint; saving the latest request alone does not cover siblings.
	saved := true
	walkNodes(c.root, func(n *trieNode) bool {
		if len(n.children) > 0 || n == q.tip {
			return true
		}
		for _, s := range q.store.saved {
			if s.record.matchesNode(n) {
				if _, err := os.Stat(s.file.Path()); err == nil {
					return true
				}
			}
		}
		saved = false
		return false
	})
	return saved
}

func (q *pendingCheckpoint) canRelease() bool {
	if q.cache.epoch != q.epoch || q.saved == "" {
		return false
	}
	// Disk eviction may have removed the saved state since the write completed.
	// Keep the resident copy in that case; rewriting it would evict a more
	// recently used conversation. A peer can still evict it after this check,
	// which is an ordinary cache miss, never permission to use partial state.
	if _, err := os.Stat(q.saved); err != nil {
		return false
	}
	return true
}

func (p *runnerCheckpoints) release(slots []*prefixCache, indexes []int) {
	for _, index := range indexes {
		c := slots[index]
		c.close()
		p.pending = slices.DeleteFunc(p.pending, func(q *pendingCheckpoint) bool { return q.cache == c })
		logutil.Trace("Released persisted idle KV state", "slot", index)
	}
}

// reclaimSaved gives pressure relief a cheap first choice: inactive state
// which can already be restored from disk, oldest conversation first. The
// caller supplies idle slots; a saved checkpoint never makes active KV evictable.
func (p *runnerCheckpoints) reclaimSaved(slots, idle []*prefixCache, preferred map[*trieNode]int, bytes int64) int64 {
	if p == nil || bytes <= 0 {
		return 0
	}
	before := mlx.ActiveMemory()
	for _, index := range p.savedVictims(slots, idle, preferred) {
		if int64(before-mlx.ActiveMemory()) >= bytes {
			break
		}
		p.release(slots, []int{index})
	}
	released := int64(before - mlx.ActiveMemory())
	if released > 0 {
		mlx.ClearCache()
	}
	return released
}

// savedVictims is the only step that consults local checkpoint availability.
// Applying its slot indexes needs neither a pending write nor a local file.
func (p *runnerCheckpoints) savedVictims(slots, idle []*prefixCache, preferred map[*trieNode]int) []int {
	if p == nil {
		return nil
	}
	// A disk copy is cheaper to discard only among equally useful resident
	// prefixes. Never evict the arriving request's match ahead of colder history.
	_, cold, _ := oldestColdHistory(slots, idle, preferred, false)
	var victims []int
	for i, c := range slots {
		if c == nil || cold != nil && preferred[c.root] > preferred[cold] {
			continue
		}
		if slices.Contains(idle, c) && p.canRelease(c) {
			victims = append(victims, i)
		}
	}
	slices.SortStableFunc(victims, func(a, b int) int {
		return cmp.Or(cmp.Compare(preferred[slots[a].root], preferred[slots[b].root]), p.current(slots[a]).used.Compare(p.current(slots[b]).used))
	})
	return victims
}

// finishPending gives an already queued checkpoint a bounded chance to finish
// before pressure forces its resident state to be discarded. The caller selects
// and releases each saved victim, recalculating its budget after every release.
func (p *runnerCheckpoints) finishPending(ctx context.Context, slots, idle []*prefixCache, preferred map[*trieNode]int) bool {
	if p == nil {
		return false
	}
	for ctx.Err() == nil {
		for _, q := range p.pending {
			if slices.Contains(idle, q.cache) {
				q.writeAfter = time.Time{}
			}
		}
		mlx.Scoped(func() { p.maintain(nil) })
		if len(p.savedVictims(slots, idle, preferred)) > 0 {
			return true
		}
		pending := false
		for _, q := range p.pending {
			if slices.Contains(idle, q.cache) && q.err == nil {
				pending = pending || len(q.nodes) > 0 || q.store.job != nil && q.store.job.pending == q
			}
		}
		if !pending {
			return false
		}
		select {
		case <-ctx.Done():
		case <-p.wake():
		}
	}
	return false
}

func (p *runnerCheckpoints) wake() <-chan struct{} {
	if p == nil {
		return nil
	}
	return p.ready
}

// I/O completions wake the scheduler themselves. A timer is needed only for
// delayed writes or releasing saved idle state under the chosen policy.
func (p *runnerCheckpoints) timer() <-chan time.Time {
	if p == nil {
		return nil
	}
	var next time.Time
	for _, q := range p.pending {
		if q.store.job != nil || q.err != nil {
			continue
		}
		var due time.Time
		if len(q.nodes) > 0 {
			due = q.writeAfter
		} else if p.idleAge >= 0 && p.canRelease(q.cache) {
			due = q.used.Add(p.idleAge)
		} else {
			continue
		}
		if due.IsZero() {
			return time.After(0)
		}
		if next.IsZero() || due.Before(next) {
			next = due
		}
	}
	if next.IsZero() {
		return nil
	}
	return time.After(time.Until(next))
}

// closeAdapter drops the disk indexes and their namespace leases when the last
// slot releases this view. A later request can reopen its published checkpoints.
func (p *runnerCheckpoints) closeAdapter(ref manifest.AdapterRef) {
	if p == nil {
		return
	}
	p.pending = slices.DeleteFunc(p.pending, func(q *pendingCheckpoint) bool { return q.cache.adapter == ref })
	for key, store := range p.stores {
		if key.adapter == ref {
			store.close()
			delete(p.stores, key)
		}
	}
}

func (p *runnerCheckpoints) close() {
	if p == nil {
		return
	}
	for _, d := range p.stores {
		d.close()
	}
}

// flushCheckpoints finishes completed requests' writes before a normal model
// unload. The caller bounds the wait; a slow or unavailable disk must not keep
// the runner resident indefinitely. All cache access stays on the MLX worker.
func (r *Runner) flushCheckpoints(ctx context.Context) error {
	var saveErr error
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		pending := false
		err := r.onMLX(ctx, func() error {
			p := r.checkpoints
			if p == nil {
				return nil
			}
			for _, q := range p.pending {
				q.writeAfter = time.Time{}
			}
			mlx.Scoped(func() { p.maintain(nil) })
			for _, d := range p.stores {
				pending = pending || d != nil && d.job != nil
			}
			for _, q := range p.pending {
				if q.err != nil {
					if saveErr == nil {
						saveErr = q.err
					}
					continue
				}
				if len(q.nodes) > 0 {
					pending = true
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
		if !pending {
			return saveErr
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-r.checkpoints.wake():
		}
	}
}
