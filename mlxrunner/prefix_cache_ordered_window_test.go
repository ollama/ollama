package mlxrunner

import (
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// fakeOrderedWindowCache models cache.RotatingKVCache with ordered=true, the
// DFlash2 draft cache: a chronological buffer that retains the trailing window
// plus spare rows. Live rewind works only while the requested window's rows are
// still retained; once a write compacts the buffer, an older restore point must
// come from a snapshot.
type fakeOrderedWindowCache struct {
	tokens     []int32
	maxSize    int
	appendRows int
	spare      int

	bufStart int // absolute offset of the oldest retained row
	idx      int // retained rows
	capacity int // buffer capacity in rows

	tracker *snapshotTracker
	pending fakePending
}

func (c *fakeOrderedWindowCache) feed(tokens []int32) {
	start := len(c.tokens)
	end := start + len(tokens)
	for i, o := range c.pending.offsets {
		if c.pending.captured[i] != nil || o < start || o > end {
			continue
		}
		prefix := c.tokens
		if o > start {
			prefix = append(slices.Clone(c.tokens), tokens[:o-start]...)
		}
		s := &fakeSnapshot{tokens: slices.Clone(prefix), from: 0, to: o}
		c.tracker.track(s)
		c.pending.captured[i] = s
		c.pending.base = o
	}
	c.write(tokens)
}

func (c *fakeOrderedWindowCache) write(tokens []int32) {
	if len(tokens) == 0 {
		return
	}
	oldOffset := len(c.tokens)
	L := len(tokens)
	c.tokens = append(c.tokens, tokens...)
	if L <= c.appendRows {
		if c.capacity == 0 {
			c.bufStart = oldOffset
			c.capacity = max(L, c.spare)
		}
		if c.idx+L > c.capacity {
			keep := min(c.idx, c.maxSize)
			c.bufStart = oldOffset - keep
			c.idx = keep
			c.capacity = keep + max(L, c.spare)
		}
		c.idx += L
		return
	}
	keep := min(c.idx, c.maxSize-1)
	c.bufStart = oldOffset - keep
	c.idx = keep + L
	c.capacity = c.idx
}

func (c *fakeOrderedWindowCache) Update(keys, values *mlx.Array) (*mlx.Array, *mlx.Array) {
	return nil, nil
}
func (c *fakeOrderedWindowCache) State() []*mlx.Array { return nil }
func (c *fakeOrderedWindowCache) Offset() int         { return len(c.tokens) }

func (c *fakeOrderedWindowCache) Free() {
	c.tokens = nil
	c.bufStart, c.idx, c.capacity = 0, 0, 0
	c.pending = fakePending{}
}

func (c *fakeOrderedWindowCache) Snapshot(fromOffset int) cache.Snapshot {
	if len(c.tokens) == 0 || len(c.tokens) <= fromOffset {
		return nil
	}
	s := &fakeSnapshot{tokens: slices.Clone(c.tokens), from: 0, to: len(c.tokens)}
	c.tracker.track(s)
	return s
}

func (c *fakeOrderedWindowCache) Restore(snapshot cache.Snapshot, target int) bool {
	if target < 0 {
		return false
	}
	if snapshot == nil {
		if target >= len(c.tokens) {
			return target == len(c.tokens)
		}
		if target-c.bufStart < min(target, c.maxSize) {
			return false
		}
		delta := len(c.tokens) - target
		c.tokens = c.tokens[:target]
		c.idx -= delta
		return true
	}
	s := snapshot.(*fakeSnapshot)
	if target > s.to {
		return false
	}
	if target < s.to && s.to > c.maxSize {
		return false
	}
	c.tokens = slices.Clone(s.tokens)
	if target < len(c.tokens) {
		c.tokens = c.tokens[:target]
	}
	c.bufStart = max(0, target-c.maxSize)
	c.idx = min(target, c.maxSize)
	c.capacity = c.idx
	return true
}

func (c *fakeOrderedWindowCache) Merge(parent, child cache.Snapshot) cache.Snapshot {
	if parent != nil {
		parent.Close()
	}
	return child
}

func (c *fakeOrderedWindowCache) Split(snapshot cache.Snapshot, at int) (cache.Snapshot, cache.Snapshot) {
	return nil, snapshot
}

func (c *fakeOrderedWindowCache) PrepareSnapshots(offsets []int) {
	c.pending.prepare(len(c.tokens), offsets)
}
func (c *fakeOrderedWindowCache) TakeSnapshots() []cache.Snapshot { return c.pending.take() }

func TestPrefixCacheRestoreBeforeWrappedDraftWindow(t *testing.T) {
	logs := captureWarns(t)
	tracker := &snapshotTracker{}
	targetKV := &fakeRewindableCache{tracker: tracker}
	targetRecurrent := &fakeRecurrentCache{tracker: tracker}
	draft := &fakeOrderedWindowCache{maxSize: 4, appendRows: 2, spare: 3, tracker: tracker}
	pc := &prefixCache{caches: []cache.Cache{targetKV, targetRecurrent, draft}}
	defer pc.close()

	// Turn 1: a 12-token prompt captures a restore point just before the reply
	// (offset 8), then generates a reply. The bounded draft cache compacts
	// while the reply is appended and wraps past its sliding window.
	prompt := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	simulateRequest(t, pc, prompt, []int32{20, 21, 22}, 8)
	if draft.Offset() != 14 {
		t.Fatalf("draft offset = %d, want 14", draft.Offset())
	}

	// A follow-up matching 11 tokens diverges inside the reply node [8,14).
	// Wrapped draft state cannot follow the sliceable target cache to 11, but
	// the complete checkpoint at 8 must still be reused.
	next := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99, 30, 31, 32}
	session := pc.begin(next, nil)
	cached := len(next) - len(session.remaining)
	if cached != 8 {
		t.Errorf("cached %d tokens, want 8 (the restore point before the reply)", cached)
	}
	if out := logs(); strings.Contains(out, "failed to restore cache") {
		t.Errorf("cache restore warning fired:\n%s", out)
	}
	if cached == 8 {
		got := next[:cached]
		for name, tokens := range map[string][]int32{
			"target kv":        targetKV.tokens,
			"target recurrent": targetRecurrent.tokens,
			"draft":            draft.tokens,
		} {
			if !slices.Equal(tokens, got) {
				t.Errorf("%s tokens = %v, want %v", name, tokens, got)
			}
		}
	}
	session.close()
}
