package cache

import "github.com/ollama/ollama/mlx"

// HiddenCache retains backbone outputs for heads that read earlier tokens.
// It follows the same prefix snapshots as the attention and recurrent caches.
// Arrays are immutable: appending or restoring builds a new view or concatenation,
// so a snapshot never observes a later request's writes.
type HiddenCache struct {
	hidden       *mlx.Array
	scope        *mlx.Scope
	backingBytes int
	snapshots    pendingSnapshots
}

func NewHiddenCache() *HiddenCache { return &HiddenCache{scope: mlx.NewScope()} }

func (c *HiddenCache) Append(hidden *mlx.Array) {
	start := c.Offset()
	if c.hidden != nil {
		hidden = mlx.Concatenate([]*mlx.Array{c.hidden, hidden}, 1)
	}
	c.replace(hidden, hidden.NumBytes())
	for _, offset := range c.snapshots.scheduledIn(start, c.Offset()) {
		c.snapshots.captureReached(offset, func(int) Snapshot {
			if c.snapshots.base == offset {
				return nil
			}
			// Appends preserve earlier values. Keep private captures as ranges
			// until publication instead of retaining every growing prefix.
			return &hiddenSnapshot{scope: mlx.NewScope(), start: c.snapshots.base, end: offset}
		})
	}
}

func (c *HiddenCache) replace(hidden *mlx.Array, backingBytes int) {
	if c.hidden == nil {
		c.hidden = hidden
		c.scope.Attach(hidden)
	} else {
		c.hidden.Set(hidden)
	}
	c.backingBytes = backingBytes
}

func (c *HiddenCache) State() []*mlx.Array {
	if c.hidden == nil {
		return nil
	}
	return []*mlx.Array{c.hidden}
}

func (c *HiddenCache) Offset() int {
	if c.hidden == nil {
		return 0
	}
	return c.hidden.Dim(1)
}

func (c *HiddenCache) Free() {
	for _, s := range c.snapshots.take() {
		if s != nil {
			s.Close()
		}
	}
	c.scope.Close()
	c.scope = mlx.NewScope()
	c.hidden = nil
	c.backingBytes = 0
}

func (c *HiddenCache) PrepareSnapshots(offsets []int) { c.snapshots.prepare(c.Offset(), offsets) }

func (c *HiddenCache) TakeSnapshots() []Snapshot {
	c.freezePending()
	return c.snapshots.take()
}

// Freeze before publication or a rewind can change the captured prefix. Compact
// each range so the history budget charges its own storage, not the final prefix
// once per checkpoint. Queue the copies together on the existing MLX stream.
func (c *HiddenCache) freezePending() {
	mlx.Scoped(func() {
		var copies []*mlx.Array
		var rows *mlx.Array
		for _, snapshot := range c.snapshots.captured {
			if snapshot == nil {
				continue
			}
			s := snapshot.(*hiddenSnapshot)
			if s.hidden == nil {
				if rows == nil {
					rows = mlx.Arange(0, float64(c.hidden.Dim(0)), 1, mlx.DTypeInt32)
				}
				// Gather owns compact storage even for a nearly full view;
				// Contiguous may keep the larger backing allocation instead.
				s.hidden = c.hidden.Slice(mlx.Slice(), mlx.Slice(s.start, s.end), mlx.Slice()).TakeAxis(rows, 0)
				s.scope.Attach(s.hidden)
				s.backingBytes = s.hidden.NumBytes()
				copies = append(copies, s.hidden)
			}
		}
		if len(copies) > 0 {
			mlx.AsyncEval(copies...)
		}
	})
}

type hiddenSnapshot struct {
	hidden       *mlx.Array
	scope        *mlx.Scope
	start        int
	end          int // end offset while a scheduled capture is private
	backingBytes int
}

// Charge the whole backing array even for a view. This may overcount shared
// storage, but eviction must never undercount a small slice retaining a full row.
func (s *hiddenSnapshot) Size() int                    { return s.backingBytes }
func (s *hiddenSnapshot) Close()                       { s.scope.Close() }
func (s *hiddenSnapshot) SetMaterializeHook(func(int)) {}

func newHiddenSnapshot(hidden *mlx.Array, start, backingBytes int) *hiddenSnapshot {
	s := &hiddenSnapshot{hidden: hidden, scope: mlx.NewScope(), start: start, backingBytes: backingBytes}
	s.scope.Attach(hidden)
	return s
}

func (c *HiddenCache) snapshot(start, end int) Snapshot {
	if start == end {
		return nil
	}
	var snapshot *hiddenSnapshot
	mlx.Scoped(func() {
		hidden := c.hidden.Slice(mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
		backingBytes := c.backingBytes
		if hidden.NumBytes() < backingBytes {
			// A tiny final edge must not pin the full prefix after scheduled
			// captures have moved into compact storage.
			rows := mlx.Arange(0, float64(hidden.Dim(0)), 1, mlx.DTypeInt32)
			hidden = hidden.TakeAxis(rows, 0)
			backingBytes = hidden.NumBytes()
			mlx.AsyncEval(hidden)
		}
		snapshot = newHiddenSnapshot(hidden, start, backingBytes)
	})
	return snapshot
}

func (c *HiddenCache) Snapshot(start int) Snapshot { return c.snapshot(start, c.Offset()) }

func (c *HiddenCache) Restore(snapshot Snapshot, target int) bool {
	if target < 0 {
		return false
	}
	if target == 0 {
		c.Free()
		return true
	}
	if target <= c.Offset() {
		c.freezePending()
		c.replace(c.hidden.Slice(mlx.Slice(), mlx.Slice(0, target), mlx.Slice()), c.backingBytes)
		return true
	}
	if snapshot == nil {
		return false
	}
	s := snapshot.(*hiddenSnapshot)
	if s.start > c.Offset() || target > s.start+s.hidden.Dim(1) {
		return false
	}
	c.freezePending()
	part := s.hidden.Slice(mlx.Slice(), mlx.Slice(c.Offset()-s.start, target-s.start), mlx.Slice())
	if c.hidden == nil {
		c.replace(part, s.backingBytes)
	} else {
		c.Append(part)
	}
	return true
}

func (c *HiddenCache) Split(snapshot Snapshot, at int) (Snapshot, Snapshot) {
	if snapshot == nil {
		return nil, nil
	}
	s := snapshot.(*hiddenSnapshot)
	n := at - s.start
	if n <= 0 {
		return nil, s
	}
	if n >= s.hidden.Dim(1) {
		return s, nil
	}
	left := newHiddenSnapshot(s.hidden.Slice(mlx.Slice(), mlx.Slice(0, n), mlx.Slice()), s.start, s.backingBytes)
	right := newHiddenSnapshot(s.hidden.Slice(mlx.Slice(), mlx.Slice(n, mlx.End), mlx.Slice()), at, s.backingBytes)
	s.Close()
	return left, right
}

func (c *HiddenCache) Merge(parent, child Snapshot) Snapshot {
	if parent == nil || child == nil {
		if parent != nil {
			parent.Close()
		}
		if child != nil {
			child.Close()
		}
		return nil
	}
	a, b := parent.(*hiddenSnapshot), child.(*hiddenSnapshot)
	joined := mlx.Concatenate([]*mlx.Array{a.hidden, b.hidden}, 1)
	s := newHiddenSnapshot(joined, a.start, joined.NumBytes())
	mlx.AsyncEval(joined)
	a.Close()
	b.Close()
	return s
}
