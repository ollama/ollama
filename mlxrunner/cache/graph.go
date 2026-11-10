package cache

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// GraphCache owns one model's complete, opaque graph state. Only reached
// forward boundaries can be snapshotted; recurrent state cannot be sliced.
type GraphCache struct {
	initializer func() []*mlx.Array
	state       []*mlx.Array
	scope       *mlx.Scope
	offset      int
	initialized bool

	snapshots    pendingSnapshots
	nextSnapshot int
}

var _ Cache = (*GraphCache)(nil)

// NewGraphCache defers the initializer until State is first needed after reset.
func NewGraphCache(initializer func() []*mlx.Array) *GraphCache {
	if initializer == nil {
		panic("graph cache: nil initializer")
	}
	return &GraphCache{initializer: initializer, scope: mlx.NewScope()}
}

// State borrows the exact graph input roots, not scheduled snapshot roots.
// Callers may build dependencies but must not mutate or release these handles.
func (c *GraphCache) State() []*mlx.Array {
	if !c.initialized {
		c.replace(c.initializer())
	}
	return slices.Clone(c.state)
}

func (c *GraphCache) Offset() int { return c.offset }

// Update borrows the complete output state and retains independent handles.
// offset is absolute. The caller must stop at every NextSnapshotOffset.
func (c *GraphCache) Update(state []*mlx.Array, offset int) {
	if offset < c.offset {
		panic(fmt.Sprintf("graph cache: cannot move backwards from %d to %d", c.offset, offset))
	}
	if next, ok := c.NextSnapshotOffset(); ok && offset > next {
		panic(fmt.Sprintf("graph cache: update to %d crossed scheduled snapshot offset %d", offset, next))
	}
	c.replace(state)
	c.offset = offset
	c.captureBoundary()
}

func (c *GraphCache) replace(state []*mlx.Array) {
	for i, a := range state {
		if a == nil {
			panic(fmt.Sprintf("graph cache: state root %d is nil", i))
		}
	}
	if c.initialized && len(state) != len(c.state) {
		panic(fmt.Sprintf("graph cache: state root count changed from %d to %d", len(c.state), len(state)))
	}

	// Clone every new root before releasing any old root: outputs can alias
	// borrowed inputs or lazily depend on them in a different order.
	owned := make([]*mlx.Array, len(state))
	for i, a := range state {
		owned[i] = a.Clone()
	}
	c.scope.Attach(owned...)
	c.scope.Discard(c.state...)
	c.state = owned
	c.initialized = true
}

// PrepareSnapshots requires the graph caller to segment forwards at the
// scheduled offsets. Already-current state is captured immediately.
func (c *GraphCache) PrepareSnapshots(offsets []int) {
	c.snapshots.prepare(c.offset, offsets)
	c.nextSnapshot = 0
	c.captureBoundary()
}

// NextSnapshotOffset is the next required forward boundary, if any.
func (c *GraphCache) NextSnapshotOffset() (int, bool) {
	if c.nextSnapshot == len(c.snapshots.offsets) {
		return 0, false
	}
	return c.snapshots.offsets[c.nextSnapshot], true
}

func (c *GraphCache) captureBoundary() {
	if next, ok := c.NextSnapshotOffset(); !ok || next != c.offset {
		return
	}
	c.snapshots.captured[c.nextSnapshot] = c.Snapshot(c.snapshots.base)
	c.snapshots.base = c.offset
	// An empty initial state also consumes its boundary, despite a nil capture.
	c.nextSnapshot++
}

func (c *GraphCache) TakeSnapshots() []Snapshot {
	c.nextSnapshot = 0
	return c.snapshots.take()
}

// Snapshot copies full backing state even when fromOffset describes a suffix
// trie edge. Completing the copy here keeps State's graph-input list unchanged.
func (c *GraphCache) Snapshot(fromOffset int) Snapshot {
	if fromOffset < 0 || fromOffset > c.offset {
		panic(fmt.Sprintf("graph cache: invalid snapshot range [%d,%d)", fromOffset, c.offset))
	}
	if len(c.state) == 0 {
		return nil
	}

	s := &graphSnapshot{
		scope:      mlx.NewScope(),
		fromOffset: fromOffset,
		toOffset:   c.offset,
	}
	s.state = mlx.ScopedEval(func() []*mlx.Array {
		state := make([]*mlx.Array, len(c.state))
		for i, a := range c.state {
			// Contiguous can retain a slightly oversized buffer. Concatenation
			// forces an exact-size, bit-preserving copy, including scalar roots.
			flat := a.Reshape(a.Size())
			state[i] = mlx.Concatenate([]*mlx.Array{flat, flat.Slice(mlx.Slice(0, 0))}, 0).Reshape(a.Dims()...)
		}
		return state
	})
	s.scope.Attach(s.state...)
	for _, a := range s.state {
		s.size += a.NumBytes()
	}
	return s
}

func (c *GraphCache) Restore(snapshot Snapshot, target int) bool {
	if target < 0 {
		return false
	}
	if snapshot == nil {
		if target == 0 {
			c.Free()
			return true
		}
		return target == c.offset
	}
	s, ok := snapshot.(*graphSnapshot)
	if !ok || s == nil || s.closed || target != s.toOffset {
		return false
	}
	c.replace(s.state)
	c.clearSnapshots()
	c.offset = target
	return true
}

func (c *GraphCache) Merge(parent, child Snapshot) Snapshot {
	if parent != nil {
		if child != nil {
			p, ch := parent.(*graphSnapshot), child.(*graphSnapshot)
			ch.fromOffset = min(p.fromOffset, ch.fromOffset)
		}
		parent.Close()
	}
	return child
}

func (c *GraphCache) Split(snapshot Snapshot, at int) (Snapshot, Snapshot) {
	if snapshot == nil {
		return nil, nil
	}
	s := snapshot.(*graphSnapshot)
	if at <= s.fromOffset {
		return nil, s
	}
	if at >= s.toOffset {
		return s, nil
	}
	// No intermediate recurrent state exists. Only the child's endpoint
	// remains restorable, with the suffix edge's new start for later merges.
	s.fromOffset = at
	return nil, s
}

func (c *GraphCache) clearSnapshots() {
	for _, s := range c.TakeSnapshots() {
		if s != nil {
			s.Close()
		}
	}
	c.snapshots = pendingSnapshots{}
}

// Free resets the live cache without closing snapshots already handed out.
func (c *GraphCache) Free() {
	c.clearSnapshots()
	c.scope.Close()
	c.scope = mlx.NewScope()
	c.state = nil
	c.offset = 0
	c.initialized = false
}

type graphSnapshot struct {
	state                []*mlx.Array
	scope                *mlx.Scope
	fromOffset, toOffset int
	size                 int
	closed               bool
}

func (s *graphSnapshot) Size() int { return s.size }

// Graph snapshots are fully materialized before publication.
func (s *graphSnapshot) SetMaterializeHook(func(int)) {}

func (s *graphSnapshot) Close() {
	if s.closed {
		return
	}
	s.scope.Close()
	s.state = nil
	s.size = 0
	s.closed = true
}
