package cache

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	contract "github.com/ollama/ollama/model/graph"
)

// GraphBindings describes owners, not live cache instances.
type GraphBindings struct {
	capacity int
	states   []contract.State
	owners   []graphOwner
}

type graphOwner struct {
	declaration   contract.Cache
	first, second int
	cursors       []int
}

func NewGraphBindings(d contract.Descriptor) (*GraphBindings, error) {
	if d.Version != contract.CacheVersion && d.Version != contract.ModelContextVersion && d.Version != contract.MTPVersion && d.Version != contract.NativeVersion && d.Version != contract.BlockDraftVersion {
		return nil, fmt.Errorf("cache bindings require version 3, 4, 5, 6 or 7")
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		return nil, err
	}
	return newGraphBindings(d.ContextLength, d.States, d.Caches), nil
}

func NewGraphDraftBindings(d contract.Descriptor) (*GraphBindings, error) {
	if (d.Version != contract.MTPVersion && d.Version != contract.NativeVersion && d.Version != contract.BlockDraftVersion) || d.Draft == nil {
		return nil, fmt.Errorf("draft cache bindings require a version 5, 6 or 7 draft")
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		return nil, err
	}
	return newGraphBindings(d.ContextLength, d.Draft.States, d.Draft.Caches), nil
}

func newGraphBindings(capacity int, states []contract.State, caches []contract.Cache) *GraphBindings {
	g := &GraphBindings{capacity: capacity, states: slices.Clone(states)}
	indices := make(map[string]int, len(g.states))
	for i := range g.states {
		s := &g.states[i]
		s.Shape = slices.Clone(s.Shape)
		if s.HistoryAxis != nil {
			axis := *s.HistoryAxis
			s.HistoryAxis = &axis
		}
		indices[s.Name] = i
	}
	for _, owner := range caches {
		o := graphOwner{declaration: owner, first: indices[owner.Key], second: indices[owner.Value]}
		if owner.Kind == "recurrent" {
			o.first, o.second = indices[owner.Conv], indices[owner.Recurrent]
		}
		for _, index := range []int{o.first, o.second} {
			if name := g.states[index].Cursor; name != "" && !slices.Contains(o.cursors, indices[name]) {
				o.cursors = append(o.cursors, indices[name])
			}
		}
		g.owners = append(g.owners, o)
	}
	return g
}

func (g *GraphBindings) NewCaches() []Cache {
	caches := make([]Cache, len(g.owners))
	for i, owner := range g.owners {
		switch owner.declaration.Kind {
		case "rotating_kv":
			caches[i] = NewRotatingKVCache(owner.declaration.Window)
		case "recurrent":
			conv, delta := g.states[owner.first].Shape, g.states[owner.second].Shape
			caches[i] = NewRecurrentCache(int32(conv[1]), int32(conv[2]), int32(delta[1]), int32(delta[2]), int32(delta[3]))
		case "kv":
			caches[i] = NewKVCache()
		}
	}
	return caches
}

// PreflightNative checks owner metadata before any archived program can write.
// It never prepares or republishes legacy array state.
func (g *GraphBindings) PreflightNative(caches []Cache, offset int) error {
	if g == nil || offset < 0 || offset > g.capacity || len(caches) != len(g.owners) {
		return fmt.Errorf("native cache count/offset mismatch")
	}
	seen := make(map[*pendingSnapshots]bool, len(caches))
	for i, owner := range g.owners {
		position, snapshots, err := owner.snapshots(caches[i])
		if err != nil {
			return err
		}
		if position != offset || seen[snapshots] {
			return fmt.Errorf("cache %q: native owner offset/identity mismatch", owner.declaration.Name)
		}
		seen[snapshots] = true
		switch c := caches[i].(type) {
		case *RotatingKVCache:
			if c.ordered {
				return fmt.Errorf("cache %q: ordered window is not a native graph owner", owner.declaration.Name)
			}
		case *RecurrentCache:
			conv, delta := g.states[owner.first].Shape, g.states[owner.second].Shape
			if len(conv) != 3 || len(delta) != 4 || c.convTail != conv[1] || c.convDim != conv[2] || c.numVHeads != delta[1] || c.headVDim != delta[2] || c.headKDim != delta[3] {
				return fmt.Errorf("cache %q: incompatible recurrent geometry", owner.declaration.Name)
			}
		}
	}
	return nil
}

// NeedsVerification reports whether the batch crosses a recurrent snapshot boundary.
func (g *GraphBindings) NeedsVerification(b *batch.Batch, caches []Cache) (bool, error) {
	if _, err := g.plan(b, caches, true); err != nil {
		return false, err
	}
	for i, owner := range g.owners {
		if owner.declaration.Kind == "recurrent" && len(caches[i].(*RecurrentCache).SnapshotSplits(int(b.SeqQueryLens[0]))) != 0 {
			return true, nil
		}
	}
	return false, nil
}

// PrepareVerification prepares a call with packed recurrent boundary outputs.
func (g *GraphBindings) PrepareVerification(b *batch.Batch, caches []Cache) (*GraphCall, error) {
	return g.prepare(b, caches, true)
}

func (g *GraphBindings) Prepare(b *batch.Batch, caches []Cache) (*GraphCall, error) {
	return g.prepare(b, caches, false)
}

func (g *GraphBindings) prepare(b *batch.Batch, caches []Cache, verification bool) (*GraphCall, error) {
	plans, err := g.plan(b, caches, verification)
	if err != nil {
		return nil, err
	}
	c := &GraphCall{
		States: make([]*mlx.Array, len(g.states)), Writes: make(map[string]*mlx.Array),
		Positions: make(map[string]*mlx.Array), Extents: make(map[string]int),
		bindings: g, caches: slices.Clone(caches), plans: plans, scope: mlx.NewScope(),
		batch: &batch.Batch{InputIDs: b.InputIDs.Clone(), SeqOffsets: slices.Clone(b.SeqOffsets), SeqQueryLens: slices.Clone(b.SeqQueryLens)},
	}
	c.scope.Attach(c.batch.InputIDs)
	for i, owner := range g.owners {
		if owner.declaration.Kind == "recurrent" {
			cache := caches[i].(*RecurrentCache)
			cache.Get(c.batch, graphStateType(g.states[owner.first].DType))
			c.States[owner.first], c.States[owner.second] = cache.convState.Clone(), cache.deltaState.Clone()
			c.scope.Attach(c.States[owner.first], c.States[owner.second])
			continue
		}
		keys, values, layout, _ := owner.state(caches[i])
		p := plans[i]
		write := mlx.FromValues([]int32{int32(p.Write)}, 1)
		positions := mlx.FromValues(p.Positions, len(p.Positions))
		c.scope.Attach(write, positions)
		for j, index := range []int{owner.first, owner.second} {
			s := g.states[index]
			source := []*mlx.Array{keys, values}[j]
			c.States[index] = graphHistoryView(source, s, p)
			c.scope.Attach(c.States[index])
			c.Writes[s.Name], c.Positions[s.Name] = write, positions
			c.Extents[s.Name] = len(p.SourceSlots)
		}
		for _, index := range owner.cursors {
			cursor := graphCursor(layout, owner.declaration.Window, g.capacity)
			c.States[index] = mlx.FromValues(cursor, len(cursor))
			c.scope.Attach(c.States[index])
		}
	}
	return c, nil
}

func (g *GraphBindings) plan(b *batch.Batch, caches []Cache, verification bool) ([]contract.HistoryPlan, error) {
	if b == nil || b.InputIDs == nil || len(b.SeqOffsets) != 1 || len(b.SeqQueryLens) != 1 {
		return nil, fmt.Errorf("graph cache bindings require one sequence")
	}
	position, query := int(b.SeqOffsets[0]), int(b.SeqQueryLens[0])
	if position < 0 || query < 1 || position > g.capacity-query || b.InputIDs.DType() != mlx.DTypeInt32 || !slices.Equal(b.InputIDs.Dims(), []int{1, query}) {
		return nil, fmt.Errorf("invalid graph cache batch")
	}
	if len(caches) != len(g.owners) {
		return nil, fmt.Errorf("graph cache owner count mismatch")
	}
	plans := make([]contract.HistoryPlan, len(caches))
	seen := make(map[Cache]bool, len(caches))
	for i, owner := range g.owners {
		keys, values, layout, err := owner.state(caches[i])
		if err != nil {
			return nil, err
		}
		if seen[caches[i]] {
			return nil, fmt.Errorf("cache %q: incompatible or duplicate owner", owner.declaration.Name)
		}
		seen[caches[i]] = true
		if layout.Offset != position || (keys == nil) != (values == nil) || keys == nil && position != 0 {
			return nil, fmt.Errorf("cache %q: inconsistent position/state", owner.declaration.Name)
		}
		if owner.declaration.Kind == "recurrent" {
			c := caches[i].(*RecurrentCache)
			if !verification && len(c.SnapshotSplits(query)) != 0 {
				return nil, fmt.Errorf("cache %q: forward crosses an interior snapshot boundary", owner.declaration.Name)
			}
			conv, delta := g.states[owner.first].Shape, g.states[owner.second].Shape
			if c.convTail != conv[1] || c.convDim != conv[2] || c.numVHeads != delta[1] || c.headVDim != delta[2] || c.headKDim != delta[3] {
				return nil, fmt.Errorf("cache %q: incompatible recurrent geometry", owner.declaration.Name)
			}
			for j, a := range []*mlx.Array{keys, values} {
				if a != nil {
					if err := graphArrayShape(a, g.states[[]int{owner.first, owner.second}[j]], 0); err != nil {
						return nil, err
					}
				}
			}
			continue
		}
		dimension := 0
		for j, a := range []*mlx.Array{keys, values} {
			if a == nil {
				continue
			}
			index := []int{owner.first, owner.second}[j]
			if len(a.Dims()) != 4 {
				return nil, fmt.Errorf("cache %q: invalid backing shape", owner.declaration.Name)
			}
			if j == 0 {
				dimension = a.Dim(2)
			}
			if err := graphArrayShape(a, g.states[index], dimension); err != nil {
				return nil, err
			}
		}
		p, err := layout.Plan(g.capacity, owner.declaration.Window, query)
		if err != nil {
			return nil, fmt.Errorf("cache %q: %w", owner.declaration.Name, err)
		}
		plans[i] = p
	}
	return plans, nil
}

func (o graphOwner) state(cache Cache) (*mlx.Array, *mlx.Array, contract.HistoryLayout, error) {
	var keys, values *mlx.Array
	var layout contract.HistoryLayout
	switch o.declaration.Kind {
	case "kv":
		c, ok := cache.(*KVCache)
		if !ok || c == nil {
			return nil, nil, layout, fmt.Errorf("cache %q: incompatible owner", o.declaration.Name)
		}
		keys, values, layout.Offset = c.keys, c.values, c.offset
	case "rotating_kv":
		c, ok := cache.(*RotatingKVCache)
		if !ok || c == nil || c.maxSize != o.declaration.Window {
			return nil, nil, layout, fmt.Errorf("cache %q: incompatible owner/window", o.declaration.Name)
		}
		keys, values, layout.Offset, layout.Index = c.keys, c.values, c.offset, c.idx
	case "recurrent":
		c, ok := cache.(*RecurrentCache)
		if !ok || c == nil {
			return nil, nil, layout, fmt.Errorf("cache %q: incompatible owner", o.declaration.Name)
		}
		layout.Offset = c.offset
		return c.convState, c.deltaState, layout, nil
	}
	if keys != nil {
		if len(keys.Dims()) != 4 {
			return nil, nil, layout, fmt.Errorf("cache %q: invalid backing shape", o.declaration.Name)
		}
		layout.Dimension = keys.Dim(2)
	}
	return keys, values, layout, nil
}

func graphCursor(layout contract.HistoryLayout, window, capacity int) []int32 {
	cursor := make([]int32, capacity+2)
	cursor[0], cursor[1] = int32(layout.Index), int32(layout.Dimension)
	for i := range capacity {
		position := -1
		if i < min(layout.Offset, layout.Dimension) {
			position = i
			if layout.Offset > window {
				if layout.Dimension > window {
					position = layout.Offset - layout.Dimension + i
				} else {
					position = layout.Offset - window + (i-layout.Index+window)%window
				}
			}
		}
		cursor[i+2] = int32(position)
	}
	return cursor
}

func graphHistoryView(source *mlx.Array, state contract.State, plan contract.HistoryPlan) *mlx.Array {
	var parts []*mlx.Array
	for start := 0; start < len(plan.SourceSlots); {
		first := plan.SourceSlots[start]
		end := start + 1
		for end < len(plan.SourceSlots) && (first < 0 && plan.SourceSlots[end] < 0 || first >= 0 && plan.SourceSlots[end] == first+end-start) {
			end++
		}
		if first < 0 {
			shape := slices.Clone(state.Shape)
			shape[2] = end - start
			parts = append(parts, mlx.Zeros(graphStateType(state.DType), shape...))
		} else {
			parts = append(parts, source.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(first, first+end-start), mlx.Slice()))
		}
		start = end
	}
	return parts[0].Concatenate(2, parts[1:]...)
}

func graphStateType(dtype string) mlx.DType {
	switch dtype {
	case "BF16":
		return mlx.DTypeBFloat16
	case "F16":
		return mlx.DTypeFloat16
	case "F32":
		return mlx.DTypeFloat32
	case "I32":
		return mlx.DTypeInt32
	default:
		panic("invalid validated graph state dtype")
	}
}

func graphArrayShape(a *mlx.Array, state contract.State, extent int) error {
	shape := slices.Clone(state.Shape)
	if state.HistoryAxis != nil {
		shape[*state.HistoryAxis] = extent
	}
	if a == nil || a.DType() != graphStateType(state.DType) || !slices.Equal(a.Dims(), shape) {
		return fmt.Errorf("state %q: graph cache shape/dtype mismatch", state.Name)
	}
	return nil
}

func (g *GraphBindings) NextSnapshotOffset(caches []Cache) (int, bool, error) {
	if len(caches) != len(g.owners) {
		return 0, false, fmt.Errorf("graph cache owner count mismatch")
	}
	var position, next int
	found := false
	seen := make(map[*pendingSnapshots]bool, len(caches))
	for i, owner := range g.owners {
		offset, snapshots, err := owner.snapshots(caches[i])
		if err != nil {
			return 0, false, err
		}
		if i == 0 {
			position = offset
		}
		if offset != position || offset < 0 || offset > g.capacity || seen[snapshots] {
			return 0, false, fmt.Errorf("graph cache owners have inconsistent positions or identity")
		}
		seen[snapshots] = true
		for j, candidate := range snapshots.offsets {
			if candidate > position && snapshots.captured[j] == nil && (!found || candidate < next) {
				next, found = candidate, true
			}
		}
	}
	return next, found, nil
}

func (o graphOwner) snapshots(cache Cache) (int, *pendingSnapshots, error) {
	switch c := cache.(type) {
	case *KVCache:
		if c != nil && o.declaration.Kind == "kv" {
			return c.offset, &c.snapshots, nil
		}
	case *RotatingKVCache:
		if c != nil && o.declaration.Kind == "rotating_kv" && c.maxSize == o.declaration.Window {
			return c.offset, &c.snapshots, nil
		}
	case *RecurrentCache:
		if c != nil && o.declaration.Kind == "recurrent" {
			return c.offset, &c.snapshots, nil
		}
	}
	return 0, nil, fmt.Errorf("cache %q: incompatible owner", o.declaration.Name)
}

type GraphCall struct {
	States    []*mlx.Array // Descriptor state order.
	Writes    map[string]*mlx.Array
	Positions map[string]*mlx.Array
	Extents   map[string]int

	bindings          *GraphBindings
	caches            []Cache
	plans             []contract.HistoryPlan
	batch             *batch.Batch
	scope             *mlx.Scope
	published, closed bool
}

// PublishVerification consumes [query+1]+state.Shape boundary tensors by state name.
func (c *GraphCall) PublishVerification(states []*mlx.Array, boundaries map[string]*mlx.Array) error {
	return c.publish(states, boundaries, true)
}

func (c *GraphCall) Publish(states []*mlx.Array) error {
	return c.publish(states, nil, false)
}

func (c *GraphCall) publish(states []*mlx.Array, boundaries map[string]*mlx.Array, verification bool) error {
	if c.closed || c.published {
		return fmt.Errorf("graph cache call is closed or published")
	}
	g := c.bindings
	if len(states) != len(g.states) {
		return fmt.Errorf("graph cache output count mismatch")
	}
	query := int(c.batch.SeqQueryLens[0])
	if _, err := g.plan(c.batch, c.caches, verification); err != nil {
		return err
	}
	for i, owner := range g.owners {
		for _, index := range []int{owner.first, owner.second} {
			if err := graphArrayShape(states[index], g.states[index], len(c.plans[i].SourceSlots)); err != nil {
				return err
			}
		}
		for _, index := range owner.cursors {
			if err := graphArrayShape(states[index], g.states[index], 0); err != nil {
				return err
			}
		}
	}
	if verification {
		names := make(map[string]bool)
		for _, owner := range g.owners {
			if owner.declaration.Kind != "recurrent" {
				continue
			}
			for _, index := range []int{owner.first, owner.second} {
				state := g.states[index]
				packed := boundaries[state.Name]
				shape := append([]int{query + 1}, state.Shape...)
				if packed == nil || packed.DType() != graphStateType(state.DType) || !slices.Equal(packed.Dims(), shape) {
					return fmt.Errorf("boundary %q: graph cache shape/dtype mismatch", state.Name)
				}
				names[state.Name] = true
			}
		}
		for name := range boundaries {
			if !names[name] {
				return fmt.Errorf("unknown graph cache boundary %q", name)
			}
		}
	}
	for i, owner := range g.owners {
		if owner.declaration.Kind == "recurrent" {
			cache := c.caches[i].(*RecurrentCache)
			var conv, delta []*mlx.Array
			if verification {
				// Read the current schedule: it may have changed since preparation.
				for _, split := range cache.SnapshotSplits(query) {
					index := mlx.FromValue(split)
					convState := boundaries[g.states[owner.first].Name].TakeAxis(index, 0)
					deltaState := boundaries[g.states[owner.second].Name].TakeAxis(index, 0)
					c.scope.Attach(index, convState, deltaState)
					conv, delta = append(conv, convState), append(delta, deltaState)
				}
			}
			cache.Put(c.batch, append(conv, states[owner.first]), append(delta, states[owner.second]))
			continue
		}
		write := c.plans[i].Write
		key := states[owner.first].Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(write, write+query), mlx.Slice())
		value := states[owner.second].Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(write, write+query), mlx.Slice())
		c.caches[i].(Attention).Update(c.batch, key, value)
	}
	c.published = true
	return nil
}

func (c *GraphCall) Close() {
	if c == nil || c.closed {
		return
	}
	c.scope.Close()
	c.States, c.Writes, c.Positions, c.Extents = nil, nil, nil, nil
	c.closed = true
}
