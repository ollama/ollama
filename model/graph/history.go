package graph

import (
	"fmt"
	"slices"
)

// HistoryLayout is copied from the live owner, including after restore.
// Index is the rotating write cursor; linear histories leave it zero.
type HistoryLayout struct {
	Offset    int
	Index     int
	Dimension int
}

// HistoryPlan describes a temporary active view without changing the owner.
type HistoryPlan struct {
	SourceSlots []int   // Physical source indices; -1 reserves a new query row.
	Positions   []int32 // Absolute positions in active-view order.
	Write       int     // Local start of the query rows.
	Next        HistoryLayout
}

// Plan mirrors the owner's append geometry; window zero selects linear storage.
// Sources index pre-call storage. Decode keeps ring order; chunks linearize it.
func (h HistoryLayout) Plan(capacity, window, query int) (HistoryPlan, error) {
	if capacity < 1 || capacity > 1<<20 || query < 1 || query > capacity || h.Offset < 0 || h.Offset > capacity-query || window < 0 || window > capacity {
		return HistoryPlan{}, fmt.Errorf("invalid history geometry")
	}
	if window > 0 {
		if h.Dimension < min(h.Offset, window) || h.Dimension > capacity || h.Index < 0 || h.Index > h.Dimension {
			return HistoryPlan{}, fmt.Errorf("invalid history geometry")
		}
		if h.Offset <= window {
			if h.Index != h.Offset || h.Dimension > window {
				return HistoryPlan{}, fmt.Errorf("invalid history geometry")
			}
		} else if h.Dimension > window {
			if h.Index != h.Dimension || h.Dimension > h.Offset {
				return HistoryPlan{}, fmt.Errorf("invalid history geometry")
			}
		} else if h.Dimension != window || h.Index < 1 {
			return HistoryPlan{}, fmt.Errorf("invalid history geometry")
		}
		if query > 1 {
			return h.planRotatingChunk(window, query), nil
		}
		return h.planRotatingDecode(window), nil
	}
	// Growth retains an aligned old buffer below capacity and appends a
	// query rounded to 256. Rewind can retain that dimension at any offset.
	maxDimension := capacity - 1 + ((capacity+255)/256)*256
	if h.Index != 0 || h.Dimension < h.Offset || h.Dimension > maxDimension {
		return HistoryPlan{}, fmt.Errorf("invalid history geometry")
	}
	end := h.Offset + query
	dimension := h.Dimension
	if end > dimension {
		if h.Offset%256 != 0 {
			dimension = h.Offset
		}
		dimension += ((query + 255) / 256) * 256
	}
	p := HistoryPlan{
		SourceSlots: make([]int, end),
		Positions:   make([]int32, end),
		Write:       h.Offset,
		Next:        HistoryLayout{Offset: end, Dimension: dimension},
	}
	for i := range p.SourceSlots {
		p.SourceSlots[i] = -1
		if i < h.Offset {
			p.SourceSlots[i] = i
		}
		p.Positions[i] = int32(i)
	}
	return p, nil
}

func (h HistoryLayout) planRotatingChunk(window, query int) HistoryPlan {
	retained := min(h.Offset, window-1)
	extent := retained + query
	p := HistoryPlan{
		SourceSlots: make([]int, extent),
		Positions:   make([]int32, extent),
		Write:       retained,
		Next:        HistoryLayout{Offset: h.Offset + query, Index: extent, Dimension: extent},
	}
	start := min(h.Offset, h.Dimension) - retained
	for i := range p.SourceSlots {
		p.SourceSlots[i] = -1
		if i < retained {
			source := start + i
			if h.Offset > window && h.Dimension == window {
				source = (h.Index + source) % window
			}
			p.SourceSlots[i] = source
		}
		p.Positions[i] = int32(h.Offset - retained + i)
	}
	return p
}

func (h HistoryLayout) planRotatingDecode(window int) HistoryPlan {
	dimension, write := h.Dimension, h.Index
	if dimension == 0 || h.Offset >= dimension && dimension < window {
		dimension += min(256, window-h.Offset)
		write = h.Offset
	}
	trim := max(0, dimension-window)
	if trim > 0 {
		dimension = window
		write = window
	}
	if write >= window {
		write = 0
	}
	extent := min(h.Offset+1, window)
	p := HistoryPlan{
		SourceSlots: make([]int, extent),
		Positions:   make([]int32, extent),
		Write:       write,
		Next:        HistoryLayout{Offset: h.Offset + 1, Index: write + 1, Dimension: dimension},
	}
	for i := range p.SourceSlots {
		source := i + trim
		position := source
		if h.Offset > window {
			if h.Dimension > window {
				position = h.Offset - h.Dimension + source
			} else {
				position = h.Offset - window + (source-h.Index+window)%window
			}
		}
		p.SourceSlots[i], p.Positions[i] = source, int32(position)
	}
	p.SourceSlots[write], p.Positions[write] = -1, int32(h.Offset)
	return p
}

func (d Descriptor) historyBounds(state string, queryLength int) (int, int, error) {
	if queryLength < 1 || queryLength > d.ContextLength {
		return 0, 0, fmt.Errorf("invalid forward query length")
	}
	for _, c := range d.Caches {
		if (c.Kind == "kv" || c.Kind == "rotating_kv") && (c.Key == state || c.Value == state) {
			upper := d.ContextLength
			if c.Kind == "rotating_kv" {
				upper = min(upper, c.Window-1+queryLength)
			}
			return queryLength, upper, nil
		}
	}
	return 0, 0, fmt.Errorf("invalid history selector %q", state)
}

// SelectForwardExtents uses every planned history's post-update active extent.
// V3/V4 queries are exact; V5/V6 may declare query ranges. Validate first.
func (d Descriptor) SelectForwardExtents(queryLength int, extents map[string]int) (Profile, error) {
	if d.Version != CacheVersion && d.Version != ModelContextVersion && d.Version != MTPVersion && d.Version != NativeVersion {
		return Profile{}, fmt.Errorf("planned history extents require version 3, 4, 5 or 6")
	}
	if queryLength < 1 || queryLength > d.ContextLength {
		return Profile{}, fmt.Errorf("invalid forward query length")
	}
	for name, extent := range extents {
		lo, hi, err := d.historyBounds(name, queryLength)
		if err != nil {
			return Profile{}, fmt.Errorf("unknown history extent %q", name)
		}
		if extent < lo || extent > hi {
			return Profile{}, fmt.Errorf("unreachable history %q extent %d, want %d..%d", name, extent, lo, hi)
		}
	}
	for _, c := range d.Caches {
		if c.Kind != "kv" && c.Kind != "rotating_kv" {
			continue
		}
		for _, name := range []string{c.Key, c.Value} {
			if _, ok := extents[name]; !ok {
				return Profile{}, fmt.Errorf("missing history extent %q", name)
			}
		}
		if extents[c.Key] != extents[c.Value] {
			return Profile{}, fmt.Errorf("inconsistent paired history extents for %s", c.Name)
		}
	}
	var selected *Profile
	ranged := d.Version == MTPVersion || d.Version == NativeVersion
	for i := range d.Forward {
		p := &d.Forward[i]
		if ranged && !p.AcceptsQuery(queryLength) || !ranged && p.QueryLength != queryLength {
			continue
		}
		if p.Selector != nil {
			extent := extents[p.Selector.State]
			if extent < p.Selector.MinExtent || extent > p.Selector.MaxExtent {
				continue
			}
		}
		if selected != nil {
			return Profile{}, fmt.Errorf("ambiguous forward profile")
		}
		selected = p
	}
	if selected == nil {
		return Profile{}, fmt.Errorf("no forward profile for query %d", queryLength)
	}
	return *selected, nil
}

func (d Descriptor) validateCacheCoverage() error {
	groups := map[int][]Profile{}
	for _, p := range d.Forward {
		groups[p.QueryLength] = append(groups[p.QueryLength], p)
	}
	if len(groups[1]) == 0 {
		return fmt.Errorf("forward coverage requires query length 1")
	}
	for q, group := range groups {
		if len(group) == 1 && group[0].Selector == nil {
			continue
		}
		first := group[0].Selector
		if first == nil {
			return fmt.Errorf("inconsistent forward selector identity for query %d", q)
		}
		for _, p := range group {
			if p.Selector == nil || p.Selector.State != first.State {
				return fmt.Errorf("inconsistent forward selector identity for query %d", q)
			}
		}
		lower, upper, err := d.historyBounds(first.State, q)
		if err != nil {
			return err
		}
		for _, p := range group {
			if p.Selector.MinExtent < lower || p.Selector.MaxExtent > upper || p.Selector.MinExtent > p.Selector.MaxExtent {
				return fmt.Errorf("selector interval outside reachable extent for query %d", q)
			}
		}
		slices.SortFunc(group, func(a, b Profile) int { return a.Selector.MinExtent - b.Selector.MinExtent })
		next := lower
		for _, p := range group {
			if p.Selector.MinExtent != next {
				return fmt.Errorf("forward coverage gap/overlap for query %d", q)
			}
			next = p.Selector.MaxExtent + 1
		}
		if next != upper+1 {
			return fmt.Errorf("incomplete forward coverage for query %d", q)
		}
	}
	return nil
}
