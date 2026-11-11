package graph

import (
	"reflect"
	"strings"
	"testing"
)

func windowProfiles(t *testing.T) Descriptor {
	t.Helper()
	return historyProfiles(cacheFixture(t))
}

func modelContextProfiles(t *testing.T) Descriptor {
	t.Helper()
	return historyProfiles(modelContextFixture(t))
}

func historyProfiles(d Descriptor) Descriptor {
	base := d.Forward[0]
	d.Forward = nil
	for _, spec := range []struct {
		file, state   string
		query, lo, hi int
	}{
		{"decode-high.mlxfn", "window_key", 1, 3, 4},
		{"decode-low.mlxfn", "window_key", 1, 1, 2},
		{"chunk-high.mlxfn", "window_key", 3, 5, 6},
		{"chunk-low.mlxfn", "window_key", 3, 3, 4},
		{"full-high.mlxfn", "key", 8, 128, d.ContextLength},
		{"full-low.mlxfn", "key", 8, 8, 127},
	} {
		p := base
		p.File, p.QueryLength = spec.file, spec.query
		p.Selector = &HistorySelector{State: spec.state, MinExtent: spec.lo, MaxExtent: spec.hi}
		d.Forward = append(d.Forward, p)
	}
	return d
}

func TestSelectForwardExtentsV3(t *testing.T) {
	testSelectForwardExtents(t, windowProfiles(t))
}

func TestSelectForwardExtentsV4(t *testing.T) {
	testSelectForwardExtents(t, modelContextProfiles(t))
}

func testSelectForwardExtents(t *testing.T, d Descriptor) {
	t.Helper()
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	selector, ok := any(d).(interface {
		SelectForwardExtents(int, map[string]int) (Profile, error)
	})
	if !ok {
		t.Fatal("missing planned-extent selection")
	}
	for _, tc := range []struct {
		q, full, window int
		want            string
	}{
		{1, 511, 2, "decode-low.mlxfn"},
		{1, 511, 4, "decode-high.mlxfn"},
		{3, 502, 4, "chunk-low.mlxfn"},
		{3, 502, 6, "chunk-high.mlxfn"},
		{8, 127, 11, "full-low.mlxfn"},
		{8, 128, 11, "full-high.mlxfn"},
	} {
		p, err := selector.SelectForwardExtents(tc.q, map[string]int{"key": tc.full, "value": tc.full, "window_key": tc.window, "window_value": tc.window})
		if err != nil || p.File != tc.want {
			t.Fatalf("query %d extents %d/%d: %s %v", tc.q, tc.full, tc.window, p.File, err)
		}
	}
	for _, tc := range []struct {
		name, want string
		q          int
		extents    map[string]int
	}{
		{"missing", "missing history extent", 1, nil},
		{"missing unselected", "missing history extent", 1, map[string]int{"window_key": 4, "window_value": 4}},
		{"oversize window", "unreachable history", 1, map[string]int{"key": 500, "value": 500, "window_key": 500, "window_value": 500}},
		{"short chunk", "unreachable history", 3, map[string]int{"key": 500, "value": 500, "window_key": 2, "window_value": 2}},
		{"unknown", "unknown history extent", 1, map[string]int{"key": 500, "value": 500, "window_key": 4, "window_value": 4, "bogus": 4}},
		{"pair mismatch", "paired history extents", 1, map[string]int{"key": 500, "value": 499, "window_key": 4, "window_value": 4}},
		{"wrong query", "no forward profile", 2, map[string]int{"key": 500, "value": 500, "window_key": 4, "window_value": 4}},
		{"negative query", "query length", -1, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := selector.SelectForwardExtents(tc.q, tc.extents)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
	if _, err := d.SelectForward(1, 500); err == nil || !strings.Contains(err.Error(), "planned history extents") {
		t.Fatalf("V%d position inference: %v", d.Version, err)
	}
	d.Forward = d.Forward[:1]
	d.Forward[0].Selector = nil
	selector = any(d).(interface {
		SelectForwardExtents(int, map[string]int) (Profile, error)
	})
	if _, err := selector.SelectForwardExtents(1, nil); err == nil || !strings.Contains(err.Error(), "missing history extent") {
		t.Fatalf("unselected profile bypassed history planning: %v", err)
	}
}

func planHistory(t *testing.T, layout HistoryLayout, capacity, window, query int) (HistoryPlan, error) {
	t.Helper()
	planner, ok := any(layout).(interface {
		Plan(int, int, int) (HistoryPlan, error)
	})
	if !ok {
		t.Fatal("missing physical-slot history planner")
	}
	return planner.Plan(capacity, window, query)
}

func TestLinearHistoryPlan(t *testing.T) {
	for _, tc := range []struct {
		name             string
		layout           HistoryLayout
		query, dimension int
	}{
		{"cold", HistoryLayout{}, 2, 256},
		{"warm", HistoryLayout{Offset: 3, Dimension: 256}, 2, 256},
		{"grow", HistoryLayout{Offset: 255, Dimension: 256}, 2, 511},
		{"restore trimmed", HistoryLayout{Offset: 256, Dimension: 256}, 300, 768},
		{"restore retained", HistoryLayout{Offset: 256, Dimension: 512}, 300, 1024},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := planHistory(t, tc.layout, 1024, 0, tc.query)
			if err != nil {
				t.Fatal(err)
			}
			end := tc.layout.Offset + tc.query
			if len(p.SourceSlots) != end || len(p.Positions) != end || p.Write != tc.layout.Offset || p.Next != (HistoryLayout{Offset: end, Dimension: tc.dimension}) {
				t.Fatalf("plan: %+v", p)
			}
			for i := range p.SourceSlots {
				want := -1
				if i < tc.layout.Offset {
					want = i
				}
				if p.SourceSlots[i] != want || p.Positions[i] != int32(i) {
					t.Fatalf("slot %d: %d/%d", i, p.SourceSlots[i], p.Positions[i])
				}
			}
		})
	}
}

func TestLinearHistoryPlanBounds(t *testing.T) {
	for _, tc := range []struct {
		layout          HistoryLayout
		capacity, query int
	}{
		{HistoryLayout{}, 0, 1},
		{HistoryLayout{}, 1<<20 + 1, 1},
		{HistoryLayout{}, 8, 0},
		{HistoryLayout{}, 8, 9},
		{HistoryLayout{Offset: -1}, 8, 1},
		{HistoryLayout{Offset: 8, Dimension: 256}, 8, 1},
		{HistoryLayout{Offset: 2, Dimension: 1}, 8, 1},
		{HistoryLayout{Dimension: -1}, 8, 1},
		{HistoryLayout{Dimension: 1<<24 + 1}, 8, 1},
		{HistoryLayout{Index: 1, Dimension: 256}, 8, 1},
	} {
		if _, err := planHistory(t, tc.layout, tc.capacity, 0, tc.query); err == nil || !strings.Contains(err.Error(), "history geometry") {
			t.Fatalf("invalid %+v capacity %d query %d: %v", tc.layout, tc.capacity, tc.query, err)
		}
	}
}

func TestRotatingHistoryDecodePlan(t *testing.T) {
	for _, tc := range []struct {
		name      string
		layout    HistoryLayout
		window    int
		sources   []int
		positions []int32
		write     int
		next      HistoryLayout
	}{
		{"cold", HistoryLayout{}, 4, []int{-1}, []int32{0}, 0, HistoryLayout{1, 1, 4}},
		{"cold growth step", HistoryLayout{}, 512, []int{-1}, []int32{0}, 0, HistoryLayout{1, 1, 256}},
		{"partial fill", HistoryLayout{2, 2, 4}, 4, []int{0, 1, -1}, []int32{0, 1, 2}, 2, HistoryLayout{3, 3, 4}},
		{"ring wrap", HistoryLayout{4, 4, 4}, 4, []int{-1, 1, 2, 3}, []int32{4, 1, 2, 3}, 0, HistoryLayout{5, 1, 4}},
		{"wrapped", HistoryLayout{5, 1, 4}, 4, []int{0, -1, 2, 3}, []int32{4, 5, 2, 3}, 1, HistoryLayout{6, 2, 4}},
		{"last slot", HistoryLayout{7, 3, 4}, 4, []int{0, 1, 2, -1}, []int32{4, 5, 6, 7}, 3, HistoryLayout{8, 4, 4}},
		{"repeated wrap", HistoryLayout{9, 1, 4}, 4, []int{0, -1, 2, 3}, []int32{8, 9, 6, 7}, 1, HistoryLayout{10, 2, 4}},
		{"decode after chunk", HistoryLayout{8, 6, 6}, 4, []int{-1, 3, 4, 5}, []int32{8, 5, 6, 7}, 0, HistoryLayout{9, 1, 4}},
		{"restore trimmed", HistoryLayout{3, 3, 3}, 6, []int{0, 1, 2, -1}, []int32{0, 1, 2, 3}, 3, HistoryLayout{4, 4, 6}},
		{"restore growth step", HistoryLayout{2, 2, 2}, 512, []int{0, 1, -1}, []int32{0, 1, 2}, 2, HistoryLayout{3, 3, 258}},
		{"restore rewind", HistoryLayout{0, 0, 4}, 4, []int{-1}, []int32{0}, 0, HistoryLayout{1, 1, 4}},
		{"unit window", HistoryLayout{5, 1, 1}, 1, []int{-1}, []int32{5}, 0, HistoryLayout{6, 1, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := planHistory(t, tc.layout, 1024, tc.window, 1)
			if err != nil {
				t.Fatal(err)
			}
			want := HistoryPlan{SourceSlots: tc.sources, Positions: tc.positions, Write: tc.write, Next: tc.next}
			if !reflect.DeepEqual(p, want) {
				t.Fatalf("got %+v, want %+v", p, want)
			}
		})
	}
}

func TestRotatingHistoryChunkPlan(t *testing.T) {
	for _, tc := range []struct {
		name          string
		layout        HistoryLayout
		window, query int
		sources       []int
		positions     []int32
		write         int
		next          HistoryLayout
	}{
		{"cold", HistoryLayout{}, 4, 2, []int{-1, -1}, []int32{0, 1}, 0, HistoryLayout{2, 2, 2}},
		{"cold oversize", HistoryLayout{}, 4, 6, []int{-1, -1, -1, -1, -1, -1}, []int32{0, 1, 2, 3, 4, 5}, 0, HistoryLayout{6, 6, 6}},
		{"partial fill", HistoryLayout{2, 2, 4}, 4, 2, []int{0, 1, -1, -1}, []int32{0, 1, 2, 3}, 2, HistoryLayout{4, 4, 4}},
		{"cross window", HistoryLayout{2, 2, 4}, 4, 3, []int{0, 1, -1, -1, -1}, []int32{0, 1, 2, 3, 4}, 2, HistoryLayout{5, 5, 5}},
		{"filled", HistoryLayout{4, 4, 4}, 4, 2, []int{1, 2, 3, -1, -1}, []int32{1, 2, 3, 4, 5}, 3, HistoryLayout{6, 5, 5}},
		{"chunk after wrap", HistoryLayout{5, 1, 4}, 4, 2, []int{2, 3, 0, -1, -1}, []int32{2, 3, 4, 5, 6}, 3, HistoryLayout{7, 5, 5}},
		{"last ring slot", HistoryLayout{7, 3, 4}, 4, 2, []int{0, 1, 2, -1, -1}, []int32{4, 5, 6, 7, 8}, 3, HistoryLayout{9, 5, 5}},
		{"repeated wrap", HistoryLayout{9, 1, 4}, 4, 2, []int{2, 3, 0, -1, -1}, []int32{6, 7, 8, 9, 10}, 3, HistoryLayout{11, 5, 5}},
		{"chunk after chunk", HistoryLayout{8, 6, 6}, 4, 2, []int{3, 4, 5, -1, -1}, []int32{5, 6, 7, 8, 9}, 3, HistoryLayout{10, 5, 5}},
		{"restore trimmed", HistoryLayout{2, 2, 2}, 4, 2, []int{0, 1, -1, -1}, []int32{0, 1, 2, 3}, 2, HistoryLayout{4, 4, 4}},
		{"restore rewind", HistoryLayout{0, 0, 4}, 4, 2, []int{-1, -1}, []int32{0, 1}, 0, HistoryLayout{2, 2, 2}},
		{"unit window", HistoryLayout{5, 1, 1}, 1, 2, []int{-1, -1}, []int32{5, 6}, 0, HistoryLayout{7, 2, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := planHistory(t, tc.layout, 1024, tc.window, tc.query)
			if err != nil {
				t.Fatal(err)
			}
			want := HistoryPlan{SourceSlots: tc.sources, Positions: tc.positions, Write: tc.write, Next: tc.next}
			if !reflect.DeepEqual(p, want) {
				t.Fatalf("got %+v, want %+v", p, want)
			}
		})
	}
}

func TestRotatingHistoryPlanBounds(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	for _, tc := range []struct {
		name                    string
		layout                  HistoryLayout
		capacity, window, query int
	}{
		{"negative window", HistoryLayout{}, 8, -1, 1},
		{"oversize window", HistoryLayout{}, 8, 9, 1},
		{"zero capacity", HistoryLayout{}, 0, 1, 1},
		{"capacity bound", HistoryLayout{}, 1<<20 + 1, 4, 1},
		{"capacity overflow", HistoryLayout{}, maxInt, 4, 1},
		{"zero query", HistoryLayout{}, 8, 4, 0},
		{"negative query", HistoryLayout{}, 8, 4, -1},
		{"query overflow", HistoryLayout{}, 8, 4, maxInt},
		{"negative offset", HistoryLayout{-1, 0, 0}, 8, 4, 1},
		{"offset overflow", HistoryLayout{maxInt, 4, 4}, 8, 4, 1},
		{"at capacity", HistoryLayout{8, 4, 4}, 8, 4, 1},
		{"negative dimension", HistoryLayout{0, 0, -1}, 8, 4, 1},
		{"dimension bound", HistoryLayout{5, 9, 9}, 8, 4, 1},
		{"dimension overflow", HistoryLayout{5, maxInt, maxInt}, 8, 4, 1},
		{"negative index", HistoryLayout{5, -1, 4}, 8, 4, 1},
		{"index overflow", HistoryLayout{5, maxInt, 4}, 8, 4, 1},
		{"unfilled index", HistoryLayout{2, 1, 4}, 8, 4, 1},
		{"unfilled short storage", HistoryLayout{3, 3, 2}, 8, 4, 1},
		{"unfilled oversize storage", HistoryLayout{2, 2, 5}, 8, 4, 1},
		{"filled wrong index", HistoryLayout{4, 1, 4}, 8, 4, 1},
		{"wrapped zero index", HistoryLayout{5, 0, 4}, 8, 4, 1},
		{"wrapped short storage", HistoryLayout{5, 2, 3}, 8, 4, 1},
		{"oversize wrong index", HistoryLayout{6, 4, 6}, 8, 4, 1},
		{"oversize exceeds offset", HistoryLayout{5, 6, 6}, 8, 4, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := planHistory(t, tc.layout, tc.capacity, tc.window, tc.query)
			if err == nil || !strings.Contains(err.Error(), "history geometry") {
				t.Fatalf("invalid geometry accepted: %+v, %v", p, err)
			}
			if !reflect.DeepEqual(p, HistoryPlan{}) {
				t.Fatalf("invalid geometry allocated a plan: %+v", p)
			}
		})
	}
}

func TestModelContextHistoryBoundsV4(t *testing.T) {
	for _, maximum := range []int{65536, 262144, 1 << 20} {
		d := modelContextFixture(t)
		d.ContextLength = maximum
		for i := range d.States {
			if axis := d.States[i].HistoryAxis; axis != nil {
				d.States[i].Shape[*axis] = maximum
			}
		}
		d = historyProfiles(d)
		if err := d.Validate(testHash); err != nil {
			t.Fatal(err)
		}
		for _, query := range []int{1, 8} {
			p, err := (HistoryLayout{}).Plan(maximum, 0, query)
			if err != nil || len(p.SourceSlots) != query || len(p.Positions) != query || p.Next.Dimension != 256 {
				t.Fatalf("maximum %d short trace %d: %+v %v", maximum, query, p, err)
			}
		}
		for _, extent := range []int{2049, maximum} {
			p, err := d.SelectForwardExtents(8, map[string]int{"key": extent, "value": extent, "window_key": 11, "window_value": 11})
			if err != nil || p.File != "full-high.mlxfn" {
				t.Fatalf("maximum %d active extent %d: %s %v", maximum, extent, p.File, err)
			}
		}
		for _, tc := range []struct {
			window int
			layout HistoryLayout
			extent int
		}{
			{0, HistoryLayout{Offset: maximum - 1, Dimension: maximum}, maximum},
			{4, HistoryLayout{Offset: maximum - 1, Dimension: 4, Index: 3}, 4},
		} {
			p, err := tc.layout.Plan(maximum, tc.window, 1)
			if err != nil || len(p.SourceSlots) != tc.extent || len(p.Positions) != tc.extent || p.Next.Offset != maximum || p.Positions[p.Write] != int32(maximum-1) {
				t.Fatalf("maximum %d window %d last legal position: %v", maximum, tc.window, err)
			}
			if _, err := p.Next.Plan(maximum, tc.window, 1); err == nil || !strings.Contains(err.Error(), "history geometry") {
				t.Fatalf("maximum %d window %d accepted next position: %v", maximum, tc.window, err)
			}
		}
		for _, extent := range []int{0, maximum + 1, int(^uint(0) >> 1)} {
			_, err := d.SelectForwardExtents(8, map[string]int{"key": extent, "value": extent, "window_key": 11, "window_value": 11})
			if err == nil || !strings.Contains(err.Error(), "unreachable history") {
				t.Fatalf("maximum %d accepted extent %d: %v", maximum, extent, err)
			}
		}
	}
}

func TestWindowHistoryCoverage(t *testing.T) {
	testWindowHistoryCoverage(t, windowProfiles)
}

func TestWindowHistoryCoverageV4(t *testing.T) {
	testWindowHistoryCoverage(t, modelContextProfiles)
}

func testWindowHistoryCoverage(t *testing.T, fixture func(*testing.T) Descriptor) {
	t.Helper()
	if err := fixture(t).Validate(testHash); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"gap", "coverage", func(d *Descriptor) { d.Forward[0].Selector.MinExtent = 4 }},
		{"overlap", "coverage", func(d *Descriptor) { d.Forward[0].Selector.MinExtent = 2 }},
		{"incomplete", "coverage", func(d *Descriptor) { d.Forward[0].Selector.MaxExtent = 3 }},
		{"decode exceeds window", "reachable", func(d *Descriptor) { d.Forward[0].Selector.MaxExtent = 5 }},
		{"chunk exceeds window", "reachable", func(d *Descriptor) { d.Forward[2].Selector.MaxExtent = 7 }},
		{"mixed histories", "selector identity", func(d *Descriptor) { d.Forward[0].Selector.State = "key" }},
		{"mixed paired histories", "selector identity", func(d *Descriptor) { d.Forward[0].Selector.State = "window_value" }},
		{"mixed nil", "selector identity", func(d *Descriptor) { d.Forward[0].Selector = nil }},
		{"no decode", "coverage", func(d *Descriptor) { d.Forward = d.Forward[2:] }},
		{"opaque selector", "history selector", func(d *Descriptor) { d.Forward[0].Selector.State = "conv" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := fixture(t)
			tc.change(&d)
			if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
	// A single unselected exact-query graph covers every reachable layout.
	d := fixture(t)
	d.Forward = d.Forward[:1]
	d.Forward[0].Selector = nil
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
}
