package cache

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestGraphCacheLazyMetadata(t *testing.T) {
	calls := 0
	c := NewGraphCache(func() []*mlx.Array {
		calls++
		return nil
	})
	defer c.Free()
	var _ Cache = c
	if calls != 0 || c.Offset() != 0 {
		t.Fatal("construction must not initialize graph state")
	}
	if c.Snapshot(0) != nil || !c.Restore(nil, 0) || calls != 0 {
		t.Fatal("empty snapshot/reset must not initialize graph state")
	}
	c.State()
	c.State()
	if calls != 1 {
		t.Fatalf("initializer called %d times, want 1", calls)
	}
	c.Free()
	c.Free()
	c.State()
	if calls != 2 {
		t.Fatalf("initializer calls after reset = %d, want 2", calls)
	}
}

func TestGraphCacheScheduleMetadata(t *testing.T) {
	c := NewGraphCache(func() []*mlx.Array { return nil })
	defer c.Free()
	offsets := []int{0, 2, 5}
	c.PrepareSnapshots(offsets)
	offsets[1] = 99
	if next, ok := c.NextSnapshotOffset(); !ok || next != 2 {
		t.Fatalf("next boundary = %d, %t; want 2, true", next, ok)
	}
	c.Update(nil, 1)
	c.Update(nil, 2)
	if next, ok := c.NextSnapshotOffset(); !ok || next != 5 {
		t.Fatalf("next boundary = %d, %t; want 5, true", next, ok)
	}
	c.Update(nil, 5)
	if _, ok := c.NextSnapshotOffset(); ok {
		t.Fatal("completed schedule still has a boundary")
	}
	if got := c.TakeSnapshots(); len(got) != 3 {
		t.Fatalf("capture count = %d, want 3", len(got))
	}
	if c.TakeSnapshots() != nil {
		t.Fatal("schedule was not drained")
	}
	for _, target := range []int{-1, 1, 4, 6} {
		if c.Restore(nil, target) || c.Offset() != 5 {
			t.Fatalf("unavailable target %d changed the current state", target)
		}
	}
	if !c.Restore(nil, 5) || !c.Restore(nil, 0) || c.Offset() != 0 {
		t.Fatal("current-offset no-op or zero reset failed")
	}
}

func TestGraphCacheRejectsCrossedBoundary(t *testing.T) {
	c := NewGraphCache(func() []*mlx.Array { return nil })
	defer c.Free()
	c.PrepareSnapshots([]int{2, 4})
	graphCachePanic(t, "scheduled snapshot offset 2", func() { c.Update(nil, 3) })
	if c.Offset() != 0 {
		t.Fatalf("failed update moved offset to %d", c.Offset())
	}
	if next, ok := c.NextSnapshotOffset(); !ok || next != 2 {
		t.Fatal("failed update consumed the scheduled capture")
	}
	c.Update(nil, 2)
	graphCachePanic(t, "scheduled snapshot offset 4", func() { c.Update(nil, 5) })
	c.Update(nil, 4)
	c.TakeSnapshots()
	graphCachePanic(t, "cannot move backwards", func() { c.Update(nil, 3) })
	graphCachePanic(t, "cannot move backwards", func() { c.Update(nil, -1) })
}

func TestGraphCacheRejectsInvalidMetadata(t *testing.T) {
	graphCachePanic(t, "initializer", func() { NewGraphCache(nil) })
	c := NewGraphCache(func() []*mlx.Array { return nil })
	defer c.Free()
	c.Update(nil, 3)
	for _, offsets := range [][]int{{2}, {3, 3}, {5, 4}} {
		graphCachePanic(t, "PrepareSnapshots:", func() { c.PrepareSnapshots(offsets) })
	}
	c.PrepareSnapshots([]int{4})
	graphCachePanic(t, "previous schedule not drained", func() { c.PrepareSnapshots([]int{5}) })
	if snapshots := c.TakeSnapshots(); len(snapshots) != 1 || snapshots[0] != nil {
		t.Fatal("unreached capture must be nil")
	}
	graphCachePanic(t, "snapshot range", func() { c.Snapshot(-1) })
	graphCachePanic(t, "snapshot range", func() { c.Snapshot(4) })
	graphCachePanic(t, "state root 0 is nil", func() { c.Update([]*mlx.Array{nil}, 4) })
	if c.Offset() != 3 {
		t.Fatal("invalid state moved the offset")
	}
	if c.Restore(&graphSnapshot{closed: true, toOffset: 3}, 3) {
		t.Fatal("restored a closed snapshot")
	}
}

func TestGraphCacheOwnsLazyState(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := NewGraphCache(func() []*mlx.Array {
				return []*mlx.Array{mlx.FromValues([]float32{1, 2}, 2), mlx.FromValues([]float32{10, 20}, 2)}
			})
			defer c.Free()
			var outputs []*mlx.Array
			mlx.Scoped(func() {
				state := c.State()
				// Reusing and reordering borrowed roots must clone before discarding.
				c.Update([]*mlx.Array{state[1], state[0]}, 1)
				state = c.State()
				state[0] = nil
				if c.State()[0] == nil {
					t.Fatal("State exposed the cache's mutable root slice")
				}
				state = c.State()
				outputs = []*mlx.Array{mlx.AddScalar(state[0], 3), mlx.AddScalar(state[1], 5)}
				c.Update(outputs, 2)
				if c.State()[0] == outputs[0] || c.State()[1] == outputs[1] {
					t.Fatal("Update did not acquire independent root handles")
				}
				outputs[0].Set(mlx.FromValues([]float32{99, 99}, 2))
			})
			// Evaluate only after the source handles and old cache roots are gone.
			state := c.State()
			if got := state[0].Floats(); !slices.Equal(got, []float32{13, 23}) {
				t.Fatalf("first lazy state = %v", got)
			}
			if got := state[1].Floats(); !slices.Equal(got, []float32{6, 7}) {
				t.Fatalf("second lazy state = %v", got)
			}
			graphCachePanic(t, "state root count", func() { c.Update(state[:1], 3) })
			if c.Offset() != 2 {
				t.Fatal("invalid replacement moved the offset")
			}
		})
	})
}

func TestGraphCacheSnapshotForkRestore(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			initial := func() []*mlx.Array {
				return []*mlx.Array{
					mlx.FromValues([]float32{1, 2, 3, 4, 51, 52, 53, 54}, 1, 1, 4, 2),
					mlx.FromValues([]float32{5, 6, 7, 8, 61, 62, 63, 64}, 1, 1, 4, 2),
					mlx.FromValues([]float32{9, 10}, 1, 2, 1).AsType(mlx.DTypeBFloat16),
					mlx.FromValues([]float32{11, 12, 13, 14}, 1, 1, 2, 2),
				}
			}
			parent := NewGraphCache(initial)
			defer parent.Free()
			parent.Update(parent.State(), 2)
			snap := parent.Snapshot(1)
			if snap == nil {
				t.Fatal("missing full-state snapshot")
			}
			defer snap.Close()
			wantBytes := 0
			for _, a := range parent.State() {
				wantBytes += a.NumBytes()
			}
			if got := snap.Size(); got != wantBytes {
				t.Fatalf("snapshot size = %d, want full backing %d", got, wantBytes)
			}
			fork := NewGraphCache(initial)
			defer fork.Free()
			for _, target := range []int{-1, 0, 1, 3} {
				if fork.Restore(snap, target) || fork.Offset() != 0 {
					t.Fatalf("restored unavailable snapshot offset %d", target)
				}
			}
			if !fork.Restore(snap, 2) {
				t.Fatal("exact fork restore failed")
			}
			changed := parent.State()
			for i, a := range changed {
				changed[i] = mlx.AddScalar(a, 100)
			}
			parent.Update(changed, 3)
			mlx.Eval(parent.State()...)
			parent.Free()
			snap.Close()
			snap.Close()
			state := fork.State()
			if len(state) != 4 || state[2].DType() != mlx.DTypeBFloat16 || state[3].DType() != mlx.DTypeFloat32 {
				t.Fatal("fork lost mixed KV/conv/recurrent roots or dtypes")
			}
			if got := state[0].Floats(); !slices.Equal(got, []float32{1, 2, 3, 4, 51, 52, 53, 54}) {
				t.Fatalf("fork lost full KV backing, including future tail: %v", got)
			}
			if got := state[1].Floats(); !slices.Equal(got, []float32{5, 6, 7, 8, 61, 62, 63, 64}) {
				t.Fatalf("fork value state = %v", got)
			}
			if got := state[2].AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, []float32{9, 10}) {
				t.Fatalf("fork conv state = %v", got)
			}
			if got := state[3].Floats(); !slices.Equal(got, []float32{11, 12, 13, 14}) {
				t.Fatalf("fork recurrent state = %v", got)
			}
			if fork.Restore(nil, 1) || !fork.Restore(nil, 2) || !fork.Restore(nil, 0) {
				t.Fatal("nil restore must support only current offset or zero")
			}
			if got := fork.State()[3].Floats(); !slices.Equal(got, []float32{11, 12, 13, 14}) {
				t.Fatal("zero reset did not rerun the initializer")
			}
		})
	})
}

func TestGraphCacheScheduledSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := NewGraphCache(func() []*mlx.Array { return []*mlx.Array{mlx.FromValue(float32(0))} })
			defer c.Free()
			c.Update([]*mlx.Array{mlx.FromValue(float32(1))}, 1)
			c.PrepareSnapshots([]int{1, 3, 6, 8})
			for _, offset := range []int{2, 3, 6} {
				c.Update([]*mlx.Array{mlx.FromValue(float32(offset))}, offset)
				if len(c.State()) != 1 {
					t.Fatal("scheduled roots leaked into the graph input state list")
				}
			}
			snaps := c.TakeSnapshots()
			defer func() {
				for _, s := range snaps {
					if s != nil {
						s.Close()
					}
				}
			}()
			if len(snaps) != 4 || snaps[3] != nil {
				t.Fatal("unreached capture must stay nil in the ordered result")
			}
			c.Free()
			for i, want := range []struct{ from, to int }{{1, 1}, {1, 3}, {3, 6}} {
				s, ok := snaps[i].(*graphSnapshot)
				if !ok || s.fromOffset != want.from || s.toOffset != want.to {
					t.Fatalf("capture %d has wrong range", i)
				}
				if !c.Restore(s, want.to) || c.State()[0].Float() != float32(want.to) {
					t.Fatalf("capture %d does not contain its exact boundary state", i)
				}
			}
		})
	})
}

func TestGraphCacheMergeSplit(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := NewGraphCache(func() []*mlx.Array { return []*mlx.Array{mlx.FromValue(float32(0))} })
			defer c.Free()
			c.Update([]*mlx.Array{mlx.FromValue(float32(2))}, 2)
			parent := c.Snapshot(0)
			defer parent.Close()
			c.Update([]*mlx.Array{mlx.FromValue(float32(4))}, 4)
			child := c.Snapshot(2)
			defer child.Close()
			merged := c.Merge(parent, child)
			if merged != child || parent.Size() != 0 || c.Restore(parent, 2) {
				t.Fatal("Merge must consume the parent and retain the full child state")
			}
			if s := merged.(*graphSnapshot); s.fromOffset != 0 || s.toOffset != 4 {
				t.Fatal("merged range is not [0,4)")
			}
			left, right := c.Split(merged, 3)
			if left != nil || right != merged || right.(*graphSnapshot).fromOffset != 3 {
				t.Fatal("opaque split must retain only the full child at the new range start")
			}
			if c.Restore(right, 3) || !c.Restore(right, 4) || c.State()[0].Float() != 4 {
				t.Fatal("split invented interior state or lost the full end state")
			}
			left, right = c.Split(right, 4)
			if left != merged || right != nil {
				t.Fatal("split at end must retain the known endpoint as parent")
			}
			if c.Merge(nil, left) != left || c.Merge(left, nil) != nil || left.Size() != 0 {
				t.Fatal("Merge mishandled a missing parent or child")
			}
		})
	})
}

func TestGraphCacheSnapshotCompactsViews(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.ClearCache()
		baseline := mlx.ActiveMemory()
		var snapshot Snapshot
		defer func() {
			if snapshot != nil {
				snapshot.Close()
			}
		}()
		mlx.Scoped(func() {
			values := make([]float32, 1<<18)
			values[2] = math.Float32frombits(0x80000000)
			values[3] = math.Float32frombits(0x7fc01234)
			backing := mlx.FromValues(values, len(values))
			c := NewGraphCache(func() []*mlx.Array { return []*mlx.Array{backing.Slice(mlx.Slice(2, 4))} })
			defer c.Free()
			c.Update(c.State(), 2)
			snapshot = c.Snapshot(0)
		})
		if got := snapshot.Size(); got != 8 {
			t.Fatalf("compact snapshot charge = %d, want 8", got)
		}
		s := snapshot.(*graphSnapshot)
		got := s.state[0].Floats()
		for i, bits := range []uint32{0x80000000, 0x7fc01234} {
			if math.Float32bits(got[i]) != bits {
				t.Fatalf("copy changed bits[%d]: %08x, want %08x", i, math.Float32bits(got[i]), bits)
			}
		}
		// Drain dependent work before checking whether the source is retained.
		mlx.Scoped(func() { mlx.Eval(mlx.AddScalar(s.state[0], 1)) })
		mlx.ClearCache()
		if retained := mlx.ActiveMemory() - baseline; retained > 1<<16 {
			t.Fatalf("8-byte snapshot retained %d bytes of its 1 MiB source", retained)
		}
	})
}

func TestGraphCacheFreeReleasesPending(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := NewGraphCache(func() []*mlx.Array { return []*mlx.Array{mlx.FromValue(float32(7))} })
			defer c.Free()
			c.PrepareSnapshots([]int{1, 3})
			c.Update(c.State(), 1)
			pending := c.snapshots.captured[0]
			exported := c.Snapshot(0)
			defer exported.Close()
			c.Free()
			c.Free()
			if pending == nil || pending.Size() != 0 || !pending.(*graphSnapshot).closed {
				t.Fatal("Free did not close an undrained snapshot")
			}
			if c.Offset() != 0 || c.initialized || len(c.state) != 0 || c.TakeSnapshots() != nil {
				t.Fatal("Free retained live state or the capture schedule")
			}
			if !c.Restore(exported, 1) || c.State()[0].Float() != 7 {
				t.Fatal("Free closed an externally owned snapshot")
			}
		})
	})
}

func graphCachePanic(t interface {
	Helper()
	Fatalf(string, ...any)
}, want string, fn func(),
) {
	t.Helper()
	defer func() {
		message, ok := recover().(string)
		if !ok || !strings.Contains(message, want) {
			t.Fatalf("wanted panic containing %q, got string panic %q (string=%t)", want, message, ok)
		}
	}()
	fn()
}
