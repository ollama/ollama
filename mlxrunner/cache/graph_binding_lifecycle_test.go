package cache

import (
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	contract "github.com/ollama/ollama/model/graph"
)

func graphBindingLifecycleRun(t *testing.T, fn func(*mlxtest.T)) {
	t.Helper()
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("native MLX is required: %v", err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) { mlx.Scoped(func() { fn(t) }) })
}

func graphBindingLifecycleBindings(t *testing.T, d contract.Descriptor) *GraphBindings {
	t.Helper()
	g, err := NewGraphBindings(d)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestGraphCacheBindingsLazyRestore(t *testing.T) {
	for _, kind := range []string{"kv", "rotating_kv"} {
		t.Run(kind, func(t *testing.T) {
			d := graphBindingDescriptor(t)
			if kind == "rotating_kv" {
				d.Caches[0].Kind, d.Caches[0].Window = kind, 4
				for i := range d.States {
					d.States[i].Cursor = "cursor"
				}
				d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: "cursor", Shape: []int{34}, DType: "I32"}, Init: "history_cursor"})
				for i := range d.Forward {
					d.Forward[i].Inputs = append(d.Forward[i].Inputs, contract.Port{Role: "state", Name: "cursor"})
					d.Forward[i].Outputs = append(d.Forward[i].Outputs, contract.Port{Role: "state", Name: "cursor"})
				}
			}
			g := graphBindingLifecycleBindings(t, d)
			graphBindingLifecycleRun(t, func(t *mlxtest.T) {
				c := g.NewCaches()[0]
				var reference Cache = NewKVCache()
				if kind == "rotating_kv" {
					reference.Free()
					reference = NewRotatingKVCache(4)
				}
				defer c.Free()
				defer reference.Free()
				var snap Snapshot
				for _, owner := range []Cache{c, reference} {
					owner.PrepareSnapshots([]int{3})
					owner.(Attention).Update(newKVBatch(0, 6), mlx.FromValues(graphBindingRows(0, 6, 2), 1, 1, 6, 2), mlx.FromValues(graphBindingRows(0, 6, 3), 1, 1, 6, 3))
					s := owner.TakeSnapshots()[0]
					defer s.Close()
					if !owner.Restore(s, 1) {
						t.Fatal("restore before divergent write failed")
					}
					if owner == c {
						snap = s
					}
				}
				hooks, charged := 0, 0
				snap.SetMaterializeHook(func(n int) { hooks++; charged += n })
				before := graphBindingValues(c.State())
				call, err := g.Prepare(newKVBatch(1, 3), []Cache{c})
				if err != nil {
					t.Fatal(err)
				}
				defer call.Close()
				out := slices.Clone(call.States)
				for i, dim := range []int{2, 3} {
					out[i] = mlx.SliceUpdateDynamic(call.States[i], mlx.FromValues(graphBindingRows(100, 3, dim), 1, 1, 3, dim), call.Writes[d.States[i].Name], 2)
				}
				mlx.Eval(out...)
				graphBindingAssertCache(t, c, 1, before)
				if snap.Size() != 0 || hooks != 0 {
					t.Fatal("prepare/evaluation materialized a lazy snapshot")
				}
				if err := call.Publish(out); err != nil {
					t.Fatal(err)
				}
				reference.(Attention).Update(newKVBatch(1, 3), mlx.FromValues(graphBindingRows(100, 3, 2), 1, 1, 3, 2), mlx.FromValues(graphBindingRows(100, 3, 3), 1, 1, 3, 3))
				call.Close()
				graphBindingAssertCache(t, c, 4, graphBindingValues(reference.State()))
				if hooks != 1 || charged != 3*(2+3)*4 || snap.Size() != charged {
					t.Fatalf("snapshot accounting: hooks=%d charged=%d size=%d", hooks, charged, snap.Size())
				}
				c.Free()
				if c.Offset() != 0 || len(c.State()) != 0 {
					t.Fatal("Free retained attention roots")
				}
				if !reference.Restore(snap, 3) {
					t.Fatal("retained snapshot unusable after issuer Free")
				}
				graphBindingAssertCache(t, reference, 3, [][]float32{graphBindingRows(0, 3, 2), graphBindingRows(0, 3, 3)})
				if hooks != 1 || snap.Size() != charged {
					t.Fatal("snapshot was charged twice")
				}
			})
		})
	}
}

func TestGraphCacheBindingsRecurrentLifecycle(t *testing.T) {
	g := graphBindingLifecycleBindings(t, graphBindingRecurrentDescriptor(t))
	graphBindingLifecycleRun(t, func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := settledActiveMemory()
		mlx.Scoped(func() {
			c := g.NewCaches()[0].(*RecurrentCache)
			reference := NewRecurrentCache(2, 3, 2, 3, 4)
			defer c.Free()
			defer reference.Free()
			for _, owner := range []*RecurrentCache{c, reference} {
				h := owner.Get(newKVBatch(0, 3), mlx.DTypeBFloat16)
				owner.Put(newKVBatch(0, 3), []*mlx.Array{mlx.AddScalar(h.ConvState(), 3)}, []*mlx.Array{mlx.AddScalar(h.DeltaState(), 7)})
				s := owner.Snapshot(0)
				defer s.Close()
				h = owner.Get(newKVBatch(3, 1), mlx.DTypeBFloat16)
				owner.Put(newKVBatch(3, 1), []*mlx.Array{mlx.AddScalar(h.ConvState(), 20)}, []*mlx.Array{mlx.AddScalar(h.DeltaState(), 20)})
				if !owner.Restore(s, 3) {
					t.Fatal("recurrent restore failed")
				}
			}
			snap := c.Snapshot(0).(*recurrentSnapshot)
			defer snap.Close()
			prior := graphBindingValues([]*mlx.Array{snap.convState.AsType(mlx.DTypeFloat32), snap.deltaState})
			for _, publish := range []bool{false, true} {
				call, err := g.Prepare(newKVBatch(3, 1), []Cache{c})
				if err != nil {
					t.Fatal(err)
				}
				defer call.Close()
				out := []*mlx.Array{mlx.AddScalar(call.States[0], 2), mlx.AddScalar(call.States[1], 2)}
				mlx.Eval(out...)
				if publish {
					if err := call.Publish(out); err != nil {
						t.Fatal(err)
					}
					h := reference.Get(newKVBatch(3, 1), mlx.DTypeBFloat16)
					reference.Put(newKVBatch(3, 1), []*mlx.Array{mlx.AddScalar(h.ConvState(), 2)}, []*mlx.Array{mlx.AddScalar(h.DeltaState(), 2)})
				}
				call.Close()
				if err := call.Publish(out); err == nil || !strings.Contains(err.Error(), "closed or published") {
					t.Fatalf("closed call accepted: %v", err)
				}
				if c.Offset() != reference.Offset() {
					t.Fatal("abort/publication changed the wrong offset")
				}
				graphBindingAssertArray(t, "conv", c.convState.AsType(mlx.DTypeFloat32), []int{1, 2, 3}, mlx.Contiguous(reference.convState.AsType(mlx.DTypeFloat32), false).Floats())
				graphBindingAssertArray(t, "delta", c.deltaState, []int{1, 2, 3, 4}, mlx.Contiguous(reference.deltaState, false).Floats())
			}
			c.Free()
			if c.convState != nil || c.deltaState != nil || c.Offset() != 0 {
				t.Fatal("Free retained recurrent roots")
			}
			graphBindingAssertArray(t, "snapshot conv", snap.convState.AsType(mlx.DTypeFloat32), []int{1, 2, 3}, prior[0])
			graphBindingAssertArray(t, "snapshot delta", snap.deltaState, []int{1, 2, 3, 4}, prior[1])
		})
		mlx.DefaultStream().Synchronize()
		if after := settledActiveMemory(); after > baseline {
			t.Fatalf("lifecycle retained %d active bytes", after-baseline)
		}
	})
}

func TestGraphCacheBindingsPublishAdmission(t *testing.T) {
	d := graphBindingMixedDescriptor(t)
	g := graphBindingLifecycleBindings(t, d)
	d.States[0].Shape[3], *d.States[0].HistoryAxis = 99, 0
	d.Caches[0].Kind, d.States[3].DType, d.ContextLength = "recurrent", "BF16", 1
	graphBindingLifecycleRun(t, func(t *mlxtest.T) {
		caches, independent := g.NewCaches(), g.NewCaches()
		for i := range caches {
			defer caches[i].Free()
			defer independent[i].Free()
			if caches[i] == independent[i] {
				t.Fatal("NewCaches reused an owner")
			}
		}
		call, err := g.Prepare(newKVBatch(0, 3), caches)
		if err != nil {
			t.Fatal(err)
		}
		defer call.Close()
		out := make([]*mlx.Array, len(call.States))
		for i, a := range call.States {
			out[i] = mlx.AddScalar(a, float32(i+1))
		}
		recurrent := caches[1].(*RecurrentCache)
		for _, invalid := range []string{"shape", "dtype", "nil", "count"} {
			bad := slices.Clone(out)
			wantError := `state "delta": graph cache shape/dtype mismatch`
			switch invalid {
			case "shape":
				bad[3] = mlx.Zeros(mlx.DTypeFloat32, 1, 2, 3, 5)
			case "dtype":
				bad[3] = out[3].AsType(mlx.DTypeBFloat16)
			case "nil":
				bad[3] = nil
			case "count":
				bad, wantError = bad[:3], "output count mismatch"
			}
			if err := call.Publish(bad); err == nil || !strings.Contains(err.Error(), wantError) {
				t.Fatalf("%s rejected at wrong stage: %v", invalid, err)
			}
			if caches[0].Offset() != 0 || caches[0].(*KVCache).keys != nil || recurrent.Offset() != 0 || recurrent.convState == nil {
				t.Fatalf("%s rejection advanced an owner", invalid)
			}
			graphBindingAssertArray(t, "unpublished delta", recurrent.deltaState, []int{1, 2, 3, 4}, make([]float32, 24))
			graphBindingAssertArray(t, "unpublished conv", recurrent.convState.AsType(mlx.DTypeFloat32), []int{1, 2, 3}, make([]float32, 6))
		}
		if err := call.Publish(out); err != nil {
			t.Fatal(err)
		}
		if err := call.Publish(out); err == nil {
			t.Fatal("second publication accepted")
		}
		call.Close()
		// Shared readers borrow one owner, not extra entries in the owner slice.
		for _, borrower := range []Attention{caches[0].(Attention), caches[0].(Attention)} {
			h := borrower.View(newKVBatch(3, 1))
			graphBindingAssertArray(t, "shared keys", h.K(), []int{1, 1, 3, 2}, []float32{1, 1, 1, 1, 1, 1})
			graphBindingAssertArray(t, "shared values", h.V(), []int{1, 1, 3, 3}, []float32{2, 2, 2, 2, 2, 2, 2, 2, 2})
			if caches[0].Offset() != 3 {
				t.Fatal("shared borrower duplicated a write")
			}
		}
		graphBindingAssertArray(t, "published conv", recurrent.convState.AsType(mlx.DTypeFloat32), []int{1, 2, 3}, []float32{3, 3, 3, 3, 3, 3})
		graphBindingAssertArray(t, "published delta", recurrent.deltaState, []int{1, 2, 3, 4}, slices.Repeat([]float32{4}, 24))
		if recurrent.Offset() != 3 || independent[0].Offset() != 0 || independent[1].Offset() != 0 || independent[0].(*KVCache).keys != nil || independent[1].(*RecurrentCache).convState != nil {
			t.Fatal("publication crossed cache-set ownership")
		}
	})
}

func TestGraphCacheBindingsLateSnapshotBoundary(t *testing.T) {
	g := graphBindingLifecycleBindings(t, graphBindingMixedDescriptor(t))
	graphBindingLifecycleRun(t, func(t *mlxtest.T) {
		caches := g.NewCaches()
		defer caches[0].Free()
		defer caches[1].Free()
		call, err := g.Prepare(newKVBatch(0, 3), caches)
		if err != nil {
			t.Fatal(err)
		}
		defer call.Close()
		caches[1].PrepareSnapshots([]int{1, 3})
		if err := call.Publish(call.States); err == nil || !strings.Contains(err.Error(), "interior snapshot boundary") {
			t.Fatalf("late schedule accepted or wrong error: %v", err)
		}
		if caches[0].Offset() != 0 || caches[0].(*KVCache).keys != nil || caches[1].Offset() != 0 {
			t.Fatal("late schedule advanced an earlier owner")
		}
		caches[1].TakeSnapshots()
		caches[0].PrepareSnapshots([]int{2, 5})
		caches[1].PrepareSnapshots([]int{3, 4})
		for _, want := range []int{2, 4} {
			if next, found, err := g.NextSnapshotOffset(caches); err != nil || !found || next != want {
				t.Fatalf("next boundary = %d/%t/%v, want %d/true/nil", next, found, err, want)
			}
			if want == 2 {
				if err := call.Publish(call.States); err != nil {
					t.Fatal(err)
				}
				call.Close()
			}
		}
		for _, c := range caches {
			for _, s := range c.TakeSnapshots() {
				if s != nil {
					s.Close()
				}
			}
		}
		if next, found, err := g.NextSnapshotOffset(caches); err != nil || found || next != 0 {
			t.Fatalf("drained schedule = %d/%t/%v", next, found, err)
		}
	})
}

func TestGraphCacheBindingsPrepareAdmission(t *testing.T) {
	d := graphBindingMixedDescriptor(t)
	d.Caches = []contract.Cache{d.Caches[1], d.Caches[0], {Name: "other", Kind: "recurrent", Conv: "other_conv", Recurrent: "other_delta"}}
	for _, state := range slices.Clone(d.States[2:]) {
		state.Name = "other_" + state.Name
		d.States = append(d.States, state)
		for i := range d.Forward {
			d.Forward[i].Inputs = append(d.Forward[i].Inputs, contract.Port{Role: "state", Name: state.Name})
			d.Forward[i].Outputs = append(d.Forward[i].Outputs, contract.Port{Role: "state", Name: state.Name})
		}
	}
	g := graphBindingLifecycleBindings(t, d)
	for _, invalid := range []string{"type", "count", "offset", "geometry", "duplicate"} {
		t.Run(invalid, func(t *testing.T) {
			graphBindingLifecycleRun(t, func(t *mlxtest.T) {
				owners := g.NewCaches()
				for _, c := range owners {
					defer c.Free()
				}
				caches := slices.Clone(owners)
				last := owners[2].(*RecurrentCache)
				wantError := "incompatible owner"
				switch invalid {
				case "type":
					caches[2] = owners[1]
				case "count":
					caches, wantError = caches[:2], "owner count mismatch"
				case "offset":
					last.offset, wantError = 1, "inconsistent position/state"
				case "geometry":
					last.convTail, wantError = 99, "incompatible recurrent geometry"
				case "duplicate":
					caches[2], wantError = owners[0], "duplicate owner"
				}
				call, err := g.Prepare(newKVBatch(0, 1), caches)
				if call != nil {
					call.Close()
					t.Fatal("invalid owners produced a call")
				}
				if err == nil || !strings.Contains(err.Error(), wantError) {
					t.Fatalf("wrong admission failure: %v, want %s", err, wantError)
				}
				if owners[0].(*RecurrentCache).convState != nil || owners[1].(*KVCache).keys != nil || last.convState != nil || owners[0].Offset() != 0 || owners[1].Offset() != 0 {
					t.Fatal("late-owner rejection initialized an earlier owner")
				}
			})
		})
	}
}
