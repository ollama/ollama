package graph

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

// Packed preparation and execution import only the functions they use.
func TestPackedNativePreparedLifecycle(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	completed := false
	t.Cleanup(func() {
		if !completed {
			t.Error("packed native lifecycle did not complete")
		}
	})
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			defer mlx.DefaultStream().Synchronize()
			root, d := nativeLifecycleFixture(t, dir)
			packNativeFixture(t, root, d, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			loaded := func() map[string]importedFunction {
				result := map[string]importedFunction{}
				if m.packed == nil {
					t.Fatal("constructor did not install packed callables")
				}
				for _, f := range m.packed.members {
					if f.function != nil {
						result[f.profile.File] = f.function
					}
				}
				return result
			}
			if len(loaded()) != 0 || len(m.functions) != 0 || m.SelfDraft() != nil {
				t.Fatal("constructor eagerly imported packed graphs or published draft")
			}
			if err := m.LoadWeights(map[string]*mlx.Array{"w": nativeLifecycleWeight()}); err != nil {
				t.Fatal(err)
			}
			if got := loaded(); len(got) != 1 || got[d.Preparation.File] == nil || m.SelfDraft() == nil {
				t.Fatal("weight loading did not import only preparation")
			}
			owners := m.NewCaches()
			defer owners[0].Free()
			owners[0].PrepareSnapshots([]int{1, 3})
			var reference nativeLifecycleReference
			want, logits := reference.advance(0, []int32{0, 1, 2}, nil)
			h, a := m.Forward(nativeLifecycleBatch(0, []int32{0, 1, 2}, nil), cache.Layers(owners))
			if loaded()[d.Head.Program.Steps[0].Call.File] != nil || loaded()["v6-draft-project.mlxfn"] != nil {
				t.Fatal("target forward imported unused head or draft")
			}
			nativeLifecycleOutputs(t, "packed target", h, a, m.Unembed(h), 3, want, logits)
			reference.check(t, "packed target", owners[0])
			snapshots := owners[0].TakeSnapshots()
			if len(snapshots) != 2 {
				t.Fatal("packed forward lost interior snapshots")
			}
			for _, snapshot := range snapshots {
				defer snapshot.Close()
			}
			dm := m.SelfDraft()
			draftOwners := dm.NewCaches()
			defer draftOwners[0].Free()
			var draftReference nativeLifecycleReference
			draftWant, draftLogits := draftReference.advance(0, []int32{0, 1, 2}, want)
			dh, da := dm.Forward(nativeLifecycleBatch(0, []int32{0, 1, 2}, h), cache.Layers(owners), cache.Layers(draftOwners))
			nativeLifecycleOutputs(t, "packed draft", dh, da, dm.Unembed(dh), 3, draftWant, draftLogits)
			draftReference.check(t, "packed draft", draftOwners[0])
			cached := loaded()
			if len(cached) != len(d.GraphFunctions()) {
				t.Fatal("not all selected leaves were imported")
			}
			// Bound plans must retain the lazy closures even after these maps change.
			clear(m.calls)
			clear(m.parameters)
			clear(m.prepared)
			if !owners[0].Restore(snapshots[0], 1) {
				t.Fatal("packed restore failed")
			}
			reference.keys, reference.values = slices.Clone(reference.keys[:2]), slices.Clone(reference.values[:2])
			want, logits = reference.advance(1, []int32{2}, nil)
			h, a = m.Forward(nativeLifecycleBatch(1, []int32{2}, nil), cache.Layers(owners))
			nativeLifecycleOutputs(t, "packed retry", h, a, m.Unembed(h), 1, want, logits)
			reference.check(t, "packed retry", owners[0])
			for name, f := range loaded() {
				if f != cached[name] {
					t.Fatal("packed callable was reimported")
				}
				traces := 0
				switch name {
				case "v6-scale.mlxfn":
					traces = 1
				case "v6-head.mlxfn":
					traces = 2
				}
				if got := f.(*mlx.Function).CompileTraces(); got != traces {
					t.Fatalf("%s compilation traces=%d, want %d", name, got, traces)
				}
			}
			retained := m.nativeHead.steps[0].leaf.function.call
			m.Close()
			if _, err := retained(); err == nil || !strings.Contains(err.Error(), "closed") {
				t.Fatalf("retained packed callable after close: %v", err)
			}
			completed = true
		})
	})
}

func packNativeFixture(t *mlxtest.T, root *model.Root, d contract.Descriptor, dir string) {
	t.Helper()
	paths := map[string]string{}
	for _, f := range d.GraphFiles() {
		l, err := member(root, f.File)
		if err != nil {
			t.Fatal(err)
		}
		paths[f.File], err = manifest.BlobsPath(l.Digest)
		if err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(dir, "graphs.mlxpack")
	packed, err := contract.WriteContainer(path, d.GraphFiles(), paths)
	if err != nil {
		t.Fatal(err)
	}
	d.GraphContainer = &packed
	root.Manifest.Layers = slices.DeleteFunc(root.Manifest.Layers, func(l manifest.Layer) bool {
		return l.Name == "graph.json" || strings.HasSuffix(l.Name, ".mlxfn")
	})
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	addFixtureLayer(t, root, packed.File, data, "application/vnd.ollama.image.graph")
	data, err = contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
}
