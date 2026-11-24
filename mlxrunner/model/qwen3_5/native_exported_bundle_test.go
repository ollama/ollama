package qwen3_5

import (
	"bytes"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	modelpkg "github.com/ollama/ollama/mlxrunner/model"
	runtimegraph "github.com/ollama/ollama/mlxrunner/model/graph"
	contract "github.com/ollama/ollama/model/graph"
	modeltypes "github.com/ollama/ollama/types/model"
)

// Consumes an ordinary export verbatim; no graph author or numerical fallback.
func TestNativeExportedBundle(t *testing.T) {
	dir, enabled := os.LookupEnv("OLLAMA_GRAPH_NATIVE_BUNDLE_INPUT")
	if !enabled {
		t.Skip("set OLLAMA_GRAPH_NATIVE_BUNDLE_INPUT to an ordinary --native export")
	}
	if dir == "" {
		t.Fatal("OLLAMA_GRAPH_NATIVE_BUNDLE_INPUT is explicitly empty")
	}
	completed := false
	defer func() {
		if t.Skipped() || !completed && !t.Failed() {
			t.Error("enabled native exported-bundle acceptance did not complete")
		}
	}()
	data, err := os.ReadFile(filepath.Join(dir, "graph.json"))
	if err != nil {
		t.Fatal(err)
	}
	library, core, err := mlx.LoadedLibraryPaths()
	if err != nil {
		t.Fatal(err)
	}
	fingerprint, err := contract.NativeLibraryFingerprint(library, core)
	if err != nil {
		t.Fatal(err)
	}
	d, err := contract.Read(bytes.NewReader(data), fingerprint)
	if err != nil {
		t.Fatalf("ordinary descriptor Read: %v", err)
	}
	full := os.Getenv("OLLAMA_GRAPH_NATIVE_FULL_CHECKPOINT") == "1"
	if d.Version != contract.NativeVersion || d.ContextLength < 33 || len(d.Caches) < 2 || d.VocabSize < 3 || !full && (len(d.Caches) > 3 || d.HiddenSize > 128 || d.VocabSize > 256) {
		t.Fatal("expected a bounded V6 two/three-layer bundle, context >= 33, hidden <= 128, vocabulary 3..256")
	}
	admitted, err := contract.Admit(dir, fingerprint)
	if err != nil {
		t.Fatalf("ordinary bundle Admit: %v", err)
	}
	var reference *nativeExportReference
	if name, enabled := os.LookupEnv("OLLAMA_GRAPH_NATIVE_REFERENCE_MODEL"); enabled {
		if name == "" {
			t.Fatal("empty native reference model")
		}
		m, err := manifest.ParseNamedManifest(modeltypes.ParseName(name))
		if err != nil {
			t.Fatal(err)
		}
		reference = &nativeExportReference{manifest: m, paths: make(map[string]string)}
		for _, layer := range append([]manifest.Layer{m.Config}, m.Layers...) {
			path, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				t.Fatal(err)
			}
			reference.paths[layer.Digest] = path
		}
	}
	// NewLayer copies readers into this private store; it never renames input files.
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	graphRoot, nativeRoot := nativeExportedBundleRoots(t, dir, data, admitted, reference)
	if err := admitted.Recheck(); err != nil {
		t.Fatal(err)
	}
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("enabled GPU setup: %v", err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Fatal("enabled acceptance requires Metal; CPU fallback is not allowed")
		}
		mlx.SetDefaultDeviceGPU()
		mlx.Scoped(func() {
			defer mlx.DefaultStream().Synchronize()
			loaded, err := modelpkg.New(graphRoot)
			if err != nil {
				t.Fatalf("ordinary graph model.New: %v", err)
			}
			candidate, ok := loaded.(*runtimegraph.Model)
			if !ok {
				t.Fatal("registry did not construct SerializedGraphModel")
			}
			defer candidate.Close()
			// The source config may omit architectures; use the registered Qwen factory.
			loaded, err = NewModel(nativeRoot)
			if err != nil {
				t.Fatalf("ordinary native NewModel: %v", err)
			}
			native, ok := loaded.(*Model)
			if !ok {
				t.Fatal("source config did not construct the untouched native Qwen model")
			}
			if native.NumLayers() != len(d.Caches) || native.HiddenSize != int32(d.HiddenSize) || native.VocabSize != int32(d.VocabSize) || native.MaxContextLength() < d.ContextLength {
				t.Fatal("source config and bundle geometry differ")
			}
			for i, layer := range native.Layers {
				wantLinear := i < len(native.Layers)-1
				if full {
					wantLinear = layer.IsLinear
				}
				if layer.IsLinear != wantLinear || wantLinear && d.Caches[i].Kind != "recurrent" || !wantLinear && d.Caches[i].Kind != "kv" {
					t.Fatal("bundle cache kinds do not match the native layer layout")
				}
			}
			if candidate.SelfDraft() != nil || native.SelfDraft() != nil {
				t.Fatal("draft available before successful weight loading")
			}
			// Separate normal safetensors loads; native never sees prepared graph operands.
			if err := candidate.LoadWeights(nativeExportedBundleWeights(t, graphRoot, false)); err != nil {
				t.Fatalf("ordinary graph LoadWeights: %v", err)
			}
			if err := native.LoadWeights(nativeExportedBundleWeights(t, nativeRoot, true)); err != nil {
				t.Fatalf("ordinary native LoadWeights: %v", err)
			}
			if candidate.MaxContextLength() != d.ContextLength {
				t.Fatal("ordinary graph constructor lost the declared context bound")
			}
			gotOwners, wantOwners := candidate.NewCaches(), native.NewCaches()
			defer nativeExportedBundleFree(gotOwners)
			defer nativeExportedBundleFree(wantOwners)
			nativeExportedBundleOwners(t, gotOwners, wantOwners)
			for _, owners := range [][]cache.Cache{gotOwners, wantOwners} {
				for _, owner := range owners {
					if owner.Offset() != 0 {
						t.Fatal("cache factory did not return cold owners")
					}
					for _, array := range owner.State() {
						if array != nil {
							t.Fatal("cold owner already contains native state")
						}
					}
					owner.PrepareSnapshots([]int{1, 3})
				}
			}

			var gotDraft, wantDraft modelpkg.DraftModel
			var gotDraftOwners, wantDraftOwners []cache.Cache
			if d.Draft != nil {
				if d.Draft.Method != "mtp" {
					t.Fatal("only the ordinary inline MTP draft is covered")
				}
				gotDraft, wantDraft = candidate.SelfDraft(), native.SelfDraft()
				if gotDraft == nil || wantDraft == nil {
					t.Fatal("declared MTP missing after successful LoadWeights")
				}
				gotDraftOwners, wantDraftOwners = gotDraft.NewCaches(), wantDraft.NewCaches()
				defer nativeExportedBundleFree(gotDraftOwners)
				defer nativeExportedBundleFree(wantDraftOwners)
				if len(gotDraftOwners) != 1 || len(wantDraftOwners) != 1 {
					t.Fatal("MTP must have one independent KV owner")
				}
				nativeExportedBundleOwners(t, append(slices.Clone(gotOwners), gotDraftOwners...), append(slices.Clone(wantOwners), wantDraftOwners...))
			} else if candidate.SelfDraft() != nil {
				t.Fatal("target-only descriptor published a draft")
			}

			steps := [][]int32{{0}, {1, 2, 0}, {1}}
			for _, query := range []int{12, 16} {
				tokens := make([]int32, query)
				for i := range tokens {
					tokens[i] = int32(i % 3)
				}
				steps = append(steps, tokens)
			}
			position, targetCalls, draftCalls := 0, 0, 0
			for step, tokens := range steps {
				label := fmt.Sprintf("target/Q%d/H%d", len(tokens), position)
				if chunk := candidate.PrefillChunkSize(position, len(tokens), gotOwners); chunk != len(tokens) {
					t.Fatalf("%s split to %d instead of preserving native geometry", label, chunk)
				}
				gotAux, wantAux := nativeExportedBundleForward(t, label, candidate, native, gotOwners, wantOwners, position, tokens, d)
				targetCalls++
				if gotDraft != nil && step < 3 {
					gotBatch, wantBatch := nativeExportedBundleBatch(position, tokens), nativeExportedBundleBatch(position, tokens)
					gotBatch.Hidden, wantBatch.Hidden = gotAux, wantAux
					got, gotAux := gotDraft.Forward(gotBatch, cache.Layers(gotOwners), cache.Layers(gotDraftOwners))
					want, wantAux := wantDraft.Forward(wantBatch, cache.Layers(wantOwners), cache.Layers(wantDraftOwners))
					nativeExportedBundleOutputs(t, "draft/"+label, got, gotAux, gotDraft.Unembed(got), want, wantAux, wantDraft.Unembed(want), len(tokens), d)
					nativeExportedBundleState(t, "draft/"+label, gotDraftOwners, wantDraftOwners, position+len(tokens))
					nativeExportedBundleState(t, "target after draft", gotOwners, wantOwners, position+len(tokens))
					draftCalls++
				}
				position += len(tokens)
			}
			gotSnapshots := nativeExportedBundleSnapshots(t, gotOwners)
			wantSnapshots := nativeExportedBundleSnapshots(t, wantOwners)
			defer nativeExportedBundleCloseSnapshots(gotSnapshots)
			defer nativeExportedBundleCloseSnapshots(wantSnapshots)
			gotFrozen, wantFrozen := nativeExportedBundleFreeze(gotOwners), nativeExportedBundleFreeze(wantOwners)
			gotDraftFrozen, wantDraftFrozen := nativeExportedBundleFreeze(gotDraftOwners), nativeExportedBundleFreeze(wantDraftOwners)
			for index, offset := range []int{1, 3} {
				branchGot, branchWant := candidate.NewCaches(), native.NewCaches()
				func() {
					defer nativeExportedBundleFree(branchGot)
					defer nativeExportedBundleFree(branchWant)
					nativeExportedBundleOwners(t, append(slices.Clone(gotOwners), branchGot...), append(slices.Clone(wantOwners), branchWant...))
					for layer := range branchGot {
						if branchGot[layer].Offset() != 0 || branchWant[layer].Offset() != 0 {
							t.Fatal("restore requires new independent cold owners")
						}
					}
					// KV snapshots are edge-local: restore [0,1), then [1,3).
					for edge := 0; edge <= index; edge++ {
						at := []int{1, 3}[edge]
						for layer := range branchGot {
							if !branchGot[layer].Restore(gotSnapshots[layer][edge], at) || !branchWant[layer].Restore(wantSnapshots[layer][edge], at) {
								t.Fatalf("restore layer %d to independently captured offset %d", layer, at)
							}
						}
					}
					label := fmt.Sprintf("restore%d/divergent-Q1", offset)
					nativeExportedBundleState(t, label+" before", branchGot, branchWant, offset)
					nativeExportedBundleForward(t, label, candidate, native, branchGot, branchWant, offset, []int32{int32(2 - index)}, d)
					targetCalls++
					nativeExportedBundleUnchanged(t, label+" original graph", gotOwners, gotFrozen, position)
					nativeExportedBundleUnchanged(t, label+" original native", wantOwners, wantFrozen, position)
					nativeExportedBundleUnchanged(t, label+" graph draft", gotDraftOwners, gotDraftFrozen, 5)
					nativeExportedBundleUnchanged(t, label+" native draft", wantDraftOwners, wantDraftFrozen, 5)
				}()
			}
			if targetCalls != 7 || position != 33 || gotDraft != nil && draftCalls != 3 {
				t.Fatalf("incomplete acceptance: target=%d draft=%d", targetCalls, draftCalls)
			}
			if err := admitted.Recheck(); err != nil {
				t.Fatalf("ordinary input bundle changed: %v", err)
			}
			t.Logf("ordinary V6: target calls=%d, restored offsets=[1 3], draft calls=%d; complete hidden/aux/head/state comparisons", targetCalls, draftCalls)
			completed = true
		})
	})
}

type nativeExportReference struct {
	manifest *manifest.Manifest
	paths    map[string]string
}

func nativeExportedBundleRoots(t *testing.T, dir string, descriptor []byte, admitted *contract.Admission, reference *nativeExportReference) (*modelpkg.Root, *modelpkg.Root) {
	t.Helper()
	newLayer := func(name, mediaType string, data []byte) manifest.Layer {
		layer, err := manifest.NewLayer(bytes.NewReader(data), mediaType)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		return layer
	}
	fromFile := func(name, path, mediaType string) manifest.Layer {
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		layer, err := manifest.NewLayer(f, mediaType)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		return layer
	}
	var graphLayers, nativeLayers []manifest.Layer
	for _, asset := range admitted.Descriptor.Assets {
		layer := fromFile(asset.File, filepath.Join(dir, asset.File), manifest.MediaTypeImageJSON)
		if layer.Digest != "sha256:"+asset.SHA256 {
			t.Fatalf("asset changed while copying: %s", asset.File)
		}
		nativeLayers = append(nativeLayers, layer)
		if asset.File == "config.json" {
			layer.Name = "graph-source-config.json"
		}
		graphLayers = append(graphLayers, layer)
	}
	graphLayers = append(graphLayers, newLayer("config.json", manifest.MediaTypeImageJSON, []byte(`{"architectures":["SerializedGraphModel"]}`)))
	graphLayers = append(graphLayers, newLayer("graph.json", manifest.MediaTypeImageJSON, descriptor))
	for _, member := range admitted.Descriptor.GraphStorageFiles() {
		layer := fromFile(member.File, admitted.GraphPaths[member.File], "application/vnd.ollama.image.graph")
		if layer.Digest != "sha256:"+member.SHA256 {
			t.Fatalf("archive changed while copying: %s", member.File)
		}
		graphLayers = append(graphLayers, layer)
	}
	paths := make(map[string]bool)
	for _, path := range admitted.WeightPaths {
		paths[path] = true
	}
	for _, path := range slices.Sorted(maps.Keys(paths)) {
		layer := fromFile(filepath.Base(path), path, manifest.MediaTypeImageTensor)
		if reference == nil {
			nativeLayers = append(nativeLayers, layer)
			graphLayers = append(graphLayers, layer)
		} else if !slices.ContainsFunc(reference.manifest.TensorLayers(), func(l manifest.Layer) bool { return l.Digest == layer.Digest && l.Size == layer.Size }) {
			t.Fatalf("exported weights differ from the original native manifest: %s", path)
		}
	}
	config := newLayer("", manifest.MediaTypeImageConfig, []byte(`{"model_format":"safetensors","model_family":"qwen3_5"}`))
	nativeConfig := config
	if reference != nil {
		nativeLayers = nil
		for _, asset := range admitted.Descriptor.Assets {
			if asset.File == "config.json" {
				original, ok := reference.manifest.ConfigLayer("config.json")
				if !ok || original.Digest != "sha256:"+asset.SHA256 {
					t.Fatal("native source config differs from the exported config")
				}
			}
		}
		copyLayer := func(layer manifest.Layer) manifest.Layer {
			got := fromFile(layer.Name, reference.paths[layer.Digest], layer.MediaType)
			if got.Digest != layer.Digest || got.Size != layer.Size {
				t.Fatal("original native layer changed during copy")
			}
			return layer
		}
		nativeConfig = copyLayer(reference.manifest.Config)
		for _, layer := range reference.manifest.Layers {
			nativeLayers = append(nativeLayers, copyLayer(layer))
		}
		graphLayers = append(graphLayers, reference.manifest.TensorLayers()...)
	}
	open := func(name string, config manifest.Layer, layers []manifest.Layer) *modelpkg.Root {
		if err := manifest.WriteManifestWithMetadata(modeltypes.ParseName(name), config, layers, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
			t.Fatal(err)
		}
		root, err := modelpkg.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		if len(root.Manifest.Layers) != len(layers) {
			t.Fatal("private manifest readback lost layers")
		}
		for i, want := range layers {
			got := root.Manifest.Layers[i]
			if got.Name != want.Name || got.Digest != want.Digest || got.MediaType != want.MediaType || got.Size != want.Size {
				t.Fatalf("private manifest readback changed layer %d", i)
			}
		}
		return root
	}
	graphRoot, nativeRoot := open("native-exported-bundle-graph:test", config, graphLayers), open("native-exported-bundle-oracle:test", nativeConfig, nativeLayers)
	if reference != nil && !reflect.DeepEqual(graphRoot.Manifest.TensorLayers(), reference.manifest.TensorLayers()) {
		t.Fatal("graph changed original physical tensor descriptors")
	}
	return graphRoot, nativeRoot
}

// Match runner.loadTensorsFromManifest's two-phase suffix mapping, not shapes.
func nativeExportedBundleWeights(t *mlxtest.T, root *modelpkg.Root, legacy bool) map[string]*mlx.Array {
	t.Helper()
	raw := make(map[string]*mlx.Array)
	seen := make(map[string]bool)
	for _, layer := range root.Manifest.TensorLayers() {
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			t.Fatal(err)
		}
		for name, array := range mlx.Load(path) {
			if raw[name] != nil {
				t.Fatalf("duplicate source tensor %s", name)
			}
			raw[name] = array
		}
	}
	if !legacy {
		return raw
	}
	out := make(map[string]*mlx.Array, len(raw))
	for name, array := range raw {
		if base, ok := strings.CutSuffix(name, ".scale"); ok {
			out[base+"_scale"] = array
		}
	}
	for name, array := range raw {
		if strings.HasSuffix(name, ".scale") {
			continue
		}
		if base, ok := strings.CutSuffix(name, ".bias"); ok && raw[base+".scale"] != nil {
			out[base+"_qbias"] = array
		} else {
			out[name] = array
		}
	}
	return out
}

func nativeExportedBundleBatch(position int, tokens []int32) *batch.Batch {
	return &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, len(tokens)), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{int32(len(tokens))}}
}

func nativeExportedBundleForward(t *mlxtest.T, label string, candidate *runtimegraph.Model, native *Model, gotOwners, wantOwners []cache.Cache, position int, tokens []int32, d contract.Descriptor) (*mlx.Array, *mlx.Array) {
	t.Helper()
	got, gotAux := candidate.Forward(nativeExportedBundleBatch(position, tokens), cache.Layers(gotOwners))
	want, wantAux := native.Forward(nativeExportedBundleBatch(position, tokens), cache.Layers(wantOwners))
	nativeExportedBundleOutputs(t, label, got, gotAux, candidate.Unembed(got), want, wantAux, native.Unembed(want), len(tokens), d)
	nativeExportedBundleState(t, label, gotOwners, wantOwners, position+len(tokens))
	return gotAux, wantAux
}

func nativeExportedBundleOutputs(t *mlxtest.T, label string, hidden, aux, logits, wantHidden, wantAux, wantLogits *mlx.Array, query int, d contract.Descriptor) {
	t.Helper()
	for _, check := range []struct {
		name      string
		got, want *mlx.Array
		shape     []int
	}{
		{"hidden", hidden, wantHidden, []int{1, query, d.HiddenSize}},
		{"aux", aux, wantAux, []int{1, query, d.HiddenSize}},
		{"whole head", logits, wantLogits, []int{1, query, d.VocabSize}},
	} {
		if check.got == nil || check.want == nil || !slices.Equal(check.got.Dims(), check.shape) || !slices.Equal(check.want.Dims(), check.shape) {
			t.Fatalf("%s %s: whole-block output geometry differs", label, check.name)
		}
		nativeRecipeEqual(t, label+" "+check.name, check.got, check.want)
	}
}

func nativeExportedBundleOwners(t *mlxtest.T, got, want []cache.Cache) {
	t.Helper()
	if len(got) == 0 || len(got) != len(want) {
		t.Fatal("cache factory owner count differs")
	}
	seen := make(map[cache.Cache]bool)
	for i := range got {
		for _, owner := range []cache.Cache{got[i], want[i]} {
			if owner == nil || seen[owner] {
				t.Fatal("cache factory did not return independent owners")
			}
			seen[owner] = true
			switch owner.(type) {
			case *cache.KVCache, *cache.RecurrentCache:
			default:
				t.Fatal("cache factory did not return concrete native owners")
			}
		}
		if fmt.Sprintf("%T", got[i]) != fmt.Sprintf("%T", want[i]) {
			t.Fatalf("cache factory kind differs at layer %d", i)
		}
	}
}

func nativeExportedBundleState(t *mlxtest.T, label string, got, want []cache.Cache, offset int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s owner count differs", label)
	}
	for i := range got {
		if got[i].Offset() != offset || want[i].Offset() != offset {
			t.Fatalf("%s layer %d offsets=%d/%d, want %d", label, i, got[i].Offset(), want[i].Offset(), offset)
		}
		a, b := got[i].State(), want[i].State()
		if len(a) < 2 || len(a) != len(b) {
			t.Fatalf("%s layer %d incomplete live/snapshot state", label, i)
		}
		for j := range a {
			nativeRecipeEqual(t, fmt.Sprintf("%s layer%d/state%d", label, i, j), a[j], b[j])
		}
		if owner, ok := want[i].(*cache.KVCache); ok {
			history := owner.View(nil)
			if a[0].Dim(2) != offset || a[1].Dim(2) != offset {
				t.Fatalf("%s layer %d exposed inactive KV capacity", label, i)
			}
			nativeRecipeEqual(t, label+" native active K", a[0], history.K())
			nativeRecipeEqual(t, label+" native active V", a[1], history.V())
		}
		if got[i].Offset() != offset || want[i].Offset() != offset {
			t.Fatalf("%s evaluation changed owner offsets", label)
		}
	}
}

func nativeExportedBundleSnapshots(t *mlxtest.T, owners []cache.Cache) [][]cache.Snapshot {
	t.Helper()
	snapshots := make([][]cache.Snapshot, len(owners))
	for i, owner := range owners {
		snapshots[i] = owner.TakeSnapshots()
		if len(snapshots[i]) != 2 || snapshots[i][0] == nil || snapshots[i][1] == nil {
			t.Fatalf("layer %d did not capture both sparse offsets 1 and 3", i)
		}
	}
	return snapshots
}

func nativeExportedBundleCloseSnapshots(snapshots [][]cache.Snapshot) {
	for _, layer := range snapshots {
		for _, snapshot := range layer {
			snapshot.Close()
		}
	}
}

func nativeExportedBundleFreeze(owners []cache.Cache) [][]*mlx.Array {
	frozen := make([][]*mlx.Array, len(owners))
	for i, owner := range owners {
		for _, array := range owner.State() {
			frozen[i] = append(frozen[i], array.Clone())
		}
	}
	return frozen
}

func nativeExportedBundleUnchanged(t *mlxtest.T, label string, owners []cache.Cache, frozen [][]*mlx.Array, offset int) {
	t.Helper()
	for i, owner := range owners {
		state := owner.State()
		if owner.Offset() != offset || len(state) != len(frozen[i]) {
			t.Fatalf("%s layer %d changed ownership state", label, i)
		}
		for j := range state {
			nativeRecipeEqual(t, fmt.Sprintf("%s layer%d/state%d", label, i, j), state[j], frozen[i][j])
		}
	}
}

func nativeExportedBundleFree(owners []cache.Cache) {
	for _, owner := range owners {
		owner.Free()
	}
}
