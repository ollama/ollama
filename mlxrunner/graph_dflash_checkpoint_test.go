package mlxrunner

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"testing"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
	contract "github.com/ollama/ollama/model/graph"
)

// These are the selected installed checkpoint's immutable identities, not a
// mutable tag or a historical runtime pin. Aliases must retain these bytes.
const (
	graphDFlashManifest = "34a4a4b5084f4368e9245fd4b57d0f4703ab42930eed46ccb13f4049377b8f12"
	graphDFlashConfig   = "af908e4b42c018ef923ebc38c16083aa75051dc3778b92b1443adabd2cab2267"
	graphDFlashDraft    = "1243e0e30c68efa971d551ee9a016d579ffb3b7c5356ae9ba6a3bdedbddbc1cd"
	graphDFlashWindow   = 2048
)

// OLLAMA_GRAPH_DFLASH_CHECKPOINT must name an existing absolute JSON file:
// {"native_store":"/absolute/store", "native_model":"native-alias",
//
//	"graph_store":"/absolute/store", "graph_model":"graph-alias"}.
//
// Both aliases must already exist. The test never imports or publishes a model.
// Stores may coincide. Each Open/constructor/weight load runs with its own store.
type graphDFlashFixture struct {
	NativeStore string `json:"native_store"`
	NativeModel string `json:"native_model"`
	GraphStore  string `json:"graph_store"`
	GraphModel  string `json:"graph_model"`
}

type graphDFlashAdmission struct {
	fixture graphDFlashFixture
	native  *model.Root
	graph   *model.Root
	d       contract.Descriptor
}

// TestGraphDFlashCheckpoint compares the real native pair with the registered
// serialized target/self-draft. The long draft history is a labelled cache
// fixture; actual target taps and integration are checked separately first.
func TestGraphDFlashCheckpoint(t *testing.T) {
	a := graphDFlashAdmit(t, "OLLAMA_GRAPH_DFLASH_CHECKPOINT")
	graphDFlashRun(t, func(t *mlxtest.T) {
		graphDFlashIdentity(t, a.d)
		native := graphDFlashLoad(t, a.fixture.NativeStore, a.native, false)
		defer native.close()
		candidate := graphDFlashLoad(t, a.fixture.GraphStore, a.graph, true)
		defer candidate.close()
		p := &graphDFlashPair{t: t, native: native, graph: candidate, d: a.d}
		p.checkOwners()
		p.numerical()
		t.Logf("completed real-pair acceptance: exact complete arrays=%d; target calls=%d; draft calls=%d; selector pairs=%d", p.comparisons, p.targetCalls, p.draftCalls, p.selectors)
	})
}

func graphDFlashAdmit(t *testing.T, variable string) graphDFlashAdmission {
	t.Helper()
	path, enabled := os.LookupEnv(variable)
	if !enabled {
		t.Skipf("set %s to an absolute fixture JSON path to enable the installed DFlash2 gate", variable)
	}
	if path == "" || !filepath.IsAbs(path) {
		t.Fatalf("enabled gate requires a nonempty absolute %s path", variable)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var f graphDFlashFixture
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&f); err != nil {
		t.Fatal(err)
	}
	if decoder.Decode(new(any)) != io.EOF {
		t.Fatal("fixture JSON has trailing data")
	}
	if f.NativeModel == "" || f.GraphModel == "" {
		t.Fatal("fixture requires native_model and graph_model")
	}
	for _, store := range []string{f.NativeStore, f.GraphStore} {
		info, err := os.Stat(store)
		if !filepath.IsAbs(store) || err != nil || !info.IsDir() {
			t.Fatalf("fixture store must be an existing absolute directory: %q (%v)", store, err)
		}
	}
	t.Logf("fixture path=%s sha256=%x native=%s/%s graph=%s/%s", path, sha256.Sum256(data), f.NativeStore, f.NativeModel, f.GraphStore, f.GraphModel)
	t.Setenv("OLLAMA_MODELS", f.NativeStore)
	n := graphCheckpointOpen(t, f.NativeModel)
	if n.Manifest.SelectedDigest() != graphDFlashManifest {
		t.Fatalf("native selected manifest=%s, want %s (retain the original manifest, not a reimport)", n.Manifest.SelectedDigest(), graphDFlashManifest)
	}
	if _, graph := n.Manifest.ConfigLayer("graph.json"); graph {
		t.Fatal("native reference unexpectedly contains graph.json")
	}
	if n.Draft == nil || n.Draft.Architecture != "DFlash2DraftModel" || n.Draft.Config != "draft/config.json" || n.Draft.TensorPrefix != "draft." {
		t.Fatalf("native reference has wrong external draft declaration: %+v", n.Draft)
	}
	checkConfig := func(root *model.Root, name, want string) {
		t.Helper()
		b, err := root.Manifest.ReadConfig(name)
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprintf("%x", sha256.Sum256(b)); got != want {
			t.Fatalf("%s sha256=%s, want selected config %s", name, got, want)
		}
	}
	checkConfig(n, "config.json", graphDFlashConfig)
	checkConfig(n, "draft/config.json", graphDFlashDraft)
	t.Setenv("OLLAMA_MODELS", f.GraphStore)
	g := graphCheckpointOpen(t, f.GraphModel)
	if g.Draft != nil {
		t.Fatalf("serialized pair must have no external Root.Draft: %+v", g.Draft)
	}
	d := graphCheckpointDescriptor(t, g, 7)
	if d.Draft == nil || d.Draft.Method != "dflash2" || d.Draft.Conditioning != "aux_hidden" || d.Draft.Block == nil {
		t.Fatal("V7 must declare DFlash2 conditioned on raw auxiliary taps")
	}
	b := d.Draft.Block
	if d.HiddenSize != 5120 || d.VocabSize != 248320 || b.TargetLayers != 64 || !slices.Equal(b.Taps, []int{5, 19, 33, 47, 61}) || b.FeatureSize != 5*d.HiddenSize || b.BlockSize != 8 || b.MaskToken != 248070 || b.TopK != 16 || b.HeadSource != "target_raw" {
		t.Fatal("graph declaration differs from the selected native target/DFlash2 geometry, taps or borrowed raw head")
	}
	if len(d.Caches) != 64 || len(d.Draft.Caches) != 5 || d.ContextLength < graphDFlashWindow+32 {
		t.Fatal("graph lacks the selected target/draft owners or capacity for actual draft-window wrap")
	}
	for _, owner := range d.Draft.Caches {
		if owner.Kind != "rotating_kv" || owner.Window != graphDFlashWindow {
			t.Fatalf("draft must preserve the actual rotating 2048-row owner: %+v", owner)
		}
	}
	checkConfig(g, "graph-source-config.json", graphDFlashConfig)
	checkConfig(g, b.Config, graphDFlashDraft)
	// This hashes only declared physical operands, not a whole model store.
	// It admits ordinary package import/repacking without waiving byte identity
	// or effective per-tensor quantization interpretation.
	t.Setenv("OLLAMA_MODELS", f.NativeStore)
	want := graphDFlashPhysical(t, n, d.Weights)
	t.Setenv("OLLAMA_MODELS", f.GraphStore)
	got := graphDFlashPhysical(t, g, d.Weights)
	if !reflect.DeepEqual(want, got) {
		for name, expected := range want {
			if !reflect.DeepEqual(expected, got[name]) {
				t.Fatalf("graph changed selected physical tensor payload/shape/dtype/quantization: %s", name)
			}
		}
		t.Fatal("graph physical operand set differs")
	}
	t.Logf("selected native manifest=%s graph manifest=%s; complete physical operand hashes/interpretation matched=%d", n.Manifest.SelectedDigest(), g.Manifest.SelectedDigest(), len(want))
	return graphDFlashAdmission{f, n, g, d}
}

type graphDFlashPhysicalTensor struct {
	DType       string
	Shape       []int32
	Size        int64
	SHA256      string
	Group, Bits int
	Mode        string
}

func graphDFlashPhysical(t *testing.T, root *model.Root, weights []contract.Weight) map[string]graphDFlashPhysicalTensor {
	t.Helper()
	selected := make(map[string]bool, len(weights))
	for _, w := range weights {
		selected[w.Tensor] = true
	}
	out := make(map[string]graphDFlashPhysicalTensor, len(selected))
	seen := make(map[string]bool)
	group, bits, mode, quant := root.Quantization()
	for _, layer := range root.Manifest.TensorLayers() {
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			t.Fatal(err)
		}
		func() {
			f, err := safetensors.OpenForExtraction(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			for _, name := range f.ListTensors() {
				if !selected[name] {
					continue
				}
				if _, duplicate := out[name]; duplicate {
					t.Fatalf("duplicate physical tensor %s", name)
				}
				x, err := f.GetTensor(name)
				if err != nil {
					t.Fatal(err)
				}
				h := sha256.New()
				if n, err := io.Copy(h, x.Reader()); err != nil || n != x.Size {
					t.Fatalf("hash tensor %s: bytes=%d expected=%d error=%v", name, n, x.Size, err)
				}
				g, b, m := 0, 0, ""
				if root.TensorQuant(name) != nil || selected[name+".scale"] || selected[name+"_scale"] {
					g, b, m, _ = model.TensorQuantParams(group, bits, mode, quant, name)
				}
				out[name] = graphDFlashPhysicalTensor{x.Dtype, slices.Clone(x.Shape), x.Size, fmt.Sprintf("%x", h.Sum(nil)), g, b, m}
			}
		}()
	}
	if len(out) != len(selected) || len(out) == 0 {
		for name := range selected {
			if _, ok := out[name]; !ok {
				t.Errorf("missing physical operand %s", name)
			}
		}
		t.Fatalf("physical operands=%d, expected %d", len(out), len(selected))
	}
	return out
}

func graphDFlashRun(t *testing.T, body func(*mlxtest.T)) {
	t.Helper()
	completed := false
	t.Cleanup(func() {
		if !completed {
			t.Error("enabled DFlash2 gate did not complete its native body; native initialization skips are failures")
		}
	})
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Fatal("enabled full-checkpoint gate requires the GPU runtime")
		}
		mlx.Scoped(func() { body(t) })
		completed = true
	})
}

func graphDFlashIdentity(t *mlxtest.T, d contract.Descriptor) {
	t.Helper()
	library, core, err := mlx.LoadedLibraryPaths()
	if err != nil {
		t.Fatal(err)
	}
	fingerprint, err := contract.NativeLibraryFingerprint(library, core)
	if err != nil || fingerprint != d.NativeLibrarySHA256 {
		t.Fatalf("actual native fingerprint=%s graph=%s error=%v", fingerprint, d.NativeLibrarySHA256, err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(exe)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		t.Fatal(err)
	}
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("identity host=%s go=%s binary=%s sha256=%x wrapper=%s core=%s native_fingerprint=%s", host, runtime.Version(), exe, h.Sum(nil), library, core, fingerprint)
	if info, ok := debug.ReadBuildInfo(); ok {
		t.Logf("build identity: %s", info)
	}
}

type graphDFlashLoaded struct {
	m               model.Model
	draft           model.BlockSelector
	weights         *mlx.Scope
	targets, drafts []cache.Cache
}

// Follow loadModel's ordinary registry, skipped-tensor, NewDraft/SelfDraft and
// Collect ordering, without its synthetic modelShapes forward or controller.
func graphDFlashLoad(t *mlxtest.T, store string, root *model.Root, serialized bool) *graphDFlashLoaded {
	t.Helper()
	old, present := os.LookupEnv("OLLAMA_MODELS")
	if err := os.Setenv("OLLAMA_MODELS", store); err != nil {
		t.Fatal(err)
	}
	defer func() {
		var err error
		if present {
			err = os.Setenv("OLLAMA_MODELS", old)
		} else {
			err = os.Unsetenv("OLLAMA_MODELS")
		}
		if err != nil {
			t.Error(err)
		}
	}()
	side := &graphDFlashLoaded{weights: mlx.NewScope()}
	loaded := false
	defer func() {
		if !loaded {
			side.close()
		}
	}()
	mlx.Scoped(func() {
		m, err := model.New(root)
		if err != nil {
			t.Fatal(err)
		}
		side.m = m
		if serialized {
			g, ok := m.(*graphmodel.Model)
			if !ok || g.SelfDraft() != nil {
				t.Fatalf("expected unloaded real graph with nil SelfDraft, got %T", m)
			}
		} else if _, ok := m.(*qwen3_5.Model); !ok {
			t.Fatalf("native target used wrong registry constructor %T", m)
		}
		var skipped []string
		if s, ok := m.(model.SkippedTensorsModel); ok {
			skipped = s.SkippedTensorNames()
		}
		tensors, err := loadTensorsFromManifest(root, skipped)
		if err != nil {
			t.Fatal(err)
		}
		if mlx.MetalIsAvailable() {
			arrays := make([]*mlx.Array, 0, len(tensors))
			for _, a := range tensors {
				arrays = append(arrays, a)
			}
			mlx.Eval(arrays...)
		}
		if err := m.LoadWeights(tensors); err != nil {
			t.Fatal(err)
		}
		draft, err := model.NewDraft(root, m)
		if err != nil {
			t.Fatal(err)
		}
		if serialized && draft != nil {
			t.Fatal("graph acquired an external native draft")
		}
		if !serialized && draft == nil {
			t.Fatal("native manifest did not create its external DFlash2")
		}
		var external model.DraftModel
		if draft != nil {
			if err := draft.LoadWeights(tensors); err != nil {
				t.Fatal(err)
			}
			external = draft
		} else {
			draft = m.(model.SelfDraft).SelfDraft()
		}
		weights := mlx.Collect(m)
		if external != nil {
			weights = append(weights, mlx.Collect(external)...)
		}
		selector, ok := draft.(model.BlockSelector)
		if !ok {
			t.Fatalf("loaded draft %T does not implement BlockSelector", draft)
		}
		if _, adaptive := draft.(interface{ AdaptiveDraftDepth() bool }); adaptive {
			t.Fatalf("selected DFlash2 must not expose AdaptiveDraftDepth: %T", draft)
		}
		if block, mask := selector.BlockParams(); block != 8 || mask != 248070 {
			t.Fatalf("loaded block/mask=%d/%d", block, mask)
		}
		side.draft = selector
		mlx.EnableCompile()
		mlx.Eval(weights...)
		side.weights.Attach(weights...)
		side.targets, side.drafts = m.NewCaches(), draft.NewCaches()
		t.Logf("loaded native reference=%t target=%T draft=%T retained arrays=%d", !serialized, m, draft, len(weights))
	})
	loaded = true
	return side
}

func (s *graphDFlashLoaded) close() {
	for _, c := range slices.Concat(s.targets, s.drafts) {
		if c != nil {
			c.Free()
		}
	}
	if closer, ok := s.m.(interface{ Close() }); ok {
		closer.Close()
	}
	s.weights.Close()
}

type graphDFlashPair struct {
	t                                               *mlxtest.T
	native, graph                                   *graphDFlashLoaded
	d                                               contract.Descriptor
	comparisons, targetCalls, draftCalls, selectors int
}

func (p *graphDFlashPair) equal(name string, want, got *mlx.Array) {
	p.t.Helper()
	if want == nil || got == nil {
		p.t.Fatalf("%s missing required native/graph array", name)
	}
	if want.DType() != got.DType() || !slices.Equal(want.Dims(), got.Dims()) {
		p.t.Fatalf("%s dtype/shape differ: %s %v versus %s %v", name, want.DType(), want.Dims(), got.DType(), got.Dims())
	}
	mlx.Scoped(func() {
		lhs := mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false).Floats()
		rhs := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false).Floats()
		if len(lhs) != want.Size() || len(rhs) != got.Size() || len(lhs) != len(rhs) {
			p.t.Fatalf("%s incomplete readback", name)
		}
		for i, x := range lhs {
			if math.IsNaN(float64(x)) || math.Float32bits(x) != math.Float32bits(rhs[i]) {
				p.t.Fatalf("%s element=%d native=%g (0x%08x) graph=%g (0x%08x)", name, i, x, math.Float32bits(x), rhs[i], math.Float32bits(rhs[i]))
			}
		}
	})
	p.comparisons++
}

func (p *graphDFlashPair) owners(name string, want, got []cache.Cache, position int) {
	p.t.Helper()
	if len(want) != len(got) || len(want) == 0 {
		p.t.Fatalf("%s owner count differs/empty", name)
	}
	for i, w := range want {
		g := got[i]
		if reflect.TypeOf(w) != reflect.TypeOf(g) || w == g || w.Offset() != position || g.Offset() != position {
			p.t.Fatalf("%s owner=%d native=%T/%d graph=%T/%d expected offset=%d or shared owner", name, i, w, w.Offset(), g, g.Offset(), position)
		}
		ws, gs := w.State(), g.State()
		// Pending recurrent snapshots contribute their retained roots too.
		if len(ws) < 2 || len(ws)%2 != 0 || len(ws) != len(gs) {
			p.t.Fatalf("%s owner=%d incomplete state: native=%d graph=%d", name, i, len(ws), len(gs))
		}
		for j := range ws {
			if ws[j] == nil || gs[j] == nil {
				p.t.Fatalf("%s owner=%d state=%d has no live root at positive offset", name, i, j)
			}
			p.equal(fmt.Sprintf("%s owner=%d state=%d", name, i, j), ws[j], gs[j])
		}
	}
}

func (p *graphDFlashPair) checkOwners() {
	for _, s := range []*graphDFlashLoaded{p.native, p.graph} {
		graphCheckpointOwnerTypes(p.t, p.d, s.targets, 16, 0, 48)
		graphCheckpointOwnerTypes(p.t, contract.Descriptor{Caches: p.d.Draft.Caches}, s.drafts, 0, 5, 0)
		graphCheckpointIndependent(p.t, s.targets, s.drafts)
	}
	graphCheckpointIndependent(p.t, slices.Concat(p.native.targets, p.native.drafts), slices.Concat(p.graph.targets, p.graph.drafts))
}

func (p *graphDFlashPair) target(name string, position int, ids []int32) [2]*mlx.Array {
	p.t.Helper()
	out := mlx.ScopedArrays(func() []*mlx.Array {
		wh, wa := p.native.m.Forward(graphCheckpointBatch(position, ids), cache.Layers(p.native.targets))
		gh, ga := p.graph.m.Forward(graphCheckpointBatch(position, ids), cache.Layers(p.graph.targets))
		if !slices.Equal(wh.Dims(), []int{1, len(ids), p.d.HiddenSize}) || !slices.Equal(wa.Dims(), []int{1, len(ids), p.d.Draft.Block.FeatureSize}) {
			p.t.Fatal("native target omitted complete hidden or raw taps")
		}
		p.equal(name+" hidden", wh, gh)
		p.equal(name+" raw post-layer taps", wa, ga)
		p.equal(name+" whole-block head", p.native.m.Unembed(wh), p.graph.m.Unembed(gh))
		p.owners(name+" target", p.native.targets, p.graph.targets, position+len(ids))
		return []*mlx.Array{wa, ga}
	})
	p.targetCalls++
	p.t.Logf("PASS target %s Q=%d offset=%d", name, len(ids), position)
	return [2]*mlx.Array{out[0], out[1]}
}

func (p *graphDFlashPair) draft(name string, owners [2][]cache.Cache, position int, features [2]*mlx.Array, ids []int32, selector bool) {
	p.t.Helper()
	mlx.Scoped(func() {
		var output [2]*mlx.Array
		contextRows := 0
		if features[0] != nil {
			contextRows = features[0].Dim(1)
		}
		for i, side := range []*graphDFlashLoaded{p.native, p.graph} {
			b := &batch.Batch{Hidden: features[i], SeqOffsets: []int32{int32(position)}}
			if len(ids) > 0 {
				b.InputIDs = mlx.FromValues(ids, 1, len(ids))
				b.SeqQueryLens = []int32{int32(len(ids))}
			}
			h, aux := side.draft.Forward(b, cache.Layers(side.targets), cache.Layers(owners[i]))
			output[i] = h
			if len(ids) == 0 && (h != nil || aux != nil) {
				p.t.Fatal("context-only fabricated hidden output")
			}
			if len(ids) > 0 {
				p.equal(name+" hidden/aux identity", h, aux)
			}
		}
		if len(ids) > 0 {
			p.equal(name+" hidden", output[0], output[1])
			p.equal(name+" whole-block head", p.native.draft.Unembed(output[0]), p.graph.draft.Unembed(output[1]))
			if selector {
				p.selectBlock(name, output, ids[0])
			}
		}
		p.owners(name+" draft", owners[0], owners[1], position+contextRows+len(ids))
	})
	p.draftCalls++
	p.t.Logf("PASS draft %s offset=%d Q=%d", name, position, len(ids))
}

func (p *graphDFlashPair) selectBlock(name string, hidden [2]*mlx.Array, anchor int32) {
	p.t.Helper()
	length := hidden[0].Dim(1) - 1
	if length != 1 && length != 7 {
		p.t.Fatalf("unexpected bounded selector length %d", length)
	}
	captured := mlx.NewScope()
	defer captured.Close()
	var outputs [2][]*mlx.Array
	var calls [2]int
	for side, loaded := range []*graphDFlashLoaded{p.native, p.graph} {
		h := hidden[side].Slice(mlx.Slice(), mlx.Slice(1, length+1), mlx.Slice())
		// Exactly the runner's whole actual proposal-row head, not one head call per row.
		logits := loaded.draft.Unembed(h)
		outputs[side] = append(outputs[side], logits)
		tokens, ids, probs := loaded.draft.Select(h, logits, mlx.FromValues([]int32{anchor}, 1), func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
			calls[side]++
			k, rows := p.d.Draft.Block.TopK, length*p.d.Draft.Block.TopK
			if !slices.Equal(ids.Dims(), []int{rows, k}) || !slices.Equal(scores.Dims(), []int{rows, k}) {
				p.t.Fatal("selector callback omitted flattened ID/score table")
			}
			indices := make([]int32, rows)
			for row := range indices {
				indices[row] = int32((row*7 + 3) % k)
			}
			chosen := ids.TakeAlongAxis(mlx.FromValues(indices, rows, 1), -1).Reshape(rows).AsType(mlx.DTypeInt32)
			probabilities := mlx.SoftmaxAxis(scores.AsType(mlx.DTypeFloat32), -1, true)
			captured.Attach(ids, scores, chosen, probabilities)
			outputs[side] = append(outputs[side], ids, scores, chosen, probabilities)
			return chosen, probabilities
		})
		outputs[side] = append(outputs[side], tokens, ids, probs)
	}
	if calls != [2]int{1, 1} {
		p.t.Fatalf("selector callback counts=%v, want one each", calls)
	}
	labels := []string{"actual head rows", "callback IDs", "callback scores", "callback tokens", "callback probabilities", "returned tokens", "returned candidate IDs", "returned conditional probabilities"}
	for i, label := range labels {
		p.equal(name+" selector "+label, outputs[0][i], outputs[1][i])
	}
	p.selectors++
}

func graphDFlashBlock(length int, anchor, mask int32) []int32 {
	ids := make([]int32, length)
	for i := range ids {
		ids[i] = mask
	}
	ids[0] = anchor
	return ids
}

func graphDFlashSchedule(owners [2][]cache.Cache, offsets []int) {
	for _, side := range owners {
		for _, c := range side {
			c.PrepareSnapshots(offsets)
		}
	}
}

func graphDFlashTake(t *mlxtest.T, owners [2][]cache.Cache, count int) [2][][]cache.Snapshot {
	t.Helper()
	var out [2][][]cache.Snapshot
	for side, caches := range owners {
		for _, c := range caches {
			cuts := c.TakeSnapshots()
			if len(cuts) != count {
				t.Fatalf("snapshot count=%d expected=%d", len(cuts), count)
			}
			for _, s := range cuts {
				if s == nil {
					t.Fatal("missing scheduled snapshot")
				}
			}
			out[side] = append(out[side], cuts)
		}
	}
	return out
}

func graphDFlashCloseCuts(cuts [2][][]cache.Snapshot) {
	for _, side := range cuts {
		for _, owner := range side {
			for _, s := range owner {
				s.Close()
			}
		}
	}
}

func graphDFlashRestore(t *mlxtest.T, owners [2][]cache.Cache, cuts [2][][]cache.Snapshot, index, position int) {
	t.Helper()
	for side, caches := range owners {
		for i, c := range caches {
			if !c.Restore(cuts[side][i][index], position) {
				t.Fatalf("restore failed side=%d owner=%d position=%d", side, i, position)
			}
		}
	}
}

func (p *graphDFlashPair) numerical() {
	targets := [2][]cache.Cache{p.native.targets, p.graph.targets}
	drafts := [2][]cache.Cache{p.native.drafts, p.graph.drafts}
	// These are real target features at real small input, computed independently.
	features := p.target("prefill", 0, graphCheckpointTokens(0, 16))
	seed := [2]*mlx.Array{features[0].Slice(mlx.Slice(), mlx.Slice(0, 1), mlx.Slice()), features[1].Slice(mlx.Slice(), mlx.Slice(0, 1), mlx.Slice())}
	p.draft("actual taps C16", drafts, 0, features, nil, false)
	graphDFlashSchedule(targets, []int{17, 18})
	features = p.target("short verification", 16, []int32{17, 18, 19})
	targetCuts := graphDFlashTake(p.t, targets, 2)
	defer graphDFlashCloseCuts(targetCuts)
	graphDFlashSchedule(drafts, []int{19})
	p.draft("actual unequal C3 Q2 L1", drafts, 16, features, graphDFlashBlock(2, 20, 248070), true)
	draftCuts := graphDFlashTake(p.t, drafts, 1)
	defer graphDFlashCloseCuts(draftCuts)
	graphDFlashRestore(p.t, drafts, draftCuts, 0, 19)
	p.owners("restored actual context", drafts[0], drafts[1], 19)
	graphDFlashSchedule(drafts, []int{19})
	p.draft("block-only Q8 L7", drafts, 19, [2]*mlx.Array{}, graphDFlashBlock(8, 21, 248070), true)
	blockCuts := graphDFlashTake(p.t, drafts, 1)
	defer graphDFlashCloseCuts(blockCuts)
	graphDFlashRestore(p.t, drafts, blockCuts, 0, 19)
	p.owners("block-only rollback", drafts[0], drafts[1], 19)
	graphDFlashRestore(p.t, targets, targetCuts, 0, 17)
	p.owners("short target restore", targets[0], targets[1], 17)
	p.owners("target restore leaves drafts unchanged", drafts[0], drafts[1], 19)
	p.target("return to single after short verify", 17, []int32{71})
	graphDFlashSchedule(targets, []int{19, 20, 21, 22, 23, 24, 25})
	p.target("full verification", 18, graphCheckpointTokens(18, 8))
	fullCuts := graphDFlashTake(p.t, targets, 7)
	defer graphDFlashCloseCuts(fullCuts)
	graphDFlashRestore(p.t, targets, fullCuts, 1, 20)
	p.owners("full target restore", targets[0], targets[1], 20)
	p.target("return to single after full verify", 20, []int32{73})
	p.owners("target continuation leaves drafts unchanged", drafts[0], drafts[1], 19)
	p.windowFixture(seed)
	p.owners("draft fixture leaves target unchanged", targets[0], targets[1], 21)
	if p.targetCalls != 5 || p.selectors != 2 {
		p.t.Fatalf("missing required calls: target=%d selectors=%d", p.targetCalls, p.selectors)
	}
}

func (p *graphDFlashPair) windowFixture(seed [2]*mlx.Array) {
	p.t.Log("cache fixture only: repeat each side's independently computed one-row real feature; no long target forward")
	owners := [2][]cache.Cache{p.native.draft.NewCaches(), p.graph.draft.NewCaches()}
	defer func() {
		for _, side := range owners {
			for _, c := range side {
				c.Free()
			}
		}
	}()
	graphCheckpointIndependent(p.t, owners[0], owners[1])
	repeat := func(rows int) [2]*mlx.Array {
		var out [2]*mlx.Array
		for i, s := range seed {
			out[i] = mlx.BroadcastTo(s, 1, int32(rows), int32(p.d.Draft.Block.FeatureSize))
		}
		return out
	}
	position := 0
	for step := 0; position < graphDFlashWindow; step++ {
		if step >= 9 {
			p.t.Fatal("bounded window fill exceeded nine calls")
		}
		rows := min(256, graphDFlashWindow-position)
		if position == 0 {
			rows = 257
		}
		mlx.Scoped(func() {
			p.draft(fmt.Sprintf("cache fixture context-only C%d", rows), owners, position, repeat(rows), nil, false)
		})
		position += rows
	}
	// A one-row ordinary write rotates the real full window into physical ring
	// order. Returning to a multirow combined call must linearize that history.
	for i := range 2 {
		p.draft("actual ring wrap Q1", owners, position, [2]*mlx.Array{}, []int32{81 + int32(i)}, false)
		position++
	}
	for _, side := range owners {
		for _, c := range side {
			for _, a := range c.State() {
				if a.Dim(2) != graphDFlashWindow {
					p.t.Fatal("one-row wrap did not retain the full bounded window")
				}
			}
		}
	}
	cutPosition := position + 3
	graphDFlashSchedule(owners, []int{cutPosition})
	p.draft("wrapped unequal C3 Q8", owners, position, repeat(3), graphDFlashBlock(8, 83, 248070), false)
	cuts := graphDFlashTake(p.t, owners, 1)
	defer graphDFlashCloseCuts(cuts)
	materialized := [2][]int{make([]int, 5), make([]int, 5)}
	for side := range cuts {
		for i, owner := range cuts[side] {
			if owner[0].Size() != 0 {
				p.t.Fatal("combined Update lost its lazy interior snapshot")
			}
			owner[0].SetMaterializeHook(func(bytes int) {
				if bytes <= 0 {
					p.t.Error("invalid snapshot materialization bytes")
				}
				materialized[side][i]++
			})
		}
	}
	graphDFlashRestore(p.t, owners, cuts, 0, cutPosition)
	p.owners("lazy interior restored", owners[0], owners[1], cutPosition)
	for _, side := range cuts {
		for _, owner := range side {
			if owner[0].Size() != 0 {
				p.t.Fatal("own restore materialized the lazy snapshot")
			}
		}
	}
	p.draft("divergent continuation C1 Q2", owners, cutPosition, repeat(1), graphDFlashBlock(2, 97, 248070), false)
	for side := range cuts {
		for i, owner := range cuts[side] {
			if materialized[side][i] != 1 || owner[0].Size() <= 0 {
				p.t.Fatalf("snapshot accounting side=%d owner=%d calls=%d bytes=%d", side, i, materialized[side][i], owner[0].Size())
			}
		}
	}
	// Retained snapshots also restore into independently owned fresh caches.
	// Continuing these must not modify either issuing owner.
	fresh := [2][]cache.Cache{p.native.draft.NewCaches(), p.graph.draft.NewCaches()}
	defer func() {
		for _, side := range fresh {
			for _, c := range side {
				c.Free()
			}
		}
	}()
	for _, a := range owners {
		for _, b := range fresh {
			graphCheckpointIndependent(p.t, a, b)
		}
	}
	var retained [2][][]*mlx.Array
	for side, cs := range owners {
		for _, c := range cs {
			retained[side] = append(retained[side], c.State())
		}
	}
	graphDFlashRestore(p.t, fresh, cuts, 0, cutPosition)
	p.owners("fresh owners restored", fresh[0], fresh[1], cutPosition)
	p.draft("fresh divergent continuation C1 Q2", fresh, cutPosition, repeat(1), graphDFlashBlock(2, 101, 248070), false)
	for side, cs := range owners {
		for i, c := range cs {
			if c.Offset() != cutPosition+3 {
				p.t.Fatal("fresh continuation changed issuing owner offset")
			}
			for j, a := range c.State() {
				p.equal(fmt.Sprintf("issuing owner retained side=%d owner=%d state=%d", side, i, j), retained[side][i][j], a)
			}
		}
	}
	p.t.Log("PASS actual window wrap, combined C+Q offset/state, lazy interior restore, one materialization, independently owned divergent continuation; no cache wrapper changes Update/KVHistory semantics")
}
