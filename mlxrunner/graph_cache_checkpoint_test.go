package mlxrunner

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/gemma4"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	contract "github.com/ollama/ollama/model/graph"
)

// These gates require imported model tags and the unchanged physical source view.
// No fixture variable selects a fallback model or a less exact comparison.
func TestGraphCacheCheckpointQwen(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_CACHE_QWEN_V3", "OLLAMA_GRAPH_CACHE_QWEN_V2", "OLLAMA_GRAPH_CACHE_QWEN_SOURCE")
	candidateRoot, referenceRoot := graphCheckpointOpen(t, fixtures[0]), graphCheckpointOpen(t, fixtures[1])
	candidateD, referenceD := graphCheckpointDescriptor(t, candidateRoot, 3), graphCheckpointDescriptor(t, referenceRoot, 2)
	if candidateD.Preparation == nil || referenceD.Preparation == nil {
		t.Fatal("Qwen requires both fresh V3 and retained prepared V2")
	}
	graphCheckpointPhysicalWeights(t, candidateRoot, referenceRoot, candidateD, fixtures[2], true)
	if len(candidateD.States) != len(referenceD.States) || len(candidateD.Caches) != 40 {
		t.Fatal("unexpected Qwen state/owner count")
	}
	graphCheckpointRequireNative(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			candidate := graphCheckpointLoad(t, candidateRoot)
			defer graphCheckpointClose(candidate)
			reference := graphCheckpointLoad(t, referenceRoot)
			defer graphCheckpointClose(reference)
			owners, old := candidate.cache.caches, reference.cache.caches
			graphCheckpointOwnerTypes(t, candidateD, owners, 10, 0, 30)
			if len(old) != 1 {
				t.Fatalf("V2 owner count=%d, want one GraphCache", len(old))
			}
			v2, ok := old[0].(*cache.GraphCache)
			if !ok {
				t.Fatalf("retained V2 cache=%T", old[0])
			}
			indices := make(map[string]int, len(referenceD.States))
			for i, s := range referenceD.States {
				indices[s.Name] = i
			}
			position, comparisons := 0, 0
			for step, query := range []int{256, 64, 16, 1, 1, 1} {
				mlx.Scoped(func() {
					b := graphCheckpointBatch(position, graphCheckpointTokens(position, query))
					want, _ := reference.Model.Forward(b, cache.Layers(old))
					got, _ := candidate.Model.Forward(b, cache.Layers(owners))
					comparisons += graphCheckpointOutputs(t, fmt.Sprintf("Qwen step=%d query=%d", step, query), reference.Model, candidate.Model, want, got)
				})
				position += query
				// Observe after the Forward scope ends: every concrete owner must retain its roots.
				mlx.Scoped(func() {
					state := v2.State()
					if len(state) != len(referenceD.States) || v2.Offset() != position {
						t.Fatal("V2 state count/offset differs")
					}
					seen := make(map[string]bool)
					for i, declaration := range candidateD.Caches {
						roots := graphCheckpointPair(t, owners[i], position)
						names := []string{declaration.Key, declaration.Value}
						if declaration.Kind == "recurrent" {
							names = []string{declaration.Conv, declaration.Recurrent}
						} else {
							graphCheckpointBacking(t, owners[i], []int{256, 512, 512, 512, 512, 512}[step], 0, 0)
						}
						for component, name := range names {
							index, exists := indices[name]
							if !exists || seen[name] {
								t.Fatalf("unmatched/duplicate V2 state %q", name)
							}
							seen[name] = true
							want := state[index]
							if s := referenceD.States[index]; s.HistoryAxis != nil {
								if *s.HistoryAxis != 2 || !slices.Equal(want.Dims(), s.Shape) {
									t.Fatalf("%s: ambiguous V2 backing geometry", name)
								}
								// V2 owns context-sized backing; concrete KV State excludes grow padding.
								want = want.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, position), mlx.Slice())
								if roots[component].Dim(2) != position {
									t.Fatalf("%s: concrete KV exposes non-active rows", name)
								}
							}
							assertPreparedArrayEqual(t, fmt.Sprintf("Qwen step=%d %s", step, name), want, roots[component])
							comparisons++
						}
					}
					if len(seen) != len(referenceD.States) {
						t.Fatal("not all retained V2 states were compared")
					}
				})
				t.Logf("Qwen step=%d query=%d position=%d: complete hidden/head/recurrent/active-KV exact", step, query, position)
			}
			if comparisons != 6*(2+len(referenceD.States)) {
				t.Fatalf("incomplete comparison count=%d", comparisons)
			}
			t.Logf("Qwen exact array comparisons=%d; unrelated V2/concrete backing padding excluded", comparisons)
		})
	})
}

func TestGraphCacheCheckpointGemma(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_CACHE_GEMMA_V3", "OLLAMA_GRAPH_CACHE_GEMMA_LEGACY", "OLLAMA_GRAPH_CACHE_GEMMA_SOURCE")
	candidateRoot, referenceRoot := graphCheckpointOpen(t, fixtures[0]), graphCheckpointOpen(t, fixtures[1])
	d := graphCheckpointDescriptor(t, candidateRoot, 3)
	if _, present := referenceRoot.Manifest.ConfigLayer("graph.json"); present {
		t.Fatal("Gemma reference must be the unchanged legacy model, not another graph")
	}
	graphCheckpointPhysicalWeights(t, candidateRoot, referenceRoot, d, fixtures[2], false)
	graphCheckpointRequireNative(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			candidate := graphCheckpointLoad(t, candidateRoot)
			defer graphCheckpointClose(candidate)
			reference := graphCheckpointLoad(t, referenceRoot)
			defer graphCheckpointClose(reference)
			stock, ok := reference.Model.(*gemma4.Model)
			if !ok {
				t.Fatalf("reference constructor=%T, want unchanged gemma4.Model", reference.Model)
			}
			owners, original := candidate.cache.caches, reference.cache.caches
			graphCheckpointGemmaSharing(t, d, stock)
			graphCheckpointOwnerTypes(t, d, owners, 4, 20, 0)
			graphCheckpointOwnerTypes(t, d, original, 4, 20, 0)
			graphCheckpointIndependent(t, owners, original)
			bindings, err := cache.NewGraphBindings(d)
			if err != nil {
				t.Fatal(err)
			}
			// Literal post-write layouts: fill, window edge, wrap, chunk after wrap, decode.
			steps := []struct{ query, position, dimension, index, oldest, kvDimension int }{
				{256, 256, 256, 256, 0, 256},
				{256, 512, 512, 512, 0, 512},
				{1, 513, 512, 1, 1, 768},
				{16, 529, 527, 527, 2, 768},
				{1, 530, 512, 1, 18, 768},
			}
			position, comparisons := 0, 0
			for step, expected := range steps {
				mlx.Scoped(func() {
					b := graphCheckpointBatch(position, graphCheckpointTokens(position, expected.query))
					// The legacy Forward computes its own K/V and advances its own concrete writers.
					want, _ := reference.Model.Forward(b, cache.Layers(original))
					for i, c := range owners {
						if c.Offset() != position {
							t.Fatalf("legacy forward advanced candidate owner %d", i)
						}
					}
					got, _ := candidate.Model.Forward(b, cache.Layers(owners))
					comparisons += graphCheckpointOutputs(t, fmt.Sprintf("Gemma step=%d query=%d", step, expected.query), reference.Model, candidate.Model, want, got)
				})
				position += expected.query
				if position != expected.position {
					t.Fatal("invalid literal Gemma schedule")
				}
				mlx.Scoped(func() {
					comparisons += graphCheckpointCompareOwners(t, fmt.Sprintf("Gemma step=%d", step), original, owners, position)
					for _, caches := range [][]cache.Cache{original, owners} {
						graphCheckpointGemmaLayout(t, d, bindings, caches, position, expected.dimension, expected.index, expected.oldest, expected.kvDimension)
					}
				})
				t.Logf("Gemma step=%d query=%d position=%d rotating dimension=%d index=%d: exact", step, expected.query, position, expected.dimension, expected.index)
			}
			if comparisons != len(steps)*(2+2*24) {
				t.Fatalf("incomplete Gemma comparison count=%d", comparisons)
			}
			t.Logf("Gemma exact array comparisons=%d; 24 independent owners, 20 rotating/4 full, 18 shared consumers", comparisons)
		})
	})
}

func TestGraphCacheCheckpointPrefixLifecycle(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_CACHE_PREFIX_V3", "OLLAMA_GRAPH_CACHE_GEMMA_SOURCE")
	root := graphCheckpointOpen(t, fixtures[0])
	d := graphCheckpointDescriptor(t, root, 3)
	graphCheckpointPhysicalWeights(t, root, root, d, fixtures[1], true)
	graphCheckpointRequireNative(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		baseline := graphCacheLifecycleActiveMemory()
		mlx.Scoped(func() {
			r := graphCheckpointLoad(t, root)
			defer graphCheckpointClose(r)
			m, ok := r.Model.(*graphmodel.Model)
			if !ok {
				t.Fatalf("prefix constructor=%T", r.Model)
			}
			pc, owners := r.cache, slices.Clone(r.cache.caches)
			graphCheckpointOwnerTypes(t, d, owners, 4, 20, 0)
			base, extended := graphCheckpointTokens(0, 516), graphCheckpointTokens(0, 520)
			divergent := slices.Clone(extended)
			divergent[512] += 17
			for _, tc := range []struct {
				name   string
				tokens []int32
				reuse  int
			}{
				{"cold", base, 0},
				{"exact", base, 515},
				{"extend", extended, 515},
				{"diverge-at-window", divergent, 512},
			} {
				t.Log(tc.name)
				graphCheckpointPrefixCompare(t, r, m, d, tc.tokens, tc.reuse)
				if !slices.Equal(owners, pc.caches) {
					t.Fatal("prefix transition replaced concrete owners")
				}
				graphCheckpointSnapshotAccounting(t, pc)
			}

			interrupted := slices.Clone(extended)
			interrupted[513] += 29
			mlx.Scoped(func() {
				session := pc.begin(interrupted, nil)
				defer session.close()
				if reused := len(session.inputs) - len(session.remaining); reused != 513 {
					t.Fatalf("interrupted branch reuse=%d, want 513", reused)
				}
				graphCheckpointQueueBoundaries(session)
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				calls := 0
				r.Model = &graphCheckpointObserver{Model: m, after: func(b *batch.Batch, h *mlx.Array) {
					if b.SeqOffsets[0] != 513 || b.SeqQueryLens[0] != 1 {
						t.Fatal("interrupted prefill changed its matched geometry")
					}
					mlx.Eval(h)
					calls++
					cancel()
				}}
				defer func() { r.Model = m }()
				_, _, _, err := runGraphPrefill(ctx, r, session, nil, nil)
				if !errors.Is(err, context.Canceled) || calls != 1 {
					t.Fatalf("interrupted real prefill: calls=%d error=%v", calls, err)
				}
				for i, c := range owners {
					if c.Offset() != 514 || session.caches[i] != c {
						t.Fatalf("interrupted owner %d offset=%d", i, c.Offset())
					}
				}
				if len(session.pendingSnapshots) == 0 {
					t.Fatal("interrupted fixture did not leave captures to drain at close")
				}
				session.close()
				if len(session.pendingSnapshots) != 0 {
					t.Fatal("session close retained unreached snapshot schedule")
				}
				for _, c := range owners {
					if len(c.TakeSnapshots()) != 0 {
						t.Fatal("session close failed to drain owner snapshots")
					}
				}
				path, matched := findBestMatch(pc.root, pc.key(effectiveKeyTokens(interrupted, nil)))
				if matched != 514 || !hasAllSnapshots(path[len(path)-1], owners) || !path[len(path)-1].user {
					t.Fatal("interrupted close did not preserve exactly the reached prefix")
				}
			})
			graphCheckpointSnapshotAccounting(t, pc)
			graphCheckpointPrefixCompare(t, r, m, d, interrupted, 514)
			if !slices.Equal(owners, pc.caches) {
				t.Fatal("interrupted retry replaced concrete owners")
			}
			nodes, retained := graphCheckpointSnapshotAccounting(t, pc)
			if retained <= 0 || len(nodes) < 2 || len(m.Weights) == 0 {
				t.Fatal("unload fixture retained no snapshots/weights")
			}
			r.Close()
			if r.cache != nil || r.weights != nil || m.Weights != nil || pc.root != nil || pc.activePath != nil || pc.pagedOutBytes != 0 {
				t.Fatal("Runner.Close retained graph/prefix ownership or accounting")
			}
			for _, n := range nodes {
				if len(n.snapshots) != 0 {
					t.Fatal("Runner.Close retained trie snapshots")
				}
			}
			for i, c := range owners {
				if c.Offset() != 0 || len(c.State()) != 0 || len(c.TakeSnapshots()) != 0 {
					t.Fatalf("Runner.Close retained owner %d", i)
				}
			}
			t.Logf("real V3 prefix cold/exact/extend/diverge/interrupted-retry complete; accounted snapshot bytes before close=%d", retained)
		})
		if after := graphCacheLifecycleActiveMemory(); after > baseline {
			t.Fatalf("Runner.Close retained %d active bytes (baseline=%d after=%d)", after-baseline, baseline, after)
		}
	})
}

func graphCheckpointFixtures(t *testing.T, names ...string) []string {
	t.Helper()
	values := make([]string, len(names))
	for i, name := range names {
		values[i] = os.Getenv(name)
	}
	// The first variable opts into this gate; shared source variables alone do not.
	if values[0] == "" {
		t.Skipf("set %v to run this real-checkpoint gate", names)
	}
	for i, value := range values {
		if value == "" {
			t.Fatalf("enabled checkpoint gate requires %s", names[i])
		}
	}
	return values
}

func graphCheckpointOpen(t *testing.T, name string) *model.Root {
	t.Helper()
	root, err := model.Open(name)
	if err != nil {
		t.Fatalf("model.Open(%q): %v", name, err)
	}
	return root
}

func graphCheckpointDescriptor(t *testing.T, root *model.Root, version int) contract.Descriptor {
	t.Helper()
	data, err := root.Manifest.ReadConfig("graph.json")
	if err != nil {
		t.Fatal(err)
	}
	var header struct {
		NativeLibrarySHA256 string `json:"native_library_sha256"`
	}
	if err := json.Unmarshal(data, &header); err != nil {
		t.Fatal(err)
	}
	d, err := contract.Read(bytes.NewReader(data), header.NativeLibrarySHA256)
	if err != nil {
		t.Fatal(err)
	}
	if d.Version != version {
		t.Fatalf("descriptor version=%d, want %d", d.Version, version)
	}
	return d
}

func graphCheckpointPhysicalWeights(t *testing.T, candidate, reference *model.Root, d contract.Descriptor, source string, equalSets bool) {
	t.Helper()
	type index struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	var original, packaged index
	data, err := os.ReadFile(filepath.Join(source, "model.safetensors.index.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &original); err != nil {
		t.Fatal(err)
	}
	if err := candidate.Manifest.ReadConfigJSON("model.safetensors.index.json", &packaged); err != nil {
		t.Fatal(err)
	}
	digests := func(root *model.Root) map[string]bool {
		result := make(map[string]bool)
		for _, layer := range root.Manifest.TensorLayers() {
			result[layer.Digest] = true
		}
		return result
	}
	actual, retained := digests(candidate), digests(reference)
	if len(actual) == 0 || equalSets && len(actual) != len(retained) {
		t.Fatal("physical weight blob sets differ or are empty")
	}
	for digest := range actual {
		if equalSets && !retained[digest] {
			t.Fatalf("reference lacks original physical weight blob %s", digest)
		}
	}
	checked, selected := make(map[string]string), make(map[string]bool)
	for _, w := range d.Weights {
		file := original.WeightMap[w.Tensor]
		if file == "" || packaged.WeightMap[w.Tensor] != file || filepath.Base(file) != file {
			t.Fatalf("original physical index mapping differs for %s", w.Tensor)
		}
		digest, exists := checked[file]
		if !exists {
			// Hash the original bytes, not a normalized/repacked tensor or the filename.
			f, err := os.Open(filepath.Join(source, file))
			if err != nil {
				t.Fatal(err)
			}
			h := sha256.New()
			_, copyErr := io.Copy(h, f)
			closeErr := f.Close()
			if copyErr != nil || closeErr != nil {
				t.Fatalf("hash original %s: %v / %v", file, copyErr, closeErr)
			}
			digest = fmt.Sprintf("sha256:%x", h.Sum(nil))
			checked[file] = digest
		}
		if !actual[digest] || equalSets && !retained[digest] {
			t.Fatalf("%s does not use its original physical source blob %s", w.Tensor, digest)
		}
		selected[digest] = true
	}
	if len(selected) != len(actual) {
		t.Fatal("candidate has physical weight blobs outside the declared original mapping")
	}
	if !equalSets {
		graphCheckpointLegacyPhysical(t, candidate, reference, d.Weights)
	}
	t.Logf("verified %d physical operands in %d original blobs; reference blobs=%d", len(d.Weights), len(selected), len(retained))
}

func graphCheckpointLegacyPhysical(t *testing.T, candidate, reference *model.Root, weights []contract.Weight) {
	t.Helper()
	// Split/repacked safetensors headers may differ; tensor interpretation may not.
	group, bits, mode := model.QuantizationParams(reference.QuantType())
	if reference.GroupSize() > 0 {
		group = reference.GroupSize()
	}
	referenceQuant := reference.AllTensorQuant()
	for _, w := range weights {
		if quant := candidate.TensorQuant(w.Tensor); quant != nil {
			wantGroup, wantBits, wantMode := model.QuantizationParams(quant.QuantType)
			if quant.GroupSize > 0 {
				wantGroup = quant.GroupSize
			}
			gotGroup, gotBits, gotMode, _ := model.TensorQuantParams(group, bits, mode, referenceQuant, w.Tensor)
			if gotGroup != wantGroup || gotBits != wantBits || gotMode != wantMode {
				t.Fatalf("legacy fixture changed quantization metadata for %s: original=%s/%d/%d legacy=%s/%d/%d; do not substitute math or silently patch the reference", w.Tensor, wantMode, wantBits, wantGroup, gotMode, gotBits, gotGroup)
			}
		}
	}
	type physical struct {
		dtype  string
		shape  []int32
		size   int64
		digest [sha256.Size]byte
	}
	read := func(root *model.Root) map[string]physical {
		selected := make(map[string]bool, len(weights))
		for _, w := range weights {
			selected[w.Tensor] = true
		}
		result, blobs := make(map[string]physical), make(map[string]bool)
		for _, layer := range root.Manifest.TensorLayers() {
			if blobs[layer.Digest] {
				continue
			}
			blobs[layer.Digest] = true
			path, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				t.Fatal(err)
			}
			func() {
				extractor, err := safetensors.OpenForExtraction(path)
				if err != nil {
					t.Fatal(err)
				}
				defer extractor.Close()
				for _, name := range extractor.ListTensors() {
					if !selected[name] {
						continue
					}
					if _, duplicate := result[name]; duplicate {
						t.Fatalf("ambiguous physical source for tensor %s", name)
					}
					tensor, err := extractor.GetTensor(name)
					if err != nil {
						t.Fatal(err)
					}
					h := sha256.New()
					if n, err := io.Copy(h, tensor.Reader()); err != nil || n != tensor.Size {
						t.Fatalf("read physical tensor %s: bytes=%d error=%v", name, n, err)
					}
					result[name] = physical{tensor.Dtype, tensor.Shape, tensor.Size, [sha256.Size]byte(h.Sum(nil))}
				}
			}()
		}
		return result
	}
	want, got := read(candidate), read(reference)
	for _, w := range weights {
		a, aOK := want[w.Tensor]
		b, bOK := got[w.Tensor]
		if !aOK || !bOK || a.dtype != b.dtype || !slices.Equal(a.shape, b.shape) || a.size != b.size || a.digest != b.digest {
			t.Fatalf("legacy changed original physical tensor %s (dtype/shape/complete payload)", w.Tensor)
		}
	}
	t.Logf("legacy repack preserves %d complete physical tensor payloads and quantization metadata", len(weights))
}

func graphCheckpointRequireNative(t *testing.T) {
	t.Helper()
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("explicit checkpoint gate requires native MLX: %v", err)
	}
}

func graphCheckpointLoad(t *mlxtest.T, root *model.Root) *Runner {
	t.Helper()
	r := &Runner{weights: mlx.NewScope()}
	loaded := false
	defer func() {
		if !loaded {
			graphCheckpointClose(r)
		}
	}()
	mlx.Scoped(func() {
		m, err := model.New(root)
		if err != nil {
			t.Fatal(err)
		}
		r.Model = m
		// Invoke each root's actual loader: graph physical keys and legacy suffixes differ.
		tensors, err := loadTensorsFromManifest(root, nil)
		if err != nil {
			t.Fatal(err)
		}
		arrays := make([]*mlx.Array, 0, len(tensors))
		for _, a := range tensors {
			arrays = append(arrays, a)
		}
		mlx.Eval(arrays...)
		if err := m.LoadWeights(tensors); err != nil {
			t.Fatal(err)
		}
		weights := mlx.Collect(m)
		mlx.Eval(weights...)
		r.weights.Attach(weights...)
		r.cache = newPrefixCache(m.NewCaches())
		r.Tokenizer, r.contextLength = m.Tokenizer(), m.MaxContextLength()
	})
	loaded = true
	return r
}

func graphCheckpointClose(r *Runner) {
	// Legacy models need explicit owner teardown too; never free only slot zero.
	r.cache.close()
	r.Close()
}

func graphCheckpointTokens(position, length int) []int32 {
	ids := make([]int32, length)
	for i := range ids {
		ids[i] = int32(position + i + 1)
	}
	return ids
}

func graphCheckpointBatch(position int, ids []int32) *batch.Batch {
	return &batch.Batch{InputIDs: mlx.FromValues(ids, 1, len(ids)), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{int32(len(ids))}}
}

func graphCheckpointOutputs(t *mlxtest.T, name string, reference, candidate model.Model, want, got *mlx.Array) int {
	t.Helper()
	assertPreparedArrayEqual(t, name+" complete hidden", want, got)
	query := want.Dim(1)
	wantHead := reference.Unembed(want.Slice(mlx.Slice(), mlx.Slice(query-1, query), mlx.Slice()))
	gotHead := candidate.Unembed(got.Slice(mlx.Slice(), mlx.Slice(query-1, query), mlx.Slice()))
	assertPreparedArrayEqual(t, name+" complete one-row head", wantHead, gotHead)
	return 2
}

func graphCheckpointPair(t *mlxtest.T, c cache.Cache, position int) []*mlx.Array {
	t.Helper()
	if c.Offset() != position {
		t.Fatalf("%T offset=%d, want %d", c, c.Offset(), position)
	}
	state := c.State()
	if len(state) != 2 || state[0] == nil || state[1] == nil {
		t.Fatalf("%T has %d live roots, want two", c, len(state))
	}
	return state
}

func graphCheckpointOwnerTypes(t *mlxtest.T, d contract.Descriptor, owners []cache.Cache, kv, rotating, recurrent int) {
	t.Helper()
	if len(owners) != len(d.Caches) {
		t.Fatalf("owner count=%d, declarations=%d", len(owners), len(d.Caches))
	}
	seen := make(map[cache.Cache]bool)
	counts := make(map[string]int)
	for i, c := range owners {
		kind := ""
		switch c.(type) {
		case *cache.KVCache:
			kind = "kv"
		case *cache.RotatingKVCache:
			kind = "rotating_kv"
		case *cache.RecurrentCache:
			kind = "recurrent"
		}
		if c == nil || seen[c] || kind == "" || d.Caches[i].Kind != kind {
			t.Fatalf("owner %d: duplicate or wrong concrete type %T", i, c)
		}
		seen[c] = true
		counts[kind]++
	}
	if counts["kv"] != kv || counts["rotating_kv"] != rotating || counts["recurrent"] != recurrent {
		t.Fatalf("concrete owner counts=%v", counts)
	}
}

func graphCheckpointIndependent(t *mlxtest.T, first, second []cache.Cache) {
	t.Helper()
	for _, a := range first {
		for _, b := range second {
			if a == b {
				t.Fatal("candidate and independent reference share a cache owner")
			}
		}
	}
}

func graphCheckpointCompareOwners(t *mlxtest.T, name string, want, got []cache.Cache, position int) int {
	t.Helper()
	if len(want) != len(got) {
		t.Fatal("owner count differs")
	}
	for i := range want {
		lhs, rhs := graphCheckpointPair(t, want[i], position), graphCheckpointPair(t, got[i], position)
		for j := range lhs {
			assertPreparedArrayEqual(t, fmt.Sprintf("%s owner=%d state=%d", name, i, j), lhs[j], rhs[j])
		}
	}
	return 2 * len(want)
}

func graphCheckpointGemmaSharing(t *mlxtest.T, d contract.Descriptor, stock *gemma4.Model) {
	t.Helper()
	if len(stock.Layers) != 42 || len(stock.KVShareMap) != 18 || len(d.Caches) != 24 || stock.SlidingWindow != 512 {
		t.Fatal("fixture is not the 42-layer, 24-owner, 512-window shared Gemma checkpoint")
	}
	for i, layer := range stock.Layers {
		if i < 24 {
			owner := d.Caches[i]
			kind := "rotating_kv"
			if !layer.IsSliding {
				kind = "kv"
			}
			if layer.KVShareDonor != -1 || owner.Name != fmt.Sprintf("layers.%d", i) || owner.Kind != kind || owner.Key != fmt.Sprintf("layers.%d.k", i) || owner.Value != fmt.Sprintf("layers.%d.v", i) || kind == "rotating_kv" && owner.Window != 512 {
				t.Fatalf("Gemma owner declaration differs at layer %d", i)
			}
			continue
		}
		donor := int32(22)
		if !layer.IsSliding {
			donor = 23
		}
		if layer.KVShareDonor != donor || stock.KVShareMap[int32(i)] != donor || !stock.Layers[donor].IsDonor {
			t.Fatalf("shared Gemma layer %d has wrong donor", i)
		}
		for _, s := range d.States {
			if s.Name == fmt.Sprintf("layers.%d.k", i) || s.Name == fmt.Sprintf("layers.%d.v", i) {
				t.Fatalf("shared layer %d acquired duplicate graph state", i)
			}
		}
	}
}

// Read private backing metadata only; State deliberately hides allocation padding.
func graphCheckpointBacking(t *mlxtest.T, c cache.Cache, dimension, index, window int) {
	t.Helper()
	switch c.(type) {
	case *cache.KVCache, *cache.RotatingKVCache:
	default:
		t.Fatalf("backing observer cannot inspect %T", c)
	}
	v := reflect.ValueOf(c).Elem()
	for _, name := range []string{"keys", "values"} {
		field := v.FieldByName(name)
		if !field.IsValid() || field.Kind() != reflect.Pointer || field.IsNil() {
			t.Fatalf("%T has no %s backing", c, name)
		}
		// Borrow the held Go array handle; never Set, Attach, Free, or compare padding values.
		a := (*mlx.Array)(field.UnsafePointer())
		if a.NumDims() != 4 || a.Dim(2) != dimension {
			t.Fatalf("%T %s physical shape=%v, want history dimension %d", c, name, a.Dims(), dimension)
		}
	}
	if window != 0 && (int(v.FieldByName("idx").Int()) != index || int(v.FieldByName("maxSize").Int()) != window) {
		t.Fatalf("%T physical write index/window differs: want %d/%d", c, index, window)
	}
}

func graphCheckpointGemmaLayout(t *mlxtest.T, d contract.Descriptor, bindings *cache.GraphBindings, owners []cache.Cache, position, dimension, index, oldest, kvDimension int) {
	t.Helper()
	// Prepare exposes pre-call concrete backing cursors without publishing a write.
	call, err := bindings.Prepare(graphCheckpointBatch(position, []int32{1}), owners)
	if err != nil {
		t.Fatal(err)
	}
	defer call.Close()
	states := make(map[string]int)
	for i, s := range d.States {
		states[s.Name] = i
	}
	for i, owner := range d.Caches {
		pair := graphCheckpointPair(t, owners[i], position)
		if owner.Kind == "rotating_kv" {
			graphCheckpointBacking(t, owners[i], dimension, index, 512)
		} else {
			graphCheckpointBacking(t, owners[i], kvDimension, 0, 0)
		}
		for component, name := range []string{owner.Key, owner.Value} {
			s := d.States[states[name]]
			expected := slices.Clone(s.Shape)
			expected[2] = position
			if owner.Kind == "rotating_kv" {
				expected[2] = min(position, dimension)
				cursor := call.States[states[s.Cursor]].Ints()
				if len(cursor) != d.ContextLength+2 || cursor[0] != int32(index) || cursor[1] != int32(dimension) || dimension > 512+256-1 {
					t.Fatalf("owner=%d %s: physical cursor/index/storage bound differs", i, name)
				}
				for slot, actual := range cursor[2:] {
					want := -1
					if slot < expected[2] {
						want = oldest + (slot-index+dimension)%dimension
					}
					if actual != int32(want) {
						t.Fatalf("owner=%d %s physical slot=%d position=%d, want %d", i, name, slot, actual, want)
					}
				}
			}
			if !slices.Equal(pair[component].Dims(), expected) || pair[component].DType().String() != s.DType {
				t.Fatalf("owner=%d %s: live shape/dtype differs: %v / %s", i, name, pair[component].Dims(), pair[component].DType())
			}
		}
	}
}

// Keep the normal chunk-sizing capability while observing actual runner calls.
type graphCheckpointObserver struct {
	*graphmodel.Model
	after func(*batch.Batch, *mlx.Array)
}

func (m *graphCheckpointObserver) Forward(b *batch.Batch, owners []cache.Layer) (*mlx.Array, *mlx.Array) {
	hidden, aux := m.Model.Forward(b, owners)
	m.after(b, hidden)
	return hidden, aux
}

type graphCheckpointHidden struct {
	position int
	shape    []int
	dtype    mlx.DType
	values   []float32
}

func graphCheckpointQueueBoundaries(session *cacheSession) {
	// Prefill owns the sole PrepareSnapshots call; seed its pending boundaries only.
	base := session.cache.minCacheOffset()
	for _, offset := range []int{512, 513, 514, 515, 516, 519} {
		if offset <= base || offset > len(session.inputs) {
			continue
		}
		if i := slices.IndexFunc(session.pendingSnapshots, func(p pendingSnapshot) bool { return p.offset == offset }); i >= 0 {
			session.pendingSnapshots[i].user = true
		} else {
			session.pendingSnapshots = append(session.pendingSnapshots, pendingSnapshot{offset: offset, user: true})
		}
	}
}

func graphCheckpointPrefill(t *mlxtest.T, r *Runner, m *graphmodel.Model, tokens []int32, reuse int) []graphCheckpointHidden {
	t.Helper()
	session := r.cache.begin(tokens, nil)
	defer session.close()
	if actual := len(session.inputs) - len(session.remaining); actual != reuse {
		t.Fatalf("prefix reuse=%d, want %d", actual, reuse)
	}
	// The cold control reaches the same boundaries and exact queries as the reused path.
	graphCheckpointQueueBoundaries(session)
	var calls []graphCheckpointHidden
	r.Model = &graphCheckpointObserver{Model: m, after: func(b *batch.Batch, hidden *mlx.Array) {
		calls = append(calls, graphCheckpointHidden{position: int(b.SeqOffsets[0]), shape: hidden.Dims(), dtype: hidden.DType(), values: slices.Clone(graphCacheModelValues(hidden))})
	}}
	defer func() { r.Model = m }()
	seed, position, _, err := runGraphPrefill(context.Background(), r, session, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if position != len(tokens)-1 || !slices.Equal(seed.Ints(), tokens[len(tokens)-1:]) {
		t.Fatalf("prefill consumed final decode seed: position=%d", position)
	}
	for _, c := range session.caches {
		if c.Offset() != position {
			t.Fatal("prefill left owner offsets inconsistent")
		}
	}
	return calls
}

func graphCheckpointPrefixCompare(t *mlxtest.T, r *Runner, m *graphmodel.Model, d contract.Descriptor, tokens []int32, reuse int) {
	t.Helper()
	mlx.Scoped(func() {
		// This is a cold lifecycle control, not the independent legacy numerical oracle.
		cold := &Runner{Model: m, cache: newPrefixCache(m.NewCaches())}
		defer cold.cache.close()
		graphCheckpointIndependent(t, r.cache.caches, cold.cache.caches)
		got := graphCheckpointPrefill(t, r, m, tokens, reuse)
		want := graphCheckpointPrefill(t, cold, m, tokens, 0)
		if reuse == len(tokens)-1 && len(got) != 0 {
			t.Fatal("exact hit executed Forward")
		}
		matched := 0
		for _, expected := range want {
			if expected.position < reuse {
				if expected.position+expected.shape[1] > reuse {
					t.Fatal("geometry ambiguity: restored offset splits a cold query")
				}
				continue
			}
			if matched >= len(got) {
				t.Fatal("restored prefill omitted a cold query")
			}
			actual := got[matched]
			if actual.position != expected.position || actual.dtype != expected.dtype || !slices.Equal(actual.shape, expected.shape) {
				t.Fatal("geometry ambiguity: cold/restored query schedules differ")
			}
			for i, value := range expected.values {
				if value != actual.values[i] {
					t.Fatalf("restored hidden position=%d element=%d: want %g, got %g", actual.position, i, value, actual.values[i])
				}
			}
			matched++
		}
		if matched != len(got) {
			t.Fatal("restored prefill executed extra queries")
		}
		graphCheckpointCompareOwners(t, "cold/restored", cold.cache.caches, r.cache.caches, len(tokens)-1)
		bindings, err := cache.NewGraphBindings(d)
		if err != nil {
			t.Fatal(err)
		}
		position := len(tokens) - 1
		for _, owners := range [][]cache.Cache{cold.cache.caches, r.cache.caches} {
			graphCheckpointGemmaLayout(t, d, bindings, owners, position, 512, position-512, position-512, 768)
		}
		t.Logf("prefix prompt=%d reused=%d matched forwards=%d; complete hidden/state exact", len(tokens), reuse, matched)
	})
}

func graphCheckpointSnapshotAccounting(t *mlxtest.T, pc *prefixCache) ([]*trieNode, int64) {
	t.Helper()
	var nodes []*trieNode
	var size int64
	walkNodes(pc.root, func(n *trieNode) bool {
		nodes = append(nodes, n)
		if len(n.snapshots) != 0 && len(n.snapshots) != len(pc.caches) {
			t.Fatal("snapshot row does not cover all concrete owners")
		}
		for _, snapshot := range n.snapshots {
			if snapshot != nil {
				size += int64(snapshot.Size())
			}
		}
		return true
	})
	if size != pc.pagedOutBytes {
		t.Fatalf("snapshot accounting=%d, actual retained=%d", pc.pagedOutBytes, size)
	}
	return nodes, size
}
