package mlxrunner

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/gemma4"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	contract "github.com/ollama/ollama/model/graph"
)

// These separately opted-in gates preserve the retained V3 checkpoint tests.
func TestGraphContextCheckpointQwenV4(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_CONTEXT_QWEN_V4", "OLLAMA_GRAPH_CONTEXT_QWEN_V3", "OLLAMA_GRAPH_CONTEXT_QWEN_SOURCE")
	candidateRoot, referenceRoot := graphCheckpointOpen(t, fixtures[0]), graphCheckpointOpen(t, fixtures[1])
	d, retained := graphCheckpointDescriptor(t, candidateRoot, 4), graphCheckpointDescriptor(t, referenceRoot, 3)
	graphContextCheckpointMetadata(t, d, fixtures[2], 262144, 40)
	if d.Preparation == nil || retained.Preparation == nil || !reflect.DeepEqual(d.Caches, retained.Caches) || !reflect.DeepEqual(d.Weights, retained.Weights) || d.NativeLibrarySHA256 != retained.NativeLibrarySHA256 {
		t.Fatal("Qwen V4/V3 preparation, owner topology, physical operands or native identity differ")
	}
	if len(d.States) != len(retained.States) {
		t.Fatal("Qwen V4/V3 component counts differ")
	}
	for i, state := range retained.States {
		state.Shape = slices.Clone(state.Shape)
		if state.HistoryAxis != nil {
			state.Shape[*state.HistoryAxis] = d.ContextLength
		}
		if !reflect.DeepEqual(d.States[i], state) {
			t.Fatalf("Qwen V4/V3 component %d differs beyond its model-context bound", i)
		}
	}
	graphCheckpointPhysicalWeights(t, candidateRoot, referenceRoot, d, fixtures[2], true)
	graphCheckpointRequireNative(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			candidate := graphCheckpointLoad(t, candidateRoot)
			defer graphCheckpointClose(candidate)
			reference := graphCheckpointLoad(t, referenceRoot)
			defer graphCheckpointClose(reference)
			graphContextCheckpointMaximum(t, candidate, 262144)
			graphContextCheckpointMaximum(t, reference, retained.ContextLength)
			graphCheckpointOwnerTypes(t, d, candidate.cache.caches, 10, 0, 30)
			graphCheckpointOwnerTypes(t, retained, reference.cache.caches, 10, 0, 30)
			graphContextCheckpointTrajectory(t, candidate, reference, d, []int{256, 64, 16, 1, 1, 1}, 339)
			t.Log("Qwen V4 versus retained V3: short compiled-runtime compatibility only; not a 4096-token or independent legacy oracle")
		})
	})
}

func TestGraphContextCheckpointGemmaV4(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_CONTEXT_GEMMA_V4", "OLLAMA_GRAPH_CONTEXT_GEMMA_LEGACY", "OLLAMA_GRAPH_CONTEXT_GEMMA_SOURCE")
	candidateRoot, referenceRoot := graphCheckpointOpen(t, fixtures[0]), graphCheckpointOpen(t, fixtures[1])
	d := graphCheckpointDescriptor(t, candidateRoot, 4)
	graphContextCheckpointMetadata(t, d, fixtures[2], 65536, 24)
	if _, present := referenceRoot.Manifest.ConfigLayer("graph.json"); present {
		t.Fatal("Gemma reference must use the retained original native manifest, not another graph")
	}
	// This checks complete source payloads and effective per-tensor quantization,
	// not merely repacked headers. Do not recreate or patch the legacy control.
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
			graphContextCheckpointMaximum(t, candidate, 65536)
			graphContextCheckpointMaximum(t, reference, 65536)
			graphCheckpointGemmaSharing(t, d, stock)
			graphCheckpointOwnerTypes(t, d, candidate.cache.caches, 4, 20, 0)
			graphCheckpointOwnerTypes(t, d, reference.cache.caches, 4, 20, 0)
			queries := make([]int, 0, 4096/256+5)
			for range 4096 / 256 {
				queries = append(queries, 256)
			}
			// Decode trims/wraps the oversize history; the next chunk linearizes it.
			queries = append(queries, 1, 1, 16, 1, 1)
			graphContextCheckpointTrajectory(t, candidate, reference, d, queries, 4116)
			t.Log("Gemma: independent cold legacy/V4 trajectory through 4096 plus [1,1,16,1,1]; complete hidden, one-row head and all 48 active physical K/V arrays exact")
		})
	})
}

func TestGraphContextCheckpointPrefixLifecycleV4(t *testing.T) {
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_CONTEXT_PREFIX_V4", "OLLAMA_GRAPH_CONTEXT_GEMMA_SOURCE")
	root := graphCheckpointOpen(t, fixtures[0])
	d := graphCheckpointDescriptor(t, root, 4)
	graphContextCheckpointMetadata(t, d, fixtures[1], 65536, 24)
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
			graphContextCheckpointMaximum(t, r, 65536)
			pc, owners := r.cache, slices.Clone(r.cache.caches)
			graphCheckpointOwnerTypes(t, d, owners, 4, 20, 0)
			graphContextCheckpointEmpty(t, owners)
			base, extended := graphCheckpointTokens(0, 2052), graphCheckpointTokens(0, 2056)
			divergent := slices.Clone(extended)
			divergent[2048] += 17
			for _, tc := range []struct {
				name   string
				tokens []int32
				reuse  int
			}{
				{"cold-past-2048", base, 0},
				{"exact", base, 2051},
				{"extend", extended, 2051},
				{"diverge-at-2048", divergent, 2048},
			} {
				t.Log(tc.name)
				graphContextCheckpointPrefixCompare(t, r, m, d, tc.tokens, tc.reuse)
				if !slices.Equal(owners, pc.caches) {
					t.Fatal("prefix transition replaced concrete owners")
				}
				graphCheckpointSnapshotAccounting(t, pc)
			}

			interrupted := slices.Clone(extended)
			interrupted[2049] += 29
			mlx.Scoped(func() {
				session := pc.begin(interrupted, nil)
				defer session.close()
				if reused := len(session.inputs) - len(session.remaining); reused != 2049 {
					t.Fatalf("interrupted branch reuse=%d, want 2049", reused)
				}
				graphContextCheckpointQueueBoundaries(session)
				layouts := graphContextCheckpointOwnerLayouts(t, d, owners)
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				calls := 0
				r.Model = &graphCheckpointObserver{Model: m, after: func(b *batch.Batch, hidden *mlx.Array) {
					if b.SeqOffsets[0] != 2049 || b.SeqQueryLens[0] != 1 {
						t.Fatal("interrupted prefill changed matched query geometry")
					}
					layouts = graphContextCheckpointPlan(t, d, layouts, 2049, 1)
					graphContextCheckpointCheckLayouts(t, d, owners, layouts)
					mlx.Eval(hidden)
					calls++
					cancel()
				}}
				defer func() { r.Model = m }()
				_, _, _, err := runGraphPrefill(ctx, r, session, nil, nil)
				if !errors.Is(err, context.Canceled) || calls != 1 {
					t.Fatalf("interrupted real prefill: calls=%d error=%v", calls, err)
				}
				for i, owner := range owners {
					if owner.Offset() != 2050 || session.caches[i] != owner {
						t.Fatalf("interrupted owner %d offset=%d", i, owner.Offset())
					}
				}
				if len(session.pendingSnapshots) == 0 {
					t.Fatal("interrupted fixture left no unreached captures to drain")
				}
				session.close()
				graphContextCheckpointDrained(t, session)
				path, matched := findBestMatch(pc.root, pc.key(effectiveKeyTokens(interrupted, nil)))
				if matched != 2050 || !hasAllSnapshots(path[len(path)-1], owners) || !path[len(path)-1].user {
					t.Fatal("interrupted close did not preserve exactly the reached prefix")
				}
			})
			graphCheckpointSnapshotAccounting(t, pc)
			graphContextCheckpointPrefixCompare(t, r, m, d, interrupted, 2050)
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
			for _, node := range nodes {
				if len(node.snapshots) != 0 {
					t.Fatal("Runner.Close retained trie snapshots")
				}
			}
			graphContextCheckpointEmpty(t, owners)
			for _, owner := range owners {
				if len(owner.TakeSnapshots()) != 0 {
					t.Fatal("Runner.Close retained owner snapshots")
				}
			}
			t.Logf("real V4 prefix cold/exact/extend/diverge/interrupted-retry past 2048; accounted snapshot bytes before Runner.Close=%d", retained)
		})
		if after := graphCacheLifecycleActiveMemory(); after > baseline {
			t.Fatalf("Runner.Close retained %d active bytes (baseline=%d after=%d)", after-baseline, baseline, after)
		}
	})
}

func graphContextCheckpointMetadata(t *testing.T, d contract.Descriptor, source string, maximum, owners int) {
	t.Helper()
	if d.Version != 4 || d.ContextLength != maximum || len(d.Caches) != owners || len(d.States) != 2*owners {
		t.Fatalf("V4 model maximum/owner/component metadata differs: version=%d maximum=%d owners=%d states=%d", d.Version, d.ContextLength, len(d.Caches), len(d.States))
	}
	data, err := os.ReadFile(filepath.Join(source, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var config struct {
		Text struct {
			Maximum int `json:"max_position_embeddings"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		t.Fatal(err)
	}
	if config.Text.Maximum != maximum {
		t.Fatalf("original configured maximum=%d, want %d (not an export trace limit)", config.Text.Maximum, maximum)
	}
	components := make(map[string]bool, len(d.States))
	for _, owner := range d.Caches {
		names := []string{owner.Key, owner.Value}
		if owner.Kind == "recurrent" {
			names = []string{owner.Conv, owner.Recurrent}
		}
		for _, name := range names {
			if name == "" || components[name] {
				t.Fatalf("empty or multiply owned component %q", name)
			}
			components[name] = true
		}
	}
	for _, state := range d.States {
		if !components[state.Name] || state.Cursor != "" || state.Init != "zero" {
			t.Fatalf("V4 state %q is not a cursor-free owned component", state.Name)
		}
		if state.HistoryAxis != nil && (*state.HistoryAxis != 2 || len(state.Shape) != 4 || state.Shape[2] != maximum) {
			t.Fatalf("V4 history %q does not declare the model maximum as its metadata bound", state.Name)
		}
	}
	for _, profile := range d.Forward {
		if !profile.Shapeless {
			t.Fatalf("V4 forward %q cannot replay dynamic histories", profile.File)
		}
		for _, ports := range [][]contract.Port{profile.Inputs, profile.Outputs} {
			seen := make(map[string]bool)
			for _, port := range ports {
				if port.Role == "state" {
					if !components[port.Name] || seen[port.Name] {
						t.Fatalf("V4 forward %q has extra/duplicate state port %q", profile.File, port.Name)
					}
					seen[port.Name] = true
				}
			}
			if len(seen) != len(components) {
				t.Fatalf("V4 forward %q omits owned state ports", profile.File)
			}
		}
	}
	t.Logf("source config SHA256=%x; configured/model maximum=%d, not the numerically exercised extent", sha256.Sum256(data), maximum)
}

func graphContextCheckpointMaximum(t *mlxtest.T, r *Runner, maximum int) {
	t.Helper()
	if r.contextLength != maximum || r.Model.MaxContextLength() != maximum {
		t.Fatalf("runner/model maxima=%d/%d, want %d", r.contextLength, r.Model.MaxContextLength(), maximum)
	}
}

func graphContextCheckpointEmpty(t *mlxtest.T, owners []cache.Cache) {
	t.Helper()
	for i, owner := range owners {
		if owner.Offset() != 0 {
			t.Fatalf("empty owner %d has offset=%d", i, owner.Offset())
		}
		// Recurrent State exposes two nil slots before its first Get.
		for _, root := range owner.State() {
			if root != nil {
				t.Fatalf("owner %d preallocated or retained a live state root", i)
			}
		}
	}
}

func graphContextCheckpointTrajectory(t *mlxtest.T, candidate, reference *Runner, d contract.Descriptor, queries []int, finalPosition int) {
	t.Helper()
	owners, original := slices.Clone(candidate.cache.caches), slices.Clone(reference.cache.caches)
	graphCheckpointIndependent(t, owners, original)
	graphContextCheckpointEmpty(t, owners)
	graphContextCheckpointEmpty(t, original)
	layouts := make([]contract.HistoryLayout, len(owners))
	position, comparisons := 0, 0
	for step, query := range queries {
		layouts = graphContextCheckpointPlan(t, d, layouts, position, query)
		mlx.Scoped(func() {
			b := graphCheckpointBatch(position, graphCheckpointTokens(position, query))
			want, _ := reference.Model.Forward(b, cache.Layers(original))
			for i, owner := range owners {
				if owner.Offset() != position {
					t.Fatalf("reference Forward advanced candidate owner %d", i)
				}
			}
			got, _ := candidate.Model.Forward(b, cache.Layers(owners))
			comparisons += graphCheckpointOutputs(t, fmt.Sprintf("V4 step=%d query=%d position=%d", step, query, position), reference.Model, candidate.Model, want, got)
		})
		position += query
		// Read after the Forward scope ends: all roots must be cache-owned.
		mlx.Scoped(func() {
			comparisons += graphCheckpointCompareOwners(t, fmt.Sprintf("V4 step=%d", step), original, owners, position)
			graphContextCheckpointCheckLayouts(t, d, original, layouts)
			graphContextCheckpointCheckLayouts(t, d, owners, layouts)
		})
		if !slices.Equal(owners, candidate.cache.caches) || !slices.Equal(original, reference.cache.caches) {
			t.Fatal("Forward replaced a concrete owner")
		}
		t.Logf("V4 step=%d query=%d position=%d: complete hidden/one-row head/all active components exact", step, query, position)
	}
	if position != finalPosition || comparisons != len(queries)*(2+2*len(owners)) {
		t.Fatalf("incomplete trajectory: position=%d comparisons=%d", position, comparisons)
	}
	t.Logf("V4 complete array comparisons=%d; unrelated backing padding excluded", comparisons)
}

func graphContextCheckpointPlan(t *mlxtest.T, d contract.Descriptor, layouts []contract.HistoryLayout, position, query int) []contract.HistoryLayout {
	t.Helper()
	next := slices.Clone(layouts)
	for i, owner := range d.Caches {
		if layouts[i].Offset != position {
			t.Fatalf("owner %d planner position=%d, want %d", i, layouts[i].Offset, position)
		}
		if owner.Kind == "recurrent" {
			next[i].Offset += query
			continue
		}
		plan, err := layouts[i].Plan(d.ContextLength, owner.Window, query)
		if err != nil {
			t.Fatalf("owner %d history plan: %v", i, err)
		}
		next[i] = plan.Next
	}
	return next
}

// Only the restored owner's scalar/backing metadata is observed; no cursor ports.
func graphContextCheckpointOwnerLayouts(t *mlxtest.T, d contract.Descriptor, owners []cache.Cache) []contract.HistoryLayout {
	t.Helper()
	layouts := make([]contract.HistoryLayout, len(owners))
	for i, owner := range owners {
		layouts[i].Offset = owner.Offset()
		if d.Caches[i].Kind == "recurrent" {
			continue
		}
		v := reflect.ValueOf(owner).Elem()
		keys := v.FieldByName("keys")
		if !keys.IsValid() || keys.Kind() != reflect.Pointer {
			t.Fatalf("owner %d has no concrete keys backing", i)
		}
		if !keys.IsNil() {
			layouts[i].Dimension = (*mlx.Array)(keys.UnsafePointer()).Dim(2)
		}
		if d.Caches[i].Kind == "rotating_kv" {
			layouts[i].Index = int(v.FieldByName("idx").Int())
		}
	}
	return layouts
}

func graphContextCheckpointCheckLayouts(t *mlxtest.T, d contract.Descriptor, owners []cache.Cache, layouts []contract.HistoryLayout) {
	t.Helper()
	actual := graphContextCheckpointOwnerLayouts(t, d, owners)
	if !slices.Equal(actual, layouts) {
		t.Fatalf("physical owner layouts differ: got=%v want engine plans=%v", actual, layouts)
	}
	states := make(map[string]contract.State, len(d.States))
	for _, state := range d.States {
		states[state.Name] = state
	}
	for i, owner := range d.Caches {
		layout := layouts[i]
		pair := graphCheckpointPair(t, owners[i], layout.Offset)
		names := []string{owner.Key, owner.Value}
		if owner.Kind == "recurrent" {
			names = []string{owner.Conv, owner.Recurrent}
		} else {
			graphCheckpointBacking(t, owners[i], layout.Dimension, layout.Index, owner.Window)
			if layout.Dimension >= d.ContextLength || owner.Kind == "rotating_kv" && layout.Dimension > owner.Window+256-1 {
				t.Fatalf("owner %d allocated model-max or unbounded rotating storage: dimension=%d", i, layout.Dimension)
			}
		}
		for component, name := range names {
			state := states[name]
			shape := slices.Clone(state.Shape)
			if state.HistoryAxis != nil {
				shape[*state.HistoryAxis] = min(layout.Offset, layout.Dimension)
			}
			if !slices.Equal(pair[component].Dims(), shape) || pair[component].DType().String() != state.DType {
				t.Fatalf("owner %d component %s active shape/dtype differs", i, name)
			}
		}
	}
}

func graphContextCheckpointQueueBoundaries(session *cacheSession) {
	// The native prefill cursor alone arms owners. Add boundaries, never schedule twice.
	base := session.cache.minCacheOffset()
	for _, offset := range []int{2048, 2049, 2050, 2051, 2052, 2055} {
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

func graphContextCheckpointDrained(t *mlxtest.T, session *cacheSession) {
	t.Helper()
	if len(session.pendingSnapshots) != 0 {
		t.Fatal("session close retained unreached snapshot schedule")
	}
	for _, owner := range session.caches {
		if len(owner.TakeSnapshots()) != 0 {
			t.Fatal("session close failed to drain owner snapshots")
		}
	}
}

func graphContextCheckpointPrefill(t *mlxtest.T, r *Runner, m *graphmodel.Model, d contract.Descriptor, tokens []int32, reuse int) []graphCheckpointHidden {
	t.Helper()
	session := r.cache.begin(tokens, nil)
	defer session.close()
	if actual := len(session.inputs) - len(session.remaining); actual != reuse {
		t.Fatalf("prefix reuse=%d, want %d", actual, reuse)
	}
	graphContextCheckpointQueueBoundaries(session)
	layouts := graphContextCheckpointOwnerLayouts(t, d, session.caches)
	var calls []graphCheckpointHidden
	r.Model = &graphCheckpointObserver{Model: m, after: func(b *batch.Batch, hidden *mlx.Array) {
		position, query := int(b.SeqOffsets[0]), int(b.SeqQueryLens[0])
		if position < 2048 && query != 256 || position >= 2048 && query != 1 {
			t.Fatalf("prefix query geometry changed at %d: query=%d", position, query)
		}
		layouts = graphContextCheckpointPlan(t, d, layouts, position, query)
		graphContextCheckpointCheckLayouts(t, d, session.caches, layouts)
		calls = append(calls, graphCheckpointHidden{position: position, shape: hidden.Dims(), dtype: hidden.DType(), values: slices.Clone(graphCacheModelValues(hidden))})
	}}
	defer func() { r.Model = m }()
	seed, position, _, err := runGraphPrefill(context.Background(), r, session, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if position != len(tokens)-1 || !slices.Equal(seed.Ints(), tokens[len(tokens)-1:]) {
		t.Fatalf("prefill consumed final decode seed: position=%d", position)
	}
	graphContextCheckpointCheckLayouts(t, d, session.caches, layouts)
	session.close()
	graphContextCheckpointDrained(t, session)
	return calls
}

func graphContextCheckpointPrefixCompare(t *mlxtest.T, r *Runner, m *graphmodel.Model, d contract.Descriptor, tokens []int32, reuse int) {
	t.Helper()
	mlx.Scoped(func() {
		// Same-model cold lifecycle control, not the independent legacy oracle.
		cold := &Runner{Model: m, cache: newPrefixCache(m.NewCaches())}
		defer cold.cache.close()
		graphCheckpointIndependent(t, r.cache.caches, cold.cache.caches)
		got := graphContextCheckpointPrefill(t, r, m, d, tokens, reuse)
		want := graphContextCheckpointPrefill(t, cold, m, d, tokens, 0)
		if reuse == len(tokens)-1 && len(got) != 0 {
			t.Fatal("exact prefix hit executed Forward")
		}
		matched := 0
		for _, expected := range want {
			if expected.position < reuse {
				if expected.position+expected.shape[1] > reuse {
					t.Fatal("restored offset splits a cold query")
				}
				continue
			}
			if matched >= len(got) {
				t.Fatal("restored prefill omitted a cold query")
			}
			actual := got[matched]
			if actual.position != expected.position || actual.dtype != expected.dtype || !slices.Equal(actual.shape, expected.shape) || len(actual.values) != len(expected.values) {
				t.Fatal("cold/restored query geometry differs")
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
		graphCheckpointCompareOwners(t, "V4 cold/restored", cold.cache.caches, r.cache.caches, len(tokens)-1)
		// Full-cache restore may retain different padding; physical active K/V above
		// must still match. Ring index/dimension must match the cold trajectory too.
		coldLayouts := graphContextCheckpointOwnerLayouts(t, d, cold.cache.caches)
		reusedLayouts := graphContextCheckpointOwnerLayouts(t, d, r.cache.caches)
		for i, owner := range d.Caches {
			if owner.Kind == "rotating_kv" && coldLayouts[i] != reusedLayouts[i] {
				t.Fatalf("restored ring owner %d differs from matched cold geometry", i)
			}
		}
		t.Logf("V4 prefix prompt=%d reused=%d matched forwards=%d; complete hidden/active physical state exact", len(tokens), reuse, matched)
	})
}
