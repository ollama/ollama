package mlxrunner

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
)

const graphMTPProfileHistory = 256

type graphMTPProfileRole struct {
	name, kind string
	query      int
	capture    bool
}

type graphMTPProfileSide struct {
	name                  string
	runner                *Runner
	draft                 model.DraftModel
	target, draftCaches   []cache.Cache
	targetBase, draftBase []cache.Snapshot
}

type graphMTPProfileSample struct {
	EnqueueNS  int64  `json:"enqueue_ns"`
	EvalNS     int64  `json:"eval_ns"`
	RoundNS    int64  `json:"round_ns"`
	EnqueueCgo int64  `json:"enqueue_cgo"`
	EvalCgo    int64  `json:"eval_cgo"`
	GoAllocs   uint64 `json:"go_allocs,omitempty"`
	GoBytes    uint64 `json:"go_bytes,omitempty"`
}

// Opt-in diagnosis, not a throughput assertion or a fixed-depth controller.
// Fixtures are model tags in OLLAMA_MODELS, not checkpoint-directory paths.
func TestGraphMTPProfile(t *testing.T) {
	if os.Getenv("OLLAMA_GRAPH_MTP_PROFILE") != "1" {
		t.Skip("set OLLAMA_GRAPH_MTP_PROFILE=1 to enable role timing")
	}
	if os.Getenv("OLLAMA_GRAPH_MTP_MODEL") == "" {
		t.Fatal("enabled profiling requires OLLAMA_GRAPH_MTP_MODEL and OLLAMA_GRAPH_MTP_REFERENCE")
	}
	fixtures := graphCheckpointFixtures(t, "OLLAMA_GRAPH_MTP_MODEL", "OLLAMA_GRAPH_MTP_REFERENCE")
	roles := []graphMTPProfileRole{
		{"target-q1", "target", 1, false},
		{"target-q2", "target", 2, true},
		{"target-q3", "target", 3, true},
		{"target-q4", "target", 4, true},
		{"head-q1", "head", 1, false},
		{"head-q3", "head", 3, true},
		{"draft-q1", "draft", 1, false},
		{"draft-q256", "draft", 256, false},
	}
	if filter := os.Getenv("OLLAMA_GRAPH_MTP_PROFILE_ROLES"); filter != "" {
		selected := make(map[string]bool)
		for _, name := range strings.Split(filter, ",") {
			if !slices.ContainsFunc(roles, func(r graphMTPProfileRole) bool { return r.name == name }) || selected[name] {
				t.Fatalf("unknown or duplicate profile role %q", name)
			}
			selected[name] = true
		}
		roles = slices.DeleteFunc(roles, func(r graphMTPProfileRole) bool { return !selected[r.name] })
	}
	repeats := 16
	if value := os.Getenv("OLLAMA_GRAPH_MTP_PROFILE_REPEAT"); value != "" {
		var err error
		repeats, err = strconv.Atoi(value)
		if err != nil || repeats < 1 || repeats > 256 {
			t.Fatal("OLLAMA_GRAPH_MTP_PROFILE_REPEAT must be in [1,256]")
		}
	}
	allocations := os.Getenv("OLLAMA_GRAPH_MTP_PROFILE_ALLOC") == "1"
	candidateRoot, referenceRoot := graphCheckpointOpen(t, fixtures[0]), graphCheckpointOpen(t, fixtures[1])
	d := graphCheckpointDescriptor(t, candidateRoot, 5)
	if d.Draft == nil || d.Draft.Method != "mtp" {
		t.Fatal("candidate must declare inline MTP")
	}
	if _, present := referenceRoot.Manifest.ConfigLayer("graph.json"); present {
		t.Fatal("reference must use the original native forward")
	}
	if !reflect.DeepEqual(candidateRoot.Manifest.TensorLayers(), referenceRoot.Manifest.TensorLayers()) {
		t.Fatal("candidate changed the original physical tensor descriptors")
	}
	graphCheckpointRequireNative(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Fatal("role timing requires the native GPU backend")
		}
		mlx.Scoped(func() {
			sides := []*graphMTPProfileSide{{name: "native"}, {name: "graph"}}
			for i, root := range []*model.Root{referenceRoot, candidateRoot} {
				s := sides[i]
				s.runner = graphCheckpointLoad(t, root)
				defer s.close()
				s.target = s.runner.cache.caches
				sd, ok := s.runner.Model.(model.SelfDraft)
				if !ok || sd.SelfDraft() == nil {
					t.Fatalf("missing inline draft on %T", s.runner.Model)
				}
				s.draft = sd.SelfDraft()
				s.draftCaches = s.draft.NewCaches()
				if len(s.target) == 0 || len(s.draftCaches) == 0 {
					t.Fatal("model returned empty cache owners")
				}
				graphCheckpointIndependent(t, s.target, s.draftCaches)
			}
			if _, ok := sides[0].runner.Model.(*qwen3_5.Model); !ok {
				t.Fatalf("reference has wrong constructor %T", sides[0].runner.Model)
			}
			if _, ok := sides[1].runner.Model.(*graphmodel.Model); !ok {
				t.Fatalf("candidate has wrong constructor %T", sides[1].runner.Model)
			}
			graphCheckpointIndependent(t, append(slices.Clone(sides[0].target), sides[0].draftCaches...), append(slices.Clone(sides[1].target), sides[1].draftCaches...))
			graphMTPProfileSeed(t, sides)
			for _, s := range sides {
				for _, group := range []struct {
					owners []cache.Cache
					base   *[]cache.Snapshot
				}{{s.target, &s.targetBase}, {s.draftCaches, &s.draftBase}} {
					for _, owner := range group.owners {
						if owner.Offset() != graphMTPProfileHistory {
							t.Fatal("baseline cache offset differs from history")
						}
						snapshot := owner.Snapshot(0)
						if snapshot == nil {
							t.Fatal("missing evaluated baseline snapshot")
						}
						*group.base = append(*group.base, snapshot)
					}
				}
			}
			graphMTPProfileJSON(t, map[string]any{
				"kind": "config", "candidate": fixtures[0], "reference": fixtures[1],
				"history": graphMTPProfileHistory, "repeats": repeats, "warmups": 3,
				"allocations": allocations,
				"timing":      "construction/enqueue includes synchronous native work, scope release, scheduling and State; Eval is round completion, not isolated GPU time",
				"excluded":    "load, restore, input construction, comparisons, snapshot drainage and final output release",
				"counters":    "cgo and optional Go allocations are process-wide; allocations exclude native/device memory",
			})
			for _, role := range roles {
				mlx.Scoped(func() { graphMTPProfileRunRole(t, sides, role, repeats, allocations) })
			}
		})
	})
}

func (s *graphMTPProfileSide) close() {
	for _, owners := range [][]cache.Cache{s.target, s.draftCaches} {
		graphMTPProfileDrain(nil, owners, -1)
	}
	for _, snapshots := range [][]cache.Snapshot{s.targetBase, s.draftBase} {
		for _, snapshot := range snapshots {
			snapshot.Close()
		}
	}
	for _, c := range s.draftCaches {
		c.Free()
	}
	graphCheckpointClose(s.runner)
}

func graphMTPProfileRoots(owners []cache.Cache) []*mlx.Array {
	var roots []*mlx.Array
	for _, c := range owners {
		roots = append(roots, c.State()...)
	}
	return roots
}

func graphMTPProfileRestore(t *mlxtest.T, owners []cache.Cache, snapshots []cache.Snapshot) {
	t.Helper()
	mlx.Scoped(func() {
		for i, c := range owners {
			if !c.Restore(snapshots[i], graphMTPProfileHistory) || c.Offset() != graphMTPProfileHistory {
				t.Fatalf("restore owner %d to baseline failed", i)
			}
		}
		mlx.Eval(graphMTPProfileRoots(owners)...)
	})
}

func graphMTPProfileDrain(t *mlxtest.T, owners []cache.Cache, expected int) {
	for i, c := range owners {
		cuts := c.TakeSnapshots()
		complete := true
		for _, cut := range cuts {
			if cut == nil {
				complete = false
			} else {
				cut.Close()
			}
		}
		if expected >= 0 && (len(cuts) != expected || !complete) {
			t.Fatalf("owner %d: snapshot count=%d complete=%t, want %d", i, len(cuts), complete, expected)
		}
	}
}

func graphMTPProfileCall(build func() []*mlx.Array, allocations bool) ([]*mlx.Array, graphMTPProfileSample) {
	var before, after runtime.MemStats
	if allocations {
		runtime.ReadMemStats(&before)
	}
	cgoStart := runtime.NumCgoCall()
	start := time.Now()
	// End the construction scope BEFORE Eval so intermediate handles cannot
	// retain the whole lazy graph through device execution or later samples.
	out := mlx.ScopedArrays(build)
	enqueued := time.Now()
	cgoEnqueued := runtime.NumCgoCall()
	mlx.Eval(out...)
	completed := time.Now()
	cgoCompleted := runtime.NumCgoCall()
	sample := graphMTPProfileSample{
		EnqueueNS: enqueued.Sub(start).Nanoseconds(), EvalNS: completed.Sub(enqueued).Nanoseconds(),
		RoundNS: completed.Sub(start).Nanoseconds(), EnqueueCgo: cgoEnqueued - cgoStart, EvalCgo: cgoCompleted - cgoEnqueued,
	}
	if allocations {
		runtime.ReadMemStats(&after)
		sample.GoAllocs, sample.GoBytes = after.Mallocs-before.Mallocs, after.TotalAlloc-before.TotalAlloc
	}
	return out, sample
}

func graphMTPProfileCompare(t *mlxtest.T, name string, sides []*graphMTPProfileSide, outputs [][]*mlx.Array, headRows int) {
	t.Helper()
	if len(outputs[0]) != len(outputs[1]) {
		t.Fatalf("%s output/root counts differ", name)
	}
	for i := range outputs[0] {
		assertPreparedArrayEqual(t, fmt.Sprintf("%s output/root=%d", name, i), outputs[0][i], outputs[1][i])
	}
	comparisons := len(outputs[0])
	if headRows != 0 {
		mlx.Scoped(func() {
			logits := mlx.ScopedArrays(func() []*mlx.Array {
				var result []*mlx.Array
				for i, s := range sides {
					h := outputs[i][0]
					h = h.Slice(mlx.Slice(), mlx.Slice(h.Dim(1)-headRows, h.Dim(1)), mlx.Slice())
					result = append(result, s.runner.Model.Unembed(h))
				}
				return result
			})
			mlx.Eval(logits...)
			assertPreparedArrayEqual(t, name+" logits", logits[0], logits[1])
		})
		comparisons++
	}
	graphMTPProfileJSON(t, map[string]any{"kind": "comparison", "name": name, "arrays": comparisons, "head_rows": headRows, "exact": true})
}

func graphMTPProfileSeed(t *mlxtest.T, sides []*graphMTPProfileSide) {
	mlx.Scoped(func() {
		outputs := make([][]*mlx.Array, len(sides))
		for i, s := range sides {
			outputs[i], _ = graphMTPProfileCall(func() []*mlx.Array {
				h, aux := s.runner.Model.Forward(graphCheckpointBatch(0, graphCheckpointTokens(0, graphMTPProfileHistory)), cache.Layers(s.target))
				return append([]*mlx.Array{h, aux}, graphMTPProfileRoots(s.target)...)
			}, false)
		}
		graphMTPProfileCompare(t, "baseline target", sides, outputs, 1)
		for i, s := range sides {
			conditioning := outputs[i][1]
			outputs[i], _ = graphMTPProfileCall(func() []*mlx.Array {
				b := graphCheckpointBatch(0, graphCheckpointTokens(1, graphMTPProfileHistory))
				b.Hidden = conditioning
				h, aux := s.draft.Forward(b, cache.Layers(s.target), cache.Layers(s.draftCaches))
				return append([]*mlx.Array{h, aux}, graphMTPProfileRoots(s.draftCaches)...)
			}, false)
		}
		graphMTPProfileCompare(t, "baseline draft", sides, outputs, 1)
	})
}

func graphMTPProfileRunRole(t *mlxtest.T, sides []*graphMTPProfileSide, role graphMTPProfileRole, repeats int, allocations bool) {
	inputs := make([]*batch.Batch, len(sides))
	owners := make([][]cache.Cache, len(sides))
	bases := make([][]cache.Snapshot, len(sides))
	conditioning := make([][]*mlx.Array, len(sides))
	for i, s := range sides {
		graphMTPProfileRestore(t, s.target, s.targetBase)
		graphMTPProfileRestore(t, s.draftCaches, s.draftBase)
		inputs[i] = graphCheckpointBatch(graphMTPProfileHistory, graphCheckpointTokens(graphMTPProfileHistory, role.query))
		mlx.Eval(inputs[i].InputIDs)
		owners[i], bases[i] = s.target, s.targetBase
		if role.kind != "target" {
			conditioning[i], _ = graphMTPProfileCall(func() []*mlx.Array {
				if role.capture {
					scheduleSpeculation(s.target, graphMTPProfileHistory+1, role.query-1)
				}
				h, aux := s.runner.Model.Forward(inputs[i], cache.Layers(s.target))
				return append([]*mlx.Array{h, aux}, graphMTPProfileRoots(s.target)...)
			}, false)
			defer graphMTPProfileDrain(nil, s.target, -1)
			if role.kind == "head" {
				owners[i], bases[i] = nil, nil
			} else {
				owners[i], bases[i] = s.draftCaches, s.draftBase
				inputs[i] = graphCheckpointBatch(graphMTPProfileHistory, graphCheckpointTokens(graphMTPProfileHistory+1, role.query))
				inputs[i].Hidden = conditioning[i][1]
				mlx.Eval(inputs[i].InputIDs)
			}
		}
	}
	if role.kind != "target" {
		graphMTPProfileCompare(t, role.name+" input target", sides, conditioning, 0)
		// Snapshot roots in conditioning are borrowed: compare before draining,
		// then retain only the two forward outputs needed by this role.
		expected := 0
		if role.capture {
			expected = role.query - 1
		}
		for i, s := range sides {
			graphMTPProfileDrain(t, s.target, expected)
			conditioning[i] = conditioning[i][:2]
		}
	}
	build := func(i int, complete bool) []*mlx.Array {
		s := sides[i]
		if role.kind == "head" {
			return []*mlx.Array{s.runner.Model.Unembed(conditioning[i][0])}
		}
		var h, aux *mlx.Array
		if role.kind == "draft" {
			h, aux = s.draft.Forward(inputs[i], cache.Layers(s.target), cache.Layers(s.draftCaches))
		} else {
			if role.capture {
				scheduleSpeculation(s.target, graphMTPProfileHistory+1, role.query-1)
			}
			h, aux = s.runner.Model.Forward(inputs[i], cache.Layers(s.target))
		}
		if role.kind == "draft" && role.query > 1 && !complete {
			// Match flushPending's completion roots; compare full outputs first.
			h, aux = lastHiddenRow(h), lastHiddenRow(aux)
		}
		return append([]*mlx.Array{h, aux}, graphMTPProfileRoots(owners[i])...)
	}
	expectedCuts := 0
	if role.kind == "target" && role.capture {
		expectedCuts = role.query - 1
	}
	check := func(i int) {
		for _, c := range owners[i] {
			if c.Offset() != graphMTPProfileHistory+role.query {
				t.Fatalf("%s %s offset=%d", role.name, sides[i].name, c.Offset())
			}
		}
		graphMTPProfileDrain(t, owners[i], expectedCuts)
	}
	mlx.Scoped(func() {
		outputs := make([][]*mlx.Array, len(sides))
		for i := range sides {
			defer graphMTPProfileDrain(nil, owners[i], -1)
			outputs[i], _ = graphMTPProfileCall(func() []*mlx.Array { return build(i, true) }, false)
		}
		headRows := role.query
		if role.kind == "head" {
			headRows = 0
		} else if role.query == 256 {
			headRows = 1 // Maintenance does not project a whole-block head.
		}
		graphMTPProfileCompare(t, role.name+" first call", sides, outputs, headRows)
		for i := range sides {
			check(i)
		}
	})
	samples := make([][]graphMTPProfileSample, len(sides))
	for iteration := range 3 + repeats {
		// Alternate AB/BA; every call starts from its own evaluated baseline.
		for turn := range sides {
			i := (turn + iteration%2) % len(sides)
			mlx.Scoped(func() {
				graphMTPProfileRestore(t, owners[i], bases[i])
				defer graphMTPProfileDrain(nil, owners[i], -1)
				_, sample := graphMTPProfileCall(func() []*mlx.Array { return build(i, false) }, allocations && iteration >= 3)
				check(i)
				if iteration >= 3 {
					samples[i] = append(samples[i], sample)
				}
			})
		}
	}
	outputRows := role.query
	if role.kind == "draft" {
		outputRows = 1
	}
	for i, s := range sides {
		graphMTPProfileJSON(t, map[string]any{
			"kind": "timing", "role": role.name, "side": s.name, "query": role.query,
			"output_rows": outputRows,
			"history":     graphMTPProfileHistory, "captured_target": role.kind == "target" && role.capture,
			"warmups": 3, "repeats": repeats, "allocations": allocations, "samples": samples[i],
		})
	}
}

func graphMTPProfileJSON(t *mlxtest.T, value any) {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("PROFILE %s", data)
}
