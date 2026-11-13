package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
)

func TestGraphCacheRunnerPrefixLifecycle(t *testing.T) {
	graphCacheLifecycleRun(t, func(t *mlxtest.T, r *Runner, m *graphmodel.Model) {
		prompt := []int32{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1}
		owners := slices.Clone(r.cache.caches)
		for _, tc := range []struct {
			name          string
			branch, reuse int
		}{
			{"cold", -1, 0},
			{"repeat", -1, 13},
			{"extended", -2, 13},
			{"at-capture", 10, 10},
			{"before-capture", 9, 0},
			{"window-wrap", 4, 0},
			{"original-after-forks", -1, 10},
		} {
			t.Log(tc.name)
			tokens := slices.Clone(prompt)
			if tc.branch == -2 {
				tokens = append(tokens, 2, 0, 1)
			} else if tc.branch >= 0 {
				tokens[tc.branch] = (tokens[tc.branch] + 1) % 3
			}
			graphCacheLifecycleCompare(t, r, m, tokens, tc.reuse)
			if !slices.Equal(r.cache.caches, owners) {
				t.Fatal("prefix switch replaced cache owners")
			}
		}
	})
}

func TestGraphCacheRunnerCancelledPrefill(t *testing.T) {
	graphCacheLifecycleRun(t, func(t *mlxtest.T, r *Runner, m *graphmodel.Model) {
		prompt := []int32{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1}
		owners := slices.Clone(r.cache.caches)
		graphCacheLifecycleCompare(t, r, m, prompt, 0)
		extended := append(slices.Clone(prompt), 2, 0, 1)
		graphCacheLifecycleCompare(t, r, m, extended, 13)
		tokens := append(slices.Clone(extended), 2)
		tokens[13] = 2
		mlx.Scoped(func() {
			session := r.cache.begin(tokens, nil)
			defer session.close()
			if reused := len(session.inputs) - len(session.remaining); reused != 10 {
				t.Fatalf("cancelled branch reused %d tokens, want 10", reused)
			} else {
				t.Logf("cancel prompt=%d reused=%d", len(tokens), reused)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			calls := 0
			r.Model = &graphCacheLifecycleObserver{Model: m, after: func(*mlx.Array) { calls++; cancel() }}
			defer func() { r.Model = m }()
			_, _, _, err := runGraphPrefill(ctx, r, session, nil, nil)
			if !errors.Is(err, context.Canceled) || calls != 1 {
				t.Fatalf("interrupted prefill: calls=%d error=%v", calls, err)
			}
			for i, c := range owners {
				if c.Offset() != 13 || session.caches[i] != c {
					t.Fatalf("cancelled owner %d offset=%d", i, c.Offset())
				}
			}
			session.close()
			path, matched := findBestMatch(r.cache.root, r.cache.key(effectiveKeyTokens(tokens[:14], nil)))
			if matched != 13 || !hasAllSnapshots(path[len(path)-1], owners) || len(session.pendingSnapshots) != 0 {
				t.Fatal("cancel close lost the crossed capture or retained the unreached boundary")
			}
			for _, c := range owners {
				if len(c.TakeSnapshots()) != 0 {
					t.Fatal("cancel close did not drain the snapshot schedule")
				}
			}
		})
		graphCacheLifecycleCompare(t, r, m, tokens, 13)
		if !slices.Equal(r.cache.caches, owners) {
			t.Fatal("cancel/retry replaced cache owners")
		}
	})
}

// The observer preserves the real Forward and its promoted chunk-sizing hook.
type graphCacheLifecycleObserver struct {
	*graphmodel.Model
	after func(*mlx.Array)
}

func (m *graphCacheLifecycleObserver) Forward(b *batch.Batch, owners []cache.Layer) (*mlx.Array, *mlx.Array) {
	hidden, aux := m.Model.Forward(b, owners)
	m.after(hidden)
	return hidden, aux
}

func graphCacheLifecyclePrefill(t *mlxtest.T, r *Runner, m *graphmodel.Model, tokens []int32, reuse int) *mlx.Array {
	t.Helper()
	session := r.cache.begin(tokens, nil)
	defer session.close()
	if got := len(session.inputs) - len(session.remaining); got != reuse {
		t.Fatalf("reused prefix=%d, want %d", got, reuse)
	} else {
		t.Logf("prompt=%d reused=%d", len(tokens), got)
	}
	keep := mlx.NewScope()
	defer keep.Close()
	var hidden *mlx.Array
	r.Model = &graphCacheLifecycleObserver{Model: m, after: func(h *mlx.Array) {
		keep.Discard(hidden)
		hidden = h.Clone()
		keep.Attach(hidden)
	}}
	defer func() { r.Model = m }()
	seed, position, _, err := runGraphPrefill(context.Background(), r, session, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if position != len(tokens)-1 || !slices.Equal(seed.Ints(), tokens[len(tokens)-1:]) {
		t.Fatalf("prefill consumed the final seed: position=%d", position)
	}
	for _, c := range session.caches {
		if c.Offset() != position {
			t.Fatalf("prefill owner offset=%d, want %d", c.Offset(), position)
		}
	}
	keep.Detach(hidden)
	return hidden
}

func graphCacheLifecycleCompare(t *mlxtest.T, r *Runner, m *graphmodel.Model, tokens []int32, reuse int) {
	t.Helper()
	mlx.Scoped(func() {
		// Same-model cold state is a lifecycle control, not an independent numerical oracle.
		cold := &Runner{Model: m, cache: newPrefixCache(m.NewCaches())}
		defer cold.cache.close()
		got := graphCacheLifecyclePrefill(t, r, m, tokens, reuse)
		want := graphCacheLifecyclePrefill(t, cold, m, tokens, 0)
		if reuse == len(tokens)-1 {
			if got != nil {
				t.Fatal("exact repeat forwarded its decode seed")
			}
		} else {
			// All compared prefill schedules end with the same three-token geometry.
			graphCacheModelEqual(t, "restored hidden", got, want)
		}
		for i, c := range r.cache.caches {
			if c.Offset() != len(tokens)-1 || cold.cache.caches[i].Offset() != c.Offset() {
				t.Fatalf("closed session owner %d offset=%d", i, c.Offset())
			}
			actual, expected := c.State(), cold.cache.caches[i].State()
			if len(actual) != 2 || len(expected) != 2 {
				t.Fatalf("owner %d retained unexpected roots", i)
			}
			for j := range actual {
				graphCacheModelEqual(t, fmt.Sprintf("owner %d state %d", i, j), actual[j], expected[j])
			}
		}
	})
}

func graphCacheLifecycleRun(t *testing.T, run func(*mlxtest.T, *Runner, *graphmodel.Model)) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("native MLX is required: %v", err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		var root *model.Root
		mlx.Scoped(func() { root = graphCacheModelFixture(t, dir) })
		baseline := graphCacheLifecycleActiveMemory()
		mlx.Scoped(func() {
			loaded, err := model.New(root)
			if err != nil {
				t.Fatal(err)
			}
			m, ok := loaded.(*graphmodel.Model)
			if !ok {
				t.Fatalf("registry dispatched %T, want graph model", loaded)
			}
			defer m.Close()
			pc := newPrefixCache(m.NewCaches())
			defer pc.close()
			r := &Runner{Model: m, cache: pc, weights: mlx.NewScope()}
			defer r.Close()
			weight := mlx.FromValues([]float32{1, 0, 0, 1, 0, 0}, 3, 2).AsType(mlx.DTypeBFloat16)
			r.weights.Attach(weight)
			if err := m.LoadWeights(map[string]*mlx.Array{"w": weight}); err != nil {
				t.Fatal(err)
			}
			if len(pc.caches) != 3 {
				t.Fatalf("owner count=%d, want 3", len(pc.caches))
			}
			if _, ok := pc.caches[2].(*cache.RecurrentCache); !ok {
				t.Fatalf("close cannot reach recurrent compaction through %T", pc.caches[2])
			}
			run(t, r, m)
			var nodes []*trieNode
			walkNodes(pc.root, func(n *trieNode) bool { nodes = append(nodes, n); return true })
			if len(nodes) < 2 || pc.pagedOutBytes <= 0 || len(m.Weights) == 0 {
				t.Fatal("cleanup fixture has no retained resources")
			}
			r.Close()
			if r.cache != nil || r.weights != nil || m.Weights != nil || pc.root != nil || pc.activePath != nil || pc.pagedOutBytes != 0 {
				t.Fatal("Runner.Close retained graph/prefix ownership or accounting")
			}
			for _, n := range nodes {
				if len(n.snapshots) != 0 {
					t.Fatal("Runner.Close retained prefix snapshots")
				}
			}
			for i, c := range pc.caches {
				if c.Offset() != 0 {
					t.Fatalf("closed owner %d offset=%d", i, c.Offset())
				}
				for _, a := range c.State() {
					if a != nil {
						t.Fatalf("closed owner %d retained a live root", i)
					}
				}
			}
			var failure any
			func() {
				defer func() { failure = recover() }()
				m.Unembed(mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 2))
			}()
			if failure == nil || !strings.Contains(fmt.Sprint(failure), "graph function head.mlxfn missing or input count mismatch") {
				t.Fatalf("closed model head rejection=%v", failure)
			}
		})
		if after := graphCacheLifecycleActiveMemory(); after > baseline {
			t.Fatalf("Runner.Close retained %d active bytes", after-baseline)
		}
	})
}

func graphCacheLifecycleActiveMemory() int {
	mlx.DefaultStream().Synchronize()
	mlx.ClearCache()
	return mlx.ActiveMemory()
}
