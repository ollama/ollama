package mlxrunner

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

type graphPipelineModel struct {
	chunks []int
	closed bool
}

func (m *graphPipelineModel) LoadWeights(map[string]*mlx.Array) error { return nil }
func (m *graphPipelineModel) Tokenizer() *tokenizer.Tokenizer         { return nil }
func (m *graphPipelineModel) MaxContextLength() int                   { return 64 }
func (m *graphPipelineModel) Unembed(h *mlx.Array) *mlx.Array         { return h }
func (m *graphPipelineModel) Close()                                  { m.closed = true }
func (m *graphPipelineModel) NewCaches() []cache.Cache {
	return []cache.Cache{cache.NewGraphCache(func() []*mlx.Array {
		return []*mlx.Array{mlx.Zeros(mlx.DTypeFloat32, 1)}
	})}
}

func (m *graphPipelineModel) PrefillChunkSize(position, limit int, caches []cache.Cache) int {
	if next, ok := caches[0].(*cache.GraphCache).NextSnapshotOffset(); ok {
		limit = min(limit, next-position)
	}
	if limit >= 16 {
		return 16
	}
	return 1
}

func (m *graphPipelineModel) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	n := b.InputIDs.Dim(1)
	m.chunks = append(m.chunks, n)
	caches[0].(*cache.GraphCache).Update([]*mlx.Array{mlx.FromValues([]float32{float32(int(b.SeqOffsets[0]) + n)}, 1)}, int(b.SeqOffsets[0])+n)
	h := mlx.Zeros(mlx.DTypeBFloat16, 1, n, 2)
	return h, h
}

// runGraphPrefill drives the native cursor; it alone schedules and attaches snapshots.
func runGraphPrefill(ctx context.Context, r *Runner, session *cacheSession, spec *speculationSession, media *requestMedia) (*mlx.Array, int, time.Duration, error) {
	p := r.newPrefill(session, spec, media)
	for {
		done, err := p.step(ctx)
		if err != nil {
			return nil, p.position, time.Since(p.started), err
		}
		if done {
			seed := p.seed()
			return seed, p.position, time.Since(p.started), nil
		}
	}
}

func TestPrefillRespectsGraphProfilesAndSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := &graphPipelineModel{}
		pc := newPrefixCache(m.NewCaches())
		defer pc.close()
		tokens := make([]int32, 20)
		for i := range tokens {
			tokens[i] = int32(i)
		}
		session := pc.begin(tokens, nil)
		r := &Runner{Model: m, cache: pc}
		seed, position, _, err := runGraphPrefill(context.Background(), r, session, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if position != 19 || !slices.Equal(seed.Ints(), []int32{19}) || !slices.Equal(m.chunks, []int{16, 1, 1, 1}) {
			t.Fatalf("prefill handoff position=%d chunks=%v", position, m.chunks)
		}
		path, matched := findBestMatch(pc.root, pc.key(effectiveKeyTokens(tokens[:16], nil)))
		if matched != 16 || len(path) < 2 || path[len(path)-1].snapshots[0] == nil {
			t.Fatal("requested boundary did not retain complete graph state")
		}
	})
}

func TestRunnerClosesGraphResources(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := &graphPipelineModel{}
		pc := newPrefixCache(m.NewCaches())
		defer pc.close()
		c := pc.caches[0].(*cache.GraphCache)
		c.Update([]*mlx.Array{mlx.FromValues([]float32{3}, 1)}, 3)
		r := &Runner{Model: m, cache: pc, weights: mlx.NewScope()}
		defer r.Close()
		r.Close()
		if !m.closed || c.Offset() != 0 || r.cache != nil {
			t.Fatalf("graph resources retained: closed=%t offset=%d cache=%t", m.closed, c.Offset(), r.cache != nil)
		}
	})
}

func TestGraphTensorLoaderPreservesPhysicalBindings(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	path := filepath.Join(t.TempDir(), "packed.safetensors")
	mlxtest.Run(t, func(t *mlxtest.T) {
		arrays := map[string]*mlx.Array{
			"projection":              mlx.FromValues([]uint32{0x1234, 0x5678}, 1, 2),
			"projection.scale":        mlx.FromValues([]uint8{7, 9}, 1, 2),
			"projection.bias":         mlx.FromValues([]float32{1, 2}, 1, 2),
			"projection.global_scale": mlx.FromValues([]float32{2}, 1).Reshape(),
		}
		if err := mlx.SaveSafetensors(path, arrays); err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		layer, err := manifest.NewLayer(f, manifest.MediaTypeImageTensor)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}}}
		legacy, err := loadTensorsFromManifest(root, nil)
		if err != nil {
			t.Fatal(err)
		}
		if legacy["projection_scale"] == nil || legacy["projection_qbias"] == nil || legacy["projection.scale"] != nil || legacy["projection.bias"] != nil {
			t.Fatal("legacy suffix remapping changed")
		}
		marker, err := manifest.NewLayer(strings.NewReader(`{"version":1}`), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		marker.Name = "graph.json"
		root.Manifest.Layers = append(root.Manifest.Layers, marker)
		loaded, err := loadTensorsFromManifest(root, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(loaded) != len(arrays) {
			t.Fatalf("loaded %d bindings, want %d", len(loaded), len(arrays))
		}
		for name, expected := range arrays {
			got := loaded[name]
			if got == nil {
				t.Fatalf("physical binding renamed: %s", name)
			}
			if got.DType() != expected.DType() || !slices.Equal(got.Dims(), expected.Dims()) || !slices.Equal(got.AsType(mlx.DTypeFloat32).Floats(), expected.AsType(mlx.DTypeFloat32).Floats()) {
				t.Fatalf("physical binding changed: %s", name)
			}
		}
	})
}
