package graph

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	contract "github.com/ollama/ollama/model/graph"
)

func TestGraphModelContextNative(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, d := tokenizerFixture(t, dir)
			d.Version, d.ContextLength = 4, 4096
			axis := 2
			d.States = nil
			for _, name := range []string{"k", "v"} {
				d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: name, Shape: []int{1, 1, d.ContextLength, 1}, DType: "F32"}, HistoryAxis: &axis, Init: "zero"})
			}
			d.Caches = []contract.Cache{{Name: "attention", Kind: "kv", Key: "k", Value: "v"}}
			d.Forward = nil
			digests := map[string][sha256.Size]byte{}
			for _, query := range []int{1, 16, 256} {
				p := contract.Profile{
					File: fmt.Sprintf("context-%d.mlxfn", query), QueryLength: query, Shapeless: true,
					Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
				}
				path := filepath.Join(dir, p.File)
				mlx.Scoped(func() {
					args := []*mlx.Array{mlx.Zeros(mlx.DTypeInt32, 1, query), mlx.Zeros(mlx.DTypeInt32, query), mlx.Zeros(mlx.DTypeBFloat16, 3, 2)}
					for _, s := range d.States {
						p.Inputs = append(p.Inputs, contract.Port{Role: "state", Name: s.Name}, contract.Port{Role: "history_write", Name: s.Name}, contract.Port{Role: "history_positions", Name: s.Name})
						p.Outputs = append(p.Outputs, contract.Port{Role: "state", Name: s.Name})
						args = append(args, mlx.Zeros(mlx.DTypeFloat32, 1, 1, query, 1), mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeInt32, query))
					}
					if err := mlx.ExportShapeless(path, func(in ...*mlx.Array) []*mlx.Array {
						position := in[1].AsType(mlx.DTypeFloat32)
						rows := position.Reshape(1, 1, -1, 1)
						k := mlx.SliceUpdateDynamic(in[3], rows, in[4], 2)
						v := mlx.SliceUpdateDynamic(in[6], mlx.AddScalar(rows, 1), in[7], 2)
						return []*mlx.Array{mlx.Concatenate([]*mlx.Array{position.Reshape(-1, 1), mlx.AddScalar(position, 1).Reshape(-1, 1)}, 1).AsType(mlx.DTypeBFloat16), k, v}
					}, args...); err != nil {
						t.Fatal(err)
					}
				})
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				digests[path] = sha256.Sum256(data)
				layer := addFixtureLayer(t, root, p.File, data, "application/vnd.ollama.image.graph")
				p.SHA256 = strings.TrimPrefix(layer.Digest, "sha256:")
				d.Forward = append(d.Forward, p)
			}
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
			loaded, err := New(root)
			if err != nil {
				t.Fatalf("model-context constructor: %v", err)
			}
			m := loaded.(*Model)
			defer m.Close()
			if m.MaxContextLength() != 4096 || m.bindings == nil {
				t.Fatal("model context was replaced by a trace length or legacy state holder")
			}
			if err := m.LoadWeights(map[string]*mlx.Array{"w": mlx.FromValues([]float32{1, 0, 0, 1, 0, 0}, 3, 2).AsType(mlx.DTypeBFloat16)}); err != nil {
				t.Fatal(err)
			}
			owners := m.NewCaches()
			if len(owners) != 1 {
				t.Fatal("unexpected owner count")
			}
			c, ok := owners[0].(*cache.KVCache)
			if !ok || len(c.State()) != 0 {
				t.Fatal("new model did not create an empty growing KV cache")
			}
			defer c.Free()
			queries := []int{256, 256, 256, 256, 256, 256, 256, 256, 1, 16, 1}
			position := 0
			for _, query := range queries {
				mlx.Scoped(func() {
					if got := m.PrefillChunkSize(position, query, owners); got != query {
						t.Fatalf("query clipped at old export capacity: got %d, want %d", got, query)
					}
					b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, query), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{int32(query)}}
					hidden, _ := m.Forward(b, cache.Layers(owners))
					want := make([]float32, 2*query)
					for i := range query {
						want[2*i], want[2*i+1] = float32(position+i), float32(position+i+1)
					}
					expected := mlx.FromValues(want, 1, query, 2).AsType(mlx.DTypeBFloat16)
					if !slices.Equal(hidden.Dims(), expected.Dims()) || !slices.Equal(mlx.Contiguous(hidden.AsType(mlx.DTypeFloat32), false).Floats(), expected.AsType(mlx.DTypeFloat32).Floats()) {
						t.Fatal("complete hidden differs")
					}
					row := expected.Slice(mlx.Slice(), mlx.Slice(query-1, query), mlx.Slice()).AsType(mlx.DTypeFloat32).Floats()
					logits := mlx.Contiguous(m.Unembed(hidden.Slice(mlx.Slice(), mlx.Slice(query-1, query), mlx.Slice())).AsType(mlx.DTypeFloat32), false).Floats()
					if !slices.Equal(logits, []float32{row[0], row[1], 0}) {
						t.Fatal("one-row head differs")
					}
				})
				position += query
				mlx.Scoped(func() {
					for component, state := range c.State() {
						if !slices.Equal(state.Dims(), []int{1, 1, position, 1}) || c.Offset() != position {
							t.Fatal("published active extent or offset differs")
						}
						for i, value := range mlx.Contiguous(state, false).Floats() {
							if value != float32(i+component) {
								t.Fatalf("complete state row %d differs", i)
							}
						}
					}
				})
			}
			for path, digest := range digests {
				data, err := os.ReadFile(path)
				if err != nil || sha256.Sum256(data) != digest {
					t.Fatal("forward archive changed during longer-history execution")
				}
			}
			t.Logf("actual graph model reached %d with unchanged short-traced archives and growing KV", position)
		})
	})
}
