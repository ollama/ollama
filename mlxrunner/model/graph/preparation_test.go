package graph

import (
	"encoding/json"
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
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

func TestPreparationEvaluatesOnceAndRetainsOutputs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		root := preparationFixture(t, dir, false)
		loaded, err := New(root)
		if err != nil {
			t.Fatal(err)
		}
		m := loaded.(*Model)
		defer m.Close()
		weights := mlx.NewScope()
		defer weights.Close()
		const preparedBytes = 256 * 128 * 4
		retained := mlx.ScopedArrays(func() []*mlx.Array {
			values := make([]float32, 128*128)
			for i := range values {
				values[i] = float32(i % 7)
			}
			tensors := map[string]*mlx.Array{
				"w":      mlx.FromValues([]float32{1, 2, 3, 4, 5, 6}, 3, 2).AsType(mlx.DTypeBFloat16),
				"source": mlx.FromValues(values, 128, 128),
			}
			mlx.Eval(tensors["w"], tensors["source"])
			before := mlx.ActiveMemory()
			if err := m.LoadWeights(tensors); err != nil {
				t.Fatal(err)
			}
			if allocated := mlx.ActiveMemory() - before; allocated < preparedBytes {
				t.Fatalf("preparation was not materialized at load: allocated %d, want at least %d", allocated, preparedBytes)
			}
			return mlx.Collect(m)
		})
		weights.Attach(retained...)
		// Reusing prepared arrays must not invoke their producer again.
		m.functions["prepare.mlxfn"].Close()
		caches := m.NewCaches()
		defer caches[0].Free()
		for position := range 2 {
			mlx.Scoped(func() {
				hidden, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues([]int32{0}, 1, 1), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{1}}, cache.Layers(caches))
				if got := hidden.AsType(mlx.DTypeFloat32).Floats(); !slices.Equal(got, []float32{0, 1}) {
					t.Fatalf("prepared forward values %v", got)
				}
				if got := m.Unembed(hidden).Dims(); !slices.Equal(got, []int{1, 1, 3}) {
					t.Fatalf("head shape %v", got)
				}
			})
		}
		if got := caches[0].(*cache.GraphCache).State()[0].Floats(); !slices.Equal(got, []float32{2}) {
			t.Fatalf("forward state %v", got)
		}
		caches[0].Free()
		beforeClose := mlx.ActiveMemory()
		m.Close()
		if released := beforeClose - mlx.ActiveMemory(); released < preparedBytes {
			t.Fatalf("close retained prepared storage: released %d, want at least %d", released, preparedBytes)
		}
	})
}

func TestPreparationRejectsOutputMismatch(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		loaded, err := New(preparationFixture(t, dir, true))
		if err != nil {
			t.Fatal(err)
		}
		m := loaded.(*Model)
		defer m.Close()
		err = m.LoadWeights(map[string]*mlx.Array{
			"w":      mlx.Zeros(mlx.DTypeBFloat16, 3, 2),
			"source": mlx.Zeros(mlx.DTypeFloat32, 128, 128),
		})
		if err == nil || !strings.Contains(err.Error(), "invalid preparation output: packed") {
			t.Fatalf("want preparation output rejection, got %v", err)
		}
		if m.loaded || len(m.prepared) != 0 || m.preparation != nil || len(m.Weights) != 0 {
			t.Fatal("failed preparation published model weights")
		}
	})
}

func preparationFixture(t *mlxtest.T, dir string, wrongOutput bool) *model.Root {
	t.Helper()
	root, d := tokenizerFixture(t, dir)
	d.Weights = append(d.Weights, contract.Weight{Name: "source", Tensor: "source", Shape: []int{128, 128}, DType: "F32"})
	preparePath := filepath.Join(dir, "prepare.mlxfn")
	if err := mlx.Export(preparePath, func(in ...*mlx.Array) []*mlx.Array {
		if wrongOutput {
			return []*mlx.Array{in[1]}
		}
		return []*mlx.Array{mlx.Concatenate([]*mlx.Array{in[1], in[1]}, 0)}
	}, mlx.Zeros(mlx.DTypeBFloat16, 3, 2), mlx.Zeros(mlx.DTypeFloat32, 128, 128)); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(preparePath)
	if err != nil {
		t.Fatal(err)
	}
	preparation := addFixtureLayer(t, root, "prepare.mlxfn", data, "application/vnd.ollama.image.graph")
	forwardPath := filepath.Join(dir, "prepared-forward.mlxfn")
	if err := mlx.ExportShapeless(forwardPath, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[4].Slice(mlx.Slice(0, 1), mlx.Slice(0, 2)).AsType(mlx.DTypeBFloat16), mlx.AddScalar(in[5], 1)}
	}, mlx.Zeros(mlx.DTypeInt32, 1, 1), mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeBFloat16, 3, 2), mlx.Zeros(mlx.DTypeFloat32, 128, 128), mlx.Zeros(mlx.DTypeFloat32, 256, 128), mlx.Zeros(mlx.DTypeFloat32, 1)); err != nil {
		t.Fatal(err)
	}
	data, err = os.ReadFile(forwardPath)
	if err != nil {
		t.Fatal(err)
	}
	forward := addFixtureLayer(t, root, "prepared-forward.mlxfn", data, "application/vnd.ollama.image.graph")
	d.Forward = []contract.Profile{{
		File: forward.Name, SHA256: strings.TrimPrefix(forward.Digest, "sha256:"), QueryLength: 1, Shapeless: true,
		Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}, {Role: "weight", Name: "source"}, {Role: "prepared", Name: "packed"}, {Role: "state", Name: "s"}},
		Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "state", Name: "s"}},
	}}
	data, err = json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatal(err)
	}
	raw["version"] = 2
	raw["preparation"] = map[string]any{
		"file": preparation.Name, "sha256": strings.TrimPrefix(preparation.Digest, "sha256:"),
		"inputs":  []contract.Port{{Role: "weight", Name: "w"}, {Role: "weight", Name: "source"}},
		"outputs": []contract.Tensor{{Name: "packed", Shape: []int{256, 128}, DType: "F32"}},
	}
	data, err = json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
	return root
}
