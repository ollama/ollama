package mlxrunner

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestPreparedGraphMatchesOriginalCheckpoint(t *testing.T) {
	reference, candidate := os.Getenv("OLLAMA_GRAPH_REFERENCE"), os.Getenv("OLLAMA_GRAPH_PREPARED")
	if reference == "" || candidate == "" {
		t.Skip("set OLLAMA_GRAPH_REFERENCE and OLLAMA_GRAPH_PREPARED to retained and prepared graph models")
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		originalRoot, err := model.Open(reference)
		if err != nil {
			t.Fatal(err)
		}
		preparedRoot, err := model.Open(candidate)
		if err != nil {
			t.Fatal(err)
		}
		tensorDigests := func(root *model.Root) []string {
			var digests []string
			for _, layer := range root.Manifest.Layers {
				if layer.MediaType == manifest.MediaTypeImageTensor {
					digests = append(digests, layer.Digest)
				}
			}
			slices.Sort(digests)
			return digests
		}
		if !slices.Equal(tensorDigests(originalRoot), tensorDigests(preparedRoot)) {
			t.Fatal("prepared model changed physical weight blobs")
		}
		tensors, err := loadTensorsFromManifest(originalRoot, nil)
		if err != nil {
			t.Fatal(err)
		}
		var weights []*mlx.Array
		for _, a := range tensors {
			weights = append(weights, a)
		}
		mlx.Eval(weights...)
		original, err := model.New(originalRoot)
		if err != nil {
			t.Fatal(err)
		}
		defer original.(interface{ Close() }).Close()
		prepared, err := model.New(preparedRoot)
		if err != nil {
			t.Fatal(err)
		}
		defer prepared.(interface{ Close() }).Close()
		for _, m := range []model.Model{original, prepared} {
			if err := m.LoadWeights(tensors); err != nil {
				t.Fatal(err)
			}
		}
		originalCaches, preparedCaches := original.NewCaches(), prepared.NewCaches()
		defer originalCaches[0].Free()
		defer preparedCaches[0].Free()
		position, comparisons := 0, 0
		for step, length := range []int{256, 64, 16, 1, 1, 1} {
			mlx.Scoped(func() {
				ids := make([]int32, length)
				for i := range ids {
					ids[i] = int32(position + i + 1)
				}
				b := &batch.Batch{InputIDs: mlx.FromValues(ids, 1, length), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{int32(length)}}
				want, _ := original.Forward(b, cache.Layers(originalCaches))
				got, _ := prepared.Forward(b, cache.Layers(preparedCaches))
				wantHead := original.Unembed(want.Slice(mlx.Slice(), mlx.Slice(length-1, length), mlx.Slice()))
				gotHead := prepared.Unembed(got.Slice(mlx.Slice(), mlx.Slice(length-1, length), mlx.Slice()))
				wantState := originalCaches[0].(*cache.GraphCache).State()
				gotState := preparedCaches[0].(*cache.GraphCache).State()
				if len(wantState) != len(gotState) {
					t.Fatal("state count differs")
				}
				lhs := append([]*mlx.Array{want, wantHead}, wantState...)
				rhs := append([]*mlx.Array{got, gotHead}, gotState...)
				mlx.Eval(append(slices.Clone(lhs), rhs...)...)
				for i := range lhs {
					name := fmt.Sprintf("step=%d output=%d", step, i)
					assertPreparedArrayEqual(t, name, lhs[i], rhs[i])
					comparisons++
				}
			})
			position += length
		}
		t.Logf("Compared %d complete hidden/head/state arrays across all four profiles and decode continuation; physical weights unchanged", comparisons)
	})
}

func assertPreparedArrayEqual(t *mlxtest.T, name string, want, got *mlx.Array) {
	t.Helper()
	if want.DType() != got.DType() || !slices.Equal(want.Dims(), got.Dims()) {
		t.Fatalf("%s dtype/shape differ: %s %v versus %s %v", name, want.DType(), want.Dims(), got.DType(), got.Dims())
	}
	mlx.Scoped(func() {
		lhs := mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false).Floats()
		rhs := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false).Floats()
		for i := range lhs {
			if lhs[i] != rhs[i] {
				t.Fatalf("%s element %d differs: want %g, got %g", name, i, lhs[i], rhs[i])
			}
		}
	})
}
