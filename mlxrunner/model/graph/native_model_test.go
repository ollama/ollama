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

func TestNativeGraphModelContract(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, d := nativeModelFixture(t, dir)
			loaded, err := model.New(root)
			if err != nil {
				t.Fatalf("native recipe constructor: %v", err)
			}
			m := loaded.(*Model)
			defer m.Close()
			weight := mlx.FromValues([]float32{1, 2, 3, 4, 5, 6}, 3, 2).AsType(mlx.DTypeBFloat16)
			if err := m.LoadWeights(map[string]*mlx.Array{"w": weight}); err != nil {
				t.Fatal(err)
			}
			owners := m.NewCaches()
			defer owners[0].Free()
			if _, ok := owners[0].(*cache.KVCache); !ok {
				t.Fatal("native recipe did not create a concrete KV owner")
			}
			owners[0].PrepareSnapshots([]int{1, 3})
			if got := m.PrefillChunkSize(0, 3, owners); got != 3 {
				t.Fatalf("native prefill was split at a snapshot: %d", got)
			}
			var keys, values []float32
			check := func(name string, got *mlx.Array, shape []int, want []float32) {
				t.Helper()
				expected := mlx.FromValues(want, shape...).AsType(mlx.DTypeBFloat16)
				if got.DType() != mlx.DTypeBFloat16 || !slices.Equal(got.Dims(), shape) || !slices.Equal(mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false).Floats(), expected.AsType(mlx.DTypeFloat32).Floats()) {
					t.Fatalf("%s shape/dtype/complete values differ", name)
				}
			}
			run := func(position int, tokens []int32) {
				t.Helper()
				b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, len(tokens)), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{int32(len(tokens))}}
				hidden, aux := m.Forward(b, cache.Layers(owners))
				if owners[0].Offset() != position+len(tokens) {
					t.Fatal("owner was not updated exactly once before Forward returned")
				}
				for _, id := range tokens {
					for col := range 2 {
						k := float32(2*id+int32(col)+1) + float32(position)
						keys, values = append(keys, k), append(values, 2*k)
					}
				}
				var want, logits []float32
				for _, id := range tokens {
					row := make([]float32, 2)
					for col := range 2 {
						row[col] = 2 * (float32(2*id+int32(col)+1) + keys[col] + values[len(values)-2+col])
					}
					want = append(want, row...)
					for word := range 3 {
						logits = append(logits, row[0]*float32(2*word+1)+row[1]*float32(2*word+2))
					}
				}
				check("hidden", hidden, []int{1, len(tokens), 2}, want)
				check("aux", aux, []int{1, len(tokens), 2}, want)
				check("head", m.Unembed(hidden), []int{1, len(tokens), 3}, logits)
				state := owners[0].State()
				check("K", state[0], []int{1, 1, position + len(tokens), 2}, keys)
				check("V", state[1], []int{1, 1, position + len(tokens), 2}, values)
			}
			run(0, []int32{0, 1, 2})
			snapshots := owners[0].TakeSnapshots()
			if len(snapshots) != 2 || snapshots[0] == nil || snapshots[1] == nil {
				t.Fatal("native update did not capture interior/end snapshots")
			}
			for _, s := range snapshots {
				defer s.Close()
			}
			// Subsequent calls must use load-bound operands, not these maps.
			m.parameters["w"] = mlx.Zeros(mlx.DTypeBFloat16, 3, 2)
			run(3, []int32{1})
			if !owners[0].Restore(snapshots[0], 1) {
				t.Fatal("interior restore failed")
			}
			keys, values = slices.Clone(keys[:2]), slices.Clone(values[:2])
			run(1, []int32{2, 1, 0})
			// The retained program must not capture the first request's owner.
			other := m.NewCaches()
			defer other[0].Free()
			owners = other
			keys, values = nil, nil
			run(0, []int32{2, 2, 1})
			for name, traces := range map[string]int{"v6-project.mlxfn": 0, "v6-post.mlxfn": 0, "v6-scale.mlxfn": 1, "v6-head.mlxfn": 2} {
				if got := m.functions[name].CompileTraces(); got != traces {
					t.Fatalf("%s traces=%d, want %d", name, got, traces)
				}
			}
			if m.MaxContextLength() != d.ContextLength {
				t.Fatal("native recipe changed declared context")
			}
		})
	})
}

func nativeModelFixture(t *mlxtest.T, dir string) (*model.Root, contract.Descriptor) {
	t.Helper()
	root, d := tokenizerFixture(t, dir)
	d.Version, d.ContextLength = contract.NativeVersion, 32
	axis := 2
	d.States = nil
	for _, name := range []string{"k", "v"} {
		d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: name, DType: "BF16", Shape: []int{1, 1, d.ContextLength, 2}}, HistoryAxis: &axis, Init: "zero"})
	}
	d.Caches = []contract.Cache{{Name: "attention", Kind: "kv", Key: "k", Value: "v"}}
	export := func(name, policy string, outputs int, fn mlx.CompileFunc, args ...*mlx.Array) contract.Function {
		path := filepath.Join(dir, name)
		if err := mlx.ExportShapeless(path, fn, args...); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		l := addFixtureLayer(t, root, name, data, "application/vnd.ollama.image.graph")
		return contract.Function{File: name, SHA256: strings.TrimPrefix(l.Digest, "sha256:"), Shapeless: true, Compile: policy, InputCount: len(args), OutputCount: outputs}
	}
	tokens, offset := mlx.Zeros(mlx.DTypeInt32, 1, 3), mlx.Zeros(mlx.DTypeInt32, 1)
	weight, hidden := mlx.Zeros(mlx.DTypeBFloat16, 3, 2), mlx.Zeros(mlx.DTypeBFloat16, 1, 3, 2)
	kv := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 3, 2)
	project := export("v6-project.mlxfn", "raw", 3, func(in ...*mlx.Array) []*mlx.Array {
		x := in[2].TakeAxis(in[0], 0)
		k := x.Add(in[1].AsType(mlx.DTypeBFloat16).Reshape(1, 1, 1)).ExpandDims(1)
		return []*mlx.Array{x, k, mlx.MulScalar(k, 2)}
	}, tokens, offset, weight)
	post := export("v6-post.mlxfn", "raw", 1, func(in ...*mlx.Array) []*mlx.Array {
		first := in[1].TakeAxis(mlx.FromValues([]int32{0}, 1), 2).Squeeze(1)
		last := in[2].TakeAxis(mlx.FromValues([]int32{-1}, 1), 2).Squeeze(1)
		return []*mlx.Array{in[0].Add(first).Add(last)}
	}, hidden, kv, kv)
	scale := export("v6-scale.mlxfn", "shapeless", 1, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{mlx.MulScalar(in[0], 2)}
	}, hidden)
	head := export("v6-head.mlxfn", "fixed", 1, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[0].Flatten(0, -2).Matmul(in[1].Transpose(1, 0)).Reshape(1, -1, 3)}
	}, hidden, weight)
	d.Forward = []contract.Profile{{
		QueryLength: 3, MinQueryLength: 1, MaxQueryLength: d.ContextLength,
		Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		Program: &contract.Program{Steps: []contract.Step{
			{Inputs: []int{0, 1, 2}, Call: &project},
			{Inputs: []int{4, 5}, Effect: &contract.Effect{Kind: "attention_update", Cache: "attention"}},
			{Inputs: []int{3, 6, 7}, Call: &post},
			{Inputs: []int{8}, Call: &scale},
		}, Outputs: []int{9}},
	}}
	d.Head = contract.Profile{
		QueryLength: 1, MinQueryLength: 1, MaxQueryLength: d.ContextLength,
		Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Call: &head}}, Outputs: []int{2}},
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatalf("native fixture admission: %v", err)
	}
	data, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
	addFixtureLayer(t, root, "config.json", []byte(`{"architectures":["SerializedGraphModel"]}`), manifest.MediaTypeImageJSON)
	return root, d
}
