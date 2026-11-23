package mlxrunner

import (
	"bytes"
	"context"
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
	"github.com/ollama/ollama/mlxrunner/model"
	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
	contract "github.com/ollama/ollama/model/graph"
)

func TestGraphCacheModelNative(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("native MLX is required: %v", err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m, err := graphmodel.New(graphCacheModelFixture(t, dir))
			if err != nil {
				t.Fatalf("graphmodel.New: %v", err)
			}
			defer m.(*graphmodel.Model).Close()
			if err := m.LoadWeights(map[string]*mlx.Array{
				"w": mlx.FromValues([]float32{1, 0, 0, 1, 0, 0}, 3, 2).AsType(mlx.DTypeBFloat16),
			}); err != nil {
				t.Fatal(err)
			}
			persistent, probe := m.NewCaches(), m.NewCaches()
			for _, owners := range [][]cache.Cache{persistent, probe} {
				for _, c := range owners {
					defer c.Free()
				}
				if len(owners) != 3 {
					t.Fatalf("owner count = %d, want 3 (not one owner per state/read)", len(owners))
				}
				_, kv := owners[0].(*cache.KVCache)
				_, rotating := owners[1].(*cache.RotatingKVCache)
				_, recurrent := owners[2].(*cache.RecurrentCache)
				if !kv || !rotating || !recurrent {
					t.Fatalf("owner order = %T, %T, %T", owners[0], owners[1], owners[2])
				}
			}
			for _, a := range persistent {
				for _, b := range probe {
					if a == b {
						t.Fatal("persistent and probe caches share an owner")
					}
				}
			}
			graphCacheModelDrive(t, m, probe, []int{1}) // Low active-extent decode profile.
			for _, c := range persistent {
				if c.Offset() != 0 {
					t.Fatal("probe forward advanced persistent caches")
				}
			}
			graphCacheModelDrive(t, m, persistent, []int{3, 1, 1, 1, 1, 1, 1, 3, 1})
			for _, c := range probe {
				if c.Offset() != 1 {
					t.Fatal("persistent forward advanced probe caches")
				}
			}
		})
	})
}

func TestGraphCacheModelPrefill(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m, err := graphmodel.New(graphCacheModelFixture(t, dir))
			if err != nil {
				t.Fatal(err)
			}
			r := &Runner{Model: m, cache: newPrefixCache(m.NewCaches()), weights: mlx.NewScope()}
			defer r.Close()
			if err := m.LoadWeights(map[string]*mlx.Array{"w": mlx.FromValues([]float32{1, 0, 0, 1, 0, 0}, 3, 2).AsType(mlx.DTypeBFloat16)}); err != nil {
				t.Fatal(err)
			}
			if width, _ := modelShapes(m, nil, 0); width != 3 {
				t.Fatalf("startup probe width = %d", width)
			}
			for _, c := range r.cache.caches {
				if c.Offset() != 0 {
					t.Fatal("startup probe advanced persistent owners")
				}
			}
			tokens := make([]int32, 14)
			for i := range tokens {
				tokens[i] = int32(i % 3)
			}
			session := r.cache.begin(tokens, nil)
			defer session.close()
			seed, position, _, err := runGraphPrefill(context.Background(), r, session, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if position != 13 || !slices.Equal(seed.Ints(), tokens[13:]) {
				t.Fatalf("prefill handoff position = %d", position)
			}
			for _, c := range r.cache.caches {
				if c.Offset() != position {
					t.Fatal("prefill left owners at different offsets")
				}
			}
			path, matched := findBestMatch(r.cache.root, r.cache.key(effectiveKeyTokens(tokens[:10], nil)))
			if matched != 10 || len(path) < 2 || len(path[len(path)-1].snapshots) != 3 {
				t.Fatal("prefill boundary did not retain all three owners")
			}
			for _, s := range path[len(path)-1].snapshots {
				if s == nil {
					t.Fatal("missing owner snapshot at the prefill boundary")
				}
			}
		})
	})
}

func TestGraphCacheModelRejectsLastOutput(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m, err := model.New(graphCacheModelFixtureOutput(t, dir, true))
			if err != nil {
				t.Fatal(err)
			}
			defer m.(*graphmodel.Model).Close()
			if err := m.LoadWeights(map[string]*mlx.Array{"w": mlx.Zeros(mlx.DTypeBFloat16, 3, 2)}); err != nil {
				t.Fatal(err)
			}
			owners := m.NewCaches()
			for _, c := range owners {
				defer c.Free()
			}
			var failure any
			func() {
				defer func() { failure = recover() }()
				m.Forward(&batch.Batch{InputIDs: mlx.FromValues([]int32{0}, 1, 1), SeqOffsets: []int32{0}, SeqQueryLens: []int32{1}}, cache.Layers(owners))
			}()
			if failure == nil || !strings.Contains(fmt.Sprint(failure), `state "cursor": graph cache shape/dtype mismatch`) {
				t.Fatalf("wrong output rejection: %v", failure)
			}
			for _, c := range owners {
				if c.Offset() != 0 {
					t.Fatalf("invalid last output advanced %T", c)
				}
			}
			if len(owners[0].State()) != 0 || len(owners[1].State()) != 0 {
				t.Fatal("invalid last output published attention state")
			}
			for _, a := range owners[2].State() {
				for _, v := range graphCacheModelValues(a) {
					if v != 0 {
						t.Fatal("invalid last output published recurrent state")
					}
				}
			}
		})
	})
}

func graphCacheModelDrive(t *mlxtest.T, m model.Model, owners []cache.Cache, queries []int) {
	t.Helper()
	reference := []cache.Cache{cache.NewKVCache(), cache.NewRotatingKVCache(4), cache.NewRecurrentCache(1, 2, 1, 1, 2)}
	for _, c := range reference {
		defer c.Free()
	}
	var cumulative [2]float32
	for _, query := range queries {
		mlx.Scoped(func() {
			start := reference[0].Offset()
			tokens, rows := make([]int32, query), make([]float32, 2*query)
			for j := range tokens {
				tokens[j] = int32((start + j) % 3)
				rows[2*j], rows[2*j+1] = float32(tokens[j]+1), float32(start+j+1)
				cumulative[0] += rows[2*j]
				cumulative[1] += rows[2*j+1]
			}
			b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, query), SeqOffsets: []int32{int32(start)}, SeqQueryLens: []int32{int32(query)}}
			// Independent ordinary writers receive CPU-authored rows, never graph outputs.
			var observation float32
			for owner := range 2 {
				pair := make([]*mlx.Array, 2)
				for component := range 2 {
					values := slices.Clone(rows)
					for j := range values {
						values[j] += float32(2*owner + component)
					}
					pair[component] = mlx.FromValues(values, 1, 1, query, 2).AsType(mlx.DTypeBFloat16)
				}
				reference[owner].(cache.Attention).Update(b, pair[0], pair[1])
				for component, a := range reference[owner].State() {
					values := graphCacheModelValues(a)
					for j, value := range values {
						positionPlusOne := values[(j/2)*2+1] - float32(2*owner+component)
						observation += value * positionPlusOne
					}
				}
			}
			conv := mlx.FromValues(cumulative[:], 1, 1, 2).AsType(mlx.DTypeBFloat16)
			delta := mlx.FromValues([]float32{2 * cumulative[0], 2 * cumulative[1]}, 1, 1, 1, 2)
			reference[2].(*cache.RecurrentCache).Put(b, []*mlx.Array{conv}, []*mlx.Array{delta})
			hidden, aux := m.Forward(b, cache.Layers(owners))
			marker := float32(32)
			if query == 1 {
				marker = 0
				if reference[1].State()[0].Dim(2) == 4 {
					marker = 64
				}
			}
			want := make([]float32, 2*query)
			for j := range query {
				want[2*j], want[2*j+1] = observation/128, float32(start+j)+marker
			}
			expected := mlx.FromValues(want, 1, query, 2).AsType(mlx.DTypeBFloat16)
			graphCacheModelEqual(t, "hidden", hidden, expected)
			graphCacheModelEqual(t, "aux hidden", aux, expected)
			rounded := graphCacheModelValues(expected)
			last := hidden.Slice(mlx.Slice(), mlx.Slice(query-1, query), mlx.Slice())
			logits := mlx.FromValues([]float32{rounded[2*(query-1)], rounded[2*(query-1)+1], 0}, 1, 1, 3).AsType(mlx.DTypeBFloat16)
			graphCacheModelEqual(t, "one-row head", m.Unembed(last), logits)
		})
		// Read again outside the forward scope: publication must retain its own roots.
		mlx.Scoped(func() {
			for i, c := range owners {
				if c.Offset() != reference[i].Offset() {
					t.Fatalf("owner %d offset = %d, want %d (one publication)", i, c.Offset(), reference[i].Offset())
				}
				roots, want := c.State(), reference[i].State()
				mlx.Eval(roots...) // Recurrent State may also carry snapshot evaluation roots.
				if len(roots) < 2 {
					t.Fatalf("owner %d has no live pair", i)
				}
				for j := range 2 {
					graphCacheModelEqual(t, fmt.Sprintf("owner %d component %d", i, j), roots[j], want[j])
				}
			}
		})
	}
}

func graphCacheModelValues(a *mlx.Array) []float32 {
	return mlx.Contiguous(a.AsType(mlx.DTypeFloat32), false).Floats()
}

func graphCacheModelEqual(t *mlxtest.T, name string, got, want *mlx.Array) {
	t.Helper()
	if got == nil || got.DType() != want.DType() || !slices.Equal(got.Dims(), want.Dims()) {
		t.Fatalf("%s shape/dtype mismatch", name)
	}
	if actual, expected := graphCacheModelValues(got), graphCacheModelValues(want); !slices.Equal(actual, expected) {
		t.Fatalf("%s = %v, want %v", name, actual, expected)
	}
}

// graphCacheModelFixture is shared by constructor and future real-prefix tests.
func graphCacheModelFixture(t *mlxtest.T, dir string) *model.Root {
	t.Helper()
	return graphCacheModelFixtureOutput(t, dir, false)
}

func graphCacheModelFixtureOutput(t *mlxtest.T, dir string, invalidOutput bool) *model.Root {
	t.Helper()
	root := &model.Root{Manifest: &manifest.Manifest{}}
	add := func(name string, data []byte, media string) contract.File {
		l, err := manifest.NewLayer(bytes.NewReader(data), media)
		if err != nil {
			t.Fatal(err)
		}
		l.Name = name
		root.Manifest.Layers = append(root.Manifest.Layers, l)
		return contract.File{File: name, SHA256: strings.TrimPrefix(l.Digest, "sha256:")}
	}
	read := func(path string) []byte {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	library, core, err := mlx.LoadedLibraryPaths()
	if err != nil {
		t.Fatal(err)
	}
	fingerprint, err := contract.NativeLibraryFingerprint(library, core)
	if err != nil {
		t.Fatal(err)
	}
	d := contract.Descriptor{
		Version: contract.CacheVersion, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: fingerprint,
		ContextLength:       32, HiddenSize: 2, VocabSize: 3,
		Weights: []contract.Weight{{Name: "w", Tensor: "w", Shape: []int{3, 2}, DType: "BF16"}},
		Caches: []contract.Cache{
			{Name: "full", Kind: "kv", Key: "k", Value: "v"},
			{Name: "window", Kind: "rotating_kv", Key: "wk", Value: "wv", Window: 4},
			{Name: "recurrence", Kind: "recurrent", Conv: "conv", Recurrent: "delta"},
		},
	}
	axis := 2
	for i, name := range []string{"k", "v", "wk", "wv", "conv", "delta", "cursor"} {
		s := contract.State{Tensor: contract.Tensor{Name: name, Shape: []int{1, 1, 32, 2}, DType: "BF16"}, Init: "zero"}
		switch i {
		case 0, 1, 2, 3:
			s.HistoryAxis = &axis
			if i >= 2 {
				s.Cursor = "cursor"
			}
		case 4:
			s.Shape = []int{1, 1, 2}
		case 5:
			s.Shape, s.DType = []int{1, 1, 1, 2}, "F32"
		case 6:
			s.Shape, s.DType, s.Init = []int{34}, "I32", "history_cursor"
		}
		d.States = append(d.States, s)
	}
	add("config.json", []byte(`{"architectures":["SerializedGraphModel"]}`), manifest.MediaTypeImageJSON)
	for _, asset := range []struct{ name, content string }{
		{"config.json", `{"eos_token_id":1}`},
		{"tokenizer.json", `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}`},
		{"tokenizer_config.json", `{}`},
		{"model.safetensors.index.json", `{"weight_map":{"w":"weights.safetensors"}}`},
	} {
		name := asset.name
		if name == "config.json" {
			name = "graph-source-config.json"
		}
		f := add(name, []byte(asset.content), manifest.MediaTypeImageJSON)
		f.File = asset.name
		d.Assets = append(d.Assets, f)
	}
	// Reverse decode interval order; the selected extent is the active window, not position/capacity.
	for _, spec := range []struct {
		query, lo, hi int
		marker        float32
	}{{1, 4, 4, 64}, {1, 1, 3, 0}, {3, 3, 6, 32}} {
		p := contract.Profile{
			File: fmt.Sprintf("forward-%d-%d.mlxfn", spec.query, spec.lo), QueryLength: spec.query, Shapeless: true,
			Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		}
		if spec.query == 1 {
			p.Selector = &contract.HistorySelector{State: "wk", MinExtent: spec.lo, MaxExtent: spec.hi}
		}
		args := []*mlx.Array{mlx.Zeros(mlx.DTypeInt32, 1, spec.query), mlx.Zeros(mlx.DTypeInt32, spec.query), mlx.Zeros(mlx.DTypeBFloat16, 3, 2)}
		for _, s := range d.States {
			shape := slices.Clone(s.Shape)
			dtype := map[string]mlx.DType{"BF16": mlx.DTypeBFloat16, "F32": mlx.DTypeFloat32, "I32": mlx.DTypeInt32}[s.DType]
			if s.HistoryAxis != nil {
				shape[2] = spec.lo
			}
			p.Inputs, p.Outputs = append(p.Inputs, contract.Port{Role: "state", Name: s.Name}), append(p.Outputs, contract.Port{Role: "state", Name: s.Name})
			args = append(args, mlx.Zeros(dtype, shape...))
			if s.HistoryAxis != nil {
				p.Inputs = append(p.Inputs, contract.Port{Role: "history_write", Name: s.Name}, contract.Port{Role: "history_positions", Name: s.Name})
				args = append(args, mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeInt32, spec.lo))
			}
		}
		path := filepath.Join(dir, p.File)
		if err := mlx.ExportShapeless(path, func(in ...*mlx.Array) []*mlx.Array {
			out := graphCacheModelProgram(spec.marker, in...)
			if invalidOutput {
				out[len(out)-1] = out[len(out)-1].AsType(mlx.DTypeFloat32)
			}
			return out
		}, args...); err != nil {
			t.Fatal(err)
		}
		p.SHA256 = add(p.File, read(path), "application/vnd.ollama.image.graph").SHA256
		d.Forward = append(d.Forward, p)
	}
	path := filepath.Join(dir, "head.mlxfn")
	if err := mlx.Export(path, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[0].Matmul(in[1].Transpose(1, 0))}
	}, mlx.Zeros(mlx.DTypeBFloat16, 1, 2), mlx.Zeros(mlx.DTypeBFloat16, 3, 2)); err != nil {
		t.Fatal(err)
	}
	f := add("head.mlxfn", read(path), "application/vnd.ollama.image.graph")
	d.Head = contract.Profile{File: f.File, SHA256: f.SHA256, QueryLength: 1, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "logits", Name: "logits"}}}
	data, err := contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	add("graph.json", data, manifest.MediaTypeImageJSON)
	return root
}

func graphCacheModelProgram(marker float32, in ...*mlx.Array) []*mlx.Array {
	// Rows are [token+1, absolute-position+1]; component i adds i to both columns.
	rows := mlx.AddScalar(mlx.Concatenate([]*mlx.Array{in[0].Reshape(-1, 1), in[1].Reshape(-1, 1)}, 1).AsType(mlx.DTypeFloat32), 1)
	out := make([]*mlx.Array, 8)
	observation := mlx.Zeros(mlx.DTypeFloat32, 1, 1)
	for i := range 4 {
		n := 3 + 3*i
		out[i+1] = mlx.SliceUpdateDynamic(in[n], mlx.AddScalar(rows, float32(i)).AsType(mlx.DTypeBFloat16).Reshape(1, 1, -1, 2), in[n+1], 2)
		positions := mlx.AddScalar(in[n+2].AsType(mlx.DTypeFloat32), 1).Reshape(1, 1, -1, 1)
		observation = mlx.Add(observation, mlx.Sum(mlx.Sum(mlx.Mul(out[i+1].AsType(mlx.DTypeFloat32), positions), 3, false), 2, false))
	}
	// Hidden observes every supplied history row and position; column 1 identifies dispatch.
	positions := in[1].AsType(mlx.DTypeFloat32).Reshape(-1, 1)
	out[0] = mlx.Concatenate([]*mlx.Array{mlx.Add(mlx.DivScalar(observation, 128), mlx.MulScalar(positions, 0)), mlx.AddScalar(positions, marker)}, 1).AsType(mlx.DTypeBFloat16)
	sum := mlx.Sum(rows, 0, false)
	out[5] = mlx.Add(in[15].AsType(mlx.DTypeFloat32), sum.Reshape(1, 1, 2)).AsType(mlx.DTypeBFloat16)
	out[6] = mlx.Add(in[16], mlx.MulScalar(sum, 2).Reshape(1, 1, 1, 2))
	out[7] = in[17]
	return out
}
