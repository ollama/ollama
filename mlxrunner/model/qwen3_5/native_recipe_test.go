package qwen3_5

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	modelpkg "github.com/ollama/ollama/mlxrunner/model"
	runtimegraph "github.com/ollama/ollama/mlxrunner/model/graph"
	"github.com/ollama/ollama/mlxrunner/nn"
	contract "github.com/ollama/ollama/model/graph"
)

// These immutable component archives were exported with this native payload.
const nativeRecipeLibrarySHA256 = "3310307a825cf239f9f4802c9ff44758a6576518fd9ba3b6b7904ab6e3f8e364"

const nativeRecipeContext = 20 // Fixture bound, not serving capacity.

func nativeRecipeInput(t *testing.T) (string, attentionImportFixture, [][]contract.Tensor, Config) {
	t.Helper()
	root, enabled := os.LookupEnv("OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT")
	if !enabled {
		t.Skip("set OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT to run this fixture test")
	}
	if root == "" {
		t.Fatal("OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT is explicitly empty")
	}
	data, err := os.ReadFile(filepath.Join(root, "attention-fixture.json"))
	if err != nil {
		t.Fatal(err)
	}
	var f attentionImportFixture
	var catalog struct {
		Variants []struct {
			Source []contract.Tensor `json:"source_tensors"`
		}
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &catalog); err != nil {
		t.Fatal(err)
	}
	if f.Version != 1 || !f.ShiftNorms || len(f.Variants) != 3 || len(catalog.Variants) != 3 {
		t.Fatal("incomplete native recipe fixture")
	}
	var cfg Config
	var computed struct {
		Scale   float32
		RopeDim int32 `json:"rope_dim"`
	}
	if err := json.Unmarshal(f.Config, &cfg); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(f.Config, &computed); err != nil {
		t.Fatal(err)
	}
	cfg.Scale, cfg.RopeDim = computed.Scale, computed.RopeDim
	if cfg.HiddenSize != 64 || cfg.HeadDim != 256 || cfg.NumAttentionHeads != 2 || cfg.NumKeyValueHeads != 1 {
		t.Fatal("unexpected component geometry")
	}
	var specs [][]contract.Tensor
	for i, v := range f.Variants {
		if v.Mode != []string{"bf16", "mxfp8", "nvfp4"}[i] || v.NativePlan == nil || len(catalog.Variants[i].Source) == 0 {
			t.Fatal("incomplete native recipe precision/plan/source catalog")
		}
		if len(v.NativePlan.Families) != 3 {
			t.Fatal("native recipe requires separate Q1/Q3/Q9 families")
		}
		specs = append(specs, catalog.Variants[i].Source)
	}
	return root, f, specs, cfg
}

func nativeRecipeDigest(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }

// Conversion only: execution belongs exclusively to the ordinary runtime model.
func nativeRecipeDescriptor(root string, v attentionImportVariant, specs []contract.Tensor, members map[string][]byte) (contract.Descriptor, error) {
	d := contract.Descriptor{
		Version: contract.NativeVersion, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: nativeRecipeLibrarySHA256,
		ContextLength:       nativeRecipeContext, HiddenSize: 64, VocabSize: 64,
	}
	byName := make(map[string]contract.Tensor)
	for _, spec := range specs {
		byName[spec.Name] = spec
		d.Weights = append(d.Weights, contract.Weight{Name: spec.Name, Tensor: spec.Name, Shape: spec.Shape, DType: spec.DType})
	}
	d.Weights = append(d.Weights, contract.Weight{Name: "fixture.embedding", Tensor: "fixture.embedding", Shape: []int{64, 64}, DType: "BF16"})
	p := v.NativePlan.Prepare
	if p.Mode != "raw" || len(p.Inputs) != len(p.Outputs) {
		return d, fmt.Errorf("unexpected preparation contract")
	}
	load := func(step attentionNativeStep) (contract.Function, error) {
		if !filepath.IsLocal(step.Archive) || step.Mode != "raw" && step.Mode != "shapeless" {
			return contract.Function{}, fmt.Errorf("invalid archive/policy %s/%s", step.Archive, step.Mode)
		}
		data, err := os.ReadFile(filepath.Join(root, step.Archive))
		if err != nil {
			return contract.Function{}, err
		}
		name := filepath.Base(step.Archive)
		if old, ok := members[name]; ok && !bytes.Equal(old, data) {
			return contract.Function{}, fmt.Errorf("archive basename collision: %s", name)
		}
		members[name] = data
		return contract.Function{File: name, SHA256: nativeRecipeDigest(data), Shapeless: true, Compile: step.Mode, InputCount: len(step.Inputs), OutputCount: len(step.Outputs)}, nil
	}
	prep, err := load(p)
	if err != nil {
		return d, err
	}
	d.Preparation = &contract.Preparation{File: prep.File, SHA256: prep.SHA256}
	for i, input := range p.Inputs {
		name, ok := strings.CutPrefix(input, "weight:")
		spec, exists := byName[name]
		out, prepared := strings.CutPrefix(p.Outputs[i], "prepared:")
		if !ok || !exists || !prepared {
			return d, fmt.Errorf("invalid preparation binding %s", input)
		}
		d.Preparation.Inputs = append(d.Preparation.Inputs, contract.Port{Role: "weight", Name: name})
		spec.Name = out
		if strings.HasSuffix(name, ".global_scale") {
			size := 1
			for _, dim := range spec.Shape {
				size *= dim
			}
			spec.DType, spec.Shape = "F32", []int{size}
		}
		d.Preparation.Outputs = append(d.Preparation.Outputs, spec)
	}
	axis := 2
	for _, name := range []string{"key", "value"} {
		d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: name, Shape: []int{1, 1, nativeRecipeContext, 256}, DType: "BF16"}, HistoryAxis: &axis, Init: "zero"})
	}
	d.Caches = []contract.Cache{{Name: "attention", Kind: "kv", Key: "key", Value: "value"}}
	for familyIndex, family := range v.NativePlan.Families {
		if family.Query != []int{1, 3, 9}[familyIndex] {
			return d, fmt.Errorf("expected separate Q1/Q3/Q9 archives")
		}
		profile := contract.Profile{QueryLength: family.Query, Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}}, Program: &contract.Program{}}
		if family.Query == 3 {
			profile.MinQueryLength, profile.MaxQueryLength = 2, 8
		} else if family.Query == 9 {
			profile.MinQueryLength, profile.MaxQueryLength = 9, nativeRecipeContext
		}
		profile.Inputs = []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}}
		slots := map[string]int{"tokens": 0, "position": 1}
		for _, w := range d.Weights {
			slots["weight:"+w.Name] = len(profile.Inputs)
			profile.Inputs = append(profile.Inputs, contract.Port{Role: "weight", Name: w.Name})
		}
		for _, out := range d.Preparation.Outputs {
			slots["prepared:"+out.Name] = len(profile.Inputs)
			profile.Inputs = append(profile.Inputs, contract.Port{Role: "prepared", Name: out.Name})
		}
		next := len(profile.Inputs)
		appendStep := func(inputs, outputs []string, call *contract.Function, effect *contract.Effect) error {
			step := contract.Step{Call: call, Effect: effect}
			for _, name := range inputs {
				slot, ok := slots[name]
				if !ok {
					return fmt.Errorf("unbound native recipe input %s", name)
				}
				step.Inputs = append(step.Inputs, slot)
			}
			for _, name := range outputs {
				if _, exists := slots[name]; exists || name == "" {
					return fmt.Errorf("invalid/redefined native recipe slot %s", name)
				}
				slots[name], next = next, next+1
			}
			profile.Program.Steps = append(profile.Program.Steps, step)
			return nil
		}
		embed := contract.Function{File: "embedding.mlxfn", SHA256: nativeRecipeDigest(members["embedding.mlxfn"]), Shapeless: true, Compile: "raw", InputCount: 2, OutputCount: 1}
		if err := appendStep([]string{"tokens", "weight:fixture.embedding"}, []string{"hidden"}, &embed, nil); err != nil {
			return d, err
		}
		for group, steps := range [][]attentionNativeStep{family.Before, family.After} {
			if group == 1 {
				s := v.NativePlan.Slots
				if err := appendStep([]string{s["new_k"], s["new_v"]}, []string{s["active_k"], s["active_v"]}, nil, &contract.Effect{Kind: "attention_update", Cache: "attention"}); err != nil {
					return d, err
				}
			}
			for _, step := range steps {
				fn, err := load(step)
				if err != nil {
					return d, err
				}
				if err := appendStep(step.Inputs, step.Outputs, &fn, nil); err != nil {
					return d, err
				}
			}
		}
		out, ok := slots[v.NativePlan.Slots["output"]]
		if !ok {
			return d, fmt.Errorf("missing attention output")
		}
		profile.Program.Outputs = []int{out}
		d.Forward = append(d.Forward, profile)
	}
	head := contract.Function{File: "head.mlxfn", SHA256: nativeRecipeDigest(members["head.mlxfn"]), Shapeless: true, Compile: "raw", InputCount: 2, OutputCount: 1}
	d.Head = contract.Profile{
		QueryLength: 1, MinQueryLength: 1, MaxQueryLength: nativeRecipeContext,
		Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "fixture.embedding"}}, Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Call: &head}}, Outputs: []int{2}},
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"} {
		d.Assets = append(d.Assets, contract.File{File: name, SHA256: nativeRecipeDigest(members[name])})
	}
	return d, d.Validate(nativeRecipeLibrarySHA256)
}

// CPU-only conversion test. Sentinels are not exported archives or acceptance artifacts.
func TestNativeRecipeMetadata(t *testing.T) {
	root, fixture, specs, _ := nativeRecipeInput(t)
	for i, v := range fixture.Variants {
		t.Run(v.Mode, func(t *testing.T) {
			members := map[string][]byte{"embedding.mlxfn": []byte("metadata-only embedding"), "head.mlxfn": []byte("metadata-only head")}
			d, err := nativeRecipeDescriptor(root, v, specs[i], members)
			if err != nil {
				t.Fatal(err)
			}
			encoded, err := contract.Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := contract.Read(bytes.NewReader(encoded), nativeRecipeLibrarySHA256); err != nil {
				t.Fatal(err)
			}
			for q := 1; q <= nativeRecipeContext; q++ {
				traceQuery := 3
				if q == 1 {
					traceQuery = 1
				} else if q >= 9 {
					traceQuery = 9
				}
				p, err := d.SelectForwardExtents(q, map[string]int{"key": q, "value": q})
				if err != nil || p.QueryLength != traceQuery {
					t.Fatalf("query %d metadata selection: %v", q, err)
				}
			}
			compiled := 0
			for _, fn := range d.GraphFunctions() {
				if fn.Compile == "shapeless" {
					compiled++
					if fn.File != "native-scale.mlxfn" {
						t.Fatalf("unexpected compiled member %s", fn.File)
					}
				}
			}
			if (v.Mode == "nvfp4" && compiled != 1) || (v.Mode != "nvfp4" && compiled != 0) {
				t.Fatal("shared scale compilation policy changed")
			}
			broken := *v.NativePlan
			broken.Slots = map[string]string{}
			v.NativePlan = &broken
			if _, err := nativeRecipeDescriptor(root, v, specs[i], members); err == nil || !strings.Contains(err.Error(), "unbound native recipe input") {
				t.Fatalf("missing cache wiring must fail conversion: %v", err)
			}
			t.Log("CPU conversion only; Q9/Q20 numerical acceptance remains required")
		})
	}
}

func nativeRecipeWrite(t *mlxtest.T, dir, name string, data []byte) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestNativeRecipeTensorHeader(t *testing.T) {
	header := []byte(`{"__metadata__":null,"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}`)
	data := make([]byte, 8+len(header)+4)
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	copy(data[8:], header)
	copy(data[8+len(header):], []byte{0x80, 0x3f, 0, 0x40})
	before := slices.Clone(data)
	got, err := nativeRecipeTensorHeader(data)
	if err != nil {
		t.Fatal(err)
	}
	n := binary.LittleEndian.Uint64(got[:8])
	var oldHeader, newHeader map[string]json.RawMessage
	if err := json.Unmarshal(header, &oldHeader); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(got[8:8+n], &newHeader); err != nil {
		t.Fatal(err)
	}
	if string(newHeader["__metadata__"]) != "{}" || !bytes.Equal(oldHeader["w"], newHeader["w"]) || !bytes.Equal(got[8+n:], data[8+len(header):]) || !bytes.Equal(before, data) {
		t.Fatal("fixture header repair changed a tensor, payload or source bytes")
	}
	again, err := nativeRecipeTensorHeader(got)
	if err != nil || !bytes.Equal(again, got) {
		t.Fatal("non-null fixture metadata was rewritten")
	}
}

func nativeRecipeTensorHeader(data []byte) ([]byte, error) {
	if len(data) < 8 {
		return nil, fmt.Errorf("short fixture header")
	}
	n := binary.LittleEndian.Uint64(data[:8])
	if n > uint64(len(data)-8) {
		return nil, fmt.Errorf("invalid fixture header length")
	}
	var header map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+n], &header); err != nil {
		return nil, err
	}
	if !bytes.Equal(bytes.TrimSpace(header["__metadata__"]), []byte("null")) {
		return data, nil
	}
	header["__metadata__"] = json.RawMessage(`{}`)
	encoded, err := json.Marshal(header)
	if err != nil {
		return nil, err
	}
	for len(encoded)%8 != 0 {
		encoded = append(encoded, ' ')
	}
	out := make([]byte, 8+len(encoded)+len(data)-8-int(n))
	binary.LittleEndian.PutUint64(out, uint64(len(encoded)))
	copy(out[8:], encoded)
	copy(out[8+len(encoded):], data[8+n:])
	return out, nil
}

func nativeRecipePackage(t *mlxtest.T, dir, root string, v attentionImportVariant, specs []contract.Tensor, embedding *mlx.Array) (*modelpkg.Root, contract.Descriptor) {
	t.Helper()
	members := make(map[string][]byte)
	for name, fn := range map[string]mlx.CompileFunc{
		"embedding.mlxfn": func(in ...*mlx.Array) []*mlx.Array { return []*mlx.Array{in[1].TakeAxis(in[0], 0)} },
		"head.mlxfn": func(in ...*mlx.Array) []*mlx.Array {
			return []*mlx.Array{in[0].Flatten(0, -2).Matmul(in[1].Transpose(1, 0)).Reshape(1, -1, 64)}
		},
	} {
		example := mlx.Zeros(mlx.DTypeInt32, 1, 3)
		if name == "head.mlxfn" {
			example = mlx.Zeros(mlx.DTypeBFloat16, 1, 3, 64)
		}
		path := filepath.Join(dir, name)
		if err := mlx.ExportShapeless(path, fn, example, embedding); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		members[name] = data
	}
	data, err := os.ReadFile(filepath.Join(root, v.SourceFile))
	if err != nil {
		t.Fatal(err)
	}
	data, err = nativeRecipeTensorHeader(data)
	if err != nil {
		t.Fatal(err)
	}
	nativeRecipeWrite(t, dir, "source.safetensors", data)
	if err := mlx.SaveSafetensors(filepath.Join(dir, "embedding.safetensors"), map[string]*mlx.Array{"fixture.embedding": embedding}); err != nil {
		t.Fatal(err)
	}
	data, err = os.ReadFile(filepath.Join(dir, "embedding.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	data, err = nativeRecipeTensorHeader(data)
	if err != nil {
		t.Fatal(err)
	}
	nativeRecipeWrite(t, dir, "embedding.safetensors", data)
	weightMap := map[string]string{"fixture.embedding": "embedding.safetensors"}
	for _, spec := range specs {
		weightMap[spec.Name] = "source.safetensors"
	}
	members["model.safetensors.index.json"], err = json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	vocab := make(map[string]int)
	for i := range 64 {
		vocab[fmt.Sprintf("token%d", i)] = i
	}
	members["tokenizer.json"], err = json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}}})
	if err != nil {
		t.Fatal(err)
	}
	members["config.json"] = []byte(`{"eos_token_id":63}`)
	members["tokenizer_config.json"] = []byte(`{}`)
	d, err := nativeRecipeDescriptor(root, v, specs, members)
	if err != nil {
		t.Fatal(err)
	}
	members["graph.json"], err = contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	result := &modelpkg.Root{Manifest: &manifest.Manifest{}}
	for _, name := range slices.Sorted(maps.Keys(members)) {
		data := members[name]
		nativeRecipeWrite(t, dir, name, data)
		mediaType, layerName := manifest.MediaTypeImageJSON, name
		if strings.HasSuffix(name, ".mlxfn") {
			mediaType = "application/vnd.ollama.image.graph"
		} else if name == "config.json" {
			layerName = "graph-source-config.json"
		}
		layer, err := manifest.NewLayer(bytes.NewReader(data), mediaType)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = layerName
		result.Manifest.Layers = append(result.Manifest.Layers, layer)
	}
	layer, err := manifest.NewLayer(strings.NewReader(`{"architectures":["SerializedGraphModel"]}`), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "config.json"
	result.Manifest.Layers = append(result.Manifest.Layers, layer)
	if _, err := contract.Admit(dir, nativeRecipeLibrarySHA256); err != nil {
		t.Fatalf("complete actual package admission: %v", err)
	}
	nativeRecipeWrite(t, dir, "ACCEPTANCE.txt", []byte("Synthetic test package, not a serving export. Q1/Q3/Q9 families preserve the attention branch boundary. Metadata admission does not establish numerical or full execution-graph acceptance. See the test result.\n"))
	return result, d
}

func nativeRecipeHidden(t *mlxtest.T, root string, v attentionImportVariant, q int) *mlx.Array {
	t.Helper()
	for _, c := range v.NativePlan.Cases {
		if c.Query == q {
			arrays := loadAttentionArrays(t, root, c.ArraysFile)
			defer arrays.Free()
			return attentionArray(t, arrays, c.Hidden)
		}
	}
	values := make([]float32, q*64)
	for i := range values {
		values[i] = float32(math.Sin(float64(i*7+(31+q)*13+1) * 0.17))
	}
	return mlx.FromValues(values, 1, q, 64).AsType(mlx.DTypeBFloat16)
}

// Report all boundary mismatches instead of hiding Q20 behind Q9's first failure.
func nativeRecipeEqual(t *mlxtest.T, label string, got, want *mlx.Array) bool {
	t.Helper()
	if got == nil || want == nil || got.DType() != want.DType() || !slices.Equal(got.Dims(), want.Dims()) {
		t.Errorf("%s: missing array or dtype/shape mismatch", label)
		return false
	}
	a, b := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false), mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(a, b)
	av, bv := a.Floats(), b.Floats()
	if len(av) == 0 || len(av) != len(bv) {
		t.Errorf("%s: invalid value counts %d/%d", label, len(av), len(bv))
		return false
	}
	mismatches, first := 0, -1
	for i := range av {
		if math.Float32bits(av[i]) != math.Float32bits(bv[i]) {
			mismatches++
			if first < 0 {
				first = i
			}
		}
	}
	if mismatches != 0 {
		t.Errorf("%s: %d/%d exact mismatches; first[%d]=%g want %g", label, mismatches, len(av), first, av[first], bv[first])
		return false
	}
	return true
}

func TestNativeRecipeAttention(t *testing.T) {
	root, fixture, specs, cfg := nativeRecipeInput(t)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	// CheckInit is metadata-only and prevents mlxtest.Run's unavailable skip.
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	output := os.Getenv("OLLAMA_GRAPH_NATIVE_RECIPE_OUTPUT")
	if output == "" {
		output = filepath.Join(t.TempDir(), "packages")
	}
	if err := os.Mkdir(output, 0o700); err != nil {
		t.Fatalf("recipe output must be fresh: %v", err)
	}
	for i, v := range fixture.Variants {
		t.Run(v.Mode, func(t *testing.T) {
			dir := filepath.Join(output, v.Mode)
			if err := os.Mkdir(dir, 0o700); err != nil {
				t.Fatal(err)
			}
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					library, err := mlx.LoadedLibraryPath()
					if err != nil {
						t.Fatal(err)
					}
					data, err := os.ReadFile(library)
					if err != nil || nativeRecipeDigest(data) != nativeRecipeLibrarySHA256 {
						t.Fatal("native payload does not match immutable attention archives")
					}
					source := loadAttentionArrays(t, root, v.SourceFile)
					defer source.Free()
					ref := referenceAttention(t, v, &cfg, source, fixture.ShiftNorms)
					hidden, ids := make(map[int]*mlx.Array), make(map[int][]int32)
					var rows []*mlx.Array
					next := 0
					for _, q := range []int{1, 3, 4, 8, 9, 20} {
						hidden[q] = nativeRecipeHidden(t, root, v, q)
						rows = append(rows, hidden[q].Reshape(q, 64))
						for range q {
							ids[q] = append(ids[q], int32(next))
							next++
						}
					}
					if next >= 64 {
						t.Fatal("synthetic vocabulary overflow")
					}
					rows = append(rows, mlx.Zeros(mlx.DTypeBFloat16, 64-next, 64))
					embedding := mlx.Contiguous(mlx.Concatenate(rows, 0), false)
					mlx.Eval(embedding)
					manifestRoot, d := nativeRecipePackage(t, dir, root, v, specs[i], embedding)
					loaded, err := modelpkg.New(manifestRoot)
					if err != nil {
						t.Fatalf("ordinary V6 constructor: %v", err)
					}
					m, ok := loaded.(*runtimegraph.Model)
					if !ok {
						t.Fatal("registry did not construct the serialized graph model")
					}
					defer m.Close()
					// Read the actual package shards, not candidate-prepared weights.
					weightsFile := loadAttentionArrays(t, dir, "source.safetensors")
					defer weightsFile.Free()
					embeddingFile := loadAttentionArrays(t, dir, "embedding.safetensors")
					defer embeddingFile.Free()
					weights := make(map[string]*mlx.Array)
					for _, w := range specs[i] {
						weights[w.Name] = attentionArray(t, weightsFile, w.Name)
					}
					weights["fixture.embedding"] = attentionArray(t, embeddingFile, "fixture.embedding")
					if err := m.LoadWeights(weights); err != nil {
						t.Fatal(err)
					}
					clear(weights)
					if m.MaxContextLength() != d.ContextLength {
						t.Fatal("constructor lost the explicit fixture context bound")
					}
					for pass := range 2 {
						for _, c := range []struct{ query, history int }{{1, 0}, {3, 0}, {4, 0}, {8, 0}, {9, 0}, {20, 0}, {4, 16}} {
							mlx.Scoped(func() {
								owners := m.NewCaches()
								if len(owners) != 1 {
									t.Fatal("normal factory did not create one attention owner")
								}
								owner, ok := owners[0].(*cache.KVCache)
								if !ok {
									t.Fatal("normal factory did not create native KVCache")
								}
								defer owner.Free()
								native := &countedAttentionCache{KVCache: cache.NewKVCache()}
								defer native.Free()
								if c.history != 0 {
									arrays := loadAttentionArrays(t, root, v.Mode+"/q4-h16.safetensors")
									defer arrays.Free()
									for _, seed := range []*cache.KVCache{owner, native.KVCache} {
										h := seed.Update(attentionBatch(0, c.history), attentionArray(t, arrays, "history_k"), attentionArray(t, arrays, "history_v"))
										mlx.Eval(h.K(), h.V())
									}
								}
								run := func(position, query int) {
									label := fmt.Sprintf("%s/pass%d/Q%d/H%d", v.Mode, pass, query, position)
									b := attentionBatch(position, query)
									b.InputIDs = mlx.FromValues(ids[query], 1, query)
									x := hidden[query]
									requireAttentionEqual(t, label+" embedding", embedding.TakeAxis(b.InputIDs, 0), x)
									pos := mlx.FromValues([]int32{int32(position)}, 1)
									writes := native.writes
									want := ref.Forward(x, b, native, pos, 1, int32(query), &cfg, nil, nil)
									if chunk := m.PrefillChunkSize(position, query, owners); chunk != query {
										t.Fatalf("%s: normal prefill unexpectedly split query to %d", label, chunk)
									}
									got, aux := m.Forward(b, cache.Layers(owners))
									if owner.Offset() != position+query || native.Offset() != position+query || native.writes != writes+1 {
										t.Fatalf("%s: wrong current owner/offset before evaluation", label)
									}
									state := owner.State()
									checks := []struct {
										name      string
										got, want *mlx.Array
									}{
										{"hidden", got, want},
										{"aux", aux, want},
										{"K", state[0], native.history.K()},
										{"V", state[1], native.history.V()},
										{"head", m.Unembed(got), nn.NewLinear(embedding, nil).Forward(want)},
									}
									matched := true
									for _, check := range checks {
										if !nativeRecipeEqual(t, label+" "+check.name, check.got, check.want) {
											matched = false
										}
									}
									if owner.Offset() != position+query || native.Offset() != position+query {
										t.Fatalf("%s: evaluation changed owner offset", label)
									}
									t.Logf("ordinary V6 arrays=%d mode=%s query=%d history=%d pass=%d exact=%t", len(checks), v.Mode, query, position, pass, matched)
								}
								run(c.history, c.query)
								if c.query == 4 && c.history == 0 {
									run(4, 1)
								}
							})
						}
					}
				})
			})
		})
	}
}
