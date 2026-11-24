package graph

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
	modeltypes "github.com/ollama/ollama/types/model"
)

func blockConfigFixture() (contract.Descriptor, map[string][]byte) {
	d := blockBindingModel().descriptor
	b := d.Draft.Block
	b.Config = "draft-config.json"
	b.TargetLayers = 4
	b.Taps = []int{0, 2}
	d.Draft.Caches = []contract.Cache{{Name: "draft", Kind: "rotating_kv", Window: 5, Key: "k", Value: "v"}}
	for _, name := range []string{"k", "v"} {
		d.Draft.States = append(d.Draft.States, contract.State{Tensor: contract.Tensor{Name: name, Shape: []int{1, 1, 16, 2}, DType: "BF16"}})
	}
	return d, map[string][]byte{
		"config.json": []byte(`{"text_config":{"hidden_size":2,"num_hidden_layers":4,"vocab_size":8}}`),
		b.Config:      []byte(`{"architectures":["DFlash2DraftModel"],"hidden_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":2,"vocab_size":8,"layer_types":["sliding_attention"],"sliding_window":5,"has_own_lm_head":false,"dflash_config":{"block_size":3,"mask_token_id":7,"target_layer_ids":[0,2],"num_target_layers":4,"conv_group_size":1,"conv_kernel_size":2,"selector_rank":2,"selector_top_k":2}}`),
	}
}

func TestBlockConfigPreImportBinding(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("config admission changed library state")
		}
	}()
	d, assets := blockConfigFixture()
	if err := validateBlockAssets(d, assets); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, path string
		value      any
	}{
		{"hidden", "hidden_size", 3},
		{"vocab", "vocab_size", 9},
		{"layers", "num_hidden_layers", 2},
		{"heads", "num_key_value_heads", 2},
		{"head-dim", "head_dim", 4},
		{"window", "sliding_window", 6},
		{"layer-kind", "layer_types", []string{"full_attention"}},
		{"head-source", "has_own_lm_head", true},
		{"architecture", "architectures", []string{"DFlashDraftModel"}},
		{"missing-dim", "hidden_size", nil},
		{"block", "dflash_config.block_size", 2},
		{"mask", "dflash_config.mask_token_id", 0},
		{"missing-mask", "dflash_config.mask_token_id", nil},
		{"taps", "dflash_config.target_layer_ids", []int{1, 2}},
		{"missing-taps", "dflash_config.target_layer_ids", nil},
		{"target-layers", "dflash_config.num_target_layers", 5},
		{"top-k", "dflash_config.selector_top_k", 1},
		{"missing-conv", "dflash_config.conv_group_size", nil},
		{"missing-rank", "dflash_config.selector_rank", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, a := blockConfigFixture()
			var raw map[string]any
			json.Unmarshal(a[d.Draft.Block.Config], &raw)
			parts := strings.Split(tc.path, ".")
			dst := raw
			if len(parts) > 1 {
				dst = raw[parts[0]].(map[string]any)
			}
			key := parts[len(parts)-1]
			if tc.value == nil {
				delete(dst, key)
			} else {
				dst[key] = tc.value
			}
			a[d.Draft.Block.Config], _ = json.Marshal(raw)
			if err := validateBlockAssets(d, a); err == nil {
				t.Fatal("source config mismatch admitted")
			}
		})
	}
	for _, name := range []string{"config.json", d.Draft.Block.Config} {
		for _, data := range [][]byte{nil, []byte(`{}`), []byte(`null`), []byte(`{"hidden_size":"two"}`)} {
			_, a := blockConfigFixture()
			a[name] = data
			if err := validateBlockAssets(d, a); err == nil {
				t.Fatalf("missing/malformed %s admitted", name)
			}
		}
	}
	for _, field := range []string{"hidden_size", "num_hidden_layers", "vocab_size"} {
		_, a := blockConfigFixture()
		a["config.json"] = []byte(fmt.Sprintf(`{"hidden_size":2,"num_hidden_layers":4,"vocab_size":8,"text_config":{"hidden_size":2,"num_hidden_layers":4,"vocab_size":8,"%s":99}}`, field))
		if err := validateBlockAssets(d, a); err == nil {
			t.Fatalf("nested target %s mismatch admitted", field)
		}
	}
}

func TestBlockConfigNativeDefaults(t *testing.T) {
	d, a := blockConfigFixture()
	d.Draft.Block.HeadSource = "own"
	var raw map[string]any
	json.Unmarshal(a[d.Draft.Block.Config], &raw)
	raw["has_own_lm_head"] = true
	nested := raw["dflash_config"].(map[string]any)
	delete(nested, "block_size")
	raw["block_size"] = 3
	a[d.Draft.Block.Config], _ = json.Marshal(raw)
	a["config.json"] = []byte(`{"hidden_size":2,"num_hidden_layers":4,"vocab_size":8}`)
	if err := validateBlockAssets(d, a); err != nil {
		t.Fatal(err)
	}
	// Missing head ownership defaults to borrowed, exactly like the native parser.
	delete(raw, "has_own_lm_head")
	d.Draft.Block.HeadSource = "target_raw"
	a[d.Draft.Block.Config], _ = json.Marshal(raw)
	if err := validateBlockAssets(d, a); err != nil {
		t.Fatal(err)
	}
}

func TestBlockConfigRejectsRotaryOverrides(t *testing.T) {
	d, assets := blockConfigFixture()
	var raw map[string]any
	if err := json.Unmarshal(assets[d.Draft.Block.Config], &raw); err != nil {
		t.Fatal(err)
	}
	raw["no_rope_layers"] = []int{0}
	assets[d.Draft.Block.Config], _ = json.Marshal(raw)
	if err := validateBlockAssets(d, assets); err == nil || !strings.Contains(err.Error(), "no_rope_layers") {
		t.Fatalf("unsupported rotary override admitted: %v", err)
	}
}

func TestBlockConfigAttentionDirection(t *testing.T) {
	d, assets := blockConfigFixture()
	a := &contract.Attention{Cache: "draft", Mask: "none"}
	d.Draft.Block.Forward[1].Program.Steps = append(d.Draft.Block.Forward[1].Program.Steps, contract.Step{Attention: a})
	if err := validateBlockAssets(d, assets); err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.Unmarshal(assets[d.Draft.Block.Config], &raw); err != nil {
		t.Fatal(err)
	}
	raw["is_causal"] = true
	assets[d.Draft.Block.Config], _ = json.Marshal(raw)
	if err := validateBlockAssets(d, assets); err == nil {
		t.Fatal("source/graph attention direction mismatch admitted")
	}
	a.Mask = "causal"
	if err := validateBlockAssets(d, assets); err != nil {
		t.Fatal(err)
	}
	raw["dflash_config"].(map[string]any)["causal"] = false
	assets[d.Draft.Block.Config], _ = json.Marshal(raw)
	if err := validateBlockAssets(d, assets); err == nil {
		t.Fatal("nested direction override ignored")
	}
	a.Mask = "none"
	if err := validateBlockAssets(d, assets); err != nil {
		t.Fatal(err)
	}
}

// This fixture is metadata only. Callable members are deliberately absent: an
// invalid digest-bound config must fail before lookup or import of any leaf.
func blockAdmissionDescriptor(t *testing.T) (contract.Descriptor, map[string][]byte) {
	t.Helper()
	d, assets := blockConfigFixture()
	b := d.Draft.Block
	d.Draft.Forward = []contract.Profile{}
	d.ArchiveLayout = contract.ArchiveLayout
	d.NativeLibrarySHA256 = strings.Repeat("a", 64)
	d.Weights = []contract.Weight{{Name: "w", Tensor: "w", Shape: []int{8, 2}, DType: "BF16"}}
	axis := 2
	for i := range d.Draft.States {
		d.Draft.States[i].HistoryAxis = &axis
		d.Draft.States[i].Init = "zero"
	}
	d.States, d.Caches = d.Draft.States, d.Draft.Caches
	leaf := func(name string, inputs, outputs int) *contract.Function {
		return &contract.Function{File: name + ".mlxfn", SHA256: d.NativeLibrarySHA256, Shapeless: true, Compile: "raw", InputCount: inputs, OutputCount: outputs}
	}
	d.Forward = []contract.Profile{{
		QueryLength: 1, MinQueryLength: 1, MaxQueryLength: d.ContextLength,
		Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "aux_hidden", Name: "aux_hidden"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2}, Call: leaf("target", 3, 4)}, {Inputs: []int{4, 5}, Effect: &contract.Effect{Kind: "attention_update", Cache: "draft"}}}, Outputs: []int{3, 6}},
	}}
	d.Verify = d.Forward
	d.Head = contract.Profile{QueryLength: 1, MinQueryLength: 1, MaxQueryLength: d.ContextLength, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "logits", Name: "logits"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Call: leaf("head", 2, 1)}}, Outputs: []int{2}}}
	b.Head = d.Head
	b.Head.MaxQueryLength = b.BlockSize
	for i := range b.Forward {
		p := &b.Forward[i]
		p.Inputs = append(p.Inputs, contract.Port{Role: "weight", Name: "w"})
		n := len(p.Inputs)
		refs := make([]int, n)
		for j := range refs {
			refs[j] = j
		}
		count := 2
		if p.QueryLength > 0 {
			count = 3
		}
		p.Program = &contract.Program{Steps: []contract.Step{{Inputs: refs, Call: leaf(fmt.Sprintf("block-%d", i), n, count)}, {Inputs: []int{n, n + 1}, Effect: &contract.Effect{Kind: "attention_update", Cache: "draft"}}}, Outputs: []int{}}
		if p.QueryLength > 0 {
			p.Program.Outputs = []int{n + 2}
		} else {
			p.Outputs = []contract.Port{}
		}
	}
	for _, profiles := range [][]contract.Profile{b.BeforeChoose, b.AfterChoose} {
		for i := range profiles {
			p := &profiles[i]
			p.Program.Steps[0].Call = leaf(fmt.Sprintf("select-%d-%d", len(p.Outputs), p.QueryLength), len(p.Inputs), len(p.Outputs))
		}
	}
	assets["tokenizer.json"] = []byte(`{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`)
	assets["tokenizer_config.json"] = []byte(`{}`)
	assets["model.safetensors.index.json"] = []byte(`{"weight_map":{"w":"weights.safetensors"}}`)
	d.Assets = nil
	for name, data := range assets {
		d.Assets = append(d.Assets, contract.File{File: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(data))})
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatalf("metadata fixture: %v", err)
	}
	return d, assets
}

func TestBlockNewRejectsConfigBeforeNativeImport(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("constructor changed native library state")
		}
	}()
	// The parent explicitly authorized this isolated CPU constructor fixture.
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	d, assets := blockAdmissionDescriptor(t)
	assets[d.Draft.Block.Config] = []byte(`{}`)
	root := &model.Root{Manifest: &manifest.Manifest{}}
	for i := range d.Assets {
		asset := &d.Assets[i]
		data := assets[asset.File]
		asset.SHA256 = fmt.Sprintf("%x", sha256.Sum256(data))
		layer, err := manifest.NewLayer(bytes.NewReader(data), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = asset.File
		if layer.Name == "config.json" {
			layer.Name = "graph-source-config.json"
		}
		root.Manifest.Layers = append(root.Manifest.Layers, layer)
	}
	encoded, err := contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	layer, err := manifest.NewLayer(bytes.NewReader(encoded), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "graph.json"
	root.Manifest.Layers = append(root.Manifest.Layers, layer)
	loaded, err := New(root)
	if loaded != nil {
		loaded.(*Model).Close()
		t.Fatal("malformed config produced a model")
	}
	if err == nil || !strings.Contains(err.Error(), "graph block config binding: block source architecture differs") {
		t.Fatalf("config did not fail before callable/native lookup: %v", err)
	}
}

func TestBlockNewRejectsExternalDraft(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("constructor changed native library state")
		}
	}()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	d, _ := blockAdmissionDescriptor(t)
	encoded, err := contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	layer, err := manifest.NewLayer(bytes.NewReader(encoded), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "graph.json"
	root := &model.Root{
		Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}},
		Draft:    &modeltypes.Draft{Config: "draft/config.json"},
	}
	loaded, err := New(root)
	if loaded != nil {
		loaded.(*Model).Close()
		t.Fatal("conflicting root draft produced a model")
	}
	if err == nil || err.Error() != "serialized package draft conflicts with external draft metadata" {
		t.Fatalf("conflicting root draft accepted: %v", err)
	}
}
