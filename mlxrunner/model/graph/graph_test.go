package graph

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

func TestCacheBindingsRequireRuntime(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer, err := manifest.NewLayer(bytes.NewReader([]byte(`{"version":3}`)), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "graph.json"
	root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}}}
	if _, err := New(root); err == nil || !strings.Contains(err.Error(), "cache bindings are not enabled") {
		t.Fatalf("expected runtime capability rejection before reading members, got %v", err)
	}
}

func TestCacheBindingsValidPackageRequiresRuntime(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const digest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	axis := 2
	d := contract.Descriptor{
		Version: contract.CacheVersion, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: digest, ContextLength: 8, HiddenSize: 4, VocabSize: 8,
		Weights: []contract.Weight{{Name: "w", Tensor: "w", Shape: []int{8, 4}, DType: "BF16"}},
		Caches:  []contract.Cache{{Name: "attention", Kind: "kv", Key: "k", Value: "v"}},
		Forward: []contract.Profile{{
			File: "forward.mlxfn", SHA256: digest, QueryLength: 1, Shapeless: true,
			Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}},
			Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		}},
		Head: contract.Profile{
			File: "head.mlxfn", SHA256: digest, QueryLength: 1,
			Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}},
			Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		},
	}
	for _, name := range []string{"k", "v"} {
		d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: name, Shape: []int{1, 1, 8, 2}, DType: "BF16"}, HistoryAxis: &axis, Init: "zero"})
		d.Forward[0].Inputs = append(d.Forward[0].Inputs, contract.Port{Role: "state", Name: name}, contract.Port{Role: "history_write", Name: name}, contract.Port{Role: "history_positions", Name: name})
		d.Forward[0].Outputs = append(d.Forward[0].Outputs, contract.Port{Role: "state", Name: name})
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"} {
		d.Assets = append(d.Assets, contract.File{File: name, SHA256: digest})
	}
	data, err := contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	layer, err := manifest.NewLayer(bytes.NewReader(data), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "graph.json"
	root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}}}
	if _, err := New(root); err == nil || !strings.Contains(err.Error(), "cache bindings are not enabled") {
		t.Fatalf("expected runtime capability rejection for valid V3 metadata, got %v", err)
	}
}

func TestTokenizerUsesBoundGraphAssets(t *testing.T) {
	for _, tc := range []struct {
		name, mediaType string
		declare         bool
		wantEOS         int32
		wantError       string
	}{
		{name: "undeclared override", wantEOS: 1},
		{name: "declared override", declare: true, wantEOS: 2},
		{name: "wrong asset type", mediaType: "application/octet-stream", wantError: "invalid graph asset"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				root, d := tokenizerFixture(t, dir)
				generation := addFixtureLayer(t, root, "generation_config.json", []byte(`{"eos_token_id":2}`), manifest.MediaTypeImageJSON)
				if tc.declare {
					d.Assets = append(d.Assets, contract.File{File: generation.Name, SHA256: strings.TrimPrefix(generation.Digest, "sha256:")})
				}
				if tc.mediaType != "" {
					for i := range root.Manifest.Layers {
						if root.Manifest.Layers[i].Name == "tokenizer_config.json" {
							root.Manifest.Layers[i].MediaType = tc.mediaType
						}
					}
				}
				data, err := contract.Encode(d)
				if err != nil {
					t.Fatal(err)
				}
				addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
				m, err := New(root)
				if m != nil {
					defer m.(*Model).Close()
				}
				if tc.wantError != "" {
					if err == nil || !strings.Contains(err.Error(), tc.wantError) {
						t.Fatalf("want %q before import, got %v", tc.wantError, err)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if eos := m.Tokenizer().EOS(); eos != tc.wantEOS {
					t.Fatalf("EOS=%d, want bound EOS=%d", eos, tc.wantEOS)
				}
			})
		})
	}
}

func addFixtureLayer(t *mlxtest.T, root *model.Root, name string, data []byte, mediaType string) manifest.Layer {
	t.Helper()
	l, err := manifest.NewLayer(bytes.NewReader(data), mediaType)
	if err != nil {
		t.Fatal(err)
	}
	l.Name = name
	root.Manifest.Layers = append(root.Manifest.Layers, l)
	return l
}

func tokenizerFixture(t *mlxtest.T, dir string) (*model.Root, contract.Descriptor) {
	t.Helper()
	library, err := mlx.LoadedLibraryPath()
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(library)
	if err != nil {
		t.Fatal(err)
	}
	root := &model.Root{Manifest: &manifest.Manifest{}}
	d := contract.Descriptor{
		Version: contract.Version, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: fmt.Sprintf("%x", sha256.Sum256(data)),
		ContextLength:       4, HiddenSize: 2, VocabSize: 3,
		Weights: []contract.Weight{{Name: "w", Tensor: "w", Shape: []int{3, 2}, DType: "BF16"}},
		States:  []contract.State{{Tensor: contract.Tensor{Name: "s", Shape: []int{1}, DType: "F32"}}},
	}
	for name, content := range map[string]string{
		"config.json":                  `{"eos_token_id":1}`,
		"tokenizer.json":               `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}`,
		"tokenizer_config.json":        `{}`,
		"model.safetensors.index.json": `{"weight_map":{"w":"weights.safetensors"}}`,
	} {
		memberName := name
		if name == "config.json" {
			memberName = "graph-source-config.json"
		}
		l := addFixtureLayer(t, root, memberName, []byte(content), manifest.MediaTypeImageJSON)
		d.Assets = append(d.Assets, contract.File{File: name, SHA256: strings.TrimPrefix(l.Digest, "sha256:")})
	}
	forwardPath, headPath := filepath.Join(dir, "forward.mlxfn"), filepath.Join(dir, "head.mlxfn")
	if err := mlx.ExportShapeless(forwardPath, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[2].Slice(mlx.Slice(0, 1), mlx.Slice()), in[3]}
	}, mlx.Zeros(mlx.DTypeInt32, 1, 1), mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeBFloat16, 3, 2), mlx.Zeros(mlx.DTypeFloat32, 1)); err != nil {
		t.Fatal(err)
	}
	if err := mlx.Export(headPath, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[0].Matmul(in[1].Transpose(1, 0))}
	}, mlx.Zeros(mlx.DTypeBFloat16, 1, 2), mlx.Zeros(mlx.DTypeBFloat16, 3, 2)); err != nil {
		t.Fatal(err)
	}
	profiles := make([]contract.Profile, 2)
	for i, path := range []string{forwardPath, headPath} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		l := addFixtureLayer(t, root, filepath.Base(path), data, "application/vnd.ollama.image.graph")
		profiles[i] = contract.Profile{File: l.Name, SHA256: strings.TrimPrefix(l.Digest, "sha256:"), QueryLength: 1}
	}
	profiles[0].Shapeless = true
	profiles[0].Inputs = []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}, {Role: "state", Name: "s"}}
	profiles[0].Outputs = []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "state", Name: "s"}}
	profiles[1].Inputs = []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}}
	profiles[1].Outputs = []contract.Port{{Role: "logits", Name: "logits"}}
	d.Forward, d.Head = profiles[:1], profiles[1]
	return root, d
}
