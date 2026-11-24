package graph

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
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

func TestGraphRejectsFutureVersionBeforeMembers(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	version := contract.BlockDraftVersion + 1
	layer, err := manifest.NewLayer(strings.NewReader(fmt.Sprintf(`{"version":%d}`, version)), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "graph.json"
	root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}}}
	if _, err := New(root); err == nil || !strings.Contains(err.Error(), fmt.Sprintf("unsupported graph version %d", version)) {
		t.Fatalf("expected runtime capability rejection before reading members, got %v", err)
	}
}

func TestCacheBindingsValidateBeforeMembers(t *testing.T) {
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
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatal(err)
	}
	for _, invalid := range []bool{false, true} {
		t.Run(fmt.Sprintf("invalid=%t", invalid), func(t *testing.T) {
			want := "missing graph member graph-source-config.json"
			if invalid {
				d.Caches[0].Value = d.Caches[0].Key
				want = "duplicate component ownership"
			}
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			layer, err := manifest.NewLayer(bytes.NewReader(data), manifest.MediaTypeImageJSON)
			if err != nil {
				t.Fatal(err)
			}
			layer.Name = "graph.json"
			root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer}}}
			if _, err := New(root); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
		})
	}
}

func TestLegacyGraphCacheVersions(t *testing.T) {
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	for _, version := range []int{contract.LegacyVersion, contract.Version} {
		t.Run(fmt.Sprintf("v%d", version), func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					root, d := tokenizerFixture(t, dir)
					d.Version = version
					data, err := contract.Encode(d)
					if err != nil {
						t.Fatal(err)
					}
					addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
					loaded, err := New(root)
					if err != nil {
						t.Fatal(err)
					}
					m := loaded.(*Model)
					defer m.Close()
					if err := m.LoadWeights(map[string]*mlx.Array{"w": mlx.FromValues([]float32{1, 2, 3, 4, 5, 6}, 3, 2).AsType(mlx.DTypeBFloat16)}); err != nil {
						t.Fatal(err)
					}
					owners := m.NewCaches()
					if len(owners) != 1 {
						t.Fatal("legacy owner count changed")
					}
					c, ok := owners[0].(*cache.GraphCache)
					if !ok {
						t.Fatalf("legacy cache type changed to %T", owners[0])
					}
					defer c.Free()
					for position := range 2 {
						if q := m.PrefillChunkSize(position, 4-position, owners); q != 1 {
							t.Fatal("legacy chunk selection changed")
						}
						hidden, _ := m.Forward(&batch.Batch{InputIDs: mlx.FromValues([]int32{0}, 1, 1), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{1}}, cache.Layers(owners))
						if got := mlx.Contiguous(hidden.AsType(mlx.DTypeFloat32), false).Floats(); len(got) != 2 || got[0] != 1 || got[1] != 2 || c.Offset() != position+1 {
							t.Fatal("legacy forward values or offset changed")
						}
					}
				})
			})
		})
	}
}

func TestGraphRejectsWrapperOnlyFingerprint(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		root, d := tokenizerFixture(t, dir)
		wrapper, _, err := mlx.LoadedLibraryPaths()
		if err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(wrapper)
		if err != nil {
			t.Fatal(err)
		}
		wrapperHash := fmt.Sprintf("%x", sha256.Sum256(data))
		if d.NativeLibrarySHA256 == wrapperHash {
			t.Skip("requires a separate core library")
		}
		d.NativeLibrarySHA256 = wrapperHash
		data, err = contract.Encode(d)
		if err != nil {
			t.Fatal(err)
		}
		addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
		loaded, err := New(root)
		if loaded != nil {
			defer loaded.(*Model).Close()
		}
		if err == nil || !strings.Contains(err.Error(), "graph requires a different native library build") {
			t.Fatalf("expected wrapper-only identity rejection, got %v", err)
		}
	})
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
	library, core, err := mlx.LoadedLibraryPaths()
	if err != nil {
		t.Fatal(err)
	}
	fingerprint, err := contract.NativeLibraryFingerprint(library, core)
	if err != nil {
		t.Fatal(err)
	}
	root := &model.Root{Manifest: &manifest.Manifest{}}
	d := contract.Descriptor{
		Version: contract.Version, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: fingerprint,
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
