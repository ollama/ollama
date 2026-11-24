package create

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/model/graph"
	"github.com/ollama/ollama/types/model"
)

func TestCreateGraphRejectsDescriptorBeforeInventory(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["Qwen3ForCausalLM"]}`)
	if err := os.WriteFile(filepath.Join(dir, "graph.json"), []byte(`{"version":`), 0o600); err != nil {
		t.Fatal(err)
	}
	store := newCaptureStore()
	err := Create(context.Background(), "graph-model", dir, PipelineOptions{}, store, func(context.Context, string, ManifestInfo) error {
		t.Fatal("published a manifest for an invalid graph")
		return nil
	}, func(string) {})
	if err == nil || !strings.Contains(err.Error(), "graph.json") {
		t.Fatalf("Create() error = %v, want graph.json rejection before missing safetensors", err)
	}
	if len(store.blobs) != 0 {
		t.Fatalf("wrote blobs before graph validation: %v", store.names())
	}
}

func TestCreateGraphPreservesPackage(t *testing.T) {
	for _, mode := range []string{"v1", "v2", "preparation"} {
		t.Run(mode, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			if mode == "preparation" {
				addGraphImportPreparation(t, dir, &d)
			} else {
				if mode == "v1" {
					d.Version = graph.LegacyVersion
				}
				data, err := graph.Encode(d)
				if err != nil {
					t.Fatal(err)
				}
				writeGraphImportFile(t, dir, "graph.json", data)
			}
			testCreateGraphPreservesPackage(t, dir, d)
		})
	}
}

func TestCreateGraphPreservesCacheBindings(t *testing.T) {
	for _, prepared := range []bool{false, true} {
		t.Run(fmt.Sprint(prepared), func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			if prepared {
				addGraphImportPreparation(t, dir, &d)
			}
			addGraphImportCaches(t, dir, &d)
			testCreateGraphPreservesPackage(t, dir, d)

			t.Setenv("OLLAMA_MODELS", t.TempDir())
			writer := NewSafetensorsManifestWriter(SafetensorsManifestOptions{MinVersion: SafetensorsMinOllamaVersion})
			if err := Create(context.Background(), "graph-cache", dir, PipelineOptions{}, ManifestBlobStore{}, writer, func(string) {}); err != nil {
				t.Fatal(err)
			}
			m, err := manifest.ParseNamedManifest(model.ParseName("graph-cache"))
			if err != nil {
				t.Fatal(err)
			}
			data, err := m.ReadConfig("graph.json")
			if err != nil {
				t.Fatal(err)
			}
			want, err := graph.Encode(d)
			if err != nil || !bytes.Equal(data, want) {
				t.Fatalf("stored descriptor changed: %v", err)
			}
			if _, err := graph.Read(bytes.NewReader(data), d.NativeLibrarySHA256); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestCreateGraphContainer(t *testing.T) {
	for _, mode := range []string{"preserve", "corrupt", "wrong stored digest", "cancel", "write error", "source changed"} {
		t.Run(mode, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			addGraphImportPreparation(t, dir, &d)
			pack := writeGraphImportContainer(t, dir, d)
			original, err := os.ReadFile(filepath.Join(dir, pack.File))
			if err != nil {
				t.Fatal(err)
			}
			if mode == "corrupt" {
				changed := bytes.Clone(original)
				changed[24] ^= 1
				writeGraphImportFile(t, dir, pack.File, changed)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			store := newCaptureStore()
			written := false
			storeWithDigests := blobStoreFunc(func(r io.Reader, mediaType, name string) (LayerInfo, error) {
				layer, err := store.WriteBlob(r, mediaType, name)
				if err != nil {
					return layer, err
				}
				layer.Digest = "sha256:" + graphImportHash(store.blobs[name])
				if name == pack.File {
					written = true
					switch mode {
					case "wrong stored digest":
						layer.Digest = "sha256:" + strings.Repeat("0", 64)
					case "cancel":
						cancel()
					case "write error":
						return LayerInfo{}, errors.New("container write failed")
					case "source changed":
						writeGraphImportFile(t, dir, pack.File, []byte("replaced container"))
					}
				}
				return layer, nil
			})
			var info *ManifestInfo
			err = Create(ctx, "graph-container", dir, PipelineOptions{}, storeWithDigests, func(_ context.Context, _ string, got ManifestInfo) error {
				info = &got
				return nil
			}, func(string) {})
			if mode != "preserve" {
				if err == nil || info != nil {
					t.Fatalf("invalid import: error=%v published=%v", err, info != nil)
				}
				if mode == "corrupt" {
					if len(store.blobs) != 0 || !strings.Contains(err.Error(), "digest") {
						t.Fatalf("corruption not rejected before writes: %v, %v", err, store.names())
					}
				} else if !written {
					t.Fatalf("did not reach container write: %v", err)
				}
				return
			}
			if err != nil || info == nil {
				t.Fatalf("packed Create() = %v, published=%v", err, info != nil)
			}
			var graphs, tensors []string
			for _, layer := range info.Layers {
				switch layer.MediaType {
				case mediaTypeImageGraph:
					graphs = append(graphs, layer.Name)
				case manifest.MediaTypeImageTensor:
					tensors = append(tensors, layer.Name)
				}
			}
			if !slices.Equal(graphs, []string{pack.File}) || !slices.Equal(tensors, []string{"weights.safetensors"}) {
				t.Fatalf("physical graph/tensor layers = %v / %v", graphs, tensors)
			}
			if !bytes.Equal(store.blobs[pack.File], original) {
				t.Fatal("container bytes changed during import")
			}
			for _, name := range []string{"weights.safetensors", "graph.json"} {
				want, err := os.ReadFile(filepath.Join(dir, name))
				if err != nil || !bytes.Equal(store.blobs[name], want) {
					t.Fatalf("changed %s: %v", name, err)
				}
			}
		})
	}
}

func writeGraphImportContainer(t *testing.T, dir string, d graph.Descriptor) graph.File {
	t.Helper()
	data := binary.LittleEndian.AppendUint64([]byte("MLXPACK1"), 0)
	data = binary.LittleEndian.AppendUint64(data, 0)
	type entry struct {
		Name   string `json:"name"`
		Offset int64  `json:"offset"`
		Length int64  `json:"length"`
		SHA256 string `json:"sha256"`
	}
	var entries []entry
	files := d.GraphFiles()
	slices.SortFunc(files, func(a, b graph.File) int { return strings.Compare(a.File, b.File) })
	for _, f := range files {
		member, err := os.ReadFile(filepath.Join(dir, f.File))
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, entry{f.File, int64(len(data)), int64(len(member)), f.SHA256})
		data = append(data, member...)
		if err := os.Remove(filepath.Join(dir, f.File)); err != nil {
			t.Fatal(err)
		}
	}
	index, err := json.Marshal(entries)
	if err != nil {
		t.Fatal(err)
	}
	binary.LittleEndian.PutUint64(data[8:16], uint64(len(data)))
	binary.LittleEndian.PutUint64(data[16:24], uint64(len(index)))
	data = append(data, index...)
	pack := graph.File{File: "graphs.mlxpack", SHA256: graphImportHash(data)}
	writeGraphImportFile(t, dir, pack.File, data)
	// Encode the wire field independently of the container implementation.
	metadata := struct {
		graph.Descriptor
		Container graph.File `json:"graph_container"`
	}{d, pack}
	encoded, err := json.Marshal(metadata)
	if err != nil {
		t.Fatal(err)
	}
	writeGraphImportFile(t, dir, "graph.json", encoded)
	return pack
}

func TestCreateGraphModelContext(t *testing.T) {
	for _, prepared := range []bool{false, true} {
		t.Run(fmt.Sprint(prepared), func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			if prepared {
				addGraphImportPreparation(t, dir, &d)
			}
			addGraphImportCaches(t, dir, &d)
			d.Version, d.ContextLength = graph.ModelContextVersion, 4096
			d.States = slices.DeleteFunc(d.States, func(s graph.State) bool { return s.Init == "history_cursor" })
			for i := range d.States {
				d.States[i].Cursor = ""
				if d.States[i].HistoryAxis != nil {
					d.States[i].Shape[*d.States[i].HistoryAxis] = d.ContextLength
				}
			}
			cursor := func(p graph.Port) bool { return p.Role == "state" && p.Name == "cursor" }
			for i := range d.Forward {
				d.Forward[i].Inputs = slices.DeleteFunc(d.Forward[i].Inputs, cursor)
				d.Forward[i].Outputs = slices.DeleteFunc(d.Forward[i].Outputs, cursor)
			}
			data, err := os.ReadFile(filepath.Join(dir, "config.json"))
			if err != nil {
				t.Fatal(err)
			}
			var config map[string]any
			if err := json.Unmarshal(data, &config); err != nil {
				t.Fatal(err)
			}
			config["max_position_embeddings"] = d.ContextLength
			data, err = json.Marshal(config)
			if err != nil {
				t.Fatal(err)
			}
			writeGraphImportFile(t, dir, "config.json", data)
			for i := range d.Assets {
				if d.Assets[i].File == "config.json" {
					d.Assets[i].SHA256 = graphImportHash(data)
				}
			}
			data, err = graph.Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			writeGraphImportFile(t, dir, "graph.json", data)
			testCreateGraphPreservesPackage(t, dir, d)
		})
	}
}

func addGraphImportCaches(t *testing.T, dir string, d *graph.Descriptor) {
	t.Helper()
	d.Version = graph.CacheVersion
	axis := 2
	d.States = []graph.State{
		{Tensor: graph.Tensor{Name: "key", Shape: []int{1, 1, d.ContextLength, 2}, DType: "BF16"}, HistoryAxis: &axis, Init: "zero"},
		{Tensor: graph.Tensor{Name: "value", Shape: []int{1, 1, d.ContextLength, 2}, DType: "BF16"}, HistoryAxis: &axis, Init: "zero"},
		{Tensor: graph.Tensor{Name: "window_key", Shape: []int{1, 1, d.ContextLength, 2}, DType: "BF16"}, HistoryAxis: &axis, Init: "zero", Cursor: "cursor"},
		{Tensor: graph.Tensor{Name: "window_value", Shape: []int{1, 1, d.ContextLength, 2}, DType: "BF16"}, HistoryAxis: &axis, Init: "zero", Cursor: "cursor"},
		{Tensor: graph.Tensor{Name: "cursor", Shape: []int{d.ContextLength + 2}, DType: "I32"}, Init: "history_cursor"},
		{Tensor: graph.Tensor{Name: "conv", Shape: []int{1, 2, 2}, DType: "BF16"}, Init: "zero"},
		{Tensor: graph.Tensor{Name: "recurrent", Shape: []int{1, 1, 2, 2}, DType: "F32"}, Init: "zero"},
	}
	d.Caches = []graph.Cache{
		{Name: "full", Kind: "kv", Key: "key", Value: "value"},
		{Name: "window", Kind: "rotating_kv", Key: "window_key", Value: "window_value", Window: 4},
		{Name: "state", Kind: "recurrent", Conv: "conv", Recurrent: "recurrent"},
	}
	for i := range d.Forward {
		p := &d.Forward[i]
		for _, s := range d.States {
			p.Inputs = append(p.Inputs, graph.Port{Role: "state", Name: s.Name})
			p.Outputs = append(p.Outputs, graph.Port{Role: "state", Name: s.Name})
		}
		for _, s := range d.States {
			if s.HistoryAxis != nil {
				p.Inputs = append(p.Inputs, graph.Port{Role: "history_write", Name: s.Name}, graph.Port{Role: "history_positions", Name: s.Name})
			}
		}
	}
	data, err := graph.Encode(*d)
	if err != nil {
		t.Fatal(err)
	}
	writeGraphImportFile(t, dir, "graph.json", data)
	if _, err := graph.Admit(dir, d.NativeLibrarySHA256); err != nil {
		t.Fatal(err)
	}
}

func TestCreateGraphRejectsInvalidCacheBindings(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		mutate     func(*graph.Descriptor)
	}{
		{"duplicate writer", "duplicate component ownership", func(d *graph.Descriptor) { d.Caches[1].Key = d.Caches[0].Key }},
		{"missing cursor", "invalid cursor state", func(d *graph.Descriptor) { d.States[2].Cursor = "missing" }},
		{"unknown kind", "unsupported cache kind", func(d *graph.Descriptor) { d.Caches[2].Kind = "unknown" }},
		{"invalid initializer", "invalid component init", func(d *graph.Descriptor) { d.States[6].Init = "" }},
		{"legacy declaration", "cache bindings require version 3", func(d *graph.Descriptor) { d.Version = graph.Version }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			addGraphImportCaches(t, dir, &d)
			tc.mutate(&d)
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			writeGraphImportFile(t, dir, "graph.json", data)
			store := newCaptureStore()
			err = Create(context.Background(), "graph-cache", dir, testPipelineOptions(), store, func(context.Context, string, ManifestInfo) error {
				t.Fatal("published invalid cache bindings")
				return nil
			}, func(string) {})
			if err == nil || !strings.Contains(err.Error(), tc.want) || len(store.blobs) != 0 {
				t.Fatalf("Create() = %v, want %q before writes (got %d)", err, tc.want, len(store.blobs))
			}
		})
	}
}

func testCreateGraphPreservesPackage(t *testing.T, dir string, d graph.Descriptor) {
	t.Helper()
	store := newCaptureStore()
	var info ManifestInfo
	var writes []string
	storeWithDigests := blobStoreFunc(func(r io.Reader, mediaType, name string) (LayerInfo, error) {
		layer, err := store.WriteBlob(r, mediaType, name)
		layer.Digest = "sha256:" + graphImportHash(store.blobs[name])
		writes = append(writes, name)
		return layer, err
	})
	opts := PipelineOptions{Parser: "qwen3", Renderer: "qwen3-coder", Requires: "v0.20.0"}
	err := Create(context.Background(), "graph-model", dir, opts, storeWithDigests, func(_ context.Context, name string, got ManifestInfo) error {
		if name != "graph-model" {
			t.Errorf("manifest name = %q", name)
		}
		info = got
		return nil
	}, func(string) {})
	if err != nil {
		t.Fatal(err)
	}
	wantFiles := map[string]string{
		"config.json":         "application/vnd.ollama.image.json",
		"graph.json":          "application/vnd.ollama.image.json",
		"weights.safetensors": manifest.MediaTypeImageTensor,
	}
	for _, asset := range d.Assets {
		name := asset.File
		if name == "config.json" {
			name = "graph-source-config.json"
		}
		wantFiles[name] = "application/vnd.ollama.image.json"
	}
	for _, p := range append(slices.Clone(d.Forward), d.Head) {
		wantFiles[p.File] = "application/vnd.ollama.image.graph"
	}
	if d.Preparation != nil {
		wantFiles[d.Preparation.File] = "application/vnd.ollama.image.graph"
	}
	if len(info.Layers) != len(wantFiles) || len(writes) != len(wantFiles) {
		t.Fatalf("layers=%d writes=%d, want %d direct members (one whole shard)", len(info.Layers), len(writes), len(wantFiles))
	}
	seen := map[string]bool{}
	for _, layer := range info.Layers {
		if seen[layer.Name] || wantFiles[layer.Name] != layer.MediaType {
			t.Errorf("unexpected/duplicate layer: %+v", layer)
		}
		seen[layer.Name] = true
		data := store.blobs[layer.Name]
		if layer.Digest != "sha256:"+graphImportHash(data) || layer.Size != int64(len(data)) {
			t.Errorf("incorrect layer identity: %+v", layer)
		}
		if layer.Name == "config.json" {
			continue
		}
		sourceName := layer.Name
		if sourceName == "graph-source-config.json" {
			sourceName = "config.json"
		}
		original, err := os.ReadFile(filepath.Join(dir, sourceName))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(data, original) {
			t.Errorf("source bytes changed for %s", layer.Name)
		}
	}
	for name := range wantFiles {
		if !seen[name] {
			t.Errorf("manifest is missing %s", name)
		}
	}
	var entry, original map[string]json.RawMessage
	if err := json.Unmarshal(store.blobs["config.json"], &entry); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(store.blobs["graph-source-config.json"], &original); err != nil {
		t.Fatal(err)
	}
	var architectures []string
	if err := json.Unmarshal(entry["architectures"], &architectures); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(architectures, []string{"SerializedGraphModel"}) {
		t.Errorf("entry architectures = %v", architectures)
	}
	delete(entry, "architectures")
	delete(original, "architectures")
	entryJSON, _ := json.Marshal(entry)
	originalJSON, _ := json.Marshal(original)
	if !bytes.Equal(entryJSON, originalJSON) {
		t.Error("entry config changed fields other than architectures")
	}
	if info.ConfigLayer.Name != "config.json" || info.ConfigLayer.Digest != "sha256:"+graphImportHash(store.blobs["config.json"]) {
		t.Errorf("wrong entry config layer: %+v", info.ConfigLayer)
	}
	for _, asset := range d.Assets {
		if asset.File == "config.json" && graphImportHash(store.blobs["graph-source-config.json"]) != asset.SHA256 {
			t.Error("original config no longer satisfies graph asset binding")
		}
	}
	cfg := info.ModelConfig
	if cfg.ModelFormat != "safetensors" || cfg.Parser != opts.Parser || cfg.Renderer != opts.Renderer || cfg.Requires != "0.20.0" || cfg.ContextLen != d.ContextLength || cfg.EmbedLen != d.HiddenSize {
		t.Errorf("manifest config = %+v", cfg)
	}
	if !slices.Equal(cfg.Capabilities, []string{"completion", "tools", "thinking"}) {
		t.Errorf("capabilities = %v, want text only", cfg.Capabilities)
	}
	if cfg.FileType != "BF16" || info.Class.Kind != SourceFloat || info.Class.Quantize != "" {
		t.Errorf("precision/classification changed: %q %+v", cfg.FileType, info.Class)
	}
}

func TestCreateGraphMetadataUsesDeclaredAssets(t *testing.T) {
	for _, tc := range []struct {
		name, generation string
		declared         bool
	}{
		{name: "undeclared defaults", generation: `{"temperature":0.01}`},
		{name: "undeclared malformed defaults", generation: `not json`},
		{name: "declared defaults", generation: `{"temperature":0.01}`, declared: true},
		{name: "undeclared template"},
		{name: "declared template", declared: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			d.Assets = slices.DeleteFunc(d.Assets, func(f graph.File) bool { return f.File == "generation_config.json" })
			if tc.generation == "" {
				writeGraphImportFile(t, dir, "generation_config.json", []byte(`{}`))
				writeGraphImportFile(t, dir, "tokenizer_config.json", []byte(`{}`))
				for i := range d.Assets {
					if d.Assets[i].File == "tokenizer_config.json" {
						d.Assets[i].SHA256 = graphImportHash([]byte(`{}`))
					}
				}
				// This marker selects a different protocol if the unbound file is read.
				writeGraphImportFile(t, dir, "chat_template.jinja", []byte(`resolved_reasoning_effort preserve_thinking`))
				if tc.declared {
					d.Assets = append(d.Assets, graph.File{File: "chat_template.jinja", SHA256: graphImportHash([]byte(`resolved_reasoning_effort preserve_thinking`))})
				}
			} else {
				writeGraphImportFile(t, dir, "generation_config.json", []byte(tc.generation))
				if tc.declared {
					d.Assets = append(d.Assets, graph.File{File: "generation_config.json", SHA256: graphImportHash([]byte(tc.generation))})
				}
			}
			data, err := graph.Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			writeGraphImportFile(t, dir, "graph.json", data)
			var info ManifestInfo
			err = Create(context.Background(), "graph-model", dir, PipelineOptions{}, newCaptureStore(), func(_ context.Context, _ string, got ManifestInfo) error {
				info = got
				return nil
			}, func(string) {})
			if err != nil {
				t.Fatal(err)
			}
			if tc.declared && tc.generation != "" {
				if len(info.ModelConfig.GenerationDefaults) == 0 {
					t.Fatal("declared generation defaults were dropped")
				}
			} else if len(info.ModelConfig.GenerationDefaults) != 0 {
				t.Fatalf("undeclared defaults leaked: %v", info.ModelConfig.GenerationDefaults)
			}
			wantRenderer := "qwen3.5"
			if tc.declared && tc.generation == "" {
				wantRenderer = "qwen3.8"
			}
			if info.ModelConfig.Renderer != wantRenderer {
				t.Fatalf("undeclared template changed renderer: %s", info.ModelConfig.Renderer)
			}
		})
	}
}

// The graph bytes are deliberately non-executable: these fixtures test CPU
// metadata admission and byte preservation, not native graph replay.
func writeGraphImportFixture(t *testing.T) (string, graph.Descriptor) {
	t.Helper()
	dir := t.TempDir()
	d := graph.Descriptor{
		Version: graph.Version, ArchiveLayout: graph.ArchiveLayout,
		NativeLibrarySHA256: strings.Repeat("a", 64),
		ContextLength:       512, HiddenSize: 4, VocabSize: 8,
		Weights: []graph.Weight{
			{Name: "embedding", Tensor: "model.embed_tokens.weight", Shape: []int{8, 4}, DType: "BF16"},
			{Name: "norm", Tensor: "model.norm.weight", Shape: []int{4}, DType: "BF16"},
			{Name: "tied_head", Tensor: "model.embed_tokens.weight", Shape: []int{8, 4}, DType: "BF16"},
		},
		States: []graph.State{},
		Head: graph.Profile{
			File: "head.mlxfn", QueryLength: 1,
			Inputs:  []graph.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "tied_head"}},
			Outputs: []graph.Port{{Role: "logits", Name: "logits"}},
		},
	}
	for _, q := range []int{1, 4} {
		d.Forward = append(d.Forward, graph.Profile{
			File: fmt.Sprintf("forward-%d.mlxfn", q), QueryLength: q, Shapeless: true,
			Inputs: []graph.Port{
				{Role: "tokens", Name: "tokens"},
				{Role: "positions", Name: "positions"},
				{Role: "weight", Name: "embedding"},
				{Role: "weight", Name: "norm"},
				{Role: "weight", Name: "tied_head"},
			},
			Outputs: []graph.Port{{Role: "hidden", Name: "hidden"}},
		})
	}
	for _, asset := range []struct{ name, data string }{
		{"config.json", `{"architectures":["UnregisteredGraphForCausalLM"],"model_type":"qwen3_5","vision_config":{},"audio_config":{},"max_position_embeddings":9999,"hidden_size":99,"preserved_integer":9007199254740993}`},
		{"tokenizer.json", `{}`},
		{"tokenizer_config.json", `{"chat_template":"{{ messages }}"}`},
		{"generation_config.json", `{"temperature":0.7}`},
		{"model.safetensors.index.json", `{"weight_map":{"model.embed_tokens.weight":"weights.safetensors","model.norm.weight":"weights.safetensors"}}`},
		{"extra.json", `{"bound":true}`},
	} {
		data := []byte(asset.data)
		writeGraphImportFile(t, dir, asset.name, data)
		d.Assets = append(d.Assets, graph.File{File: asset.name, SHA256: graphImportHash(data)})
	}
	for i := range d.Forward {
		data := []byte("CPU-only fixture " + d.Forward[i].File)
		writeGraphImportFile(t, dir, d.Forward[i].File, data)
		d.Forward[i].SHA256 = graphImportHash(data)
	}
	head := []byte("CPU-only fixture head")
	writeGraphImportFile(t, dir, d.Head.File, head)
	d.Head.SHA256 = graphImportHash(head)
	checkpoint := filepath.Join(t.TempDir(), "weights.safetensors")
	createTestSafetensors(t, checkpoint, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 4}, bytes.Repeat([]byte{0x80, 0x3f}, 32)),
		st.NewTensorDataFromBytes("model.norm.weight", "BF16", []int32{4}, bytes.Repeat([]byte{0x00, 0x40}, 4)),
	})
	if err := os.Symlink(checkpoint, filepath.Join(dir, "weights.safetensors")); err != nil {
		t.Fatal(err)
	}
	data, err := graph.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	writeGraphImportFile(t, dir, "graph.json", data)
	if _, err := graph.Admit(dir, d.NativeLibrarySHA256); err != nil {
		t.Fatalf("invalid fixture: %v", err)
	}
	return dir, d
}

func TestCreateGraphRejectsTransforms(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts PipelineOptions
	}{
		{"quantize", PipelineOptions{Quantize: "int4"}},
		{"draft", PipelineOptions{DraftDir: "unused-draft-directory"}},
		{"draft quantize", PipelineOptions{DraftQuantize: "int8"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, _ := writeGraphImportFixture(t)
			store := newCaptureStore()
			published := false
			err := Create(context.Background(), "graph-model", dir, tc.opts, store, func(context.Context, string, ManifestInfo) error {
				published = true
				return nil
			}, func(string) {})
			if err == nil || !strings.Contains(err.Error(), "serialized graph") {
				t.Errorf("Create() = %v, want graph-specific unsupported option error", err)
			}
			if published || len(store.blobs) != 0 {
				t.Errorf("unsupported graph options wrote blobs=%v, published=%v", store.names(), published)
			}
		})
	}
}

func addGraphImportPreparation(t *testing.T, dir string, d *graph.Descriptor) {
	t.Helper()
	data := []byte("CPU-only fixture preparation")
	d.Version = graph.Version
	d.Preparation = &graph.Preparation{
		File: "prepare.mlxfn", SHA256: graphImportHash(data),
		Outputs: []graph.Tensor{{Name: "packed", Shape: []int{8, 4}, DType: "BF16"}},
	}
	for _, w := range d.Weights {
		d.Preparation.Inputs = append(d.Preparation.Inputs, graph.Port{Role: "weight", Name: w.Name})
	}
	for i := range d.Forward {
		d.Forward[i].Inputs = slices.Insert(d.Forward[i].Inputs, 2+len(d.Weights), graph.Port{Role: "prepared", Name: "packed"})
	}
	writeGraphImportFile(t, dir, d.Preparation.File, data)
	encoded, err := graph.Encode(*d)
	if err != nil {
		t.Fatal(err)
	}
	writeGraphImportFile(t, dir, "graph.json", encoded)
}

func TestCreateGraphRejectsInvalidPreparation(t *testing.T) {
	for _, mode := range []string{"missing", "corrupt"} {
		t.Run(mode, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			addGraphImportPreparation(t, dir, &d)
			if _, err := graph.Admit(dir, d.NativeLibrarySHA256); err != nil {
				t.Fatalf("valid preparation fixture: %v", err)
			}
			want := d.Preparation.File
			if mode == "missing" {
				if err := os.Remove(filepath.Join(dir, d.Preparation.File)); err != nil {
					t.Fatal(err)
				}
			} else {
				writeGraphImportFile(t, dir, d.Preparation.File, []byte("corrupt"))
				want = "digest mismatch for " + d.Preparation.File
			}
			store := newCaptureStore()
			err := Create(context.Background(), "graph-model", dir, testPipelineOptions(), store, func(context.Context, string, ManifestInfo) error {
				t.Error("published invalid preparation")
				return nil
			}, func(string) {})
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("Create() = %v, want %q", err, want)
			}
			if len(store.blobs) != 0 {
				t.Errorf("wrote blobs before preparation admission: %v", store.names())
			}
		})
	}
}

func TestCreateGraphRejectsInvalidEntryAssets(t *testing.T) {
	for _, tc := range []struct{ name, file, data, want string }{
		{"reserved asset", "graph-source-config.json", `{}`, "graph-source-config.json"},
		{"null config", "config.json", `null`, "config.json"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			writeGraphImportFile(t, dir, tc.file, []byte(tc.data))
			if tc.file == "config.json" {
				d.Assets[0].SHA256 = graphImportHash([]byte(tc.data))
			} else {
				d.Assets = append(d.Assets, graph.File{File: tc.file, SHA256: graphImportHash([]byte(tc.data))})
			}
			data, err := graph.Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			writeGraphImportFile(t, dir, "graph.json", data)
			store := newCaptureStore()
			err = Create(context.Background(), "graph-model", dir, PipelineOptions{}, store, func(context.Context, string, ManifestInfo) error {
				t.Error("published invalid entry assets")
				return nil
			}, func(string) {})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("Create() = %v, want %q rejection", err, tc.want)
			}
			if len(store.blobs) != 0 {
				t.Errorf("wrote blobs before entry asset validation: %v", store.names())
			}
		})
	}
}

func TestCreateGraphRejectsInvalidPackage(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		mutate     func(*testing.T, string, *graph.Descriptor)
	}{
		{"graph digest", "digest mismatch", func(t *testing.T, dir string, d *graph.Descriptor) {
			writeGraphImportFile(t, dir, d.Head.File, []byte("changed"))
		}},
		{"asset digest", "digest mismatch", func(t *testing.T, dir string, d *graph.Descriptor) {
			writeGraphImportFile(t, dir, "tokenizer.json", []byte(`{"changed":true}`))
		}},
		{"physical shape", "physical tensor mismatch", func(t *testing.T, dir string, d *graph.Descriptor) {
			d.Weights[1].Shape = []int{3}
		}},
		{"native fingerprint", "native library", func(t *testing.T, dir string, d *graph.Descriptor) {
			d.NativeLibrarySHA256 = "invalid"
		}},
		{"missing member", "head.mlxfn", func(t *testing.T, dir string, d *graph.Descriptor) {
			if err := os.Remove(filepath.Join(dir, d.Head.File)); err != nil {
				t.Fatal(err)
			}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			tc.mutate(t, dir, &d)
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			writeGraphImportFile(t, dir, "graph.json", data)
			store := newCaptureStore()
			// Force cannot turn a declared invalid graph into an architecture import.
			err = Create(context.Background(), "graph-model", dir, testPipelineOptions(), store, func(context.Context, string, ManifestInfo) error {
				t.Error("published invalid graph")
				return nil
			}, func(string) {})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("Create() = %v, want %q", err, tc.want)
			}
			if len(store.blobs) != 0 {
				t.Errorf("wrote blobs before graph admission: %v", store.names())
			}
		})
	}
}

func TestCreateGraphDanglingMarkerDoesNotFallThrough(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["Qwen3ForCausalLM"]}`)
	if err := os.Symlink("missing.json", filepath.Join(dir, "graph.json")); err != nil {
		t.Fatal(err)
	}
	err := Create(context.Background(), "graph-model", dir, PipelineOptions{}, newCaptureStore(), func(context.Context, string, ManifestInfo) error {
		t.Fatal("published a graph with a dangling descriptor")
		return nil
	}, func(string) {})
	if err == nil || !strings.Contains(err.Error(), "graph.json") {
		t.Fatalf("Create() = %v, want declared graph rejection", err)
	}
}

func TestCreateGraphDoesNotPublishInterruptedImport(t *testing.T) {
	for _, mode := range []string{"cancel read", "cancel after write", "write error", "source changed", "preparation changed"} {
		t.Run(mode, func(t *testing.T) {
			dir, d := writeGraphImportFixture(t)
			if mode == "preparation changed" {
				addGraphImportPreparation(t, dir, &d)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			storeErr := errors.New("store failed")
			store := blobStoreFunc(func(r io.Reader, mediaType, name string) (LayerInfo, error) {
				if mediaType == manifest.MediaTypeImageTensor {
					switch mode {
					case "cancel read":
						if _, err := r.Read(make([]byte, 1)); err != nil {
							t.Fatal(err)
						}
						cancel()
					case "write error":
						return LayerInfo{}, storeErr
					}
				}
				data, err := io.ReadAll(r)
				if mediaType == manifest.MediaTypeImageTensor {
					switch mode {
					case "cancel after write":
						cancel()
					case "source changed":
						writeGraphImportFile(t, dir, "tokenizer.json", []byte(`{"changed":true}`))
					case "preparation changed":
						writeGraphImportFile(t, dir, d.Preparation.File, []byte("changed"))
					}
				}
				return LayerInfo{Name: name, MediaType: mediaType, Digest: "sha256:" + graphImportHash(data), Size: int64(len(data))}, err
			})
			err := Create(ctx, "graph-model", dir, PipelineOptions{}, store, func(context.Context, string, ManifestInfo) error {
				t.Error("published interrupted graph import")
				return nil
			}, func(string) {})
			switch mode {
			case "cancel read", "cancel after write":
				if !errors.Is(err, context.Canceled) {
					t.Errorf("Create() = %v, want cancellation", err)
				}
			case "write error":
				if !errors.Is(err, storeErr) {
					t.Errorf("Create() = %v, want store error", err)
				}
			case "source changed", "preparation changed":
				if err == nil || !strings.Contains(err.Error(), "changed after admission") {
					t.Errorf("Create() = %v, want changed source rejection", err)
				}
			}
		})
	}
}

func TestCreateGraphCommonManifestWriter(t *testing.T) {
	for _, prepared := range []bool{false, true} {
		t.Run(fmt.Sprint(prepared), func(t *testing.T) {
			testCreateGraphCommonManifestWriter(t, prepared)
		})
	}
}

func testCreateGraphCommonManifestWriter(t *testing.T, prepared bool) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir, d := writeGraphImportFixture(t)
	wantLayers := len(d.Assets) + len(d.Forward) + 4
	if prepared {
		addGraphImportPreparation(t, dir, &d)
		wantLayers++
	}
	writer := NewSafetensorsManifestWriter(SafetensorsManifestOptions{MinVersion: SafetensorsMinOllamaVersion})
	if err := Create(context.Background(), "graph-model", dir, PipelineOptions{}, ManifestBlobStore{}, writer, func(string) {}); err != nil {
		t.Fatal(err)
	}
	m, err := manifest.ParseNamedManifest(model.ParseName("graph-model"))
	if err != nil {
		t.Fatal(err)
	}
	if m.Runner != manifest.RunnerMLX || m.Format != manifest.FormatSafetensors {
		t.Errorf("manifest runner/format = %q/%q", m.Runner, m.Format)
	}
	cfg := readSafetensorsManifestConfig(t, "graph-model")
	if cfg.ModelFormat != "safetensors" || cfg.ContextLen != d.ContextLength || cfg.EmbedLen != d.HiddenSize || cfg.FileType != "BF16" {
		t.Errorf("stored manifest config = %+v", cfg)
	}
	if len(m.Layers) != wantLayers {
		t.Fatalf("stored layers = %d, want %d complete package members", len(m.Layers), wantLayers)
	}
	for _, layer := range m.Layers {
		f, err := layer.Open()
		if err != nil {
			t.Fatalf("manifest member %s is not stored: %v", layer.Name, err)
		}
		data, err := io.ReadAll(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if "sha256:"+graphImportHash(data) != layer.Digest || int64(len(data)) != layer.Size {
			t.Errorf("stored member %s has wrong digest/size", layer.Name)
		}
	}
}

func TestCreateGraphDeduplicatesIdenticalShards(t *testing.T) {
	dir, d := writeGraphImportFixture(t)
	shard, err := os.ReadFile(filepath.Join(dir, "weights.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	writeGraphImportFile(t, dir, "duplicate.safetensors", shard)
	index := []byte(`{"weight_map":{"model.embed_tokens.weight":"weights.safetensors","model.norm.weight":"duplicate.safetensors"}}`)
	writeGraphImportFile(t, dir, "model.safetensors.index.json", index)
	for i := range d.Assets {
		if d.Assets[i].File == "model.safetensors.index.json" {
			d.Assets[i].SHA256 = graphImportHash(index)
		}
	}
	descriptor, err := graph.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	writeGraphImportFile(t, dir, "graph.json", descriptor)
	store := blobStoreFunc(func(r io.Reader, mediaType, name string) (LayerInfo, error) {
		data, err := io.ReadAll(r)
		return LayerInfo{Name: name, MediaType: mediaType, Digest: "sha256:" + graphImportHash(data), Size: int64(len(data))}, err
	})
	err = Create(context.Background(), "graph-model", dir, PipelineOptions{}, store, func(_ context.Context, _ string, info ManifestInfo) error {
		var tensors []LayerInfo
		for _, layer := range info.Layers {
			if layer.MediaType == manifest.MediaTypeImageTensor {
				tensors = append(tensors, layer)
			}
		}
		if len(tensors) != 1 || tensors[0].Digest != "sha256:"+graphImportHash(shard) {
			t.Errorf("tensor layers = %+v, want one unchanged shard", tensors)
		}
		return nil
	}, func(string) {})
	if err != nil {
		t.Fatal(err)
	}
}

func graphImportHash(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }

func writeGraphImportFile(t *testing.T, dir, name string, data []byte) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
		t.Fatal(err)
	}
}
