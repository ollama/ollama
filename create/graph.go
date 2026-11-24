package create

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/model/graph"
)

const mediaTypeImageGraph = "application/vnd.ollama.image.graph"

func createGraph(ctx context.Context, modelName, modelDir string, opts PipelineOptions, store BlobStore, writeManifest ManifestWriter, fn func(string)) error {
	if opts.Quantize != "" || opts.DraftDir != "" || opts.DraftQuantize != "" {
		return fmt.Errorf("serialized graph import does not support quantization or draft models")
	}
	admission, err := admitGraphImport(ctx, modelDir)
	if err != nil {
		return fmt.Errorf("read graph.json: %w", err)
	}
	d := admission.Descriptor
	for _, asset := range d.Assets {
		if asset.File == "graph-source-config.json" {
			return fmt.Errorf("graph-source-config.json is reserved for the original graph config")
		}
	}
	// Infer protocol and sampler settings only from the declared package.
	metadataDir, err := os.MkdirTemp("", "ollama-graph-metadata-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(metadataDir)
	for _, asset := range d.Assets {
		if err := checkContext(ctx); err != nil {
			return err
		}
		data, err := os.ReadFile(filepath.Join(modelDir, asset.File))
		if err != nil {
			return err
		}
		if fmt.Sprintf("%x", sha256.Sum256(data)) != asset.SHA256 {
			return fmt.Errorf("graph metadata changed: %s", asset.File)
		}
		if err := os.WriteFile(filepath.Join(metadataDir, asset.File), data, 0o600); err != nil {
			return err
		}
	}
	cfg, rawConfig, err := readSourceModelConfig(metadataDir)
	if err != nil {
		return err
	}
	modelConfig, err := inferSafetensorsConfig(metadataDir, cfg, opts.Parser, opts.Renderer)
	if err != nil {
		return err
	}
	if opts.Requires != "" {
		modelConfig.Requires, err = validateRequires(opts.Requires)
		if err != nil {
			return err
		}
	}
	modelConfig.Capabilities = slices.DeleteFunc(modelConfig.Capabilities, func(capability string) bool {
		switch capability {
		case "vision", "audio", "embedding", "decision", "speech":
			return true
		default:
			return false
		}
	})
	modelConfig.ContextLen, modelConfig.EmbedLen = d.ContextLength, d.HiddenSize
	inv := Inventory{Tensors: make(map[string]SourceTensor)}
	for _, w := range d.Weights {
		shape := make([]int32, len(w.Shape))
		for i, n := range w.Shape {
			shape[i] = int32(n)
		}
		inv.Tensors[w.Tensor] = SourceTensor{Dtype: w.DType, Shape: shape}
	}
	modelConfig.FileType = sourceFloatFileType(inv)

	// Older runners must reject this package instead of selecting a model author.
	var entry map[string]json.RawMessage
	if err := json.Unmarshal(rawConfig, &entry); err != nil {
		return fmt.Errorf("parse graph source config: %w", err)
	}
	if entry == nil {
		return fmt.Errorf("graph source config.json must be an object")
	}
	entry["architectures"] = json.RawMessage(`["SerializedGraphModel"]`)
	entryConfig, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	if err := admission.Recheck(); err != nil {
		return err
	}
	if err := checkContext(ctx); err != nil {
		return err
	}

	fn(fmt.Sprintf("importing serialized graph %s", modelName))
	configLayer, err := store.WriteBlob(ReaderWithContext(ctx, bytes.NewReader(entryConfig)), mediaTypeImageJSON, "config.json")
	if err != nil {
		return fmt.Errorf("write graph entry config: %w", err)
	}
	layers := []LayerInfo{configLayer}
	files := []struct{ path, mediaType, name string }{{filepath.Join(modelDir, "graph.json"), mediaTypeImageJSON, "graph.json"}}
	for _, asset := range d.Assets {
		name := asset.File
		if name == "config.json" {
			name = "graph-source-config.json"
		}
		files = append(files, struct{ path, mediaType, name string }{filepath.Join(modelDir, asset.File), mediaTypeImageJSON, name})
	}
	for _, f := range d.GraphStorageFiles() {
		files = append(files, struct{ path, mediaType, name string }{admission.GraphPaths[f.File], mediaTypeImageGraph, f.File})
	}
	for _, file := range files {
		layer, err := writeGraphFile(ctx, file.path, file.mediaType, file.name, store)
		if err != nil {
			return err
		}
		if d.GraphContainer != nil && file.name == d.GraphContainer.File && layer.Digest != "sha256:"+d.GraphContainer.SHA256 {
			return fmt.Errorf("graph container digest mismatch: %s", file.name)
		}
		layers = append(layers, layer)
	}

	// Keep physical shards intact: captured operands cannot be transformed.
	paths, digests := map[string]bool{}, map[string]bool{}
	for _, w := range d.Weights {
		path := admission.WeightPaths[w.Name]
		if paths[path] {
			continue
		}
		paths[path] = true
		layer, err := writeGraphFile(ctx, path, manifest.MediaTypeImageTensor, filepath.Base(path), store)
		if err != nil {
			return err
		}
		if !digests[layer.Digest] {
			digests[layer.Digest] = true
			layers = append(layers, layer)
		}
	}
	if err := admission.Recheck(); err != nil {
		return err
	}
	if err := checkContext(ctx); err != nil {
		return err
	}
	fn(fmt.Sprintf("writing manifest for %s", modelName))
	if err := writeManifest(ctx, modelName, ManifestInfo{ModelConfig: modelConfig, ConfigLayer: configLayer, Layers: layers, Class: Classification{Kind: SourceFloat}}); err != nil {
		return fmt.Errorf("write manifest: %w", err)
	}
	fn(fmt.Sprintf("successfully imported %s with %d layers", modelName, len(layers)))
	return nil
}

func writeGraphFile(ctx context.Context, path, mediaType, name string, store BlobStore) (LayerInfo, error) {
	if err := checkContext(ctx); err != nil {
		return LayerInfo{}, err
	}
	f, err := os.Open(path)
	if err != nil {
		return LayerInfo{}, fmt.Errorf("open graph member %s: %w", name, err)
	}
	layer, err := store.WriteBlob(ReaderWithContext(ctx, f), mediaType, name)
	closeErr := f.Close()
	if err != nil {
		return LayerInfo{}, fmt.Errorf("write graph member %s: %w", name, err)
	}
	if closeErr != nil {
		return LayerInfo{}, fmt.Errorf("close graph member %s: %w", name, closeErr)
	}
	return layer, nil
}

func admitGraphImport(ctx context.Context, dir string) (*graph.Admission, error) {
	f, err := os.Open(filepath.Join(dir, "graph.json"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > graph.MaxDescriptorBytes {
		return nil, fmt.Errorf("invalid graph descriptor file/size")
	}
	data, err := io.ReadAll(ReaderWithContext(ctx, io.LimitReader(f, graph.MaxDescriptorBytes+1)))
	if err != nil {
		return nil, err
	}
	if len(data) > graph.MaxDescriptorBytes {
		return nil, fmt.Errorf("graph descriptor exceeds size limit")
	}
	// Import checks the declared fingerprint; the runner checks the loaded library.
	var fingerprint struct {
		NativeLibrarySHA256 string `json:"native_library_sha256"`
	}
	if err := json.Unmarshal(data, &fingerprint); err != nil {
		return nil, err
	}
	return graph.Admit(dir, fingerprint.NativeLibrarySHA256)
}
