package server

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func listedModel(t *testing.T, name string) api.ListModelResponse {
	t.Helper()
	models, err := listModels(context.Background())
	if err != nil {
		t.Fatalf("listModels failed: %v", err)
	}
	for _, m := range models {
		if m.Name == name {
			return m
		}
	}
	t.Fatalf("%s not listed; got %v", name, models)
	return api.ListModelResponse{}
}

func TestListModelsDescribesModel(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "list-describe", map[string]any{
		"test.context_length":   uint32(4096),
		"test.embedding_length": uint32(384),
	}, "{{ .prompt }}{{ if .tools }}{{ .tools }}{{ end }}{{ if .suffix }}{{ .suffix }}{{ end }}")

	got := listedModel(t, "list-describe:latest")

	if got.Model != "list-describe:latest" {
		t.Errorf("model = %q", got.Model)
	}
	if got.Digest == "" || got.Size == 0 {
		t.Errorf("digest = %q size = %d, want both set", got.Digest, got.Size)
	}
	if got.Details.Family != "test" || got.Details.Format != "gguf" {
		t.Errorf("details = %+v, want gguf/test", got.Details)
	}
	if got.Details.ContextLength != 4096 {
		t.Errorf("context length = %d, want 4096", got.Details.ContextLength)
	}
	if got.Details.EmbeddingLength != 384 {
		t.Errorf("embedding length = %d, want 384", got.Details.EmbeddingLength)
	}
	// The test GGUF has no general.file_type; the list must not guess F32
	// (FileType 0) from a missing key.
	if !isUnknownQuantization(got.Details.QuantizationLevel) {
		t.Errorf("quantization = %q, want unknown (no general.file_type in GGUF)", got.Details.QuantizationLevel)
	}
	for _, capability := range []model.Capability{model.CapabilityCompletion, model.CapabilityTools, model.CapabilityInsert} {
		if !slices.Contains(got.Capabilities, capability) {
			t.Errorf("capabilities = %v, want %s", got.Capabilities, capability)
		}
	}
}

func TestDescribeModelUsesSelectedManifest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("moving-tag")
	child := model.ParseName("child")
	cfg, err := manifest.NewLayer(strings.NewReader(`{"model_format":"gguf","capabilities":["embedding"]}`), manifest.MediaTypeImageConfig)
	if err != nil {
		t.Fatal(err)
	}
	// A known list entry keeps the model visible even if this version of
	// Ollama doesn't recognize the runner declared by the child.
	if err := manifest.WriteManifestWithMetadata(child, cfg, nil, "future-runner", manifest.FormatGGUF); err != nil {
		t.Fatal(err)
	}
	selected, err := manifest.ParseNamedManifest(child)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := manifest.NewManifestReference(selected.BlobDigest(), manifest.RunnerLlamaCPP, manifest.FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manifest.WriteManifestList(name, []manifest.Manifest{ref}); err != nil {
		t.Fatal(err)
	}
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}

	// Retagging after enumeration must not mix the new model with the old digest.
	next := makeManifestListConfig(t, manifest.FormatSafetensors)
	if err := manifest.WriteManifestWithMetadata(name, next, nil, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
		t.Fatal(err)
	}
	got, err := describeModelFromManifest(name, mf)
	if err != nil {
		t.Fatal(err)
	}
	if got.Digest != selected.Digest() || got.Details.Format != manifest.FormatGGUF ||
		got.Details.Runner != ref.Runner || !slices.Contains(got.Capabilities, model.CapabilityEmbedding) {
		t.Fatalf("expected original GGUF child %s, got %+v", selected.Digest(), got)
	}
	if current := listedModel(t, "moving-tag:latest"); current.Details.Runner != manifest.RunnerMLX {
		t.Fatalf("next listing did not pick up replacement: %+v", current)
	}
}

// Listing reads the manifests every time, so a model created or deleted after
// the last call shows up without anything needing to be told about it.
func TestListModelsFollowsManifestChanges(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "list-follow-a", map[string]any{"test.context_length": uint32(1024)}, "")

	listedModel(t, "list-follow-a:latest")

	createListedModelFromKV(t, "list-follow-b", map[string]any{"test.context_length": uint32(2048)}, "")
	listedModel(t, "list-follow-a:latest")
	listedModel(t, "list-follow-b:latest")

	deleteModelNamed(t, "list-follow-a")

	models, err := listModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(models))
	for _, m := range models {
		names = append(names, m.Name)
	}
	if slices.Contains(names, "list-follow-a:latest") || !slices.Contains(names, "list-follow-b:latest") {
		t.Fatalf("names after delete = %v, want only list-follow-b", names)
	}
}

func TestCapabilitiesExposeNemotronSafetensorsVision(t *testing.T) {
	caps := []model.Capability{
		model.CapabilityCompletion,
		model.CapabilityTools,
		model.CapabilityThinking,
		model.CapabilityVision,
		model.CapabilityAudio,
	}
	got := (&Model{Config: model.ConfigV2{
		ModelFormat: "safetensors",
		Renderer:    "nemotron-3-nano",
		Parser:      "nemotron-3-nano",
	}}).filterUnsupportedCapabilities(caps, "")

	for _, capability := range []model.Capability{
		model.CapabilityCompletion,
		model.CapabilityTools,
		model.CapabilityThinking,
		model.CapabilityVision,
	} {
		if !slices.Contains(got, capability) {
			t.Errorf("capabilities = %v, want %s", got, capability)
		}
	}
	if slices.Contains(got, model.CapabilityAudio) {
		t.Errorf("capabilities = %v, did not expect audio", got)
	}
}

// A model whose layers no longer parse must still be listed: it is the one the
// user most needs to see, in order to remove it.
func TestListModelsKeepsUnloadableModel(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "broken", map[string]any{"test.context_length": uint32(1024)}, "{{ .Prompt }}")

	mf, err := manifest.ParseNamedManifest(model.ParseName("broken"))
	if err != nil {
		t.Fatal(err)
	}
	var corrupted bool
	for _, layer := range mf.Layers {
		if layer.MediaType != "application/vnd.ollama.image.template" {
			continue
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("{{ if }"), 0o644); err != nil {
			t.Fatal(err)
		}
		corrupted = true
	}
	if !corrupted {
		t.Fatal("no template layer to corrupt")
	}
	if _, err := GetModel("broken"); err == nil {
		t.Fatal("model still loads, so the listing is not being asked the question")
	}

	got := listedModel(t, "broken:latest")
	if got.Details.Family != "test" {
		t.Errorf("details = %+v, want the manifest config's family", got.Details)
	}
}

func createListedModelFromKV(t *testing.T, name string, kv map[string]any, tmpl string) {
	t.Helper()
	_, digest := createBinFile(t, kv, nil)
	createModelFromBlob(t, name, digest, tmpl)
}

func BenchmarkListModels(b *testing.B) {
	b.Setenv("OLLAMA_MODELS", b.TempDir())
	config, err := manifest.NewLayer(strings.NewReader(`{"model_format":"safetensors","model_family":"qwen35","capabilities":["completion"]}`), manifest.MediaTypeImageConfig)
	if err != nil {
		b.Fatal(err)
	}

	// Tensor models can have hundreds of layers in a single manifest.
	const tags = 32
	for i := range tags {
		layers := make([]manifest.Layer, 733)
		for j := range layers {
			layers[j] = manifest.Layer{
				MediaType: manifest.MediaTypeImageTensor,
				Digest:    fmt.Sprintf("sha256:%064x", i*len(layers)+j),
				Name:      fmt.Sprintf("language_model.model.layers.%d.mlp.up_proj.weight", j),
				Size:      13271348,
			}
		}
		name := model.ParseName(fmt.Sprintf("model%d:latest", i))
		if err := manifest.WriteManifestWithMetadata(name, config, layers, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
			b.Fatal(err)
		}
	}

	b.ReportAllocs()
	for b.Loop() {
		rows, err := listModels(b.Context())
		if err != nil || len(rows) != tags {
			b.Fatalf("got %d models and error %v, want %d models", len(rows), err, tags)
		}
	}
}
