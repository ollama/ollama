package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/create"
	st "github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/parser"
	"github.com/ollama/ollama/types/model"
)

func TestModelfileConfig(t *testing.T) {
	// Test that modelfileConfig struct works as expected
	config := &modelfileConfig{
		Template: "{{ .Prompt }}",
		System:   "You are a helpful assistant.",
		Licenses: []string{"MIT"},
		Parser:   "qwen3",
		Renderer: "qwen3",
	}

	if config.Template != "{{ .Prompt }}" {
		t.Errorf("Template = %q, want %q", config.Template, "{{ .Prompt }}")
	}
	if config.System != "You are a helpful assistant." {
		t.Errorf("System = %q, want %q", config.System, "You are a helpful assistant.")
	}
	if !slices.Equal(config.Licenses, []string{"MIT"}) {
		t.Errorf("Licenses = %q, want %q", config.Licenses, []string{"MIT"})
	}
	if config.Parser != "qwen3" {
		t.Errorf("Parser = %q, want %q", config.Parser, "qwen3")
	}
	if config.Renderer != "qwen3" {
		t.Errorf("Renderer = %q, want %q", config.Renderer, "qwen3")
	}
}

func TestConfigFromModelfile(t *testing.T) {
	modelfile, err := parser.ParseFile(strings.NewReader(`
FROM ./model
DRAFT ./assistant
TEMPLATE {{ .Prompt }}
REQUIRES 0.20.0
LICENSE MIT
LICENSE Apache-2.0
MESSAGE user Hello
PARAMETER temperature 0.7
PARAMETER stop USER:
PARAMETER stop ASSISTANT:
`))
	if err != nil {
		t.Fatal(err)
	}

	modelDir, mfConfig, err := configFromModelfile(modelfile)
	if err != nil {
		t.Fatal(err)
	}

	if modelDir != "./model" {
		t.Fatalf("modelDir = %q, want %q", modelDir, "./model")
	}

	if mfConfig.Template != "{{ .Prompt }}" {
		t.Fatalf("Template = %q, want %q", mfConfig.Template, "{{ .Prompt }}")
	}

	if mfConfig.Draft != "./assistant" {
		t.Fatalf("Draft = %q, want %q", mfConfig.Draft, "./assistant")
	}

	if mfConfig.Requires != "0.20.0" {
		t.Fatalf("Requires = %q, want %q", mfConfig.Requires, "0.20.0")
	}
	if !slices.Equal(mfConfig.Licenses, []string{"MIT", "Apache-2.0"}) {
		t.Fatalf("Licenses = %v, want both licenses", mfConfig.Licenses)
	}
	if len(mfConfig.Messages) != 1 || mfConfig.Messages[0].Role != "user" || mfConfig.Messages[0].Content != "Hello" {
		t.Fatalf("Messages = %#v, want one user message", mfConfig.Messages)
	}

	if got := mfConfig.Parameters["temperature"]; got != float32(0.7) {
		t.Fatalf("temperature = %#v, want %v", got, float32(0.7))
	}

	if got := mfConfig.Parameters["stop"]; got == nil || len(got.([]string)) != 2 {
		t.Fatalf("unexpected stop params: %#v", got)
	}
}

func TestConfigFromModelfileMatchesCreateRequestMetadata(t *testing.T) {
	modelfile, err := parser.ParseFile(strings.NewReader(`
FROM missing-model
TEMPLATE {{ .Prompt }}
SYSTEM system prompt
LICENSE MIT
LICENSE Apache-2.0
PARSER test-parser
RENDERER test-renderer
CAPABILITY decision
CAPABILITY tools
REQUIRES 0.20.0
MESSAGE user Hello
PARAMETER temperature 0.7
PARAMETER stop USER:
PARAMETER stop ASSISTANT:
`))
	if err != nil {
		t.Fatal(err)
	}

	modelDir, got, err := configFromModelfile(modelfile)
	if err != nil {
		t.Fatal(err)
	}
	req, err := modelfile.CreateRequest(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	licenses, ok := req.License.([]string)
	if !ok {
		t.Fatalf("CreateRequest license = %#v, want []string", req.License)
	}
	want := &modelfileConfig{
		Template:     req.Template,
		System:       req.System,
		Licenses:     licenses,
		Parser:       req.Parser,
		Renderer:     req.Renderer,
		Requires:     req.Requires,
		Parameters:   req.Parameters,
		Messages:     req.Messages,
		Capabilities: req.Capabilities,
	}
	if modelDir != req.From {
		t.Fatalf("model source = %q, want %q", modelDir, req.From)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("Modelfile metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestConfigFromModelfileRejectsUnknownCapability(t *testing.T) {
	for _, capability := range []string{"", "system-one", "decision tools"} {
		mf := &parser.Modelfile{Commands: []parser.Command{{Name: "capability", Args: capability}}}
		if _, _, err := configFromModelfile(mf); err == nil || !strings.Contains(err.Error(), "unknown capability") {
			t.Fatalf("capability %q: got %v, want unknown capability", capability, err)
		}
	}
}

func TestConfigFromModelfilePreservesRequiresBelowSafetensorsMinimum(t *testing.T) {
	modelfile, err := parser.ParseFile(strings.NewReader(`
FROM ./model
REQUIRES 0.14.0
`))
	if err != nil {
		t.Fatal(err)
	}

	_, config, err := configFromModelfile(modelfile)
	if err != nil {
		t.Fatal(err)
	}
	if config.Requires != "0.14.0" {
		t.Fatalf("Requires = %q, want 0.14.0", config.Requires)
	}
}

func TestConfigFromModelfile_RequiresInvalidSemver(t *testing.T) {
	modelfile, err := parser.ParseFile(strings.NewReader(`
FROM ./model
REQUIRES not-a-version
`))
	if err != nil {
		t.Fatal(err)
	}

	_, _, err = configFromModelfile(modelfile)
	if err == nil {
		t.Fatal("expected error for invalid semver, got nil")
	}
	if !strings.Contains(err.Error(), "valid semver") {
		t.Fatalf("error = %v, want semver error", err)
	}
}

func TestModelfileConfig_Empty(t *testing.T) {
	config := &modelfileConfig{}

	if config.Template != "" {
		t.Errorf("Template should be empty, got %q", config.Template)
	}
	if config.System != "" {
		t.Errorf("System should be empty, got %q", config.System)
	}
	if len(config.Licenses) != 0 {
		t.Errorf("Licenses should be empty, got %q", config.Licenses)
	}
	if config.Parser != "" {
		t.Errorf("Parser should be empty, got %q", config.Parser)
	}
	if config.Renderer != "" {
		t.Errorf("Renderer should be empty, got %q", config.Renderer)
	}
}

func TestModelfileConfig_PartialFields(t *testing.T) {
	// Test config with only some fields set
	config := &modelfileConfig{
		Template: "{{ .Prompt }}",
		// System and License intentionally empty
	}

	if config.Template == "" {
		t.Error("Template should not be empty")
	}
	if config.System != "" {
		t.Error("System should be empty")
	}
	if len(config.Licenses) != 0 {
		t.Error("License should be empty")
	}
	if config.Parser != "" {
		t.Error("Parser should be empty")
	}
	if config.Renderer != "" {
		t.Error("Renderer should be empty")
	}
}

func TestMinOllamaVersion(t *testing.T) {
	// Verify the minimum version constant is set
	if create.SafetensorsMinOllamaVersion == "" {
		t.Error("SafetensorsMinOllamaVersion should not be empty")
	}
	if create.SafetensorsMinOllamaVersion != "0.19.0" {
		t.Errorf("SafetensorsMinOllamaVersion = %q, want %q", create.SafetensorsMinOllamaVersion, "0.19.0")
	}
}

func TestCreateModel_InvalidDir(t *testing.T) {
	// Test that createModel returns error for invalid directory
	err := createModel(context.Background(), createOptions{
		ModelName: "test-model",
		ModelDir:  "/nonexistent/path",
	}, nil)
	if err == nil {
		t.Error("expected error for nonexistent directory, got nil")
	}
}

func TestCreateModel_NotSafetensorsDir(t *testing.T) {
	// Test that createModel returns error for directory without safetensors
	dir := t.TempDir()

	err := createModel(context.Background(), createOptions{
		ModelName: "test-model",
		ModelDir:  dir,
	}, nil)
	if err == nil {
		t.Error("expected error for empty directory, got nil")
	}
}

func TestConfigFromModelfileRejectsAdapters(t *testing.T) {
	modelfile, err := parser.ParseFile(strings.NewReader("FROM ./model\nADAPTER ./adapter.gguf\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := configFromModelfile(modelfile); !errors.Is(err, errAdaptersUnsupported) {
		t.Fatalf("configFromModelfile() error = %v, want %v", err, errAdaptersUnsupported)
	}
}

func TestCreateRejectsSameSafetensorsModelAndDraftSource(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	type draftSource struct {
		name string
		path string
	}
	draftSources := []draftSource{{name: "same path", path: dir}}
	alias := filepath.Join(t.TempDir(), "model-alias")
	if err := os.Symlink(dir, alias); err != nil {
		t.Logf("symlink alias unavailable: %v", err)
	} else {
		draftSources = append(draftSources, draftSource{name: "symlink alias", path: alias})
	}
	for _, source := range draftSources {
		t.Run(source.name, func(t *testing.T) {
			opts := createOptions{
				ModelDir: dir,
				Modelfile: &modelfileConfig{
					Draft: source.path,
				},
			}
			for _, tt := range []struct {
				name   string
				create func() error
			}{
				{name: "local", create: func() error { return createModel(t.Context(), opts, nil) }},
				{name: "remote", create: func() error { return createModelRemote(t.Context(), nil, opts, nil) }},
			} {
				t.Run(tt.name, func(t *testing.T) {
					err := tt.create()
					if err == nil || !strings.Contains(err.Error(), "DRAFT must not reference the same local path as FROM") {
						t.Fatalf("error = %v, want matching source rejection", err)
					}
				})
			}
		})
	}
}

func TestCreateModel_DraftQuantizeRequiresDraft(t *testing.T) {
	err := createModel(context.Background(), createOptions{
		ModelName:     "test-model",
		ModelDir:      t.TempDir(),
		DraftQuantize: "mxfp8",
	}, nil)
	if err == nil || !strings.Contains(err.Error(), "--draft-quantize requires a DRAFT model") {
		t.Fatalf("error = %v, want draft-quantize requires DRAFT", err)
	}
}

func TestCreateModelCanceledContext(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"architectures":["Qwen3ForCausalLM"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), nil, 0o644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := createModel(ctx, createOptions{
		ModelName: "test-model",
		ModelDir:  dir,
	}, nil)
	if err != context.Canceled {
		t.Fatalf("createModel() error = %v, want context.Canceled", err)
	}
}

func TestCreateOptions(t *testing.T) {
	opts := createOptions{
		ModelName:     "my-model",
		ModelDir:      "/path/to/model",
		Quantize:      "fp8",
		DraftQuantize: "mxfp8",
		Modelfile: &modelfileConfig{
			Template: "test",
			System:   "system",
			Licenses: []string{"MIT"},
			Parser:   "qwen3-thinking",
			Renderer: "qwen3",
			Parameters: map[string]any{
				"temperature": float32(0.7),
			},
		},
	}

	if opts.ModelName != "my-model" {
		t.Errorf("ModelName = %q, want %q", opts.ModelName, "my-model")
	}
	if opts.ModelDir != "/path/to/model" {
		t.Errorf("ModelDir = %q, want %q", opts.ModelDir, "/path/to/model")
	}
	if opts.Quantize != "fp8" {
		t.Errorf("Quantize = %q, want %q", opts.Quantize, "fp8")
	}
	if opts.DraftQuantize != "mxfp8" {
		t.Errorf("DraftQuantize = %q, want %q", opts.DraftQuantize, "mxfp8")
	}
	if opts.Modelfile == nil {
		t.Error("Modelfile should not be nil")
	}
	if opts.Modelfile.Template != "test" {
		t.Errorf("Modelfile.Template = %q, want %q", opts.Modelfile.Template, "test")
	}
	if opts.Modelfile.Parser != "qwen3-thinking" {
		t.Errorf("Modelfile.Parser = %q, want %q", opts.Modelfile.Parser, "qwen3-thinking")
	}
	if opts.Modelfile.Renderer != "qwen3" {
		t.Errorf("Modelfile.Renderer = %q, want %q", opts.Modelfile.Renderer, "qwen3")
	}
	if opts.Modelfile.Parameters["temperature"] != float32(0.7) {
		t.Errorf("Modelfile.Parameters[temperature] = %v, want %v", opts.Modelfile.Parameters["temperature"], float32(0.7))
	}
}

func TestCreateOptions_Defaults(t *testing.T) {
	opts := createOptions{
		ModelName: "test",
		ModelDir:  "/tmp",
	}

	// Quantize should default to empty
	if opts.Quantize != "" {
		t.Errorf("Quantize should be empty by default, got %q", opts.Quantize)
	}
	if opts.DraftQuantize != "" {
		t.Errorf("DraftQuantize should be empty by default, got %q", opts.DraftQuantize)
	}

	// Modelfile should default to nil
	if opts.Modelfile != nil {
		t.Error("Modelfile should be nil by default")
	}
}

func TestNewManifestWriter_PopulatesFileTypeFromEffectiveQuantize(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	opts := createOptions{
		ModelName: "test-quantized",
		ModelDir:  t.TempDir(),
		Modelfile: &modelfileConfig{Capabilities: []string{"decision", "completion", "decision"}},
	}

	writer := newManifestWriter(opts)
	if err := writer(context.Background(), opts.ModelName, create.ManifestInfo{ModelConfig: model.ConfigV2{
		Capabilities: []string{"completion"},
		Parser:       "qwen3",
		Renderer:     "qwen3",
	}, Class: create.Classification{Quantize: "mxfp8"}}); err != nil {
		t.Fatalf("newManifestWriter() error = %v", err)
	}

	name := model.ParseName(opts.ModelName)
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatalf("ParseNamedManifest() error = %v", err)
	}

	configPath, err := manifest.BlobsPath(mf.Config.Digest)
	if err != nil {
		t.Fatalf("BlobsPath() error = %v", err)
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("ReadFile() error = %v", err)
	}

	var cfg model.ConfigV2
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("Unmarshal() error = %v", err)
	}

	if cfg.FileType != "mxfp8" {
		t.Fatalf("FileType = %q, want %q", cfg.FileType, "mxfp8")
	}
	if want := []string{"completion", "decision"}; !slices.Equal(cfg.Capabilities, want) {
		t.Fatalf("Capabilities = %v, want %v", cfg.Capabilities, want)
	}
}

func TestNewManifestWriterPreservesMultipleLicenses(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	opts := createOptions{
		ModelName: "test-licenses",
		ModelDir:  t.TempDir(),
		Modelfile: &modelfileConfig{
			Licenses: []string{"MIT", "Apache-2.0"},
		},
	}
	writer := newManifestWriter(opts)
	if err := writer(context.Background(), opts.ModelName, create.ManifestInfo{ModelConfig: model.ConfigV2{Capabilities: []string{"completion"}}}); err != nil {
		t.Fatal(err)
	}

	mf, err := manifest.ParseNamedManifest(model.ParseName(opts.ModelName))
	if err != nil {
		t.Fatal(err)
	}
	var licenses []string
	for _, layer := range mf.Layers {
		if layer.MediaType != "application/vnd.ollama.image.license" {
			continue
		}
		f, err := layer.Open()
		if err != nil {
			t.Fatal(err)
		}
		data, readErr := io.ReadAll(f)
		closeErr := f.Close()
		if readErr != nil {
			t.Fatal(readErr)
		}
		if closeErr != nil {
			t.Fatal(closeErr)
		}
		licenses = append(licenses, string(data))
	}
	if !slices.Equal(licenses, []string{"MIT", "Apache-2.0"}) {
		t.Fatalf("licenses = %v, want both licenses", licenses)
	}
}

func TestNewManifestWriter_PopulatesDraftMetadata(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	draftDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(draftDir, "config.json"), []byte(`{"architectures":["DFlashDraftModel"],"model_type":"qwen3"}`), 0o644); err != nil {
		t.Fatalf("WriteFile() error = %v", err)
	}

	opts := createOptions{
		ModelName: "test-draft",
		ModelDir:  t.TempDir(),
		Modelfile: &modelfileConfig{Draft: draftDir},
	}

	writer := newManifestWriter(opts)
	if err := writer(context.Background(), opts.ModelName, create.ManifestInfo{ModelConfig: model.ConfigV2{
		Capabilities: []string{"completion"},
		Parser:       "gemma4",
		Renderer:     "gemma4",
	}}); err != nil {
		t.Fatalf("newManifestWriter() error = %v", err)
	}

	name := model.ParseName(opts.ModelName)
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatalf("ParseNamedManifest() error = %v", err)
	}

	configPath, err := manifest.BlobsPath(mf.Config.Digest)
	if err != nil {
		t.Fatalf("BlobsPath() error = %v", err)
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("ReadFile() error = %v", err)
	}

	var cfg model.ConfigV2
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("Unmarshal() error = %v", err)
	}
	if cfg.Draft == nil {
		t.Fatal("Draft metadata missing")
	}
	if cfg.Draft.TensorPrefix != "draft." || cfg.Draft.Config != "draft/config.json" {
		t.Fatalf("Draft = %#v, want draft prefix/config", cfg.Draft)
	}
	if cfg.Draft.Architecture != "DFlashDraftModel" {
		t.Fatalf("Draft architecture = %q, want DFlashDraftModel", cfg.Draft.Architecture)
	}
}

func TestCreateModelFromBaseReplacesDraftLayers(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	newLayer := func(mediaType, name, content string) manifest.Layer {
		t.Helper()
		layer, err := manifest.NewLayer(strings.NewReader(content), mediaType)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		return layer
	}

	baseName := model.ParseName("base-with-draft:latest")
	config := newLayer("application/vnd.docker.container.image.v1+json", "", `{"model_format":"safetensors","capabilities":["completion"]}`)
	baseLayers := []manifest.Layer{
		newLayer(manifest.MediaTypeImageTensor, "model.embed_tokens.weight", "base"),
		newLayer("application/vnd.ollama.image.json", "config.json", `{}`),
		newLayer(manifest.MediaTypeImageTensor, "draft.model.embed_tokens.weight", "old tensor draft"),
		newLayer("application/vnd.ollama.image.json", "draft/config.json", "old config draft"),
		newLayer(manifest.MediaTypeImageDraft, "", "old GGUF draft"),
		newLayer(manifest.MediaTypeImageTensor, "drafting.weight", "not a draft"),
	}
	if err := manifest.WriteManifest(baseName, config, baseLayers); err != nil {
		t.Fatal(err)
	}

	draftDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(draftDir, "config.json"), []byte(`{"architectures":["DFlashDraftModel"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	newDraft := newLayer(manifest.MediaTypeImageTensor, "draft.model.embed_tokens.weight", "new tensor draft")
	draftLayers := []create.LayerInfo{{
		Digest: newDraft.Digest, Size: newDraft.Size, MediaType: newDraft.MediaType, Name: newDraft.Name,
	}}
	opts := createOptions{
		ModelName: "base-with-replaced-draft:latest",
		ModelDir:  baseName.String(),
		Modelfile: &modelfileConfig{Draft: draftDir},
	}
	if err := createModelFromBaseWithDraft(t.Context(), opts, draftLayers, func(string) {}); err != nil {
		t.Fatal(err)
	}

	got, err := manifest.ParseNamedManifest(model.ParseName(opts.ModelName))
	if err != nil {
		t.Fatal(err)
	}
	seen := make(map[string]int)
	for _, layer := range got.Layers {
		seen[layer.Digest]++
	}
	for _, old := range baseLayers[2:5] {
		if seen[old.Digest] != 0 {
			t.Errorf("stale draft layer %q was retained", old.Name)
		}
	}
	if seen[newDraft.Digest] != 1 {
		t.Errorf("new draft layer count = %d, want 1", seen[newDraft.Digest])
	}
	if seen[baseLayers[0].Digest] != 1 || seen[baseLayers[5].Digest] != 1 {
		t.Errorf("non-draft layers were not preserved")
	}
}

func writeTestSafetensorsDir(t *testing.T, configJSON string, tensors []*st.TensorData) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(configJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(st.BuildPackedSafetensorsReader(tensors))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func listBlobNames(t *testing.T) []string {
	t.Helper()
	blobsDir, err := manifest.BlobsPath("")
	if err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(blobsDir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	slices.Sort(names)
	return names
}

func TestCreateModelPrunesReplacedBlobs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	const cfgJSON = `{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}`
	sharedWeights := make([]byte, 8*8*2)
	oldWeights := make([]byte, 8*8*2)
	oldWeights[0] = 1
	newWeights := make([]byte, 8*8*2)
	newWeights[0] = 2

	dir1 := writeTestSafetensorsDir(t, cfgJSON, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, oldWeights),
		st.NewTensorDataFromBytes("lm_head.weight", "BF16", []int32{8, 8}, sharedWeights),
	})
	dir2 := writeTestSafetensorsDir(t, cfgJSON, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, newWeights),
		st.NewTensorDataFromBytes("lm_head.weight", "BF16", []int32{8, 8}, sharedWeights),
	})

	if err := createModel(t.Context(), createOptions{
		ModelName: "recreate-target",
		ModelDir:  dir1,
		Force:     true,
	}, nil); err != nil {
		t.Fatalf("first createModel() error = %v", err)
	}
	oldDigests, err := manifest.ReferencedBlobDigestsForName(model.ParseName("recreate-target"))
	if err != nil {
		t.Fatal(err)
	}

	// Create another model sharing lm_head and config.json so only recreate-target's
	// unique blobs should be pruned when recreate-target is replaced.
	sharedOnlyDir := writeTestSafetensorsDir(t, cfgJSON, []*st.TensorData{
		st.NewTensorDataFromBytes("lm_head.weight", "BF16", []int32{8, 8}, sharedWeights),
	})
	if err := createModel(t.Context(), createOptions{
		ModelName: "other-model",
		ModelDir:  sharedOnlyDir,
		Force:     true,
	}, nil); err != nil {
		t.Fatalf("createModel(other-model) error = %v", err)
	}
	otherDigests, err := manifest.ReferencedBlobDigestsForName(model.ParseName("other-model"))
	if err != nil {
		t.Fatal(err)
	}

	// Re-create recreate-target with dir2; old unique blobs must be pruned.
	if err := createModel(t.Context(), createOptions{
		ModelName: "recreate-target",
		ModelDir:  dir2,
		Force:     true,
	}, nil); err != nil {
		t.Fatalf("second createModel() error = %v", err)
	}
	newDigests, err := manifest.ReferencedBlobDigestsForName(model.ParseName("recreate-target"))
	if err != nil {
		t.Fatal(err)
	}

	retained := make(map[string]bool)
	for _, d := range append(slices.Clone(newDigests), otherDigests...) {
		retained[d] = true
	}

	prunedCount := 0
	for _, d := range oldDigests {
		blobPath, err := manifest.BlobsPath(d)
		if err != nil {
			t.Fatal(err)
		}
		_, statErr := os.Stat(blobPath)
		if retained[d] {
			if statErr != nil {
				t.Errorf("retained blob %s missing after recreate: %v", d, statErr)
			}
		} else {
			if !errors.Is(statErr, os.ErrNotExist) {
				t.Errorf("replaced unreferenced blob %s still exists after recreate", d)
			} else {
				prunedCount++
			}
		}
	}
	if prunedCount == 0 {
		t.Fatal("expected at least one replaced blob to be pruned")
	}
}

func TestCreateModelFailurePrunesNewBlobsOnly(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	const cfgJSON = `{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}`
	// Pre-create config.json blob as an existing unreferenced blob on disk;
	// a failed create must NOT delete blobs that already existed before it ran.
	preexisting, err := manifest.NewLayer(strings.NewReader(cfgJSON), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	beforeBlobs := listBlobNames(t)

	w1 := make([]byte, 8*8*2)
	w1[0] = 3
	w2 := make([]byte, 8*8*2)
	w2[0] = 4
	dir := writeTestSafetensorsDir(t, cfgJSON, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, w1),
		st.NewTensorDataFromBytes("lm_head.weight", "BF16", []int32{8, 8}, w2),
	})

	err = createModel(t.Context(), createOptions{
		ModelName: "failed-create",
		ModelDir:  dir,
		Force:     true,
		Modelfile: &modelfileConfig{Template: "{{ .Broken"},
	}, nil)
	if !errors.Is(err, create.ErrBadTemplate) {
		t.Fatalf("createModel() error = %v, want %v", err, create.ErrBadTemplate)
	}

	afterBlobs := listBlobNames(t)
	if !slices.Equal(afterBlobs, beforeBlobs) {
		t.Fatalf("blobs after failed create = %v, want %v (preexisting %s)", afterBlobs, beforeBlobs, preexisting.Digest)
	}
}

func TestCreateModelBaseWithDraftFailurePrunesNewBlobs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	const baseCfg = `{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}`
	baseDir := writeTestSafetensorsDir(t, baseCfg, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, make([]byte, 8*8*2)),
	})
	if err := createModel(t.Context(), createOptions{
		ModelName: "base-for-draft",
		ModelDir:  baseDir,
		Force:     true,
	}, nil); err != nil {
		t.Fatalf("create base model error = %v", err)
	}
	beforeBlobs := listBlobNames(t)

	draftWeights := make([]byte, 8*8*2)
	draftWeights[0] = 9
	draftDir := writeTestSafetensorsDir(t, `{"architectures":["DFlashDraftModel"],"model_type":"qwen3"}`, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, draftWeights),
	})

	err := createModel(t.Context(), createOptions{
		ModelName: "base-with-failed-draft",
		ModelDir:  "base-for-draft",
		Force:     true,
		Modelfile: &modelfileConfig{
			Draft:    draftDir,
			Template: "{{ .Broken",
		},
	}, nil)
	if !errors.Is(err, create.ErrBadTemplate) {
		t.Fatalf("createModel() error = %v, want %v", err, create.ErrBadTemplate)
	}

	if afterBlobs := listBlobNames(t); !slices.Equal(afterBlobs, beforeBlobs) {
		t.Fatalf("blobs after failed draft create = %v, want %v", afterBlobs, beforeBlobs)
	}
}

func TestCreateModelRespectsNoPrune(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_NOPRUNE", "1")

	const cfgJSON = `{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}`
	w1 := make([]byte, 8*8*2)
	w1[0] = 5
	w2 := make([]byte, 8*8*2)
	w2[0] = 6
	dir1 := writeTestSafetensorsDir(t, cfgJSON, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, w1),
	})
	dir2 := writeTestSafetensorsDir(t, cfgJSON, []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{8, 8}, w2),
	})

	// 1. Failed create with OLLAMA_NOPRUNE=1 leaves newly created blobs on disk.
	err := createModel(t.Context(), createOptions{
		ModelName: "noprune-failed",
		ModelDir:  dir1,
		Force:     true,
		Modelfile: &modelfileConfig{Template: "{{ .Broken"},
	}, nil)
	if !errors.Is(err, create.ErrBadTemplate) {
		t.Fatalf("failed createModel() error = %v, want %v", err, create.ErrBadTemplate)
	}
	if len(listBlobNames(t)) == 0 {
		t.Fatal("expected blobs to remain on failure when OLLAMA_NOPRUNE=1")
	}

	// 2. Replacement create with OLLAMA_NOPRUNE=1 leaves replaced model blobs on disk.
	if err := createModel(t.Context(), createOptions{
		ModelName: "noprune-replace",
		ModelDir:  dir1,
		Force:     true,
	}, nil); err != nil {
		t.Fatalf("first createModel() error = %v", err)
	}
	oldDigests, err := manifest.ReferencedBlobDigestsForName(model.ParseName("noprune-replace"))
	if err != nil {
		t.Fatal(err)
	}
	if err := createModel(t.Context(), createOptions{
		ModelName: "noprune-replace",
		ModelDir:  dir2,
		Force:     true,
	}, nil); err != nil {
		t.Fatalf("second createModel() error = %v", err)
	}
	for _, d := range oldDigests {
		blobPath, err := manifest.BlobsPath(d)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(blobPath); err != nil {
			t.Errorf("replaced blob %s was pruned despite OLLAMA_NOPRUNE=1: %v", d, err)
		}
	}
}
