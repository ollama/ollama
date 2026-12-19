package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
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

func TestListModelsKeepsModelWithUnreadableConfig(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, broken := range []string{"missing", "invalid"} {
		t.Run(broken, func(t *testing.T) {
			setTestHome(t, t.TempDir())
			createListedModelFromKV(t, "healthy", map[string]any{"test.context_length": uint32(1024)}, "")
			name := model.ParseName("broken")
			cfg := makeManifestListConfig(t, manifest.FormatGGUF)
			if err := manifest.WriteManifest(name, cfg, nil); err != nil {
				t.Fatal(err)
			}
			mf, err := manifest.ParseNamedManifest(name)
			if err != nil {
				t.Fatal(err)
			}
			path, err := manifest.BlobsPath(cfg.Digest)
			if err != nil {
				t.Fatal(err)
			}
			if broken == "missing" {
				err = os.Rename(path, path+".missing")
			} else {
				err = os.WriteFile(path, []byte(`{"model_format":"gguf","model_family":[]}`), 0o644)
			}
			if err != nil {
				t.Fatal(err)
			}

			var s Server
			router, err := s.GenerateRoutes()
			if err != nil {
				t.Fatal(err)
			}
			list := func() map[string]api.ListModelResponse {
				t.Helper()
				w := httptest.NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/tags", nil))
				if w.Code != http.StatusOK {
					t.Fatalf("list: %d: %s", w.Code, w.Body.String())
				}
				var resp api.ListResponse
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Fatal(err)
				}
				rows := make(map[string]api.ListModelResponse)
				for _, row := range resp.Models {
					rows[row.Name] = row
				}
				return rows
			}
			rows := list()
			if rows["healthy:latest"].Details.Family != "test" {
				t.Fatalf("healthy model missing details: %+v", rows)
			}
			got, ok := rows["broken:latest"]
			if !ok {
				t.Fatal("GET /api/tags omitted the named manifest with unreadable config")
			}
			if got.Model != "broken:latest" || got.Digest != strings.TrimPrefix(mf.Digest(), "sha256:") || got.Size != mf.Size() || got.ModifiedAt.IsZero() {
				t.Errorf("manifest identity = %+v", got)
			}
			if got.Details.Format != "" || got.Details.Runner != "" || len(got.Capabilities) != 0 {
				t.Errorf("unexpected inferred metadata: %+v", got)
			}

			w := httptest.NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodDelete, "/api/delete", strings.NewReader(`{"model":"broken"}`)))
			if w.Code != http.StatusOK {
				t.Fatalf("delete: %d: %s", w.Code, w.Body.String())
			}
			if rows := list(); len(rows) != 1 || rows["healthy:latest"].Name == "" {
				t.Errorf("models after delete: %+v", rows)
			}
		})
	}
}

func createListedModelFromKV(t *testing.T, name string, kv map[string]any, tmpl string) {
	t.Helper()
	_, digest := createBinFile(t, kv, nil)
	createModelFromBlob(t, name, digest, tmpl)
}
