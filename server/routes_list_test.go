package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/types/model"
)

func TestList(t *testing.T) {
	gin.SetMode(gin.TestMode)

	t.Setenv("OLLAMA_MODELS", t.TempDir())

	expectNames := []string{
		"mistral:7b-instruct-q4_0",
		"zephyr:7b-beta-q5_K_M",
		"apple/OpenELM:latest",
		"boreas:2b-code-v1.5-q6_K",
		"notus:7b-v1-IQ2_S",
		// TODO: host:port currently fails on windows (#4107)
		// "localhost:5000/library/eurus:700b-v0.5-iq3_XXS",
		"mynamespace/apeliotes:latest",
		"myhost/mynamespace/lips:code",
	}

	var s Server

	for _, n := range expectNames {
		_, digest := createBinFile(t, nil, nil)

		createRequest(t, s.CreateHandler, api.CreateRequest{
			Name:  n,
			Files: map[string]string{"test.gguf": digest},
		})
	}

	w := createRequest(t, s.ListHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("expected status code 200, actual %d", w.Code)
	}

	var resp api.ListResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	if len(resp.Models) != len(expectNames) {
		t.Fatalf("expected %d models, actual %d", len(expectNames), len(resp.Models))
	}

	actualNames := make([]string, len(resp.Models))
	for i, m := range resp.Models {
		actualNames[i] = m.Name
	}

	slices.Sort(actualNames)
	slices.Sort(expectNames)

	if !slices.Equal(actualNames, expectNames) {
		t.Fatalf("expected slices to be equal %v", actualNames)
	}

	for _, m := range resp.Models {
		if !slices.Contains(m.Capabilities, "completion") {
			t.Fatalf("capabilities for %q = %v, want completion", m.Name, m.Capabilities)
		}
	}
}

func TestOpenAIListMatchesTagsModels(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	var s Server

	createModel := func(name string) {
		t.Helper()

		_, digest := createBinFile(t, nil, nil)
		w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model:  name,
			Files:  map[string]string{"model.gguf": digest},
			Stream: &stream,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("create %s status = %d, want 200: %s", name, w.Code, w.Body.String())
		}
	}

	createModel("older-model")
	createModel("newer-model")

	setManifestTime := func(name string, modified time.Time) {
		t.Helper()

		parsed := model.ParseName(name)
		path, err := manifest.ResolvePathForName(parsed)
		if err != nil {
			t.Fatalf("manifest path for %s: %v", name, err)
		}
		if err := os.Chtimes(path, modified, modified); err != nil {
			t.Fatalf("set manifest time for %s: %v", name, err)
		}
	}

	older := time.Unix(1000, 0).UTC()
	newer := time.Unix(2000, 0).UTC()
	setManifestTime("older-model:latest", older)
	setManifestTime("newer-model:latest", newer)

	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}

	doGet := func(path string, dest any) {
		t.Helper()

		req := httptest.NewRequest(http.MethodGet, path, nil)
		w := httptest.NewRecorder()
		router.ServeHTTP(w, req)

		body, err := io.ReadAll(w.Body)
		if err != nil {
			t.Fatalf("read %s response: %v", path, err)
		}
		if w.Code != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200: %s", path, w.Code, string(body))
		}
		if err := json.Unmarshal(body, dest); err != nil {
			t.Fatalf("decode %s response: %v", path, err)
		}
	}

	var tags api.ListResponse
	doGet("/api/tags", &tags)

	var models openai.ListCompletion
	doGet("/v1/models", &models)

	if len(tags.Models) != 2 {
		t.Fatalf("/api/tags models = %d, want 2: %+v", len(tags.Models), tags.Models)
	}
	if len(models.Data) != len(tags.Models) {
		t.Fatalf("/v1/models data = %d, want %d", len(models.Data), len(tags.Models))
	}

	for i, tagModel := range tags.Models {
		v1Model := models.Data[i]
		if v1Model.Id != tagModel.Model {
			t.Fatalf("model %d id = %q, want /api/tags model %q", i, v1Model.Id, tagModel.Model)
		}
		if v1Model.Created != tagModel.ModifiedAt.Unix() {
			t.Fatalf("model %d created = %d, want modified_at %d", i, v1Model.Created, tagModel.ModifiedAt.Unix())
		}
	}

	if got, want := models.Data[0].Id, "newer-model:latest"; got != want {
		t.Fatalf("first /v1/models id = %q, want %q", got, want)
	}
}

// makeManifestListConfig writes a minimal model config blob for format and
// returns its layer.
func makeManifestListConfig(t *testing.T, format string) manifest.Layer {
	t.Helper()

	data, err := json.Marshal(model.ConfigV2{ModelFormat: format})
	if err != nil {
		t.Fatal(err)
	}

	layer, err := manifest.NewLayer(bytes.NewReader(data), "application/vnd.docker.container.image.v1+json")
	if err != nil {
		t.Fatal(err)
	}

	return layer
}

type manifestListFixtureChild struct {
	name   string
	runner string
	format string
}

// writeManifestListFixture assembles a manifest list named name from
// already-written child manifests and writes it. It returns the parsed child
// manifests in the same order as children so callers can inspect their
// digests and layers.
func writeManifestListFixture(t *testing.T, name string, children ...manifestListFixtureChild) []*manifest.Manifest {
	t.Helper()

	refs := make([]manifest.Manifest, 0, len(children))
	manifests := make([]*manifest.Manifest, 0, len(children))
	for _, child := range children {
		m, err := manifest.ParseNamedManifestForRunner(model.ParseName(child.name), child.runner)
		if err != nil {
			t.Fatal(err)
		}
		ref, err := manifest.NewManifestReference(m.BlobDigest(), child.runner, child.format)
		if err != nil {
			t.Fatal(err)
		}
		manifests = append(manifests, m)
		refs = append(refs, ref)
	}

	parentData, err := json.Marshal(manifest.Manifest{
		SchemaVersion: 2,
		MediaType:     manifest.MediaTypeManifestList,
		Manifests:     refs,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifestData(model.ParseName(name), parentData); err != nil {
		t.Fatal(err)
	}

	return manifests
}

func TestListShowsPreferredManifestListChild(t *testing.T) {
	gin.SetMode(gin.TestMode)

	t.Setenv("OLLAMA_MODELS", t.TempDir())

	ggufConfig := makeManifestListConfig(t, manifest.FormatGGUF)
	mlxConfig := makeManifestListConfig(t, manifest.FormatSafetensors)

	sharedBlob, err := manifest.NewLayer(bytes.NewReader([]byte("shared-weights")), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	ggufBlob, err := manifest.NewLayer(bytes.NewReader([]byte("gguf-weights")), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	mlxBlob, err := manifest.NewLayer(bytes.NewReader([]byte("mlx-weights")), manifest.MediaTypeImageTensor)
	if err != nil {
		t.Fatal(err)
	}

	ggufLayers := []manifest.Layer{
		sharedBlob,
		ggufBlob,
	}
	if err := manifest.WriteManifestWithMetadata(model.ParseName("test-gguf"), ggufConfig, ggufLayers, manifest.RunnerGGML, manifest.FormatGGUF); err != nil {
		t.Fatal(err)
	}

	mlxLayers := []manifest.Layer{
		{
			MediaType: manifest.MediaTypeImageTensor,
			Digest:    sharedBlob.Digest,
			Size:      sharedBlob.Size,
		},
		mlxBlob,
	}
	if err := manifest.WriteManifestWithMetadata(model.ParseName("test-mlx"), mlxConfig, mlxLayers, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
		t.Fatal(err)
	}

	children := writeManifestListFixture(t, "test-list",
		manifestListFixtureChild{name: "test-gguf", runner: manifest.RunnerGGML, format: manifest.FormatGGUF},
		manifestListFixtureChild{name: "test-mlx", runner: manifest.RunnerMLX, format: manifest.FormatSafetensors},
	)
	ggufManifest, mlxManifest := children[0], children[1]
	selected, err := manifest.ParseNamedManifest(model.ParseName("test-list"))
	if err != nil {
		t.Fatal(err)
	}
	parentPath, err := manifest.ResolvePathForName(model.ParseName("test-list"))
	if err != nil {
		t.Fatal(err)
	}
	parentInfo, err := os.Lstat(parentPath)
	if err != nil {
		t.Fatal(err)
	}
	parentModified := parentInfo.ModTime()

	s := Server{}

	w := createRequest(t, s.ListHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("expected status code 200, actual %d", w.Code)
	}

	var resp api.ListResponse
	if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}

	var listed []api.ListModelResponse
	for i := range resp.Models {
		if resp.Models[i].Name == "test-list:latest" {
			listed = append(listed, resp.Models[i])
		}
	}
	if len(listed) != 1 {
		t.Fatalf("test-list:latest rows = %d, want 1: %+v", len(listed), listed)
	}
	if listed[0].Digest != selected.SelectedDigest() {
		t.Fatalf("listed digest = %s, want selected digest %s", listed[0].Digest, selected.SelectedDigest())
	}

	wantSizes := map[string]int64{
		strings.TrimPrefix(ggufManifest.BlobDigest(), "sha256:"): ggufConfig.Size + sharedBlob.Size + ggufBlob.Size,
		strings.TrimPrefix(mlxManifest.BlobDigest(), "sha256:"):  mlxConfig.Size + sharedBlob.Size + mlxBlob.Size,
	}
	wantRunners := map[string]string{
		strings.TrimPrefix(ggufManifest.BlobDigest(), "sha256:"): manifest.RunnerGGML,
		strings.TrimPrefix(mlxManifest.BlobDigest(), "sha256:"):  manifest.RunnerMLX,
	}
	for _, row := range listed {
		want, ok := wantSizes[row.Digest]
		if !ok {
			t.Fatalf("unexpected digest for test-list row: %+v", row)
		}
		if row.Size != want {
			t.Fatalf("size for %s = %d, want %d", row.Digest, row.Size, want)
		}
		if !row.ModifiedAt.Equal(parentModified) {
			t.Fatalf("modified_at for %s = %s, want parent %s", row.Digest, row.ModifiedAt, parentModified)
		}
		if row.Details.Runner != wantRunners[row.Digest] {
			t.Fatalf("runner for %s = %q, want %q", row.Digest, row.Details.Runner, wantRunners[row.Digest])
		}
	}
}

func TestListRunnerRoundTrip(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	// The list selects this child by "ggml", even though the child declares "llamacpp".
	name := model.ParseName("runner-test")
	writeShowManifestVariant(t, name.String(), manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat: manifest.FormatGGUF,
	}, nil)
	child, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := manifest.NewManifestReference(child.BlobDigest(), manifest.RunnerGGML, manifest.FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manifest.WriteManifestList(name, []manifest.Manifest{ref}); err != nil {
		t.Fatal(err)
	}

	var s Server
	w := createRequest(t, s.ListHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("list status = %d: %s", w.Code, w.Body)
	}
	var tags api.ListResponse
	if err := json.NewDecoder(w.Body).Decode(&tags); err != nil {
		t.Fatal(err)
	}
	if len(tags.Models) != 1 {
		t.Fatalf("got %d listed models, want 1", len(tags.Models))
	}
	row := tags.Models[0]
	if row.Details.Runner != ref.Runner || row.Digest != child.Digest() {
		t.Errorf("listed runner/digest = %s/%s, want %s/%s", row.Details.Runner, row.Digest, ref.Runner, child.Digest())
	}

	w = createRequest(t, s.ShowHandler, api.ShowRequest{Model: row.Model, Runner: row.Details.Runner})
	if w.Code != http.StatusOK {
		t.Fatalf("show with listed runner %q returned %d: %s", row.Details.Runner, w.Code, w.Body)
	}
	var shown api.ShowResponse
	if err := json.NewDecoder(w.Body).Decode(&shown); err != nil {
		t.Fatal(err)
	}
	if shown.Details.Runner != child.Runner {
		t.Fatalf("resolved runner = %q, want %q", shown.Details.Runner, child.Runner)
	}
}

func TestBuildModelListSummaryRejectsInvalidRunner(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	cfg := makeManifestListConfig(t, manifest.FormatGGUF)
	layer, err := manifest.NewLayer(bytes.NewReader([]byte("weights")), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifestWithMetadata(model.ParseName("test-invalid"), cfg, []manifest.Layer{layer}, "bad", manifest.FormatGGUF); err != nil {
		t.Fatal(err)
	}

	mf, err := manifest.ParseNamedManifest(model.ParseName("test-invalid"))
	if err != nil {
		t.Fatal(err)
	}
	_, err = describeModelFromManifest(model.ParseName("test-invalid"), mf)
	if err == nil || err.Error() != `unknown runner "bad"` {
		t.Fatalf("error = %v, want unknown runner", err)
	}
}

func TestCopyManifestListByNameAndChildDigest(t *testing.T) {
	gin.SetMode(gin.TestMode)

	t.Setenv("OLLAMA_MODELS", t.TempDir())

	ggufConfig := makeManifestListConfig(t, manifest.FormatGGUF)
	mlxConfig := makeManifestListConfig(t, manifest.FormatSafetensors)

	ggufBlob, err := manifest.NewLayer(bytes.NewReader([]byte("gguf-weights")), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	mlxBlob, err := manifest.NewLayer(bytes.NewReader([]byte("mlx-weights")), manifest.MediaTypeImageTensor)
	if err != nil {
		t.Fatal(err)
	}

	if err := manifest.WriteManifestWithMetadata(model.ParseName("copy-gguf"), ggufConfig, []manifest.Layer{ggufBlob}, manifest.RunnerGGML, manifest.FormatGGUF); err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifestWithMetadata(model.ParseName("copy-mlx"), mlxConfig, []manifest.Layer{mlxBlob}, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
		t.Fatal(err)
	}

	children := writeManifestListFixture(t, "copy-list",
		manifestListFixtureChild{name: "copy-gguf", runner: manifest.RunnerGGML, format: manifest.FormatGGUF},
		manifestListFixtureChild{name: "copy-mlx", runner: manifest.RunnerMLX, format: manifest.FormatSafetensors},
	)
	ggufManifest := children[0]

	var s Server
	w := createRequest(t, s.CopyHandler, api.CopyRequest{
		Source:      "copy-list",
		Destination: "copy-list-copy",
	})
	if w.Code != http.StatusOK {
		t.Fatalf("copy manifest list status = %d, want 200: %s", w.Code, w.Body.String())
	}
	copiedList, err := manifest.ReadManifestData(model.ParseName("copy-list-copy"))
	if err != nil {
		t.Fatal(err)
	}
	var copiedParent manifest.Manifest
	if err := json.Unmarshal(copiedList, &copiedParent); err != nil {
		t.Fatal(err)
	}
	if copiedParent.MediaType != manifest.MediaTypeManifestList || len(copiedParent.Manifests) != 2 {
		t.Fatalf("copied parent = %+v, want manifest list with 2 children", copiedParent)
	}

	childDigestRef := strings.Replace(ggufManifest.BlobDigest(), ":", "-", 1)
	w = createRequest(t, s.CopyHandler, api.CopyRequest{
		Source:      childDigestRef,
		Destination: "copy-child",
	})
	if w.Code != http.StatusOK {
		t.Fatalf("copy child digest status = %d, want 200: %s", w.Code, w.Body.String())
	}
	copiedChild, err := manifest.ParseNamedManifest(model.ParseName("copy-child"))
	if err != nil {
		t.Fatal(err)
	}
	if copiedChild.MediaType == manifest.MediaTypeManifestList {
		t.Fatal("copying a child digest produced a manifest list")
	}
	if copiedChild.BlobDigest() != ggufManifest.BlobDigest() {
		t.Fatalf("copied child digest = %s, want %s", copiedChild.BlobDigest(), ggufManifest.BlobDigest())
	}
}

func TestCopyRejectsExplicitCloudSource(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	createShowCacheModel(t, "copy-cloud", map[string]any{"test.context_length": uint32(1024)})

	var s Server
	w := createRequest(t, s.CopyHandler, api.CopyRequest{
		Source:      "copy-cloud:cloud",
		Destination: "copy-cloud-local",
	})
	if w.Code != http.StatusBadRequest {
		t.Fatalf("copy cloud source status = %d, want 400: %s", w.Code, w.Body.String())
	}
}
