package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// listEquivGet calls ListHandler and returns the decoded response plus the raw
// JSON object of each row.
func listEquivGet(t *testing.T) ([]api.ListModelResponse, []map[string]any) {
	t.Helper()
	var s Server
	w := createRequest(t, s.ListHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("list status = %d: %s", w.Code, w.Body.String())
	}
	var resp api.ListResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	var raw struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &raw); err != nil {
		t.Fatal(err)
	}
	return resp.Models, raw.Models
}

func listEquivNames(rows []api.ListModelResponse) []string {
	names := make([]string, len(rows))
	for i, r := range rows {
		names[i] = r.Name
	}
	return names
}

func listEquivRow(t *testing.T, rows []api.ListModelResponse, name string) api.ListModelResponse {
	t.Helper()
	for _, r := range rows {
		if r.Name == name {
			return r
		}
	}
	t.Fatalf("%s not listed; got %v", name, listEquivNames(rows))
	return api.ListModelResponse{}
}

// listEquivManifestFacts returns the digest, size and mtime the listing must
// report for a plain (non manifest-list) model, read straight from disk.
func listEquivManifestFacts(t *testing.T, name string) (digest string, size int64, mtime string) {
	t.Helper()
	n := model.ParseName(name)
	mf, err := manifest.ParseNamedManifest(n)
	if err != nil {
		t.Fatal(err)
	}
	path, err := manifest.ResolvePathForName(n)
	if err != nil {
		t.Fatal(err)
	}
	// modified_at is the mtime of the name entry itself (a link to the manifest
	// blob), not of the blob it points at.
	fi, err := os.Lstat(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimPrefix(mf.Digest(), "sha256:"), mf.Size(), fi.ModTime().UTC().Format("2006-01-02T15:04:05.000000000Z")
}

// listEquivAssertRowMatchesManifest checks that the listed row for a plain
// model agrees with the manifest on disk right now.
func listEquivAssertRowMatchesManifest(t *testing.T, rows []api.ListModelResponse, name string) api.ListModelResponse {
	t.Helper()
	row := listEquivRow(t, rows, name)
	digest, size, mtime := listEquivManifestFacts(t, name)
	if row.Digest != digest {
		t.Errorf("%s digest = %s, want %s", name, row.Digest, digest)
	}
	if row.Size != size {
		t.Errorf("%s size = %d, want %d", name, row.Size, size)
	}
	if got := row.ModifiedAt.UTC().Format("2006-01-02T15:04:05.000000000Z"); got != mtime {
		t.Errorf("%s modified_at = %s, want manifest mtime %s", name, got, mtime)
	}
	return row
}

// listEquivManifestList writes a manifest list "list-multi" with a gguf and an
// mlx child, mirroring TestListShowsPreferredManifestListChild.
func listEquivManifestList(t *testing.T, name string) {
	t.Helper()
	ggufConfig := makeManifestListConfig(t, manifest.FormatGGUF)
	mlxConfig := makeManifestListConfig(t, manifest.FormatSafetensors)
	shared, err := manifest.NewLayer(bytes.NewReader([]byte("shared-weights-"+name)), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	gg, err := manifest.NewLayer(bytes.NewReader([]byte("gguf-weights-"+name)), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	mx, err := manifest.NewLayer(bytes.NewReader([]byte("mlx-weights-"+name)), manifest.MediaTypeImageTensor)
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifestWithMetadata(model.ParseName(name+"-gguf"), ggufConfig, []manifest.Layer{shared, gg}, manifest.RunnerGGML, manifest.FormatGGUF); err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifestWithMetadata(model.ParseName(name+"-mlx"), mlxConfig,
		[]manifest.Layer{{MediaType: manifest.MediaTypeImageTensor, Digest: shared.Digest, Size: shared.Size}, mx},
		manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
		t.Fatal(err)
	}
	writeManifestListFixture(t, name,
		manifestListFixtureChild{name: name + "-gguf", runner: manifest.RunnerGGML, format: manifest.FormatGGUF},
		manifestListFixtureChild{name: name + "-mlx", runner: manifest.RunnerMLX, format: manifest.FormatSafetensors},
	)
}

func listEquivCreate(t *testing.T, name string, ctxLen uint32, tmpl string) {
	t.Helper()
	createListedModelFromKV(t, name, map[string]any{
		"test.context_length":   ctxLen,
		"test.embedding_length": uint32(384),
	}, tmpl)
}

func TestListHandlerFullResponseEquivalence(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	listEquivCreate(t, "list-gone", 512, "gone {{ .prompt }}")
	listEquivCreate(t, "list-a", 4096, "{{ .prompt }}")
	listEquivCreate(t, "list-b", 2048, "{{ .prompt }}{{ if .tools }}{{ .tools }}{{ end }}")
	listEquivManifestList(t, "list-multi")
	deleteModelNamed(t, "list-gone")

	var s Server
	if w := createRequest(t, s.CopyHandler, api.CopyRequest{Source: "list-a", Destination: "list-a-copy"}); w.Code != http.StatusOK {
		t.Fatalf("copy: %d %s", w.Code, w.Body.String())
	}

	rows, raw := listEquivGet(t)

	// Order: most recently modified first, which is reverse creation order here.
	wantNames := []string{"list-a-copy:latest", "list-multi:latest", "list-multi-mlx:latest", "list-multi-gguf:latest", "list-b:latest", "list-a:latest"}
	if diff := cmp.Diff(wantNames, listEquivNames(rows)); diff != "" {
		t.Fatalf("listed names/order (-want +got):\n%s", diff)
	}
	// The manifest-list children were written under their own names, so they are
	// ordinary models and are listed too; the deleted one must be gone.
	if slices.Contains(listEquivNames(rows), "list-gone:latest") {
		t.Errorf("deleted model still listed")
	}

	// Exact content of plain rows: static fields literal, per-content fields from the manifest.
	for _, tc := range []struct {
		name   string
		ctxLen int
		caps   []model.Capability
	}{
		{"list-a:latest", 4096, []model.Capability{model.CapabilityCompletion}},
		{"list-a-copy:latest", 4096, []model.Capability{model.CapabilityCompletion}},
		{"list-b:latest", 2048, []model.Capability{model.CapabilityCompletion, model.CapabilityTools}},
	} {
		got := listEquivAssertRowMatchesManifest(t, rows, tc.name)
		digest, size, _ := listEquivManifestFacts(t, tc.name)
		want := api.ListModelResponse{
			Model:      tc.name,
			Name:       tc.name,
			Size:       size,
			Digest:     digest,
			ModifiedAt: got.ModifiedAt,
			Details: api.ModelDetails{
				// ParentModel is "model.gguf" (the Files key at create time); surprising but current.
				ParentModel:       "model.gguf",
				Format:            "gguf",
				Family:            "test",
				Families:          []string{"test"},
				ParameterSize:     "0",
				QuantizationLevel: "unknown",
				ContextLength:     tc.ctxLen,
				EmbeddingLength:   384,
				Runner:            "llamacpp",
			},
			Capabilities: tc.caps,
		}
		if diff := cmp.Diff(want, got, cmpopts.EquateEmpty()); diff != "" {
			t.Errorf("%s row (-want +got):\n%s", tc.name, diff)
		}
	}
	// A copy shares the original's manifest digest and size.
	a, ac := listEquivRow(t, rows, "list-a:latest"), listEquivRow(t, rows, "list-a-copy:latest")
	if a.Digest != ac.Digest || a.Size != ac.Size {
		t.Errorf("copy digest/size = %s/%d, original %s/%d", ac.Digest, ac.Size, a.Digest, a.Size)
	}

	// Manifest list: one row for the preferred child, digest of the selected child, parent mtime.
	multi := listEquivRow(t, rows, "list-multi:latest")
	selected, err := manifest.ParseNamedManifest(model.ParseName("list-multi"))
	if err != nil {
		t.Fatal(err)
	}
	if multi.Digest != selected.SelectedDigest() {
		t.Errorf("list-multi digest = %s, want selected child %s", multi.Digest, selected.SelectedDigest())
	}
	parentPath, _ := manifest.ResolvePathForName(model.ParseName("list-multi"))
	fi, err := os.Lstat(parentPath)
	if err != nil {
		t.Fatal(err)
	}
	if !multi.ModifiedAt.Equal(fi.ModTime()) {
		t.Errorf("list-multi modified_at = %s, want parent mtime %s", multi.ModifiedAt, fi.ModTime())
	}
	if multi.Details.Runner != manifest.RunnerGGML && multi.Details.Runner != manifest.RunnerMLX {
		t.Errorf("list-multi runner = %q", multi.Details.Runner)
	}
	t.Logf("list-multi selected runner=%q size=%d", multi.Details.Runner, multi.Size)

	// JSON key set of a row is part of the API contract.
	var keys []string
	for k := range raw[0] {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	wantKeys := []string{"capabilities", "details", "digest", "model", "modified_at", "name", "size"}
	for _, k := range wantKeys {
		if !slices.Contains(keys, k) {
			t.Errorf("row JSON missing key %q; keys = %v", k, keys)
		}
	}
	t.Logf("row JSON keys: %v", keys)
}

// A fresh listing must reflect each on-disk change on the very next call. This
// guards any future cache against staleness.
func TestListHandlerReflectsChangeOnNextCall(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	var s Server

	listEquivCreate(t, "fresh-a", 1024, "a {{ .prompt }}")
	listEquivCreate(t, "fresh-b", 2048, "b {{ .prompt }}")

	rows, _ := listEquivGet(t)
	if diff := cmp.Diff([]string{"fresh-b:latest", "fresh-a:latest"}, listEquivNames(rows)); diff != "" {
		t.Fatalf("initial (-want +got):\n%s", diff)
	}
	a0 := listEquivAssertRowMatchesManifest(t, rows, "fresh-a:latest")
	b0 := listEquivAssertRowMatchesManifest(t, rows, "fresh-b:latest")

	t.Run("copy appears immediately", func(t *testing.T) {
		if w := createRequest(t, s.CopyHandler, api.CopyRequest{Source: "fresh-a", Destination: "fresh-copy"}); w.Code != http.StatusOK {
			t.Fatalf("copy: %d %s", w.Code, w.Body.String())
		}
		rows, _ := listEquivGet(t)
		c := listEquivAssertRowMatchesManifest(t, rows, "fresh-copy:latest")
		if c.Digest != a0.Digest {
			t.Errorf("copy digest = %s, want %s", c.Digest, a0.Digest)
		}
		if got := listEquivNames(rows)[0]; got != "fresh-copy:latest" {
			t.Errorf("newest first: got %s", got)
		}
	})

	t.Run("recreate under same name with different content updates row", func(t *testing.T) {
		listEquivCreate(t, "fresh-b", 8192, "b2 {{ .prompt }}{{ if .tools }}{{ .tools }}{{ end }}")
		rows, _ := listEquivGet(t)
		b1 := listEquivAssertRowMatchesManifest(t, rows, "fresh-b:latest")
		if b1.Digest == b0.Digest {
			t.Errorf("digest unchanged after re-create: %s", b1.Digest)
		}
		if b1.Details.ContextLength != 8192 {
			t.Errorf("context length = %d, want 8192 (stale blob metadata?)", b1.Details.ContextLength)
		}
		if b1.ModifiedAt.Before(b0.ModifiedAt) || b1.ModifiedAt.Equal(b0.ModifiedAt) {
			t.Errorf("modified_at did not advance: %s -> %s", b0.ModifiedAt, b1.ModifiedAt)
		}
		if got := listEquivNames(rows)[0]; got != "fresh-b:latest" {
			t.Errorf("re-created model should list first, got %s", got)
		}
		// Untouched models are unchanged.
		a1 := listEquivAssertRowMatchesManifest(t, rows, "fresh-a:latest")
		if diff := cmp.Diff(a0, a1); diff != "" {
			t.Errorf("untouched model changed (-before +after):\n%s", diff)
		}
	})

	t.Run("delete disappears immediately", func(t *testing.T) {
		deleteModelNamed(t, "fresh-a")
		rows, _ := listEquivGet(t)
		if slices.Contains(listEquivNames(rows), "fresh-a:latest") {
			t.Fatalf("deleted model still listed: %v", listEquivNames(rows))
		}
		// The copy still references the same blobs and keeps working.
		listEquivAssertRowMatchesManifest(t, rows, "fresh-copy:latest")
	})

	t.Run("pull-equivalent manifest write appears immediately", func(t *testing.T) {
		cfg := makeManifestListConfig(t, manifest.FormatGGUF)
		blob, err := manifest.NewLayer(bytes.NewReader([]byte("pulled-weights-1")), "application/vnd.ollama.image.model")
		if err != nil {
			t.Fatal(err)
		}
		if err := manifest.WriteManifestWithMetadata(model.ParseName("fresh-pulled"), cfg, []manifest.Layer{blob}, manifest.RunnerGGML, manifest.FormatGGUF); err != nil {
			t.Fatal(err)
		}
		rows, _ := listEquivGet(t)
		p1 := listEquivAssertRowMatchesManifest(t, rows, "fresh-pulled:latest")

		// A newer pull of the same tag replaces the manifest in place.
		blob2, err := manifest.NewLayer(bytes.NewReader([]byte("pulled-weights-2-longer")), "application/vnd.ollama.image.model")
		if err != nil {
			t.Fatal(err)
		}
		if err := manifest.WriteManifestWithMetadata(model.ParseName("fresh-pulled"), cfg, []manifest.Layer{blob2}, manifest.RunnerGGML, manifest.FormatGGUF); err != nil {
			t.Fatal(err)
		}
		rows, _ = listEquivGet(t)
		p2 := listEquivAssertRowMatchesManifest(t, rows, "fresh-pulled:latest")
		if p2.Digest == p1.Digest || p2.Size == p1.Size {
			t.Errorf("row not refreshed after manifest overwrite: before %s/%d after %s/%d", p1.Digest, p1.Size, p2.Digest, p2.Size)
		}
	})

	t.Run("manifest list appears, then changes preferred rows, then disappears", func(t *testing.T) {
		listEquivManifestList(t, "fresh-multi")
		rows, _ := listEquivGet(t)
		m1 := listEquivRow(t, rows, "fresh-multi:latest")

		listEquivManifestList(t, "fresh-multi2")
		rows, _ = listEquivGet(t)
		listEquivRow(t, rows, "fresh-multi:latest")
		listEquivRow(t, rows, "fresh-multi2:latest")

		deleteModelNamed(t, "fresh-multi")
		rows, _ = listEquivGet(t)
		if slices.Contains(listEquivNames(rows), "fresh-multi:latest") {
			t.Fatalf("deleted manifest list still listed (%s): %v", m1.Digest, listEquivNames(rows))
		}
		listEquivRow(t, rows, "fresh-multi2:latest")
	})
}

func TestListHandlerEmpty(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	var s Server
	w := createRequest(t, s.ListHandler, nil)
	if w.Code != http.StatusOK || strings.TrimSpace(w.Body.String()) != `{"models":[]}` {
		t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
	}
}
