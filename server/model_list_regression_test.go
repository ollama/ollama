package server

import (
	"os"
	"sync"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func listRegressionLayerDigest(t *testing.T, name, mediaType string) string {
	t.Helper()
	mf, err := manifest.ParseNamedManifest(model.ParseName(name))
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range mf.Layers {
		if l.MediaType == mediaType {
			return l.Digest
		}
	}
	t.Fatalf("no %s layer", mediaType)
	return ""
}

// A transient failure while describing a model (blob unreadable: EMFILE,
// permissions, AV scanner lock, network FS hiccup) must not stick: once the
// blob is readable again the listing must match a fresh describe.
func TestListTransientBlobFailureIsNotCached(t *testing.T) {
	gin.SetMode(gin.TestMode)

	for name, mediaType := range map[string]string{
		"gguf model blob": "application/vnd.ollama.image.model",
		"template blob":   "application/vnd.ollama.image.template",
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			listEquivCreate(t, "list-transient", 4096, "{{ .Prompt }}")

			blob, err := manifest.BlobsPath(listRegressionLayerDigest(t, "list-transient", mediaType))
			if err != nil {
				t.Fatal(err)
			}
			// drop the gguf metadata sidecar so the blob itself is read
			if p, err := ggufMetadataPath(listRegressionLayerDigest(t, "list-transient", "application/vnd.ollama.image.model")); err == nil {
				os.Remove(p)
			}

			if err := os.Chmod(blob, 0); err != nil {
				t.Fatal(err)
			}
			listEquivGet(t)
			if err := os.Chmod(blob, 0o644); err != nil {
				t.Fatal(err)
			}
			healed, _ := listEquivGet(t)

			row := listEquivRow(t, healed, "list-transient:latest")
			if len(row.Capabilities) == 0 || row.Details.ContextLength != 4096 {
				t.Errorf("healed row still degraded (served from cache): caps=%v ctx=%d parent=%q", row.Capabilities, row.Details.ContextLength, row.Details.ParentModel)
			}
		})
	}
}

func cloneListRowsDeep(in []api.ListModelResponse) []api.ListModelResponse {
	out := make([]api.ListModelResponse, len(in))
	for i, r := range in {
		r.Capabilities = append([]model.Capability(nil), r.Capabilities...)
		r.Details.Families = append([]string(nil), r.Details.Families...)
		out[i] = r
	}
	return out
}

// Rows returned to callers must not alias the cache.
func TestListRowsDoNotAliasCache(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	listEquivCreate(t, "list-alias", 4096, "{{ .Prompt }}")

	rows1, err := listModels(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	want := cloneListRowsDeep(rows1)
	for i := range rows1 {
		rows1[i].Name = "MUTATED"
		rows1[i].Details.Family = "MUTATED"
		for j := range rows1[i].Capabilities {
			rows1[i].Capabilities[j] = "MUTATED"
		}
		for j := range rows1[i].Details.Families {
			rows1[i].Details.Families[j] = "MUTATED"
		}
	}

	rows2, err := listModels(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, rows2, cmpopts.EquateEmpty()); diff != "" {
		t.Errorf("rows changed after mutating a previous result:\n%s", diff)
	}
}

// Concurrent listings while models are created and deleted.
func TestListConcurrentWithCreateDelete(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	listEquivCreate(t, "list-race-a", 4096, "{{ .Prompt }}")

	var wg sync.WaitGroup
	stop := make(chan struct{})
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				// a listing can fail transiently while a model is being deleted
				_, _ = listModels(t.Context())
			}
		}()
	}

	for i := range 20 {
		listEquivCreate(t, "list-race-b", uint32(1024*(i%3+1)), "{{ .Prompt }}")
		if _, err := manifest.RemoveNamed(model.ParseName("list-race-b")); err != nil {
			t.Fatal(err)
		}
	}
	close(stop)
	wg.Wait()

	rows, err := listModels(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rows {
		if r.Name == "list-race-b:latest" {
			t.Errorf("deleted model still listed")
		}
	}
}
