package server

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestUploadBlobPrepareFailureReachesWaiters(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer := manifest.Layer{Digest: "sha256:" + strings.Repeat("1", 64)}
	shared := make(chan *blobUpload, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		// A concurrent push can pick up the upload while the POST is in flight
		// and enter Wait after the first push has already returned.
		v, _ := blobUploadManager.Load(layer.Digest)
		shared <- v.(*blobUpload)
		http.Error(w, "registry unavailable", http.StatusServiceUnavailable)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	n := model.ParseName(u.Host + "/library/m:latest")
	n.ProtocolScheme = "http"
	progress := func(api.ProgressResponse) { t.Error("unexpected progress for failed upload") }
	err := uploadBlob(t.Context(), n, layer, &registryOptions{Insecure: true}, progress)
	if err == nil || !strings.Contains(err.Error(), "registry unavailable") {
		t.Fatalf("uploadBlob returned %v, want registry error", err)
	}
	if _, ok := blobUploadManager.Load(layer.Digest); ok {
		t.Fatal("failed upload still registered")
	}

	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	if got := (<-shared).Wait(ctx, progress); !errors.Is(got, err) {
		t.Fatalf("waiter got %v, want %v", got, err)
	}
}

func TestUploadBlobCancelDuringPrepare(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		upload := &blobUpload{ready: make(chan struct{})}
		upload.acquire() // The push preparing the upload.
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		result := make(chan error, 1)
		go func() {
			result <- upload.Wait(ctx, func(api.ProgressResponse) {
				t.Error("unexpected progress during preparation")
			})
		}()
		synctest.Wait()
		cancel()
		if err := <-result; !errors.Is(err, context.Canceled) {
			t.Fatalf("waiter got %v, want context.Canceled", err)
		}

		if got := upload.references.Load(); got != 1 {
			t.Fatalf("got %d references, want only the first push", got)
		}
	})
}
