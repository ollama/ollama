package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
)

func newTestBlobUpload(t *testing.T) (*blobUpload, *url.URL) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "blob")
	content := []byte("0123456789abcdef")
	if err := os.WriteFile(p, content, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = f.Close() })

	return &blobUpload{
		Layer: manifest.Layer{
			Digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000",
			Size:   int64(len(content)),
		},
		Total:   int64(len(content)),
		file:    f,
		nextURL: make(chan *url.URL, 1),
	}, nil
}

func TestBlobUploadPartPutRedirectDoesNotDeadlockOrPolluteNextURL(t *testing.T) {
	var srvURL string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/upload":
			w.Header().Set("Docker-Upload-Location", srvURL+"/next-upload")
			w.Header().Set("Location", srvURL+"/storage-1")
			w.WriteHeader(http.StatusTemporaryRedirect)
		case "/storage-1":
			w.Header().Set("Location", srvURL+"/storage-2")
			w.WriteHeader(http.StatusTemporaryRedirect)
		case "/storage-2":
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()
	srvURL = srv.URL

	upload, _ := newTestBlobUpload(t)
	startURL, err := url.Parse(srv.URL + "/upload")
	if err != nil {
		t.Fatal(err)
	}
	part := &blobUploadPart{N: 0, Offset: 0, Size: upload.Total}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()

	errCh := make(chan error, 1)
	go func() {
		errCh <- upload.uploadPart(ctx, http.MethodPatch, startURL, part, &registryOptions{Insecure: true})
	}()

	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("uploadPart() error = %v, want nil", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("uploadPart() deadlocked on redirected PUT returning 307")
	}

	if got := len(upload.nextURL); got != 1 {
		t.Fatalf("len(nextURL) = %d, want 1", got)
	}
	gotNext := <-upload.nextURL
	wantNext := srv.URL + "/next-upload"
	if gotNext.String() != wantNext {
		t.Fatalf("nextURL = %q, want %q", gotNext.String(), wantNext)
	}
}

func TestBlobUploadPartRedirectMissingLocationLeavesNextURLEmpty(t *testing.T) {
	var srvURL string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Docker-Upload-Location", srvURL+"/next-upload")
		w.WriteHeader(http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	srvURL = srv.URL

	upload, _ := newTestBlobUpload(t)
	startURL, err := url.Parse(srv.URL + "/upload")
	if err != nil {
		t.Fatal(err)
	}
	part := &blobUploadPart{N: 0, Offset: 0, Size: upload.Total}

	if err := upload.uploadPart(t.Context(), http.MethodPatch, startURL, part, &registryOptions{Insecure: true}); err == nil {
		t.Fatal("uploadPart() error = nil, want missing Location error")
	}
	if got := len(upload.nextURL); got != 0 {
		t.Fatalf("len(nextURL) = %d after missing Location error, want 0", got)
	}
}
