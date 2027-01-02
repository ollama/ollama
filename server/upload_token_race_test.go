package server

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/manifest"
)

func TestRegistryOptionsTokenConcurrentRefresh(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	writeTestOllamaPrivateKey(t, home)

	blobPath := filepath.Join(t.TempDir(), "blob")
	if err := os.WriteFile(blobPath, []byte("0123456789abcdef"), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(blobPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = f.Close() })

	var issued atomic.Int64
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			n := issued.Add(1)
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprintf(w, `{"token":"tok-%d"}`, n)
			return
		}
		u, err := url.Parse(srv.URL)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("WWW-Authenticate", fmt.Sprintf(`Bearer realm="http://%s/token",service="test",scope="repo:test"`, u.Host))
		w.WriteHeader(http.StatusUnauthorized)
	}))
	t.Cleanup(srv.Close)

	uploadURL, err := url.Parse(srv.URL + "/upload")
	if err != nil {
		t.Fatal(err)
	}

	opts := &registryOptions{Insecure: true}
	upload := &blobUpload{
		Layer: manifest.Layer{
			Digest: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		},
		nextURL: make(chan *url.URL, 16),
		file:    f,
	}

	const workers = 8
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			part := &blobUploadPart{N: i, Offset: 0, Size: 16}
			for range 5 {
				u := *uploadURL
				err := upload.uploadPart(t.Context(), http.MethodPatch, &u, part, opts)
				if err == nil {
					t.Errorf("expected 401 error from uploadPart")
				}
				_ = opts.clone()
			}
		}()
	}
	wg.Wait()

	if got := opts.getToken(); !strings.HasPrefix(got, "tok-") {
		t.Fatalf("expected refreshed token with prefix tok-, got %q", got)
	}
}
