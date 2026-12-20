package server

import (
	"context"
	"crypto/md5"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
)

func TestUploadRetriesAcceptedPart(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	data := []byte("the quick brown fox jumps over the lazy dog")
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	blobPath, err := manifest.BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(blobPath, data, 0o644); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	patches := 0
	var etag string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodPost:
			w.Header().Set("Location", "http://"+r.Host+"/v2/test/model/blobs/uploads/session")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPatch:
			io.Copy(io.Discard, r.Body)
			mu.Lock()
			patches++
			first := patches == 1
			mu.Unlock()
			if first {
				conn, _, err := w.(http.Hijacker).Hijack()
				if err != nil {
					t.Errorf("hijack: %v", err)
					return
				}
				conn.Close()
				return
			}
			http.Error(w, "blob upload invalid", http.StatusNotFound)
		case http.MethodGet:
			w.Header().Set("Range", fmt.Sprintf("0-%d", len(data)-1))
			w.Header().Set("Location", "http://"+r.Host+"/v2/test/model/blobs/uploads/session")
			w.WriteHeader(http.StatusNoContent)
		case http.MethodPut:
			mu.Lock()
			etag = r.URL.Query().Get("etag")
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
		}
	}))
	defer srv.Close()

	requestURL, err := url.Parse(srv.URL + "/v2/test/model/blobs/uploads/")
	if err != nil {
		t.Fatal(err)
	}

	upload := &blobUpload{Layer: manifest.Layer{Digest: digest, Size: int64(len(data))}}
	if err := upload.Prepare(context.Background(), requestURL, &registryOptions{}); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	runDone := make(chan struct{})
	go func() {
		upload.Run(ctx, &registryOptions{})
		close(runDone)
	}()

	select {
	case <-runDone:
	case <-ctx.Done():
		t.Fatal("upload did not finish")
	}

	if upload.err != nil {
		t.Fatalf("upload failed: %v", upload.err)
	}
	if !upload.done {
		t.Fatal("upload did not complete")
	}

	mu.Lock()
	defer mu.Unlock()
	if patches != 2 {
		t.Fatalf("patches = %d, want 2", patches)
	}
	partHash := md5.Sum(data)
	commitHash := md5.Sum(partHash[:])
	if want := fmt.Sprintf("%x-1", commitHash); etag != want {
		t.Fatalf("etag = %q, want %q", etag, want)
	}
}
