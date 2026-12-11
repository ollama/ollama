package server

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
)

func TestBlobUploadRestartsInvalidSession(t *testing.T) {
	const data = "helloworld"
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(data)))
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	var requests []string
	var sessions int
	var droppedResponse bool
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read upload request: %v", err)
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		requests = append(requests, fmt.Sprintf("%s %s %s %s", r.Method, r.URL.Path, r.Header.Get("Content-Range"), body))
		switch r.Method {
		case http.MethodPost:
			sessions++
			w.Header().Set("Location", fmt.Sprintf("http://%s/upload/%d", r.Host, sessions))
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPatch:
			if r.URL.Path == "/upload/1" && string(body) == "world" {
				if !droppedResponse {
					droppedResponse = true
					conn, _, err := http.NewResponseController(w).Hijack()
					if err != nil {
						t.Errorf("drop accepted PATCH response: %v", err)
						return
					}
					conn.Close()
					return
				}
				w.WriteHeader(http.StatusNotFound)
				_, _ = io.WriteString(w, `{"errors":[{"code":"BLOB_UPLOAD_INVALID","message":"blob upload invalid"}]}`)
				return
			}
			w.Header().Set("Location", "http://"+r.Host+r.URL.Path)
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPut:
			if r.URL.Query().Get("digest") != digest {
				t.Errorf("commit digest = %q, want %q", r.URL.Query().Get("digest"), digest)
			}
			w.WriteHeader(http.StatusCreated)
		default:
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	}))
	defer registry.Close()

	startURL, err := url.Parse(registry.URL + "/uploads")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	upload := &blobUpload{Layer: manifest.Layer{Digest: digest}}
	opts := &registryOptions{}
	if err := upload.Prepare(ctx, startURL, opts); err != nil {
		t.Fatal(err)
	}
	upload.Parts = []blobUploadPart{{N: 0, Size: 5}, {N: 1, Offset: 5, Size: 5}}
	upload.Run(ctx, opts)
	if upload.err != nil {
		t.Fatalf("upload failed: %v", upload.err)
	}
	if got := upload.Completed.Load(); got != int64(len(data)) {
		t.Errorf("completed = %d, want %d", got, len(data))
	}

	mu.Lock()
	defer mu.Unlock()
	want := []string{
		"POST /uploads  ",
		"PATCH /upload/1 0-4 hello",
		"PATCH /upload/1 5-9 world",
		"PATCH /upload/1 5-9 world",
		"POST /uploads  ",
		"PATCH /upload/2 0-4 hello",
		"PATCH /upload/2 5-9 world",
		"PUT /upload/2  ",
	}
	if !reflect.DeepEqual(requests, want) {
		t.Errorf("requests = %q, want %q", requests, want)
	}
}
