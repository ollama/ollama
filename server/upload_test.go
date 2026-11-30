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
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// fakeChunkedRegistry mimics a registry:2 chunked blob upload endpoint. It
// records every PATCH Content-Range, accepts the first PATCH, and then drops
// its 202 response by closing the connection, reproducing the lost-response
// case from ollama/ollama#20030. Later PATCHes replaying an accepted range
// are rejected with 404 BLOB_UPLOAD_INVALID, as registry:2 does. A GET on the
// upload URL reports the accepted offset in a Range header, per the OCI
// Distribution spec.
type fakeChunkedRegistry struct {
	mu sync.Mutex

	acceptedEnd   int64 // last accepted byte, -1 when nothing accepted yet
	patchRanges   []string
	patchCount    int
	getCount      int
	finalizeCount int

	dropFirst    bool
	failFirstGet bool
	dropped      bool
	failedGet    bool
	uploadID     string
}

func (f *fakeChunkedRegistry) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/v2/test/trigger/blobs/uploads/") {
		switch r.Method {
		case http.MethodPost:
			loc := fmt.Sprintf("http://%s/v2/test/trigger/blobs/uploads/%s", r.Host, f.uploadID)
			w.Header().Set("Location", loc)
			w.Header().Set("Docker-Upload-Location", loc)
			w.WriteHeader(http.StatusAccepted)
			return
		case http.MethodPatch:
			f.handlePatch(w, r)
			return
		case http.MethodGet:
			f.mu.Lock()
			f.getCount++
			failGet := f.failFirstGet && !f.failedGet
			if failGet {
				f.failedGet = true
			}
			end := f.acceptedEnd
			f.mu.Unlock()

			if failGet {
				http.Error(w, "transient failure", http.StatusInternalServerError)
				return
			}

			loc := fmt.Sprintf("http://%s%s", r.Host, r.URL.Path)
			w.Header().Set("Range", fmt.Sprintf("0-%d", end))
			w.Header().Set("Location", loc)
			w.Header().Set("Docker-Upload-Location", loc)
			w.WriteHeader(http.StatusNoContent)
			return
		case http.MethodPut:
			f.mu.Lock()
			f.finalizeCount++
			f.mu.Unlock()
			w.WriteHeader(http.StatusCreated)
			return
		}
	}

	// Blob existence check: the blob is not on the registry yet.
	if r.Method == http.MethodHead {
		http.NotFound(w, r)
		return
	}
	http.NotFound(w, r)
}

func (f *fakeChunkedRegistry) handlePatch(w http.ResponseWriter, r *http.Request) {
	contentRange := r.Header.Get("Content-Range")
	start, end := parseContentRange(contentRange)

	// Read the whole body, as the registry does before answering.
	_, _ = io.Copy(io.Discard, r.Body)
	_ = r.Body.Close()

	f.mu.Lock()
	f.patchCount++
	f.patchRanges = append(f.patchRanges, contentRange)
	drop := f.dropFirst && !f.dropped
	if drop {
		f.dropped = true
		f.acceptedEnd = end
	}
	acceptedEnd := f.acceptedEnd
	f.mu.Unlock()

	if drop {
		// The registry accepted the part, but the 202 response is lost.
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "hijack unsupported", http.StatusInternalServerError)
			return
		}
		conn, buf, err := hj.Hijack()
		if err != nil {
			return
		}
		_ = buf.Flush()
		_ = conn.Close()
		return
	}

	if start <= acceptedEnd {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"errors":[{"code":"BLOB_UPLOAD_INVALID","message":"blob upload invalid"}]}`))
		return
	}

	f.mu.Lock()
	f.acceptedEnd = end
	f.mu.Unlock()

	loc := fmt.Sprintf("http://%s%s", r.Host, r.URL.Path)
	w.Header().Set("Location", loc)
	w.Header().Set("Docker-Upload-Location", loc)
	w.Header().Set("Range", fmt.Sprintf("0-%d", end))
	w.WriteHeader(http.StatusAccepted)
}

func parseContentRange(v string) (start, end int64) {
	s, e, ok := strings.Cut(v, "-")
	if !ok {
		return -1, -1
	}
	start, _ = strconv.ParseInt(s, 10, 64)
	end, _ = strconv.ParseInt(e, 10, 64)
	return start, end
}

// TestBlobUploadRetryAfterLostResponse is a regression test for
// ollama/ollama#20030: when a registry accepts a PATCH but the 202 response
// is lost, the retry must not replay the same Content-Range (the registry
// answers 404 BLOB_UPLOAD_INVALID). Instead the uploader checks the upload
// session offset and treats the already-accepted part as uploaded.
//
// Without the fix both subtests fail: the push retries the same range six
// times and fails with "max retries exceeded: http status 404 Not Found".
func TestBlobUploadRetryAfterLostResponse(t *testing.T) {
	const blobSize = 1 << 20 // single part; min part size is 100 MB

	tests := []struct {
		name         string
		failFirstGet bool // first offset check fails, forcing a 404 retry
		wantPatches  int
		wantGets     int
	}{
		{"LostResponse", false, 1, 1},
		{"LostResponseAndFailedStatusCheck", true, 2, 2},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			modelsDir := t.TempDir()
			t.Setenv("OLLAMA_MODELS", modelsDir)

			data := make([]byte, blobSize)
			for i := range data {
				data[i] = byte(i % 251)
			}
			data[0] = byte(len(tt.name))

			sum := sha256.Sum256(data)
			digest := fmt.Sprintf("sha256:%x", sum)

			blobPath, err := manifest.BlobsPath(digest)
			if err != nil {
				t.Fatalf("BlobsPath: %v", err)
			}
			if err := os.MkdirAll(filepath.Dir(blobPath), 0o755); err != nil {
				t.Fatalf("MkdirAll: %v", err)
			}
			if err := os.WriteFile(blobPath, data, 0o644); err != nil {
				t.Fatalf("WriteFile: %v", err)
			}

			reg := &fakeChunkedRegistry{
				acceptedEnd:  -1,
				dropFirst:    true,
				failFirstGet: tt.failFirstGet,
				uploadID:     "test-upload-id",
			}
			srv := httptest.NewServer(reg)
			defer srv.Close()

			u, err := url.Parse(srv.URL)
			if err != nil {
				t.Fatalf("url.Parse: %v", err)
			}

			name := model.Name{
				Host:           u.Host,
				Namespace:      "test",
				Model:          "trigger",
				Tag:            "latest",
				ProtocolScheme: "http",
			}

			ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
			defer cancel()

			err = uploadBlob(ctx, name, manifest.Layer{Digest: digest, Size: blobSize}, &registryOptions{}, func(api.ProgressResponse) {})
			if err != nil {
				t.Fatalf("uploadBlob: %v", err)
			}

			reg.mu.Lock()
			defer reg.mu.Unlock()
			if reg.patchCount != tt.wantPatches {
				t.Errorf("PATCH count = %d, want %d (ranges: %v)", reg.patchCount, tt.wantPatches, reg.patchRanges)
			}
			if reg.getCount != tt.wantGets {
				t.Errorf("GET status count = %d, want %d", reg.getCount, tt.wantGets)
			}
			if reg.finalizeCount != 1 {
				t.Errorf("finalize PUT count = %d, want 1", reg.finalizeCount)
			}
			for _, cr := range reg.patchRanges {
				if cr != "0-1048575" {
					t.Errorf("PATCH Content-Range = %q, want %q", cr, "0-1048575")
				}
			}
		})
	}
}

func TestParseUploadRange(t *testing.T) {
	tests := []struct {
		in   string
		want int64
	}{
		{"", -1},
		{"0--1", -1},
		{"0-0", 0},
		{"0-99999999", 99999999},
	}
	for _, tt := range tests {
		got, err := parseUploadRange(tt.in)
		if err != nil {
			t.Errorf("parseUploadRange(%q): %v", tt.in, err)
			continue
		}
		if got != tt.want {
			t.Errorf("parseUploadRange(%q) = %d, want %d", tt.in, got, tt.want)
		}
	}

	for _, bad := range []string{"bytes 0-99", "1-99", "0-x", "0"} {
		if _, err := parseUploadRange(bad); err == nil {
			t.Errorf("parseUploadRange(%q): expected error", bad)
		}
	}
}
