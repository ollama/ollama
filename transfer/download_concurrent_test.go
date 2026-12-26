package transfer

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"path/filepath"
	"sync/atomic"
	"testing"
	"testing/synctest"
)

// Use a direct response so the tests can count requests without depending on
// network timing or the number of GETs needed to resolve a blob.
func blobClient(blobs map[string][]byte, requests *atomic.Int32) *http.Client {
	return &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		requests.Add(1)
		data, ok := blobs[filepath.Base(r.URL.Path)]
		if !ok {
			return nil, errors.New("unexpected blob request")
		}
		return &http.Response{
			Request:       r,
			StatusCode:    http.StatusOK,
			Header:        make(http.Header),
			Body:          io.NopCloser(bytes.NewReader(data)),
			ContentLength: int64(len(data)),
		}, nil
	})}
}

func startDownload(ctx context.Context, opts DownloadOptions) <-chan error {
	done := make(chan error, 1)
	go func() { done <- Download(ctx, opts) }()
	return done
}

func TestDownloadSharedDestination(t *testing.T) {
	blob, data := createTestBlob(t, t.TempDir(), 128<<10)
	for _, scenario := range []string{"success", "cancel waiter", "cancel writer"} {
		t.Run(scenario, func(t *testing.T) {
			dir := t.TempDir()
			synctest.Test(t, func(t *testing.T) {
				var requests atomic.Int32
				opts := DownloadOptions{
					BaseURL: "https://registry.example",
					Client:  blobClient(map[string][]byte{blob.Digest: data}, &requests),
					DestDir: dir,
					Blobs:   []Blob{blob},
				}
				// Pause with the temporary file open, before the final rename.
				release := make(chan struct{})
				opts.Progress = func(n, total int64) {
					if n > 0 {
						<-release
					}
				}
				writerCtx, cancelWriter := context.WithCancel(t.Context())
				defer cancelWriter()
				writer := startDownload(writerCtx, opts)
				synctest.Wait()
				initial := requests.Load()
				if initial == 0 {
					t.Fatal("writer never started")
				}

				var progress atomic.Int64
				opts.Progress = func(n, total int64) { progress.Store(n) }
				waitCtx, cancelWait := context.WithCancel(t.Context())
				defer cancelWait()
				waiter := startDownload(waitCtx, opts)
				synctest.Wait()
				if got := requests.Load(); got != initial {
					t.Errorf("second pull made %d requests while the writer was active", got-initial)
				}

				switch scenario {
				case "cancel waiter":
					cancelWait()
					if err := <-waiter; !errors.Is(err, context.Canceled) {
						t.Errorf("waiter returned %v, want cancellation", err)
					}
				case "cancel writer":
					cancelWriter()
				}
				close(release)
				if err := <-writer; !errors.Is(err, writerCtx.Err()) {
					t.Errorf("writer returned %v, want %v", err, writerCtx.Err())
				}
				if scenario != "cancel waiter" {
					if err := <-waiter; err != nil {
						t.Fatal(err)
					}
					if got := progress.Load(); got != blob.Size {
						t.Errorf("waiter progress = %d, want %d", got, blob.Size)
					}
				}
				if got := requests.Load(); scenario != "cancel writer" && got != initial {
					t.Errorf("requests = %d, want %d", got, initial)
				}
				verifyBlob(t, dir, blob, data)
			})
		})
	}
}

func TestDownloadIndependentDestinations(t *testing.T) {
	src, dir, other := t.TempDir(), t.TempDir(), t.TempDir()
	a, dataA := createTestBlob(t, src, 1024)
	b, dataB := createTestBlob(t, src, 2048)
	synctest.Test(t, func(t *testing.T) {
		var requests atomic.Int32
		release := make(chan struct{})
		opts := DownloadOptions{
			BaseURL:     "https://registry.example",
			Client:      blobClient(map[string][]byte{a.Digest: dataA, b.Digest: dataB}, &requests),
			DestDir:     dir,
			Blobs:       []Blob{a},
			Concurrency: 1,
			Progress: func(n, total int64) {
				if n > 0 {
					<-release
				}
			},
		}
		first := startDownload(t.Context(), opts)
		synctest.Wait()

		// A waiter must not tie up the only worker needed for b.
		opts.Progress = nil
		opts.Blobs = []Blob{a, b}
		second := startDownload(t.Context(), opts)
		synctest.Wait()
		verifyBlob(t, dir, b, dataB)

		// The same digest in a different model directory is independent.
		opts.DestDir, opts.Blobs = other, []Blob{a}
		if err := Download(t.Context(), opts); err != nil {
			t.Error(err)
		}
		verifyBlob(t, other, a, dataA)
		close(release)
		for _, result := range []<-chan error{first, second} {
			if err := <-result; err != nil {
				t.Error(err)
			}
		}
		verifyBlob(t, dir, a, dataA)
	})
}

func TestDownloadDuplicateBlobInBatch(t *testing.T) {
	blob, data := createTestBlob(t, t.TempDir(), 1024)
	var requests atomic.Int32
	opts := DownloadOptions{
		BaseURL:     "https://registry.example",
		Client:      blobClient(map[string][]byte{blob.Digest: data}, &requests),
		DestDir:     t.TempDir(),
		Blobs:       []Blob{blob},
		Concurrency: 1,
	}
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	single := requests.Swap(0)

	// Both entries pass the initial cache check before the first one runs.
	opts.DestDir = t.TempDir()
	opts.Blobs = []Blob{blob, blob}
	var completed, total int64
	opts.Progress = func(n, size int64) { completed, total = n, size }
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	if got := requests.Load(); got != single {
		t.Errorf("requests = %d, want one transfer (%d requests)", got, single)
	}
	if completed != 2*blob.Size || completed != total {
		t.Errorf("progress = %d/%d, want both entries accounted for", completed, total)
	}
	verifyBlob(t, opts.DestDir, blob, data)
}
