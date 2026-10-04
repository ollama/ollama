package transfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// testRegistry is a registry that redirects blob requests to a separate CDN
// server, like registry.ollama.ai and R2. Hooks inject faults.
type testRegistry struct {
	blobs    map[string][]byte
	registry *httptest.Server
	cdn      *httptest.Server

	direct bool   // the registry serves blobs itself instead of redirecting
	token  string // the registry requires this bearer token

	registryHits atomic.Int64
	served       atomic.Int64 // body bytes the CDN sent
	active       atomic.Int64
	maxActive    atomic.Int64

	mu     sync.Mutex
	hook   cdnHook
	ranges []string // Range headers the CDN saw, in order
	auth   []string // Authorization headers the CDN saw
}

// cdnHook may answer a CDN request itself, returning true if it did.
type cdnHook func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool

func (tr *testRegistry) setHook(h cdnHook) {
	tr.mu.Lock()
	tr.hook = h
	tr.mu.Unlock()
}

func newTestRegistry(t *testing.T, blobs ...[]byte) *testRegistry {
	t.Helper()
	tr := &testRegistry{blobs: make(map[string][]byte)}
	for _, b := range blobs {
		tr.blobs[digestOf(b)] = b
	}
	tr.cdn = httptest.NewServer(http.HandlerFunc(tr.serveCDN))
	tr.registry = httptest.NewServer(http.HandlerFunc(tr.serveRegistry))
	t.Cleanup(tr.registry.Close)
	t.Cleanup(tr.cdn.Close)
	return tr
}

func (tr *testRegistry) serveRegistry(w http.ResponseWriter, r *http.Request) {
	tr.registryHits.Add(1)
	if tr.token != "" && r.Header.Get("Authorization") != "Bearer "+tr.token {
		w.Header().Set("WWW-Authenticate", `Bearer realm="http://auth.invalid/token",service="test",scope="repository:library/_:pull"`)
		w.WriteHeader(http.StatusUnauthorized)
		return
	}
	digest := path.Base(r.URL.Path)
	if _, ok := tr.blobs[digest]; !ok {
		http.NotFound(w, r)
		return
	}
	if tr.direct {
		tr.serveBlob(w, r, digest)
		return
	}
	http.Redirect(w, r, tr.cdn.URL+"/cdn/"+digest, http.StatusTemporaryRedirect)
}

func (tr *testRegistry) serveCDN(w http.ResponseWriter, r *http.Request) {
	n := tr.active.Add(1)
	defer tr.active.Add(-1)
	for m := tr.maxActive.Load(); n > m && !tr.maxActive.CompareAndSwap(m, n); m = tr.maxActive.Load() {
	}

	tr.mu.Lock()
	tr.ranges = append(tr.ranges, r.Header.Get("Range"))
	tr.auth = append(tr.auth, r.Header.Get("Authorization"))
	hook := tr.hook
	tr.mu.Unlock()

	digest := path.Base(r.URL.Path)
	if hook != nil && hook(w, r, digest, rangeStart(r)) {
		return
	}
	tr.serveBlob(w, r, digest)
}

func (tr *testRegistry) serveBlob(w http.ResponseWriter, r *http.Request, digest string) {
	data, ok := tr.blobs[digest]
	if !ok {
		http.NotFound(w, r)
		return
	}
	http.ServeContent(&countingWriter{ResponseWriter: w, n: &tr.served}, r, "", time.Time{}, bytes.NewReader(data))
}

func (tr *testRegistry) options(dir string, blobs ...Blob) DownloadOptions {
	return DownloadOptions{
		Blobs:             blobs,
		BaseURL:           tr.registry.URL,
		DestDir:           dir,
		AllowPrivateHosts: true, // the test servers are on loopback
	}
}

func (tr *testRegistry) seenRanges() []string {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	return append([]string(nil), tr.ranges...)
}

type countingWriter struct {
	http.ResponseWriter
	n *atomic.Int64
}

func (w *countingWriter) Write(b []byte) (int, error) {
	n, err := w.ResponseWriter.Write(b)
	w.n.Add(int64(n))
	return n, err
}

func (w *countingWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func rangeStart(r *http.Request) int64 {
	first, _, _ := strings.Cut(strings.TrimPrefix(r.Header.Get("Range"), "bytes="), "-")
	n, _ := strconv.ParseInt(first, 10, 64)
	return n
}

// randomBlob returns size bytes that differ at every offset, so a chunk
// written in the wrong place can't go unnoticed.
func randomBlob(size int, seed uint64) ([]byte, Blob) {
	data := make([]byte, size)
	r := rand.New(rand.NewPCG(seed, seed))
	for i := range data {
		data[i] = byte(r.Uint32())
	}
	return data, Blob{Digest: digestOf(data), Size: int64(size)}
}

func digestOf(data []byte) string {
	return fmt.Sprintf("sha256:%x", sha256.Sum256(data))
}

// smallChunks shrinks the range and small-blob sizes so that tests can split
// blobs into many ranges without much data, and makes retries quick.
func smallChunks(t *testing.T) {
	t.Helper()
	oldChunk, oldSmall, oldDelay, oldWindow := chunkSize, smallSize, retryDelay, retryWindow
	chunkSize, smallSize, retryDelay, retryWindow = 64<<10, 16<<10, time.Millisecond, 500*time.Millisecond
	t.Cleanup(func() { chunkSize, smallSize, retryDelay, retryWindow = oldChunk, oldSmall, oldDelay, oldWindow })
}

func checkBlob(t *testing.T, dir string, b Blob, want []byte) {
	t.Helper()
	got, err := os.ReadFile(filepath.Join(dir, digestToPath(b.Digest)))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("%s: content differs", b.Digest[:19])
	}
}

// checkClean fails if a download left partial files behind.
func checkClean(t *testing.T, dir string) {
	t.Helper()
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.Contains(e.Name(), "partial") {
			t.Errorf("left behind %s", e.Name())
		}
	}
}

func TestDownloadBlobsOfEverySize(t *testing.T) {
	smallChunks(t)
	var datas [][]byte
	var blobs []Blob
	for i, size := range []int{0, 1, 1000, int(smallSize), 40 << 10, int(chunkSize) - 1, int(chunkSize), int(chunkSize) + 1, 5*int(chunkSize) + 12345} {
		data, b := randomBlob(size, uint64(i))
		datas, blobs = append(datas, data), append(blobs, b)
	}
	tr := newTestRegistry(t, datas...)
	dir := t.TempDir()

	if err := Download(t.Context(), tr.options(dir, blobs...)); err != nil {
		t.Fatal(err)
	}
	for i, b := range blobs {
		checkBlob(t, dir, b, datas[i])
	}
	checkClean(t, dir)
}

func TestDownloadParallelRanges(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(20*int(chunkSize)+7, 1)
	tr := newTestRegistry(t, data)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		time.Sleep(20 * time.Millisecond) // keep requests in flight long enough to overlap
		return false
	})
	dir := t.TempDir()

	if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, blob, data)

	if got := tr.maxActive.Load(); got < minStreams {
		t.Errorf("max concurrent range requests = %d, want at least %d", got, minStreams)
	}
	// Every chunk is fetched exactly once, as one aligned range.
	seen := make(map[string]int)
	for _, r := range tr.seenRanges() {
		seen[r]++
	}
	for i := range 21 {
		start := int64(i) * chunkSize
		end := min(start+chunkSize, blob.Size) - 1
		if r := fmt.Sprintf("bytes=%d-%d", start, end); seen[r] != 1 {
			t.Errorf("%s requested %d times", r, seen[r])
		}
	}
	if len(seen) != 21 {
		t.Errorf("saw %d distinct ranges, want 21: %v", len(seen), seen)
	}
}

func TestDownloadFromRegistryDirectly(t *testing.T) {
	smallChunks(t)
	small, smallBlob := randomBlob(1000, 1)
	large, largeBlob := randomBlob(3*int(chunkSize), 2)
	tr := newTestRegistry(t, small, large)
	tr.direct = true
	dir := t.TempDir()

	if err := Download(t.Context(), tr.options(dir, smallBlob, largeBlob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, smallBlob, small)
	checkBlob(t, dir, largeBlob, large)
	// One request per blob or chunk: nothing is fetched just to find out
	// where the blob lives.
	if got := tr.registryHits.Load(); got != 4 {
		t.Errorf("registry requests = %d, want 4", got)
	}
}

func TestDownloadSkipsExisting(t *testing.T) {
	data, blob := randomBlob(1000, 1)
	tr := newTestRegistry(t, data)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, digestToPath(blob.Digest)), data, 0o644); err != nil {
		t.Fatal(err)
	}

	var last []int64
	opts := tr.options(dir, blob)
	opts.Progress = func(completed []int64) { last = completed }
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	if n := tr.registryHits.Load(); n != 0 {
		t.Errorf("registry requests = %d, want 0", n)
	}
	if len(last) != 1 || last[0] != blob.Size {
		t.Errorf("final progress = %v, want [%d]", last, blob.Size)
	}
}

func TestDownloadProgress(t *testing.T) {
	smallChunks(t)
	a, blobA := randomBlob(1000, 1)
	b, blobB := randomBlob(4*int(chunkSize), 2)
	tr := newTestRegistry(t, a, b)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		time.Sleep(150 * time.Millisecond) // long enough for a few progress ticks
		return false
	})

	var mu sync.Mutex
	var calls [][]int64
	// A blob may appear twice, as when the config is also a layer.
	opts := tr.options(t.TempDir(), blobA, blobB, blobA)
	opts.Progress = func(completed []int64) {
		mu.Lock()
		calls = append(calls, completed)
		mu.Unlock()
	}
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}

	if len(calls) < 2 {
		t.Fatalf("got %d progress calls, want several", len(calls))
	}
	for i, c := range calls {
		if len(c) != 3 {
			t.Fatalf("call %d has %d entries, want 3", i, len(c))
		}
		if i > 0 && c[1] < calls[i-1][1] {
			t.Errorf("call %d: progress went backwards from %d to %d", i, calls[i-1][1], c[1])
		}
	}
	if final := calls[len(calls)-1]; final[0] != blobA.Size || final[1] != blobB.Size || final[2] != blobA.Size {
		t.Errorf("final progress = %v", final)
	}
}

func TestDownloadResume(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(10*int(chunkSize)+999, 1)
	tr := newTestRegistry(t, data)
	dir := t.TempDir()

	// The first pull gets chunks 0-3 and half of chunk 4, then is cancelled.
	ctx, cancel := context.WithCancel(t.Context())
	half := chunkSize / 2
	var once sync.Once
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		switch {
		case start < 4*chunkSize:
			return false
		case start == 4*chunkSize:
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, start+chunkSize-1, blob.Size))
			w.Header().Set("Content-Length", strconv.FormatInt(chunkSize, 10))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(data[start : start+half])
			w.(http.Flusher).Flush()
			// Cancel once chunks 0-3 are on disk and half of 4 has had time to land.
			go func() {
				for tr.served.Load() < 4*chunkSize {
					time.Sleep(time.Millisecond)
				}
				time.Sleep(100 * time.Millisecond)
				once.Do(cancel)
			}()
		}
		<-r.Context().Done()
		return true
	})
	if err := Download(ctx, tr.options(dir, blob)); !errors.Is(err, context.Canceled) {
		t.Fatalf("first pull: %v, want context.Canceled", err)
	}
	if _, err := os.Stat(filepath.Join(dir, digestToPath(blob.Digest)+"-partial.json")); err != nil {
		t.Fatalf("no saved progress: %v", err)
	}

	// The second pull fetches only what's missing.
	tr.setHook(nil)
	tr.mu.Lock()
	tr.ranges = nil
	tr.mu.Unlock()
	tr.served.Store(0)
	if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, blob, data)
	checkClean(t, dir)

	for _, r := range tr.seenRanges() {
		if rangeStart(&http.Request{Header: http.Header{"Range": {r}}}) < 4*chunkSize+half {
			t.Errorf("refetched %s", r)
		}
	}
	if want := blob.Size - 4*chunkSize - half; tr.served.Load() != want {
		t.Errorf("second pull fetched %d bytes, want %d", tr.served.Load(), want)
	}
}

func TestDownloadResumeVerifiesBytesOnDisk(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(4*int(chunkSize), 1)
	tr := newTestRegistry(t, data)
	dir := t.TempDir()
	dest := filepath.Join(dir, digestToPath(blob.Digest))

	// Pretend an earlier pull got the first two chunks, but the bytes on disk
	// were damaged after it recorded them.
	bad := bytes.Clone(data[:2*chunkSize])
	bad[100] ^= 0xff
	if err := os.WriteFile(dest+"-partial", bad, 0o644); err != nil {
		t.Fatal(err)
	}
	record := fmt.Sprintf(`{"size":%d,"chunk":%d,"written":[%d,%d,0,0]}`, blob.Size, chunkSize, chunkSize, chunkSize)
	if err := os.WriteFile(dest+"-partial.json", []byte(record), 0o644); err != nil {
		t.Fatal(err)
	}

	err := Download(t.Context(), tr.options(dir, blob))
	if !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("got %v, want ErrDigestMismatch", err)
	}
	if _, err := os.Stat(dest); err == nil {
		t.Error("a corrupt blob was kept")
	}
	checkClean(t, dir)

	// The partial state was discarded, so the next pull starts over and succeeds.
	if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, blob, data)
}

func TestDownloadIgnoresUnusablePartialState(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(3*int(chunkSize), 1)
	for name, record := range map[string]string{
		"garbage":       `{not json`,
		"other size":    fmt.Sprintf(`{"size":%d,"chunk":%d,"written":[0,0,0]}`, blob.Size+1, chunkSize),
		"other chunk":   fmt.Sprintf(`{"size":%d,"chunk":%d,"written":[0,0,0]}`, blob.Size, chunkSize*2),
		"past the file": fmt.Sprintf(`{"size":%d,"chunk":%d,"written":[%d,0,0]}`, blob.Size, chunkSize, chunkSize),
	} {
		t.Run(name, func(t *testing.T) {
			tr := newTestRegistry(t, data)
			dir := t.TempDir()
			dest := filepath.Join(dir, digestToPath(blob.Digest))
			os.WriteFile(dest+"-partial", []byte("short"), 0o644)
			os.WriteFile(dest+"-partial.json", []byte(record), 0o644)

			if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
				t.Fatal(err)
			}
			checkBlob(t, dir, blob, data)
			if tr.served.Load() != blob.Size {
				t.Errorf("fetched %d bytes, want the whole blob (%d)", tr.served.Load(), blob.Size)
			}
		})
	}
}

func TestDownloadCorruptData(t *testing.T) {
	smallChunks(t)
	for name, size := range map[string]int{"whole": 1000, "chunked": 3*int(chunkSize) + 5} {
		t.Run(name, func(t *testing.T) {
			data, blob := randomBlob(size, 1)
			tr := newTestRegistry(t, data)
			var requests atomic.Int64
			tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
				requests.Add(1)
				if start != 0 {
					return false
				}
				bad := bytes.Clone(data)
				bad[0] ^= 0xff
				http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(bad))
				return true
			})
			dir := t.TempDir()

			err := Download(t.Context(), tr.options(dir, blob))
			if !errors.Is(err, ErrDigestMismatch) {
				t.Fatalf("got %v, want ErrDigestMismatch", err)
			}
			if _, err := os.Stat(filepath.Join(dir, digestToPath(blob.Digest))); err == nil {
				t.Error("the corrupt blob was kept")
			}
			checkClean(t, dir)
			// Bad content isn't retried: the source would serve it again.
			if want := (blob.Size + chunkSize - 1) / chunkSize; requests.Load() > want {
				t.Errorf("made %d requests, want at most %d", requests.Load(), want)
			}
		})
	}
}

func TestDownloadStalls(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(3*int(chunkSize), 1)
	small, smallBlob := randomBlob(1000, 2)
	tr := newTestRegistry(t, data, small)

	// Stall chunk 1 midway, and the small blob before its first byte. Each
	// stalls only once.
	var stalledChunk, stalledSmall atomic.Bool
	half := chunkSize / 2
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		switch {
		case digest == smallBlob.Digest && !stalledSmall.Swap(true):
		case start == chunkSize && !stalledChunk.Swap(true):
			w.Header().Set("Content-Length", strconv.FormatInt(chunkSize, 10))
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, start+chunkSize-1, blob.Size))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(data[start : start+half])
			w.(http.Flusher).Flush()
		default:
			return false
		}
		<-r.Context().Done()
		return true
	})
	old := stallTimeout
	stallTimeout = 200 * time.Millisecond
	t.Cleanup(func() { stallTimeout = old })
	dir := t.TempDir()

	if err := Download(t.Context(), tr.options(dir, blob, smallBlob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, blob, data)
	checkBlob(t, dir, smallBlob, small)

	// The retry of the stalled chunk picks up where its bytes stopped.
	resumed := fmt.Sprintf("bytes=%d-%d", chunkSize+half, 2*chunkSize-1)
	if !strings.Contains(strings.Join(tr.seenRanges(), " "), resumed) {
		t.Errorf("no request for %s in %v", resumed, tr.seenRanges())
	}
}

func TestDownloadRestartsSlowRequests(t *testing.T) {
	smallChunks(t)
	old := stallTimeout
	stallTimeout = 300 * time.Millisecond
	t.Cleanup(func() { stallTimeout = old })
	data, blob := randomBlob(8*int(chunkSize), 1)
	tr := newTestRegistry(t, data)

	// Ranges arrive at a steady pace, except that the first request for one
	// of them crawls, though never so slowly that it stalls.
	slow := 7 * chunkSize
	var crawled atomic.Bool
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		_, last, _ := strings.Cut(r.Header.Get("Range"), "-")
		end, _ := strconv.ParseInt(last, 10, 64)
		piece, pause := int64(8<<10), 5*time.Millisecond
		if start == slow && !crawled.Swap(true) {
			piece, pause = 1<<10, 20*time.Millisecond
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, blob.Size))
		w.Header().Set("Content-Length", strconv.FormatInt(end+1-start, 10))
		w.WriteHeader(http.StatusPartialContent)
		for off := start; off <= end; off += piece {
			if _, err := w.Write(data[off:min(off+piece, end+1)]); err != nil {
				return true
			}
			w.(http.Flusher).Flush()
			time.Sleep(pause)
		}
		return true
	})
	dir := t.TempDir()

	if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, blob, data)

	// The crawling request was given up on, and its retry picked up where it
	// stopped.
	resumed := false
	for _, r := range tr.seenRanges() {
		start := rangeStart(&http.Request{Header: http.Header{"Range": {r}}})
		resumed = resumed || (start > slow && start < slow+chunkSize)
	}
	if !resumed {
		t.Errorf("no request continued the slow range: %v", tr.seenRanges())
	}
}

func TestDownloadRetries(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(2*int(chunkSize), 1)

	t.Run("server errors", func(t *testing.T) {
		tr := newTestRegistry(t, data)
		var failures atomic.Int64
		tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			if failures.Add(1) <= 3 {
				http.Error(w, "unavailable", http.StatusServiceUnavailable)
				return true
			}
			return false
		})
		dir := t.TempDir()
		if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
			t.Fatal(err)
		}
		checkBlob(t, dir, blob, data)
	})

	t.Run("expired redirect", func(t *testing.T) {
		// The CDN refuses a URL once it's been used; the registry hands out
		// a fresh one.
		tr := newTestRegistry(t, data)
		var used sync.Map
		tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			if _, seen := used.LoadOrStore(r.URL.RawQuery, true); seen {
				http.Error(w, "expired", http.StatusForbidden)
				return true
			}
			return false
		})
		tr.registry.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := tr.registryHits.Add(1)
			http.Redirect(w, r, fmt.Sprintf("%s/cdn/%s?sig=%d", tr.cdn.URL, path.Base(r.URL.Path), n), http.StatusTemporaryRedirect)
		})
		dir := t.TempDir()
		if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
			t.Fatal(err)
		}
		checkBlob(t, dir, blob, data)
	})

	t.Run("gives up", func(t *testing.T) {
		tr := newTestRegistry(t, data)
		tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			http.Error(w, "unavailable", http.StatusServiceUnavailable)
			return true
		})
		err := Download(t.Context(), tr.options(t.TempDir(), blob))
		if err == nil || !strings.Contains(err.Error(), "no progress") {
			t.Fatalf("got %v, want an error after no progress", err)
		}
	})
}

func TestDownloadAuth(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(2*int(chunkSize)+10, 1)
	tr := newTestRegistry(t, data)
	tr.token = "fresh"

	var refreshes atomic.Int64
	opts := tr.options(t.TempDir(), blob)
	opts.Token = "stale"
	opts.GetToken = func(ctx context.Context, ch AuthChallenge) (string, error) {
		refreshes.Add(1)
		if ch.Realm != "http://auth.invalid/token" || ch.Scope != "repository:library/_:pull" {
			t.Errorf("challenge = %+v", ch)
		}
		return "fresh", nil
	}
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, opts.DestDir, blob, data)

	// Concurrent 401s share one refresh, and the token never leaves the
	// registry host.
	if n := refreshes.Load(); n != 1 {
		t.Errorf("token refreshed %d times, want 1", n)
	}
	tr.mu.Lock()
	defer tr.mu.Unlock()
	for _, a := range tr.auth {
		if a != "" {
			t.Errorf("CDN received Authorization %q", a)
		}
	}
}

func TestDownloadWithoutRangeSupport(t *testing.T) {
	smallChunks(t)
	small, smallBlob := randomBlob(1000, 1)
	large, largeBlob := randomBlob(3*int(chunkSize), 2)
	tr := newTestRegistry(t, small, large)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		w.Write(tr.blobs[digest]) // always the whole blob, ignoring Range
		return true
	})
	dir := t.TempDir()

	// Whole-blob downloads don't need ranges; chunked ones fail clearly rather
	// than writing data at the wrong offsets.
	if err := Download(t.Context(), tr.options(dir, smallBlob)); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, smallBlob, small)
	if err := Download(t.Context(), tr.options(dir, largeBlob)); !errors.Is(err, errNoRange) {
		t.Fatalf("got %v, want errNoRange", err)
	}
}

func TestDownloadConcurrentPulls(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(6*int(chunkSize)+1, 1)
	small, smallBlob := randomBlob(1000, 2)
	tr := newTestRegistry(t, data, small)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		time.Sleep(20 * time.Millisecond)
		return false
	})
	dir := t.TempDir()

	var wg sync.WaitGroup
	errs := make([]error, 2)
	for i := range errs {
		wg.Go(func() { errs[i] = Download(t.Context(), tr.options(dir, blob, smallBlob)) })
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	checkBlob(t, dir, blob, data)
	checkBlob(t, dir, smallBlob, small)
	if want := blob.Size + smallBlob.Size; tr.served.Load() != want {
		t.Errorf("served %d bytes for two pulls, want %d (one copy)", tr.served.Load(), want)
	}
}

func TestDownloadConcurrentPullTakesOver(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(6*int(chunkSize), 1)
	tr := newTestRegistry(t, data)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		time.Sleep(50 * time.Millisecond)
		return false
	})
	dir := t.TempDir()

	// The first pull owns the download; the second waits on it. Cancelling
	// the first must not fail the second.
	ctx, cancel := context.WithCancel(t.Context())
	first := make(chan error)
	go func() { first <- Download(ctx, tr.options(dir, blob)) }()
	for tr.served.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	second := make(chan error)
	go func() { second <- Download(t.Context(), tr.options(dir, blob)) }()
	time.Sleep(20 * time.Millisecond)
	cancel()

	if err := <-first; !errors.Is(err, context.Canceled) {
		t.Errorf("first pull: %v, want context.Canceled", err)
	}
	if err := <-second; err != nil {
		t.Fatalf("second pull: %v", err)
	}
	checkBlob(t, dir, blob, data)
	checkClean(t, dir)
}

func TestDownloadFailsFast(t *testing.T) {
	smallChunks(t)
	retryWindow = time.Minute // long enough that only failing fast can pass
	data, blob := randomBlob(1000, 1)

	t.Run("missing blob", func(t *testing.T) {
		tr := newTestRegistry(t) // has no blobs
		err := Download(t.Context(), tr.options(t.TempDir(), blob))
		if !errors.Is(err, errUnavailable) || !strings.Contains(err.Error(), "404") {
			t.Fatalf("got %v, want a 404", err)
		}
		if n := tr.registryHits.Load(); n != 1 {
			t.Errorf("made %d requests, want 1", n)
		}
	})

	t.Run("refused by the registry", func(t *testing.T) {
		tr := newTestRegistry(t, data)
		tr.registry.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			tr.registryHits.Add(1)
			http.Error(w, "denied", http.StatusForbidden)
		})
		if err := Download(t.Context(), tr.options(t.TempDir(), blob)); !errors.Is(err, errUnavailable) {
			t.Fatalf("got %v, want errUnavailable", err)
		}
		if n := tr.registryHits.Load(); n != 1 {
			t.Errorf("made %d requests, want 1", n)
		}
	})

	t.Run("range past the end", func(t *testing.T) {
		tr := newTestRegistry(t, data)
		tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			http.Error(w, "", http.StatusRequestedRangeNotSatisfiable)
			return true
		})
		if err := Download(t.Context(), tr.options(t.TempDir(), blob)); !errors.Is(err, errUnavailable) {
			t.Fatalf("got %v, want errUnavailable", err)
		}
	})

	t.Run("token still rejected", func(t *testing.T) {
		tr := newTestRegistry(t, data)
		tr.token = "secret"
		opts := tr.options(t.TempDir(), blob)
		opts.GetToken = func(context.Context, AuthChallenge) (string, error) { return "wrong", nil }
		if err := Download(t.Context(), opts); !errors.Is(err, errUnavailable) {
			t.Fatalf("got %v, want errUnavailable", err)
		}
		if n := tr.registryHits.Load(); n != 2 {
			t.Errorf("made %d requests, want 2 (one with a fresh token)", n)
		}
	})
}

func TestDownloadHonorsRetryAfter(t *testing.T) {
	smallChunks(t)
	retryWindow = 5 * time.Second
	data, blob := randomBlob(1000, 1)
	tr := newTestRegistry(t, data)
	var limited atomic.Bool
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		if limited.Swap(true) {
			return false
		}
		w.Header().Set("Retry-After", "1")
		http.Error(w, "slow down", http.StatusTooManyRequests)
		return true
	})
	dir := t.TempDir()

	began := time.Now()
	if err := Download(t.Context(), tr.options(dir, blob)); err != nil {
		t.Fatal(err)
	}
	if el := time.Since(began); el < 900*time.Millisecond {
		t.Errorf("retried after %s, before the second the server asked for", el)
	}
	checkBlob(t, dir, blob, data)
}

func TestDownloadRejectsUnexpectedResponses(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(3*int(chunkSize), 1)
	for name, hook := range map[string]cdnHook{
		"wrong length": func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			io.WriteString(w, "<html>log in to continue</html>")
			return true
		},
		"wrong range": func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start+1, start+chunkSize, blob.Size))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(data[start+1 : min(start+1+chunkSize, blob.Size)])
			return true
		},
	} {
		t.Run(name, func(t *testing.T) {
			tr := newTestRegistry(t, data)
			tr.setHook(hook)
			dir := t.TempDir()

			// Nothing is written, so there's nothing to throw away later.
			if err := Download(t.Context(), tr.options(dir, blob)); !errors.Is(err, errResponse) {
				t.Fatalf("got %v, want errResponse", err)
			}
			if fi, err := os.Stat(filepath.Join(dir, digestToPath(blob.Digest)) + "-partial"); err == nil && fi.Size() > 0 {
				t.Errorf("wrote %d bytes of the wrong response", fi.Size())
			}
		})
	}
}

func TestDownloadKeepsSlowRequestsWhileWorkRemains(t *testing.T) {
	smallChunks(t)
	old := stallTimeout
	stallTimeout = 300 * time.Millisecond
	t.Cleanup(func() { stallTimeout = old })
	data, blob := randomBlob(16*int(chunkSize), 1)
	tr := newTestRegistry(t, data)
	// Range 1 crawls while one worker has the rest of the blob still to do:
	// the link is busy, so a slow request holds nothing up.
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		piece, pause := int64(8<<10), 25*time.Millisecond
		if start == chunkSize {
			piece, pause = 1<<10, 20*time.Millisecond
		}
		_, last, _ := strings.Cut(r.Header.Get("Range"), "-")
		end, _ := strconv.ParseInt(last, 10, 64)
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, blob.Size))
		w.Header().Set("Content-Length", strconv.FormatInt(end+1-start, 10))
		w.WriteHeader(http.StatusPartialContent)
		for off := start; off <= end; off += piece {
			if _, err := w.Write(data[off:min(off+piece, end+1)]); err != nil {
				return true
			}
			w.(http.Flusher).Flush()
			time.Sleep(pause)
		}
		return true
	})
	dir := t.TempDir()
	opts := tr.options(dir, blob)
	opts.MaxStreams = 2

	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, blob, data)
	for _, r := range tr.seenRanges() {
		if start := rangeStart(&http.Request{Header: http.Header{"Range": {r}}}); start > chunkSize && start < 2*chunkSize {
			t.Errorf("restarted the slow request while work remained: %s", r)
		}
	}
}

func TestDownloadDetectsReplacedPartial(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("an open file can't be replaced on Windows")
	}
	smallChunks(t)
	data, blob := randomBlob(3*int(chunkSize), 1)
	tr := newTestRegistry(t, data)
	dir := t.TempDir()
	dest := filepath.Join(dir, digestToPath(blob.Digest))
	// Another process starts the blob over while this one fetches its last
	// range.
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		if start == 2*chunkSize {
			os.Remove(dest + "-partial")
			os.WriteFile(dest+"-partial", make([]byte, blob.Size), 0o644)
		}
		return false
	})

	err := Download(t.Context(), tr.options(dir, blob))
	if err == nil || !strings.Contains(err.Error(), "replaced") {
		t.Fatalf("got %v, want an error about the replaced partial file", err)
	}
	if _, err := os.Stat(dest); err == nil {
		t.Error("a file that wasn't verified was put in place")
	}
}

func TestClientRejectsPrivateAddresses(t *testing.T) {
	// The address check runs on the connection itself, so it holds even if
	// DNS changes between validation and dialing.
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	defer server.Close()
	registry, _ := url.Parse("https://registry.example.com")

	resp, err := newClient(registry, false).Get(server.URL)
	if err == nil {
		resp.Body.Close()
	}
	if !errors.Is(err, errRedirectNotAllowed) {
		t.Errorf("got %v, want errRedirectNotAllowed", err)
	}

	// The registry itself may be private: the user chose it.
	local, _ := url.Parse(server.URL)
	for _, c := range []*http.Client{newClient(local, false), newClient(registry, true)} {
		resp, err := c.Get(server.URL)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}
}

func TestDownloadRejectsInvalidSizes(t *testing.T) {
	tr := newTestRegistry(t)
	digest := digestOf([]byte("x"))
	for _, size := range []int64{-1, -64 << 20, math.MinInt64, maxBlobSize + 1, math.MaxInt64} {
		err := Download(t.Context(), tr.options(t.TempDir(), Blob{Digest: digest, Size: size}))
		if err == nil || !strings.Contains(err.Error(), "invalid size") {
			t.Errorf("size %d: got %v, want an invalid size error", size, err)
		}
	}
	if n := tr.registryHits.Load(); n != 0 {
		t.Errorf("made %d requests for blobs with invalid sizes", n)
	}
}

func TestPermanentErrors(t *testing.T) {
	// A redirect target that doesn't resolve may resolve on the next try; one
	// that resolves to a private address won't change.
	u, _ := url.Parse("https://no-such-host.invalid/blob")
	if err := ValidateRedirectTarget(t.Context(), u, "https://registry.example.com", false); err == nil || permanent(err) {
		t.Errorf("unresolvable redirect target: err %v, permanent %v; want a retryable error", err, permanent(err))
	}
	u, _ = url.Parse("https://127.0.0.1/blob")
	if err := ValidateRedirectTarget(t.Context(), u, "https://registry.example.com", false); err == nil || !permanent(err) {
		t.Errorf("private redirect target: err %v, permanent %v; want a permanent error", err, permanent(err))
	}
	untrusted := &url.Error{Op: "Get", URL: "https://cdn.example.com", Err: &tls.CertificateVerificationError{Err: x509.UnknownAuthorityError{}}}
	if !permanent(untrusted) {
		t.Error("an untrusted certificate is retried")
	}
}

func TestDownloadBoundsOpenBlobs(t *testing.T) {
	// An MLX model is well over a thousand blobs. Only those a worker is on
	// may hold an open file.
	var datas [][]byte
	var blobs []Blob
	for i := range 3 * maxStreams {
		data, b := randomBlob(1000, uint64(i))
		datas, blobs = append(datas, data), append(blobs, b)
	}
	tr := newTestRegistry(t, datas...)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		time.Sleep(100 * time.Millisecond) // long enough for progress to sample mid-pull
		return false
	})
	dir := t.TempDir()

	var peak int
	opts := tr.options(dir, blobs...)
	opts.Progress = func([]int64) {
		entries, _ := os.ReadDir(dir)
		open := 0
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), "-partial") {
				open++
			}
		}
		peak = max(peak, open)
	}
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	if peak > maxStreams {
		t.Errorf("%d blobs were open at once, want at most %d", peak, maxStreams)
	}
	checkClean(t, dir)
}

func TestDownloadMaxStreams(t *testing.T) {
	smallChunks(t)
	data, blob := randomBlob(12*int(chunkSize), 1)
	datas, blobs := [][]byte{data}, []Blob{blob}
	for i := range 6 {
		d, b := randomBlob(1000, uint64(i+2))
		datas, blobs = append(datas, d), append(blobs, b)
	}
	tr := newTestRegistry(t, datas...)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		time.Sleep(20 * time.Millisecond) // keep requests in flight long enough to overlap
		return false
	})
	opts := tr.options(t.TempDir(), blobs...)
	opts.MaxStreams = 2
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, opts.DestDir, blob, data)
	if got := tr.maxActive.Load(); got > 2 {
		t.Errorf("%d requests at once, want at most 2", got)
	}
}

func TestLoadDropsUnusableRecord(t *testing.T) {
	smallChunks(t)
	b := &blob{Blob: Blob{Size: 3 * chunkSize}, path: filepath.Join(t.TempDir(), "blob")}
	if err := os.WriteFile(b.record(), []byte(`{"chunk":1,"written":[5]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(b.partial(), []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	b.load()
	for _, name := range []string{b.record(), b.partial()} {
		if _, err := os.Stat(name); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("kept %s, which didn't fit: %v", filepath.Base(name), err)
		}
	}
}
