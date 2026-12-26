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
	"net"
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

// smallChunks shrinks the range size so that tests can split blobs into many
// ranges without much data, and makes retries quick.
func smallChunks(t *testing.T) {
	t.Helper()
	oldChunk, oldDelay, oldWindow := chunkSize, retryDelay, retryWindow
	chunkSize, retryDelay, retryWindow = 64<<10, time.Millisecond, 500*time.Millisecond
	t.Cleanup(func() { chunkSize, retryDelay, retryWindow = oldChunk, oldDelay, oldWindow })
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
	for i, size := range []int{0, 1, 1000, 16 << 10, 40 << 10, int(chunkSize) - 1, int(chunkSize), int(chunkSize) + 1, 5*int(chunkSize) + 12345} {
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

	if got := tr.maxActive.Load(); got < 10 {
		t.Errorf("max concurrent range requests = %d, want most of the 21 at once", got)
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
	opts := tr.options(dir, blob)
	opts.MaxStreams = 2 // so the first pull is still going when it's cancelled
	first := make(chan error)
	go func() { first <- Download(ctx, opts) }()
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
	dir := t.TempDir()
	tr := newTestRegistry(t, datas...)

	// Hold a full batch of single-range requests at the CDN. Reading the
	// directory while workers rename files and open the next ones can count
	// partials from two different batches in one ReadDir call.
	var mu sync.Mutex
	var waiting int
	batch := make(chan struct{})
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		mu.Lock()
		ready := batch
		waiting++
		if waiting == maxStreams {
			entries, err := os.ReadDir(dir)
			if err != nil {
				t.Error(err)
			}
			open := 0
			for _, e := range entries {
				if strings.HasSuffix(e.Name(), "-partial") {
					open++
				}
			}
			if open != maxStreams {
				t.Errorf("%d partial blobs with %d requests blocked", open, maxStreams)
			}
			close(ready)
			batch = make(chan struct{})
			waiting = 0
		}
		mu.Unlock()

		select {
		case <-ready:
			return false
		case <-r.Context().Done():
			return true
		}
	})
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	if err := Download(ctx, tr.options(dir, blobs...)); err != nil {
		t.Fatal(err)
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

func TestDownloadRangePlan(t *testing.T) {
	for _, tc := range []struct {
		size, chunk int64
		streams     int
	}{
		{0, 64 << 20, 64}, {64 << 20, 64 << 20, 64}, {64<<20 + 1, 16 << 20, 16},
		{1 << 30, 16 << 20, 16}, {1<<30 + 1, 32 << 20, 16}, {2 << 30, 32 << 20, 16},
		{2<<30 + 1, 64 << 20, 16}, {largeBlob - 1, 64 << 20, 16},
		{largeBlob, 32 << 20, 64}, {128 << 30, 32 << 20, 64},
		{128<<30 + 1, 64 << 20, 64}, {maxBlobSize, 64 << 20, 64},
	} {
		if got := rangeSize(tc.size); got != tc.chunk {
			t.Errorf("size %d: chunk = %d, want %d", tc.size, got, tc.chunk)
		}
		opts := DownloadOptions{Blobs: []Blob{{Size: 5}, {Size: tc.size}}}
		d, err := newDownloader(opts)
		if err != nil {
			t.Fatal(err)
		}
		if d.streams != tc.streams {
			t.Errorf("size %d: %d workers, want %d", tc.size, d.streams, tc.streams)
		}
		if proto := d.bulk.Transport.(*rangeTransport).storage.Protocols; !proto.HTTP1() || proto.HTTP2() {
			t.Fatal("bulk storage transport must use HTTP/1.1")
		}
		opts.MaxStreams = 2
		d, err = newDownloader(opts)
		if err != nil {
			t.Fatal(err)
		}
		if d.streams != 2 {
			t.Errorf("size %d: explicit concurrency limit ignored", tc.size)
		}
	}
}

func TestDownloadSharesStorageLocation(t *testing.T) {
	smallChunks(t)
	data, b := randomBlob(12*int(chunkSize), 23)
	tr := newTestRegistry(t, data)
	dir := t.TempDir()
	if err := Download(t.Context(), tr.options(dir, b)); err != nil {
		t.Fatal(err)
	}
	if got := tr.registryHits.Load(); got != 1 {
		t.Errorf("expected one registry lookup, got %d", got)
	}
	checkBlob(t, dir, b, data)
}

func TestDownloadResumeLayouts(t *testing.T) {
	for _, tc := range []struct {
		name, record            string
		length, chunk, received int64
	}{
		{"previous layout", `{"chunk":67108864,"written":[1234,0]}`, 1234, 64 << 20, 1234},
		{"new layout", `{"chunk":16777216,"written":[1234,0,0,0,0,0,0,0]}`, 1234, 16 << 20, 1234},
		{"overflow", `{"chunk":67108864,"written":[0,9223372036854775807]}`, 1234, 16 << 20, 0},
		{"oversized file", `{"chunk":67108864,"written":[1234,0]}`, 128<<20 + 1, 16 << 20, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &blob{Blob: Blob{Size: 128 << 20}, path: filepath.Join(t.TempDir(), "blob")}
			if err := os.WriteFile(b.record(), []byte(tc.record), 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(b.partial(), nil, 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.Truncate(b.partial(), tc.length); err != nil {
				t.Fatal(err)
			}
			b.load()
			if b.chunk != tc.chunk || b.received.Load() != tc.received {
				t.Fatalf("got chunk %d, received %d", b.chunk, b.received.Load())
			}
		})
	}
}

func TestDownloadSingleRangeResume(t *testing.T) {
	data, entry := randomBlob(3<<20, 11)
	tr := newTestRegistry(t, data)
	dir := t.TempDir()
	opts := tr.options(dir, entry)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		w.Header().Set("Content-Range", fmt.Sprintf("bytes 0-%d/%d", entry.Size-1, entry.Size))
		w.Header().Set("Content-Length", strconv.FormatInt(entry.Size, 10))
		w.WriteHeader(http.StatusPartialContent)
		w.Write(data[:1<<20])
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		return true
	})
	opts.Progress = func(p []int64) {
		if p[0] >= 1<<20 {
			cancel()
		}
	}
	if err := Download(ctx, opts); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel: %v", err)
	}
	tr.setHook(nil)
	opts.Progress = nil
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	got := tr.seenRanges()
	if len(got) != 2 || got[1] != "bytes=1048576-3145727" {
		t.Fatalf("ranges %v", got)
	}
	checkBlob(t, dir, entry, data)
	checkClean(t, dir)
}

func TestDownloadEarlyEOF(t *testing.T) {
	data, b := randomBlob(2<<20, 12)
	tr := newTestRegistry(t, data)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		if start != 0 {
			return false
		}
		w.Header().Set("Content-Length", strconv.FormatInt(b.Size, 10))
		w.Header().Set("Content-Range", fmt.Sprintf("bytes 0-%d/%d", b.Size-1, b.Size))
		w.WriteHeader(http.StatusPartialContent)
		w.Write(data[:1<<20])
		return true
	})
	old := retryDelay
	retryDelay = time.Minute
	t.Cleanup(func() { retryDelay = old })
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	dir := t.TempDir()
	if err := Download(ctx, tr.options(dir, b)); err != nil {
		t.Fatal(err)
	}
	if got := tr.seenRanges(); len(got) != 2 || got[1] != "bytes=1048576-2097151" {
		t.Fatalf("ranges %v", got)
	}
	checkBlob(t, dir, b, data)
}

func TestDownloadRejectsConflictingSizes(t *testing.T) {
	data, b := randomBlob(2048, 7)
	tr := newTestRegistry(t, data)
	other := b
	other.Size++
	if err := Download(t.Context(), tr.options(t.TempDir(), b, other)); err == nil || tr.registryHits.Load() != 0 {
		t.Fatalf("error = %v, registry requests = %d", err, tr.registryHits.Load())
	}
}

func TestDownloadRangeMetadata(t *testing.T) {
	for _, value := range []string{"bytes 4-7/8", "Bytes 4-7/*"} {
		if !validContentRange(value, 4, 8, 8) {
			t.Errorf("rejected %q", value)
		}
	}
	data, b := randomBlob(2048, 3)
	for _, tc := range []struct{ value, length string }{
		{"bytes 0-2047/2049", "2048"},
		{"bytes 0-2046/2048", "2048"},
		{"bytes 0-2047/2048", "2047"},
		{"bytes 0-2047/2048 extra", "2048"},
	} {
		tr := newTestRegistry(t, data)
		tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
			w.Header().Set("Content-Range", tc.value)
			w.Header().Set("Content-Length", tc.length)
			w.WriteHeader(http.StatusPartialContent)
			return true
		})
		if err := Download(t.Context(), tr.options(t.TempDir(), b)); !errors.Is(err, errResponse) {
			t.Errorf("accepted %+v: %v", tc, err)
		}
	}
}

func TestDownloadStorageProtocolFallback(t *testing.T) {
	base, err := url.Parse("https://registry.example")
	if err != nil {
		t.Fatal(err)
	}
	storage, err := url.Parse("https://storage.example/file")
	if err != nil {
		t.Fatal(err)
	}
	d := downloader{base: base}
	b := &blob{ready: make(chan struct{})}
	b.location.Store(storage)
	var bulk, normal int
	closed := errors.New("storage refused HTTP/1.1")
	d.bulk = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		bulk++
		return nil, closed
	})}
	d.client = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		normal++
		if req.URL.Host != storage.Host || req.Header.Get("Range") != "bytes=1-2" || req.Header.Get("Accept-Encoding") != "identity" {
			t.Fatalf("incorrect retry: %v", req)
		}
		return &http.Response{Request: req, StatusCode: http.StatusPartialContent, Body: http.NoBody}, nil
	})}
	if _, err := d.get(t.Context(), b, "bytes=1-2"); !errors.Is(err, closed) {
		t.Fatalf("first request: %v", err)
	}
	resp, err := d.get(t.Context(), b, "bytes=1-2")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if bulk != 1 || normal != 1 {
		t.Fatalf("bulk %d, normal %d", bulk, normal)
	}
}

func TestDownloadWorkersForNewBlobs(t *testing.T) {
	// When a second blob arrives while a worker is busy, it should not
	// have to wait for that worker if another slot is available.
	one, a := randomBlob(1024, 20)
	two, b := randomBlob(1024, 21)
	tr := newTestRegistry(t, one, two)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	started, release := make(chan struct{}), make(chan struct{})
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		if digest == a.Digest {
			close(started)
			select {
			case <-release:
			case <-ctx.Done():
			}
		}
		return false
	})
	dir := t.TempDir()
	opts := tr.options(dir, a, b)
	opts.MaxStreams = 2
	d, err := newDownloader(opts)
	if err != nil {
		t.Fatal(err)
	}
	defer d.client.CloseIdleConnections()
	defer d.bulk.CloseIdleConnections()
	d.ctx, d.cancel = context.WithCancelCause(ctx)
	defer d.cancel(nil)
	d.pending = 2
	d.done = make(chan struct{})
	secondDone := make(chan struct{})
	first := &blob{Blob: a, path: filepath.Join(dir, digestToPath(a.Digest)), release: func() {}}
	second := &blob{Blob: b, path: filepath.Join(dir, digestToPath(b.Digest)), release: func() { close(secondDone) }}
	d.add(first)
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	d.add(second)
	select {
	case <-secondDone:
	case <-ctx.Done():
		t.Error("second blob blocked on the first")
	}
	close(release)
	d.wg.Wait()
	checkBlob(t, dir, a, one)
	checkBlob(t, dir, b, two)
}

func TestDownloadInterleavesShards(t *testing.T) {
	smallChunks(t)
	first, a := randomBlob(8*int(chunkSize), 101)
	second, b := randomBlob(5*int(chunkSize)+1, 102)
	tr := newTestRegistry(t, first, second)
	started := make(chan struct{})
	var once sync.Once
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		if digest == b.Digest {
			once.Do(func() { close(started) })
		}
		if digest == a.Digest {
			select {
			case <-started:
			case <-r.Context().Done():
				return true
			}
		}
		return false
	})
	dir := t.TempDir()
	opts := tr.options(dir, a, b)
	opts.MaxStreams = 2
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	if err := Download(ctx, opts); err != nil {
		t.Fatal(err)
	}
	checkBlob(t, dir, a, first)
	checkBlob(t, dir, b, second)
	if n := tr.maxActive.Load(); n > 2 {
		t.Fatalf("got %d requests in flight, limit 2", n)
	}
}

func TestDownloadQueueResumesHoles(t *testing.T) {
	smallChunks(t)
	// The middle file has no missing ranges. It still needs a hash pass.
	a := &blob{Blob: Blob{Size: 4 * chunkSize}, chunk: chunkSize, written: []int64{chunkSize, 0, chunkSize, 7}}
	b := &blob{Blob: Blob{Size: chunkSize}, chunk: chunkSize, written: []int64{chunkSize}}
	c := &blob{Blob: Blob{Size: 2 * chunkSize}, chunk: chunkSize, written: []int64{0, 0}}
	d := downloader{streams: 2, queue: []work{{a, 0}, {b, 0}, {c, 0}}}
	for i, want := range []work{{a, 1}, {b, -1}, {a, 3}, {c, 0}, {c, 1}} {
		if got := d.take(); got != want {
			t.Fatalf("dispatch %d: got %v, want %v", i, got, want)
		}
		if d.active > d.streams {
			t.Fatal("opened too many files")
		}
		if i == 2 {
			d.active--
		} // first file is now complete
	}
	if len(d.queue) != 0 {
		t.Fatal("extra work queued")
	}
}

func TestDownloadBoundedShardQueue(t *testing.T) {
	smallChunks(t)
	var all [][]byte
	var manifest []Blob
	for i := range 2*shardWindow + 3 {
		data, b := randomBlob((2+i%4)*int(chunkSize)+i, uint64(100+i))
		all = append(all, data)
		manifest = append(manifest, b)
	}
	tr := newTestRegistry(t, all...)
	dir := t.TempDir()
	opts := tr.options(dir, manifest...)
	opts.MaxStreams = 3
	var excessive atomic.Bool
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		entries, _ := os.ReadDir(dir)
		n := 0
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), "-partial") {
				n++
			}
		}
		if n > opts.MaxStreams {
			excessive.Store(true)
		}
		return false
	})
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	if excessive.Load() {
		t.Fatal("more partial files open than worker slots")
	}
	for i, b := range manifest {
		checkBlob(t, dir, b, all[i])
	}
	checkClean(t, dir)
}

func TestDownloadLargestLayerSetsWorkers(t *testing.T) {
	for _, tc := range []struct {
		sizes []int64
		want  int
	}{
		{[]int64{4 << 30, 4 << 30, 4 << 30, 4 << 30}, bulkStreams},
		{[]int64{4 << 30, largeBlob, 13}, 64},
		{[]int64{largeBlob, 4 << 30, 13}, 64},
	} {
		var opts DownloadOptions
		for _, n := range tc.sizes {
			opts.Blobs = append(opts.Blobs, Blob{Size: n})
		}
		d, err := newDownloader(opts)
		if err != nil {
			t.Fatal(err)
		}
		if d.streams != tc.want {
			t.Errorf("sizes %v: got %d workers, want %d", tc.sizes, d.streams, tc.want)
		}
	}
}

// A 17-shard model must dispatch to the final shard before issuing a
// second range to the first one. MaxStreams is always authoritative.
func TestDownloadWideShards(t *testing.T) {
	var opts DownloadOptions
	for i := range 17 {
		opts.Blobs = append(opts.Blobs, Blob{Size: (3 << 30) + int64(i)})
	}
	for _, limit := range []int{0, 3, 32} {
		opts.MaxStreams = limit
		d, err := newDownloader(opts)
		if err != nil {
			t.Fatal(err)
		}
		want := limit
		if want == 0 {
			want = maxStreams
		}
		if d.streams != want {
			t.Fatalf("limit %d got %d", want, d.streams)
		}
		for _, file := range opts.Blobs {
			b := &blob{Blob: file, chunk: chunkSize, written: make([]int64, 49)}
			d.queue = append(d.queue, work{b, 0})
		}
		for i := range min(len(opts.Blobs), d.streams) {
			w := d.take()
			if w.i != 0 || w.b.Size != opts.Blobs[i].Size {
				t.Fatalf("dispatch %d got %d:%d", i, w.b.Size, w.i)
			}
		}
		w := d.take()
		if w.i != 1 || w.b.Size != opts.Blobs[0].Size {
			t.Fatalf("did not circle back, got %d:%d", w.b.Size, w.i)
		}
	}
}
func TestDownloadWindowBounds(t *testing.T) {
	for _, tc := range []struct {
		count           int
		size            int64
		window, streams int
	}{
		{8, 3 << 30, 8, 16}, {9, 3 << 30, 9, 36}, {17, 3 << 30, 17, 64},
		{10000, 3 << 30, 32, 64}, {10000, 250 << 20, 8, 16}, {10000, 1 << 20, 8, 64},
	} {
		opts := DownloadOptions{}
		for range tc.count {
			opts.Blobs = append(opts.Blobs, Blob{Size: tc.size})
		}
		d, err := newDownloader(opts)
		if err != nil {
			t.Fatal(err)
		}
		if d.window != tc.window || d.streams != tc.streams {
			t.Fatalf("%d x %d got window %d streams %d", tc.count, tc.size, d.window, d.streams)
		}
	}
}

// A gap with a GiB of later data blocks hashing, even with more work queued.
// A replacement that finishes within the full timeout keeps its connection.
func TestDownloadResumesLargeGap(t *testing.T) {
	testSlowRange(t, 64<<10, 600*time.Millisecond, 2)
}

// A second trickling response keeps the no-progress watchdog alive.
// Bound the restarts, then let even a slow fourth response finish.
func TestDownloadSlowReplacement(t *testing.T) {
	testSlowRange(t, 224<<10, 300*time.Millisecond, 4)
}

func testSlowRange(t *testing.T, size int, timeout time.Duration, want int) {
	t.Helper()
	old := stallTimeout
	stallTimeout = timeout
	t.Cleanup(func() { stallTimeout = old })
	data, desc := randomBlob(size, 99)
	desc.Size = largeBlob
	tr := newTestRegistry(t, data)
	tr.setHook(func(w http.ResponseWriter, r *http.Request, digest string, start int64) bool {
		end := int64(len(data))
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end-1, desc.Size))
		w.Header().Set("Content-Length", strconv.FormatInt(end-start, 10))
		w.WriteHeader(http.StatusPartialContent)
		for off := start; off < end; off += 4096 {
			if off != start {
				time.Sleep(25 * time.Millisecond)
			}
			if _, err := w.Write(data[off:min(off+4096, end)]); err != nil {
				return true
			}
			w.(http.Flusher).Flush()
		}
		return true
	})
	dir := t.TempDir()
	d, err := newDownloader(tr.options(dir, desc))
	if err != nil {
		t.Fatal(err)
	}
	defer d.client.CloseIdleConnections()
	defer d.bulk.CloseIdleConnections()
	d.ctx = t.Context()
	d.typical.Store(8 << 20)
	b := &blob{Blob: desc, chunk: int64(len(data)), path: filepath.Join(dir, "layer"), written: []int64{0}}
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	defer b.close()
	b.received.Store((1 << 30) + b.chunk)
	d.queue = []work{{b, 1}}
	if err := d.retry(b, 0); err != nil {
		t.Fatal(err)
	}
	ranges := tr.seenRanges()
	if len(ranges) != want || d.restarts.Load() != int64(want-1) || d.retries.Load() != 0 {
		t.Fatalf("expected %d requests with work queued, got %v", want, ranges)
	}
	prev := int64(-1)
	for _, r := range ranges {
		off := rangeStart(&http.Request{Header: http.Header{"Range": {r}}})
		if off <= prev || off >= int64(len(data)) {
			t.Fatalf("bad resume offsets: %v", ranges)
		}
		prev = off
	}
	got, err := os.ReadFile(b.partial())
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("bad resumed data, err %v", err)
	}
}

// The first multi-range redirect must use the same pool as subsequent
// ranges without changing registry protocol negotiation or forwarding auth.
func TestDownloadFirstRangeProtocol(t *testing.T) {
	server := func(handler http.HandlerFunc) *httptest.Server {
		s := httptest.NewUnstartedServer(handler)
		s.EnableHTTP2 = true
		s.StartTLS()
		t.Cleanup(s.Close)
		return s
	}
	storage := server(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("registry authorization reached storage")
		}
		if r.Header.Get("Range") != "bytes=0-0" {
			t.Error("range lost on redirect")
		}
		w.WriteHeader(http.StatusPartialContent)
		w.Write([]byte{1})
	})
	registry := server(func(w http.ResponseWriter, r *http.Request) {
		if r.ProtoMajor != 2 || r.Header.Get("Authorization") != "Bearer test" {
			t.Error("registry should negotiate HTTP/2 with auth")
		}
		http.Redirect(w, r, storage.URL, http.StatusTemporaryRedirect)
	})
	d, err := newDownloader(DownloadOptions{BaseURL: registry.URL, Token: "test", AllowPrivateHosts: true})
	if err != nil {
		t.Fatal(err)
	}
	defer d.client.CloseIdleConnections()
	defer d.bulk.CloseIdleConnections()
	roots := x509.NewCertPool()
	roots.AddCert(storage.Certificate())
	roots.AddCert(registry.Certificate())
	pool := d.bulk.Transport.(*rangeTransport)
	for _, tr := range []*http.Transport{pool.control, pool.storage} {
		tr.TLSClientConfig = &tls.Config{RootCAs: roots}
	}
	for _, tc := range []struct {
		size int64
		want int
	}{{1, 2}, {3 << 30, 1}, {largeBlob, 1}} {
		b := &blob{Blob: Blob{Size: tc.size}}
		if tc.size > chunkSize {
			b.ready = make(chan struct{})
		}
		for range 2 {
			r, err := d.get(t.Context(), b, "bytes=0-0")
			if err != nil {
				t.Fatal(err)
			}
			io.Copy(io.Discard, r.Body)
			r.Body.Close()
			if r.ProtoMajor != tc.want {
				t.Errorf("size %d negotiated %v, want HTTP/%d", tc.size, r.Proto, tc.want)
			}
		}
	}
}

func TestDownloadStorageVersionFallback(t *testing.T) {
	data, desc := randomBlob(4096, 31)
	tr := newTestRegistry(t, data)
	var count atomic.Int32
	tr.setHook(func(w http.ResponseWriter, r *http.Request, _ string, _ int64) bool {
		if count.Add(1) == 1 {
			w.WriteHeader(http.StatusHTTPVersionNotSupported)
			return true
		}
		return false
	})
	d, err := newDownloader(tr.options(t.TempDir(), desc))
	if err != nil {
		t.Fatal(err)
	}
	defer d.client.CloseIdleConnections()
	defer d.bulk.CloseIdleConnections()
	b := &blob{Blob: desc, ready: make(chan struct{})}
	if _, err := d.get(t.Context(), b, "bytes=0-9"); err == nil || !b.fallback.Load() {
		t.Fatal("storage protocol refusal did not enable fallback")
	}
	resp, err := d.get(t.Context(), b, "bytes=0-9")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
}

func TestDownloadLargeResumeLayout(t *testing.T) {
	for _, layout := range []int64{32 << 20, 64 << 20} {
		b := &blob{Blob: Blob{Size: largeBlob}, path: filepath.Join(t.TempDir(), "large")}
		record := fmt.Sprintf(`{"chunk":%d,"written":[19%s]}`, layout, strings.Repeat(",0", int(largeBlob/layout)-1))
		if err := os.WriteFile(b.record(), []byte(record), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(b.partial(), make([]byte, 19), 0600); err != nil {
			t.Fatal(err)
		}
		b.load()
		if b.chunk != layout || b.received.Load() != 19 {
			t.Errorf("resume lost bytes with chunk %d", layout)
		}
	}
}

func TestRangeReadBuffer(t *testing.T) {
	for _, tc := range []struct {
		ms   int
		want int
	}{
		{0, 512 << 10}, {20, 512 << 10}, {25, 512 << 10}, {26, 520 << 10},
		{50, 1000 << 10}, {100, 2000 << 10}, {101, 0}, {10000, 0},
	} {
		if got := rangeReadBuffer(time.Duration(tc.ms) * time.Millisecond); got != tc.want {
			t.Errorf("dial %d ms: buffer %d, want %d", tc.ms, got, tc.want)
		}
	}
}

// The socket hint must wrap the checked storage dialer, never replace it.
func TestDownloadWidePoolDial(t *testing.T) {
	d, err := newDownloader(DownloadOptions{BaseURL: "https://registry.example", Blobs: []Blob{{Size: largeBlob}}})
	if err != nil {
		t.Fatal(err)
	}
	defer d.client.CloseIdleConnections()
	defer d.bulk.CloseIdleConnections()
	dial := d.bulk.Transport.(*rangeTransport).storage.DialContext
	l, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	conn, err := dial(t.Context(), "tcp4", l.Addr().String())
	if conn != nil {
		conn.Close()
	}
	if !errors.Is(err, errRedirectNotAllowed) {
		t.Fatalf("private address: got %v", err)
	}
}

func TestDownloadSlowRestartBudget(t *testing.T) {
	const end = 3 * 32 << 20
	for _, tc := range []struct {
		name      string
		size, lag int64
		restarts  int
		want      bool
	}{
		{"first", largeBlob, 1 << 30, 0, true},
		{"slow replacement", largeBlob, 1 << 30, 1, true},
		{"second replacement", largeBlob, 1 << 30, 2, true},
		{"limit", largeBlob, 1 << 30, 3, false},
		{"small gap", largeBlob, (1 << 30) - 1, 1, false},
		{"small layer", largeBlob - 1, 1 << 30, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &blob{Blob: Blob{Size: tc.size}}
			b.received.Store(end + tc.lag)
			if got := b.restartSlow(end, tc.restarts); got != tc.want {
				t.Fatalf("restartSlow = %v, want %v", got, tc.want)
			}
		})
	}
}

// Ordinary retries and partial files keep their grace period. Only a
// replacement for a known slow range can use the short interval.
func TestDownloadSlowThreshold(t *testing.T) {
	const chunk = 64 << 20
	for _, size := range []int64{3 << 30, largeBlob} {
		b := &blob{Blob: Blob{Size: size}, chunk: chunk, parallel: true}
		lead := int64(2 * chunk)
		if size >= largeBlob {
			lead = 1 << 30
		}
		b.received.Store(chunk + lead - 1)
		if b.restartSlow(chunk, 1) || b.slowThreshold(false, chunk, 1) != stallTimeout {
			t.Fatal("small lead triggered an early restart")
		}
		b.received.Add(1)
		if !b.restartSlow(chunk, 1) || b.slowThreshold(true, chunk, 0) != stallTimeout/3 {
			t.Fatal("slow range not eligible")
		}
		for _, n := range []int{1, 2} {
			if b.slowThreshold(false, chunk, n) != stallTimeout/3 {
				t.Fatalf("replacement %d got full interval", n)
			}
		}
		if b.restartSlow(chunk, 3) || b.slowThreshold(false, chunk, 3) != stallTimeout {
			t.Fatal("unbounded early restart")
		}
		if b.slowThreshold(false, chunk, 0) != stallTimeout {
			t.Fatal("shortened interval on an ordinary resume")
		}
		b.parallel = false
		if b.slowThreshold(false, chunk, 1) != stallTimeout || (size < largeBlob && b.restartSlow(chunk, 0)) {
			t.Fatal("changed slow response behavior in a smaller pool")
		}
	}
}
