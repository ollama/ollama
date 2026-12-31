package transfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"
)

const (
	testRegistry = "registry.ollama.ai"
	testStorage  = "storage.registry.ollama.ai" // net/http keeps credentials for a subdomain
)

// testNetwork stands in for a registry and the storage it redirects to. Tests
// run it in a synctest bubble, so its delays cost no time.
type testNetwork struct {
	blobs map[string][]byte
	link  float64 // bytes per second, split unevenly between responses
	delay time.Duration

	offline func() bool

	// answer, if set, may replace the response to the nth request to storage,
	// or slow it down to a rate in bytes per second.
	answer func(n int, r *http.Request) (*http.Response, float64, error)

	mu       sync.Mutex
	requests []string // "host range"
	auth     map[string]int
	storage  int
	active   int
	most     int
	weights  float64
	rand     *rand.Rand
	sent     int64
}

func newTestNetwork(datas ...[]byte) *testNetwork {
	n := &testNetwork{
		blobs: make(map[string][]byte), auth: make(map[string]int),
		link: 100 << 20, delay: 50 * time.Millisecond, offline: func() bool { return false }, rand: rand.New(rand.NewPCG(1, 1)),
	}
	for _, data := range datas {
		n.blobs[testBlob(data).Digest] = data
	}
	return n
}

func testBlob(data []byte) Blob {
	return Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256(data)), Size: int64(len(data))}
}

// testData returns bytes that differ at every offset, so that none can land in
// the wrong place unnoticed.
func testData(seed uint64, size int64) []byte {
	data := make([]byte, size)
	r := rand.New(rand.NewPCG(seed, 0))
	for i := range data {
		data[i] = byte(r.Uint32())
	}
	return data
}

func (n *testNetwork) options(dir string, blobs ...Blob) DownloadOptions {
	if blobs == nil {
		for _, digest := range slices.Sorted(maps.Keys(n.blobs)) {
			blobs = append(blobs, testBlob(n.blobs[digest]))
		}
	}
	return DownloadOptions{
		Blobs:      blobs,
		BaseURL:    "https://" + testRegistry,
		Repository: "library/test",
		DestDir:    dir,
		Client:     &http.Client{Transport: n},
	}
}

func (n *testNetwork) RoundTrip(r *http.Request) (*http.Response, error) {
	n.mu.Lock()
	n.requests = append(n.requests, r.URL.Host+" "+r.Header.Get("Range"))
	if r.Header.Get("Authorization") != "" {
		n.auth[r.URL.Host]++
	}
	n.mu.Unlock()
	if n.offline() {
		return nil, syscall.ENETUNREACH
	}
	select {
	case <-time.After(n.delay):
	case <-r.Context().Done():
		return nil, r.Context().Err()
	}
	if r.URL.Host == testRegistry {
		return respond(r, http.StatusTemporaryRedirect, nil, "Location", "https://"+testStorage+"/"+path.Base(r.URL.Path)+"?signature=secret"), nil
	}

	n.mu.Lock()
	n.storage++
	i := n.storage
	n.mu.Unlock()
	var rate float64
	if n.answer != nil {
		resp, limit, err := n.answer(i, r)
		if resp != nil || err != nil {
			return resp, err
		}
		rate = limit
	}
	data := n.blobs[path.Base(r.URL.Path)]
	resp := respond(r, http.StatusOK, data)
	if span := r.Header.Get("Range"); span != "" {
		var from, to int
		fmt.Sscanf(span, "bytes=%d-%d", &from, &to)
		resp = respond(r, http.StatusPartialContent, data[from:to+1], "Content-Range", fmt.Sprintf("bytes %d-%d/%d", from, to, len(data)))
	}
	n.mu.Lock()
	n.active++
	weight := 0.2 + n.rand.Float64()
	n.weights += weight
	n.most = max(n.most, n.active)
	n.mu.Unlock()
	resp.Body = &testBody{Reader: resp.Body, n: n, done: r.Context().Done(), rate: rate, weight: weight}
	return resp, nil
}

func respond(r *http.Request, status int, body []byte, header ...string) *http.Response {
	h := make(http.Header)
	for i := 0; i < len(header); i += 2 {
		h.Set(header[i], header[i+1])
	}
	return &http.Response{
		StatusCode: status, Request: r, Header: h,
		Body: io.NopCloser(bytes.NewReader(body)), ContentLength: int64(len(body)),
	}
}

type testBody struct {
	io.Reader
	n      *testNetwork
	done   <-chan struct{}
	rate   float64
	closed bool
	weight float64
}

func (b *testBody) Read(p []byte) (int, error) {
	k, err := b.Reader.Read(p[:min(len(p), 2<<10)])
	b.n.mu.Lock()
	rate := b.n.link * b.weight / b.n.weights
	b.n.sent += int64(k)
	b.n.mu.Unlock()
	if b.rate > 0 {
		rate = min(rate, b.rate)
	}
	select {
	case <-time.After(time.Duration(float64(k) / rate * float64(time.Second))):
		if b.n.offline() {
			return 0, syscall.ECONNRESET
		}
		return k, err
	case <-b.done:
		return 0, context.Canceled
	}
}

func (b *testBody) Close() error {
	b.n.mu.Lock()
	defer b.n.mu.Unlock()
	if !b.closed {
		b.closed = true
		b.n.active--
		b.n.weights -= b.weight
	}
	return nil
}

// smallChunks scales a download down, so that tests can have many parts
// without much data.
func smallChunks(t *testing.T) {
	c, m, b := chunkSize, minPart, bufferSize
	chunkSize, minPart, bufferSize = c/64, m/64, b/64
	t.Cleanup(func() { chunkSize, minPart, bufferSize = c, m, b })
}

func checkFiles(t *testing.T, dir string, datas ...[]byte) {
	t.Helper()
	for _, data := range datas {
		got, err := os.ReadFile(filepath.Join(dir, digestToPath(testBlob(data).Digest)))
		if err != nil {
			t.Error(err)
		} else if !bytes.Equal(got, data) {
			t.Errorf("a blob of %d bytes has the wrong content", len(data))
		}
	}
	if files, _ := os.ReadDir(dir); len(files) != len(datas) {
		t.Errorf("%d files for %d blobs: %v", len(files), len(datas), files)
	}
}

func TestLargeBlobParts(t *testing.T) {
	for _, tc := range []struct {
		name string
		size int64
		want int64
	}{
		{"below", largeDownload - 1, chunkSize},
		{"at", largeDownload, 2 * chunkSize},
		{"tail", largeDownload + 1, 2 * chunkSize},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &blob{Blob: Blob{Size: tc.size}, path: filepath.Join(t.TempDir(), "weights")}
			if err := b.open(nil, false); err != nil {
				t.Fatal(err)
			}
			defer b.file.Close()
			if len(b.parts) != 0 {
				t.Fatalf("open eagerly allocated %d parts, want 0 (lazy)", len(b.parts))
			}
			var off int64
			for p := b.planNext(); p != nil; p = b.planNext() {
				if p.start != off || p.end != min(off+tc.want, tc.size) {
					t.Fatalf("unexpected range [%d, %d) at %d", p.start, p.end, off)
				}
				off = p.end
			}
			if off != tc.size {
				t.Fatalf("covered %d of %d bytes", off, tc.size)
			}
		})
	}
}

func TestLargeBlobResumesSmallerParts(t *testing.T) {
	b := &blob{Blob: Blob{Size: largeDownload}, path: filepath.Join(t.TempDir(), "weights")}
	// A checkpoint made by the old downloader can split a new, larger range.
	if err := os.WriteFile(b.partial(), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(b.partial(), 2*chunkSize); err != nil {
		t.Fatal(err)
	}
	b.save([][2]int64{{chunkSize, 2 * chunkSize}})
	if err := b.open(nil, false); err != nil {
		t.Fatal(err)
	}
	defer b.file.Close()
	d := &downloader{queue: []*blob{b}}
	first, second := d.takeNext(), d.takeNext()
	if first.start != 0 || first.end != chunkSize || second.start != 2*chunkSize || second.end != 4*chunkSize {
		t.Fatalf("got [%d, %d) and [%d, %d)", first.start, first.end, second.start, second.end)
	}
	if b.received.Load() != chunkSize {
		t.Fatalf("reused %d bytes", b.received.Load())
	}
}

func TestDownloadSizes(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		var datas [][]byte
		for i, size := range []int64{0, 1, bufferSize + 1, chunkSize - 1, chunkSize, chunkSize + 1, 5*chunkSize + 123} {
			datas = append(datas, testData(uint64(i), size))
		}
		n := newTestNetwork(datas...)
		opts := n.options(t.TempDir())
		opts.Blobs = append(opts.Blobs, opts.Blobs[2]) // as when the config is also a layer
		opts.Token = "secret"
		var last []int64
		opts.Progress = func(completed []int64) { last = completed }
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, datas...)
		for i, b := range opts.Blobs {
			if last[i] != b.Size {
				t.Errorf("progress ended at %d of %d", last[i], b.Size)
			}
		}
		if n.auth[testRegistry] == 0 || n.auth[testStorage] != 0 {
			t.Errorf("requests with credentials: %v", n.auth)
		}

		before := len(n.requests)
		if err := Download(t.Context(), opts); err != nil || len(n.requests) != before {
			t.Errorf("downloading again: %v, %d requests", err, len(n.requests)-before)
		}
	})
}

func TestDownloadResume(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 64*chunkSize)
		n := newTestNetwork(data)
		n.link = 1 << 20
		opts := n.options(t.TempDir())
		opts.MaxStreams = 8

		// The verifier is waiting for the first part. It must still
		// checkpoint what the workers are writing further ahead.
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			if strings.HasPrefix(r.Header.Get("Range"), "bytes=0-") {
				<-r.Context().Done()
				return nil, 0, r.Context().Err()
			}
			return nil, 0, nil
		}

		// Leave the way a crash would: with a record that's a little behind.
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
		type snapshot struct {
			path string
			data []byte
		}
		crash := make(chan snapshot, 1)
		time.AfterFunc(4900*time.Millisecond, func() {
			matches, _ := filepath.Glob(b.path + "-partial*.json")
			var s snapshot
			if len(matches) == 1 {
				s.path = matches[0]
				s.data, _ = os.ReadFile(matches[0])
			}
			crash <- s
		})
		if err := Download(ctx, opts); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
		snap := <-crash
		if snap.path == "" || len(snap.data) == 0 {
			t.Fatal("missing checkpoint record before crash")
		}
		if err := os.WriteFile(snap.path, snap.data, 0o644); err != nil {
			t.Fatal(err)
		}
		partialPath := strings.TrimSuffix(snap.path, ".json")
		fi, err := os.Stat(partialPath)
		if err != nil {
			t.Fatal(err)
		}
		var had int64
		for _, w := range loadRecord(snap.path, b.Size, fi.Size()) {
			if w[0] == 0 {
				t.Fatal("recorded the blocked first part")
			}
			had += w[1] - w[0]
		}
		if had < b.Size/8 {
			t.Fatalf("only %d of %d bytes were recorded", had, b.Size)
		}

		n.answer = nil
		n.sent = 0
		var first int64
		opts.Progress = func(completed []int64) {
			if first == 0 {
				first = completed[0]
			}
		}
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, data)
		if extra := n.sent - (b.Size - had); extra < 0 || extra > 8*bufferSize {
			t.Errorf("downloaded %d bytes with %d missing", n.sent, b.Size-had)
		}
		if first < had {
			t.Errorf("progress started at %d with %d on disk", first, had)
		}
	})
}

// A server that only serves whole files can still finish a small blob
// after a dropped connection, including across two separate pulls.
func TestDownloadResumeWithoutRanges(t *testing.T) {
	smallChunks(t)
	for _, restart := range []bool{false, true} {
		t.Run(fmt.Sprintf("restart=%t", restart), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, chunkSize)
				n := newTestNetwork(data)
				opts := n.options(t.TempDir())
				half := len(data) / 2
				n.answer = func(i int, r *http.Request) (*http.Response, float64, error) {
					if i == 1 {
						resp := respond(r, http.StatusOK, data[:half])
						resp.ContentLength = int64(len(data))
						return resp, 0, nil
					}
					if got, want := r.Header.Get("Range"), fmt.Sprintf("bytes=%d-%d", half, len(data)-1); got != want {
						t.Errorf("retried %q, want %q", got, want)
					}
					return respond(r, http.StatusOK, data), 0, nil
				}
				if restart {
					// Interrupt the backoff after the first, truncated response.
					ctx, cancel := context.WithTimeout(t.Context(), 250*time.Millisecond)
					defer cancel()
					if err := Download(ctx, opts); !errors.Is(err, context.DeadlineExceeded) {
						t.Fatal(err)
					}
				}
				var last int64
				opts.Progress = func(c []int64) {
					if c[0] < last || c[0] > chunkSize {
						t.Errorf("progress went from %d to %d of %d", last, c[0], chunkSize)
					}
					last = c[0]
				}
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				if n.storage != 2 || last != chunkSize {
					t.Errorf("got %d bytes after %d requests", last, n.storage)
				}
				checkFiles(t, opts.DestDir, data)
			})
		})
	}
}

func TestDownloadDiscardsUnsupportedPartial(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 2*chunkSize)
		n := newTestNetwork(data)
		opts := n.options(t.TempDir())
		b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
		if err := os.WriteFile(b.partial(), data[:chunkSize], 0o644); err != nil {
			t.Fatal(err)
		}
		b.save([][2]int64{{0, chunkSize}})
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			return respond(r, http.StatusOK, data), 0, nil
		}
		if err := Download(t.Context(), opts); !errors.Is(err, errNoRanges) {
			t.Fatalf("got %v, want unsupported ranges", err)
		}
		checkFiles(t, opts.DestDir)
		n.answer = nil
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, data)
	})
}

func TestDownloadResumeCorrupt(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 4*chunkSize)
		n := newTestNetwork(data)
		opts := n.options(t.TempDir())
		b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
		partial := bytes.Clone(data[:chunkSize+5])
		partial[100]++
		if err := os.WriteFile(b.partial(), partial, 0o644); err != nil {
			t.Fatal(err)
		}
		b.save([][2]int64{{0, chunkSize + 5}})

		if err := Download(t.Context(), opts); !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("got %v, want a digest mismatch", err)
		}
		checkFiles(t, opts.DestDir)
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, data)
	})
}

// An oversized partial is discarded upfront instead of wasting a download,
// and publish still refuses a file whose size grew beyond b.Size.
func TestDownloadOversizedPartial(t *testing.T) {
	t.Run("discarded on resume", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			data := testData(1, 4096)
			n := newTestNetwork(data)
			opts := n.options(t.TempDir())
			b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
			if err := os.WriteFile(b.partial(), append(bytes.Clone(data), 1), 0o644); err != nil {
				t.Fatal(err)
			}
			b.save([][2]int64{{0, b.Size}})
			if err := Download(t.Context(), opts); err != nil {
				t.Fatalf("got %v, want clean redownload after discarding oversized partial", err)
			}
			checkFiles(t, opts.DestDir, data)
		})
	})

	t.Run("publish rejects trailing bytes", func(t *testing.T) {
		data := testData(1, 4096)
		dir := t.TempDir()
		b := &blob{Blob: testBlob(data), path: filepath.Join(dir, digestToPath(testBlob(data).Digest))}
		if err := b.open(nil, false); err != nil {
			t.Fatal(err)
		}
		if _, err := b.file.Write(append(bytes.Clone(data), 1)); err != nil {
			t.Fatal(err)
		}
		err := b.publish()
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("publish() = %v, want ErrDigestMismatch", err)
		}
		b.abandon(true)
		checkFiles(t, dir)
	})
}

func TestDownloadIgnoresBadRecords(t *testing.T) {
	smallChunks(t)
	for _, record := range []string{
		"", "{", "null", `{"size":1,"written":[[0,1]]}`,
		`{"size":SIZE,"written":[]}`,                // empty written list
		`{"size":SIZE,"written":[[0,SIZE]]}`,        // more than there is
		`{"size":SIZE,"written":[[-1,10]]}`,         //
		`{"size":SIZE,"written":[[10,10]]}`,         //
		`{"size":SIZE,"written":[[0,20],[10,30]]}`,  //
		`{"size":SIZE,"written":[[50,60],[10,30]]}`, //
		`{"Chunk":67108864,"Written":[100]}`,        //
	} {
		t.Run(record, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 2*chunkSize)
				opts := newTestNetwork(data).options(t.TempDir())
				b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
				if err := os.WriteFile(b.partial(), make([]byte, 100), 0o644); err != nil {
					t.Fatal(err)
				}
				record := strings.ReplaceAll(record, "SIZE", strconv.FormatInt(b.Size, 10))
				if err := os.WriteFile(b.record(), []byte(record), 0o644); err != nil {
					t.Fatal(err)
				}
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				checkFiles(t, opts.DestDir, data)
			})
		})
	}
}

// A few bad connections must not hold up a download that the others could
// finish, wherever in the file they are.
func TestDownloadSlowConnections(t *testing.T) {
	smallChunks(t)
	slow := map[int]bool{1: true, 9: true, 40: true, 80: true, 81: true}
	for name, answer := range map[string]func(int, *http.Request) (*http.Response, float64, error){
		"trickling": func(i int, r *http.Request) (*http.Response, float64, error) {
			if slow[i] {
				return nil, 1 << 10, nil
			}
			return nil, 0, nil
		},
		"hung": func(i int, r *http.Request) (*http.Response, float64, error) {
			if slow[i] {
				<-r.Context().Done()
				return nil, 0, r.Context().Err()
			}
			return nil, 0, nil
		},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 80*chunkSize)
				n := newTestNetwork(data)
				n.link = 2 << 20
				n.answer = answer
				opts := n.options(t.TempDir())
				opts.MaxStreams = 8
				start := time.Now()
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				checkFiles(t, opts.DestDir, data)
				ideal := time.Duration(float64(len(data)) / n.link * float64(time.Second))
				if got := time.Since(start); got > ideal*3/2 {
					t.Errorf("took %v, not much over %v", got, ideal)
				}
				if extra := n.sent - int64(len(data)); extra > int64(len(data))/20 {
					t.Errorf("downloaded %d extra bytes", extra)
				}
			})
		})
	}
}

// When the link is what's slow, nothing is gained by starting requests over.
func TestDownloadSlowLink(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 40*chunkSize)
		n := newTestNetwork(data)
		n.link = 20 << 10
		opts := n.options(t.TempDir())
		start := time.Now()
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, data)
		ideal := time.Duration(float64(len(data)) / n.link * float64(time.Second))
		if got := time.Since(start); got > ideal*11/10 {
			t.Errorf("took %v, not much over %v", got, ideal)
		}
		// Even with the uneven shares in this fixture, allow at most one
		// extra request per part on average.
		if parts := len(data) / int(chunkSize); n.storage > 2*parts {
			t.Errorf("made %d requests for %d parts", n.storage, parts)
		}
	})
}

// Nor when it takes long to answer. Every request has to get its chance.
func TestDownloadSlowToAnswer(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 4*chunkSize)
		n := newTestNetwork(data)
		n.delay = 5 * time.Second
		opts := n.options(t.TempDir())
		start := time.Now()
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, data)
		if got := time.Since(start); got > time.Minute {
			t.Errorf("took %v", got)
		}
	})
}

func TestDownloadOutage(t *testing.T) {
	smallChunks(t)
	for _, tt := range []struct {
		name          string
		down, up, end time.Duration
	}{
		{"recovers", 5 * time.Second, 2 * time.Minute, 0},
		{"gives up", 5 * time.Second, time.Hour, 5*time.Second + patience},
		{"never starts", 0, time.Hour, startPatience},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 40*chunkSize)
				n := newTestNetwork(data)
				n.link = 1 << 20
				start := time.Now()
				n.offline = func() bool { return time.Since(start) >= tt.down && time.Since(start) < tt.up }
				opts := n.options(t.TempDir())
				opts.MaxStreams = 8
				err := Download(t.Context(), opts)
				if tt.end == 0 {
					if err != nil {
						t.Fatal(err)
					}
					checkFiles(t, opts.DestDir, data)
					if n.sent > int64(len(data))+8*bufferSize {
						t.Errorf("downloaded %d bytes of %d", n.sent, len(data))
					}
					return
				}
				if !errors.Is(err, syscall.ENETUNREACH) || strings.Contains(err.Error(), "secret") {
					t.Errorf("got %v, want what went wrong", err)
				}
				if got := time.Since(start); got < tt.end || got > tt.end+2*time.Minute {
					t.Errorf("gave up after %v, want about %v", got, tt.end)
				}
			})
		})
	}
}

// Errors that trying again can't fix are reported right away, say what
// happened, and leave nothing behind that looks like a model.
func TestDownloadFails(t *testing.T) {
	smallChunks(t)
	data := testData(1, 4*chunkSize)
	for _, tt := range []struct {
		name string
		code int
		body []byte
		span string
		want string
	}{
		{"missing", http.StatusNotFound, nil, "", testStorage + ": 404 Not Found"},
		{"range refused", http.StatusRequestedRangeNotSatisfiable, nil, "", "416"},
		{"range ignored", http.StatusOK, data, "", errNoRanges.Error()},
		{"wrong range", http.StatusPartialContent, data[:chunkSize], "bytes 5-9/100", `range "bytes 5-9/100"`},
		{"wrong length", http.StatusPartialContent, data[:10], fmt.Sprintf("bytes 0-%d/%d", chunkSize-1, len(data)), "sent 10 bytes"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				n := newTestNetwork(data)
				n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
					return respond(r, tt.code, tt.body, "Content-Range", tt.span), 0, nil
				}
				opts := n.options(t.TempDir())
				start := time.Now()
				err := Download(t.Context(), opts)
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("got %v, want %s", err, tt.want)
				}
				if time.Since(start) > time.Second {
					t.Errorf("took %v to fail", time.Since(start))
				}
				checkFiles(t, opts.DestDir)
			})
		})
	}

	t.Run("refused by the registry", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			opts := newTestNetwork(data).options(t.TempDir())
			opts.Client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return respond(r, http.StatusForbidden, nil), nil
			})
			if err := Download(t.Context(), opts); err == nil || !strings.Contains(err.Error(), testRegistry+": 403 Forbidden") {
				t.Errorf("got %v", err)
			}
		})
	})

	t.Run("disk", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			blocker := filepath.Join(t.TempDir(), "not-a-dir")
			if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
				t.Fatal(err)
			}
			opts := newTestNetwork(data).options(blocker)
			start := time.Now()
			if err := Download(t.Context(), opts); err == nil || time.Since(start) > time.Second {
				t.Errorf("got %v after %v", err, time.Since(start))
			}
		})
	})
}

func TestDownloadRetries(t *testing.T) {
	smallChunks(t)
	data := testData(1, 4*chunkSize)
	for _, tt := range []struct {
		name     string
		answer   func(n int, r *http.Request) (*http.Response, float64, error)
		min, max time.Duration
	}{
		{"unavailable", func(i int, r *http.Request) (*http.Response, float64, error) {
			if i == 1 {
				return respond(r, http.StatusServiceUnavailable, nil), 0, nil
			}
			return nil, 0, nil
		}, 500 * time.Millisecond, 3 * time.Second},
		{"asked to wait", func(i int, r *http.Request) (*http.Response, float64, error) {
			if i <= 4 {
				return respond(r, http.StatusTooManyRequests, nil, "Retry-After", "20"), 0, nil
			}
			return nil, 0, nil
		}, 20 * time.Second, 22 * time.Second},
		{"asked to wait until", func(i int, r *http.Request) (*http.Response, float64, error) {
			if i <= 4 {
				at := time.Now().Add(21 * time.Second).UTC().Format(http.TimeFormat)
				return respond(r, http.StatusServiceUnavailable, nil, "Retry-After", at), 0, nil
			}
			return nil, 0, nil
		}, 20 * time.Second, 22 * time.Second},
		{"cut short", func(i int, r *http.Request) (*http.Response, float64, error) {
			if i == 1 {
				span := strings.Replace(r.Header.Get("Range"), "=", " ", 1)
				from, _ := strconv.Atoi(strings.Split(span[len("bytes "):], "-")[0])
				resp := respond(r, http.StatusPartialContent, data[from:from+1000], "Content-Range", fmt.Sprintf("%s/%d", span, len(data)))
				resp.ContentLength = -1
				return resp, 0, nil
			}
			return nil, 0, nil
		}, 500 * time.Millisecond, 3 * time.Second},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				n := newTestNetwork(data)
				n.answer = tt.answer
				opts := n.options(t.TempDir())
				start := time.Now()
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				checkFiles(t, opts.DestDir, data)
				if got := time.Since(start); got < tt.min || got > tt.max {
					t.Errorf("took %v, want %v to %v", got, tt.min, tt.max)
				}
			})
		})
	}
}

func TestDownloadStallWithOneStream(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 4*chunkSize)
		n := newTestNetwork(data)
		n.answer = func(i int, r *http.Request) (*http.Response, float64, error) {
			if i == 2 {
				return nil, 1, nil
			}
			return nil, 0, nil
		}
		opts := n.options(t.TempDir())
		opts.MaxStreams = 1
		start := time.Now()
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		checkFiles(t, opts.DestDir, data)
		if got := time.Since(start); got < stallTimeout || got > stallTimeout+5*time.Second {
			t.Errorf("took %v, want about %v", got, stallTimeout)
		}
		if n.most != 1 {
			t.Errorf("%d requests at once, want 1", n.most)
		}
	})
}

// Once we have a storage URL, a busy response applies to that request.
// Asking the registry again would bypass Retry-After.
func TestDownloadBusyStorage(t *testing.T) {
	smallChunks(t)
	for _, code := range []int{http.StatusTooManyRequests, http.StatusServiceUnavailable} {
		t.Run(http.StatusText(code), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 3*chunkSize)
				n := newTestNetwork(data)
				opts := n.options(t.TempDir())
				opts.MaxStreams = 1
				var busy time.Time
				n.answer = func(i int, r *http.Request) (*http.Response, float64, error) {
					switch i {
					case 2:
						busy = time.Now()
						return respond(r, code, nil, "Retry-After", "10"), 0, nil
					case 3:
						if wait := time.Since(busy); wait < 10*time.Second {
							t.Errorf("retried after %v, want at least 10s", wait)
						}
					}
					return nil, 0, nil
				}
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				if busy.IsZero() || len(n.requests)-n.storage != 1 {
					t.Errorf("wanted a single redirect and a retry at storage, got %v", n.requests)
				}
				checkFiles(t, opts.DestDir, data)
			})
		})
	}
}

// Links to storage expire. The registry gives out new ones without a wait.
func TestDownloadExpiredLink(t *testing.T) {
	smallChunks(t)
	for _, code := range []int{http.StatusBadRequest, http.StatusUnauthorized, http.StatusForbidden} {
		t.Run(http.StatusText(code), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 32*chunkSize)
				n := newTestNetwork(data)
				// Measure the refresh of the affected request directly. The
				// time for the rest of the file depends on its part layout.
				var mu sync.Mutex
				var span string
				var expired time.Time
				var refreshed bool
				n.answer = func(i int, r *http.Request) (*http.Response, float64, error) {
					mu.Lock()
					defer mu.Unlock()
					if i == 10 {
						span, expired = r.Header.Get("Range"), time.Now()
						return respond(r, code, nil), 0, nil
					}
					if span != "" && r.Header.Get("Range") == span {
						refreshed = true
						if elapsed := time.Since(expired); elapsed > 2*n.delay {
							t.Errorf("refresh took %v, want one round trip each to registry and storage", elapsed)
						}
					}
					return nil, 0, nil
				}
				opts := n.options(t.TempDir())
				opts.MaxStreams = 4
				if err := Download(t.Context(), opts); err != nil {
					t.Fatal(err)
				}
				checkFiles(t, opts.DestDir, data)
				registry := len(n.requests) - n.storage
				// Singleflight coalescing means 1 initial lookup + 1 refresh.
				if !refreshed || registry != 2 {
					t.Errorf("refresh = %v, asked the registry %d times (want 2)", refreshed, registry)
				}
			})
		})
	}
}

func TestDownloadRefreshesToken(t *testing.T) {
	smallChunks(t)
	data := testData(1, 8*chunkSize)
	for _, issued := range []string{"good", "bad"} {
		t.Run(issued, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				n := newTestNetwork(data)
				opts := n.options(t.TempDir())
				opts.Client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
					if r.URL.Host == testRegistry && r.Header.Get("Authorization") != "Bearer good" {
						return respond(r, http.StatusUnauthorized, nil, "WWW-Authenticate", `Bearer realm="https://auth.test",service="s",scope="p"`), nil
					}
					return n.RoundTrip(r)
				})
				opts.Token = "expired"
				var calls int
				opts.GetToken = func(_ context.Context, c AuthChallenge) (string, error) {
					calls++
					if want := (AuthChallenge{"https://auth.test", "s", "p"}); c != want {
						t.Errorf("challenge = %v", c)
					}
					return issued, nil
				}
				err := Download(t.Context(), opts)
				if issued == "good" {
					if err != nil || calls != 1 {
						t.Fatalf("got %v after %d token requests", err, calls)
					}
					checkFiles(t, opts.DestDir, data)
				} else if err == nil || !strings.Contains(err.Error(), "401 Unauthorized") {
					t.Errorf("got %v, want 401", err)
				}
			})
		})
	}
}

// Two pulls of a blob share one download, and either can outlive the other.
func TestDownloadConcurrently(t *testing.T) {
	smallChunks(t)
	for _, canceled := range []int{-1, 0, 1} {
		t.Run(fmt.Sprint("canceled ", canceled), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 32*chunkSize)
				n := newTestNetwork(data)
				n.link = 1 << 20
				dir := t.TempDir()
				var errs [2]error
				var progress [2]atomic.Int64
				var wg sync.WaitGroup
				for i := range 2 {
					ctx, cancel := context.WithCancel(t.Context())
					defer cancel()
					if i == canceled {
						time.AfterFunc(4*time.Second, cancel)
					}
					opts := n.options(dir)
					opts.MaxStreams = 4
					opts.Progress = func(completed []int64) { progress[i].Store(completed[0]) }
					wg.Go(func() { errs[i] = Download(ctx, opts) })
					synctest.Wait()
				}
				time.Sleep(3 * time.Second)
				if a, b := progress[0].Load(), progress[1].Load(); a == 0 || max(a-b, b-a) > a/10 {
					t.Errorf("progress differs: %d and %d", a, b)
				}
				wg.Wait()
				for i, err := range errs {
					if i == canceled && !errors.Is(err, context.Canceled) || i != canceled && err != nil {
						t.Errorf("pull %d: %v", i, err)
					}
				}
				checkFiles(t, dir, data)
				if extra := n.sent - int64(len(data)); extra > 4*bufferSize {
					t.Errorf("downloaded %d extra bytes", extra)
				}
			})
		})
	}
}

// Another process could replace our working file externally. Its unfinished
// file can't be published in place of ours (and abandon must not clobber it
// with a bogus record), while if the final blob is already in place, we succeed.
func TestDownloadReplacedPartial(t *testing.T) {
	smallChunks(t)
	for _, done := range []bool{false, true} {
		t.Run(fmt.Sprint("done ", done), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := testData(1, 8*chunkSize)
				n := newTestNetwork(data)
				n.link = 512 << 10
				opts := n.options(t.TempDir())
				b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
				var replacedPath string
				time.AfterFunc(2*time.Second, func() {
					matches, _ := filepath.Glob(b.path + "-partial.*")
					for _, m := range matches {
						if strings.HasSuffix(m, ".json") || strings.HasSuffix(m, ".tmp") {
							continue
						}
						replacedPath = m
						if done {
							os.Rename(m, b.path)
							return
						}
						os.Remove(m)
						os.WriteFile(m, []byte("unfinished"), 0o644)
						return
					}
				})
				err := Download(t.Context(), opts)
				if (err == nil) != done {
					t.Errorf("got %v", err)
				}
				if b.exists() != done {
					t.Errorf("published = %v, want %v", !done, done)
				}
				if !done && replacedPath != "" {
					if _, serr := os.Stat(replacedPath + ".json"); !errors.Is(serr, os.ErrNotExist) {
						t.Errorf("abandon wrote record over replaced partial: %v", serr)
					}
				}
			})
		})
	}
}

// Work goes to the blob whose hash is waiting for it, so that shards are
// hashed side by side.
// The workers should make progress on several large files together, even
// when the first parts of the first file arrive late.
func TestDownloadShards(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		datas := [][]byte{testData(1, 36*chunkSize), testData(2, 44*chunkSize), testData(3, 28*chunkSize)}
		n := newTestNetwork(datas...)
		n.link = 6 << 20
		opts := n.options(t.TempDir())
		opts.MaxStreams = 6
		first := opts.Blobs[0].Digest
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			if path.Base(r.URL.Path) == first && strings.HasPrefix(r.Header.Get("Range"), "bytes=0-") {
				return nil, 64 << 10, nil
			}
			return nil, 0, nil
		}
		together := false
		opts.Progress = func(c []int64) {
			for i, size := range c {
				if size == 0 || size >= opts.Blobs[i].Size {
					return
				}
			}
			together = true
		}
		if err := Download(t.Context(), opts); err != nil {
			t.Fatal(err)
		}
		if !together || n.most > opts.MaxStreams {
			t.Errorf("concurrent shard progress = %v, peak requests = %d", together, n.most)
		}
		checkFiles(t, opts.DestDir, datas...)
	})
}

func TestTakeNext(t *testing.T) {
	d := &downloader{}
	b0 := &blob{Blob: Blob{Size: 4 * chunkSize}, partSize: chunkSize}
	b1 := &blob{Blob: Blob{Size: 4 * chunkSize}, partSize: chunkSize, resumed: [][2]int64{{chunkSize, 2 * chunkSize}}}
	b2 := &blob{Blob: Blob{Size: 2 * chunkSize}, partSize: chunkSize}
	d.queue = []*blob{b0, b1, b2}
	blobs := slices.Clone(d.queue)
	var got []int
	for p := d.takeNext(); p != nil; p = d.takeNext() {
		if p.resumed {
			t.Fatal("scheduled a part already on disk")
		}
		got = append(got, slices.Index(blobs, p.b))
	}
	if want := []int{0, 1, 2, 0, 1, 2, 0, 1, 0}; !slices.Equal(got, want) {
		t.Errorf("took parts from blobs %v, want %v", got, want)
	}
}

func TestTakeOver(t *testing.T) {
	const mb = 1 << 20
	for _, tt := range []struct {
		name         string
		got, claimed int64 // after 10 seconds, of 16 MB
		at           int64 // where rescue starts, or 0 to leave it alone
	}{
		{"as fast as the last", 8 * mb, 2 * mb, 0},
		{"quarter speed", 2 * mb, 6 * mb, 6 * mb},
		{"trickling", mb / 10, mb / 5, mb / 5},
		{"stuck", 0, 0, -1},
		{"nearly done", 15 * mb, 15 * mb, 0},
		{"healthy tail", 8 * mb, 14*mb + mb/10, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				b := &blob{}
				p := &part{b: b, off: tt.claimed / 2, claimed: tt.claimed, end: 16 * mb, began: time.Now()}
				var canceled bool
				p.cancel = func() { canceled = true }
				p.got.Store(tt.got)
				b.parts = []*part{p}
				d := &downloader{active: []*part{p}}
				time.Sleep(10 * time.Second)
				if d.takeOver(0) != nil {
					t.Fatal("took over before a request had established the link speed")
				}
				d.rate = 0.8 * mb
				q := d.takeOver(0)
				if tt.at == 0 {
					if q != nil {
						t.Fatalf("took over healthy stream from %d", q.start)
					}
					return
				}
				if q == nil {
					t.Fatal("left stalled/slow stream alone")
				}
				at := max(tt.at, 0)
				if q.start != at || q.end != 16*mb || p.end != at || len(b.parts) != 2 || b.parts[1] != q {
					t.Errorf("took over from %d to %d, leaving up to %d; want from %d", q.start, q.end, p.end, at)
				}
				if !canceled {
					t.Errorf("expected rescued stream to be canceled")
				}
			})
		})
	}
}

func TestRangeReadBuffer(t *testing.T) {
	for _, tc := range []struct {
		dial time.Duration
		want int
	}{
		{3 * time.Millisecond, 256 << 10},
		{25 * time.Millisecond, 600 << 10},
		{120 * time.Millisecond, 0},
	} {
		if got := rangeReadBuffer(tc.dial); got != tc.want {
			t.Errorf("dial %v: got %d bytes, want %d", tc.dial, got, tc.want)
		}
	}
}

func TestLargeDownloadPreservesClient(t *testing.T) {
	tr := &http.Transport{}
	c := &http.Client{Transport: tr, Timeout: time.Minute}
	base, _ := url.Parse("https://" + testRegistry)
	d := &downloader{opts: DownloadOptions{Client: c}, base: base, streams: defaultStreams}
	got := d.downloadClient(largeDownload)
	if got.Transport != tr || got.Timeout != c.Timeout || c.CheckRedirect != nil || tr.DialContext != nil {
		t.Fatal("changed the caller's HTTP client or transport")
	}
}

func TestDownloadUsesManyConnections(t *testing.T) {
	smallChunks(t)
	data := testData(1, 32*chunkSize)
	var mu sync.Mutex
	conns := make(map[string]bool)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		conns[r.RemoteAddr] = true
		mu.Unlock()
		time.Sleep(20 * time.Millisecond)
		http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(data))
	}))
	server.EnableHTTP2 = true
	server.StartTLS()
	defer server.Close()

	d := &downloader{opts: DownloadOptions{AllowPrivateHosts: true}}
	d.base, _ = url.Parse(server.URL)
	client := d.downloadClient(0)
	client.Transport.(*checkedTransport).direct.TLSClientConfig = server.Client().Transport.(*http.Transport).TLSClientConfig
	opts := DownloadOptions{Blobs: []Blob{testBlob(data)}, BaseURL: server.URL, DestDir: t.TempDir(), Client: client}
	if err := Download(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	checkFiles(t, opts.DestDir, data)
	if len(conns) < 8 {
		t.Errorf("used %d connections", len(conns))
	}
}

func TestDownloadRejectsNonCanonicalDigests(t *testing.T) {
	t.Parallel()
	data := testData(1, 1024)
	valid := testBlob(data)
	upper := Blob{Digest: "sha256:" + strings.ToUpper(strings.TrimPrefix(valid.Digest, "sha256:")), Size: valid.Size}
	hyphen := Blob{Digest: strings.Replace(valid.Digest, ":", "-", 1), Size: valid.Size}

	for _, tc := range []struct {
		name  string
		blobs []Blob
	}{
		{"uppercase", []Blob{upper}},
		{"mixed case collision", []Blob{valid, upper}},
		{"hyphen separator", []Blob{hyphen}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := Download(t.Context(), DownloadOptions{
				Blobs:   tc.blobs,
				BaseURL: "https://" + testRegistry,
				DestDir: t.TempDir(),
			})
			if err == nil {
				t.Fatalf("expected non-canonical digest to be rejected")
			}
		})
	}
}

func TestDownloadRejectsSymlinkPartial(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 2*chunkSize)
		n := newTestNetwork(data)
		dir := t.TempDir()
		victim := filepath.Join(t.TempDir(), "victim")
		if err := os.WriteFile(victim, []byte("untouched"), 0o600); err != nil {
			t.Fatal(err)
		}

		opts := n.options(dir)
		b := &blob{Blob: opts.Blobs[0], path: filepath.Join(dir, digestToPath(opts.Blobs[0].Digest))}
		if err := os.Symlink(victim, b.partial()); err != nil {
			t.Skipf("symlink unsupported: %v", err)
		}
		b.save([][2]int64{{0, 9}})

		if err := Download(t.Context(), opts); err != nil {
			t.Fatalf("Download() = %v", err)
		}
		gotVictim, err := os.ReadFile(victim)
		if err != nil {
			t.Fatal(err)
		}
		if string(gotVictim) != "untouched" {
			t.Fatalf("symlink target was modified: %q", gotVictim)
		}
		gotBlob, err := os.ReadFile(b.path)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(gotBlob, data) {
			t.Fatal("downloaded blob has wrong content")
		}
	})
}

func TestDownloadExclusivePartialLock(t *testing.T) {
	data := testData(1, 4096)
	dir := t.TempDir()
	b1 := &blob{Blob: testBlob(data), path: filepath.Join(dir, digestToPath(testBlob(data).Digest))}
	if err := b1.open(nil, false); err != nil {
		t.Fatal(err)
	}
	defer b1.abandon(true)
	if _, err := b1.file.WriteAt(data[:1024], 0); err != nil {
		t.Fatal(err)
	}
	b1.save([][2]int64{{0, 1024}})

	// A second opener (simulating another process) must not claim b1's locked
	// working file or share its inode.
	b2 := &blob{Blob: testBlob(data), path: b1.path}
	if err := b2.open(nil, false); err != nil {
		t.Fatal(err)
	}
	defer b2.abandon(true)

	fi1, err := b1.file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	fi2, err := b2.file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	if os.SameFile(fi1, fi2) {
		t.Fatal("second opener claimed the same inode as an active locked download")
	}
	if b2.workPath == b1.workPath {
		t.Fatalf("second opener reused workPath %s", b1.workPath)
	}
}

func TestDownloadRejectsOversizedManifestSize(t *testing.T) {
	for _, size := range []int64{-1, maxBlobSize + 1, math.MaxInt64} {
		t.Run(strconv.FormatInt(size, 10), func(t *testing.T) {
			err := Download(t.Context(), DownloadOptions{
				Blobs:   []Blob{{Digest: "sha256:" + strings.Repeat("a", 64), Size: size}},
				BaseURL: "https://" + testRegistry,
				DestDir: t.TempDir(),
			})
			if err == nil || !strings.Contains(err.Error(), "invalid size") {
				t.Fatalf("got %v, want invalid size error", err)
			}
		})
	}

	// A large size within maxBlobSize must allocate lazily and fail on the
	// first range rejection without OOMing.
	t.Run("lazy allocation on forged large size", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			n := newTestNetwork()
			n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
				return respond(r, http.StatusRequestedRangeNotSatisfiable, nil), 0, nil
			}
			opts := n.options(t.TempDir(), Blob{Digest: "sha256:" + strings.Repeat("b", 64), Size: 1 << 40})
			opts.MaxStreams = 4
			err := Download(t.Context(), opts)
			if err == nil || !strings.Contains(err.Error(), "416") {
				t.Fatalf("got %v, want 416 failure", err)
			}
		})
	})
}

func TestDownloadRedirectLoopFailsImmediately(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 2*chunkSize)
		var hits atomic.Int32
		opts := DownloadOptions{
			Blobs:      []Blob{testBlob(data)},
			BaseURL:    "https://" + testRegistry,
			Repository: "library/test",
			DestDir:    t.TempDir(),
			MaxStreams: 4,
			Client: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				hits.Add(1)
				return respond(r, http.StatusTemporaryRedirect, nil, "Location", "https://"+testRegistry+r.URL.Path), nil
			})},
		}
		start := time.Now()
		err := Download(t.Context(), opts)
		if !errors.Is(err, errRedirectNotAllowed) {
			t.Fatalf("got %v, want errRedirectNotAllowed", err)
		}
		if time.Since(start) > time.Second {
			t.Errorf("redirect loop retried for %v", time.Since(start))
		}
		if got := hits.Load(); got != 10 {
			t.Errorf("hits = %d, want 10 (single coalesced lookup stopping at redirect limit)", got)
		}
	})
}

func TestDownloadAuthErrorFailsImmediately(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 2*chunkSize)
		var tokenCalls atomic.Int32
		opts := DownloadOptions{
			Blobs:      []Blob{testBlob(data)},
			BaseURL:    "https://" + testRegistry,
			Repository: "library/test",
			DestDir:    t.TempDir(),
			MaxStreams: 4,
			Client: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return respond(r, http.StatusUnauthorized, nil, "WWW-Authenticate", `Bearer realm="https://evil.example/token"`), nil
			})},
			GetToken: func(context.Context, AuthChallenge) (string, error) {
				tokenCalls.Add(1)
				return "", fmt.Errorf("%w: realm host mismatch", ErrAuth)
			},
		}
		start := time.Now()
		err := Download(t.Context(), opts)
		if !errors.Is(err, ErrAuth) {
			t.Fatalf("got %v, want ErrAuth", err)
		}
		if time.Since(start) > time.Second {
			t.Errorf("auth failure retried for %v", time.Since(start))
		}
		if got := tokenCalls.Load(); got != 1 {
			t.Errorf("GetToken called %d times, want 1", got)
		}
	})
}

func TestDownloadBoundedOnTrickleEOF(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 2*chunkSize)
		n := newTestNetwork(data)
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			span := strings.Replace(r.Header.Get("Range"), "=", " ", 1)
			var from int
			fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-", &from)
			resp := respond(r, http.StatusPartialContent, data[from:from+1], "Content-Range", fmt.Sprintf("%s/%d", span, len(data)))
			resp.ContentLength = -1
			return resp, 0, nil
		}
		opts := n.options(t.TempDir())
		opts.MaxStreams = 1
		start := time.Now()
		err := Download(t.Context(), opts)
		if err == nil {
			t.Fatal("expected trickle EOF download to give up")
		}
		if got := time.Since(start); got < startPatience || got > startPatience+2*time.Minute {
			t.Errorf("gave up after %v, want about %v", got, startPatience)
		}
	})
}

type slowlorisBody struct {
	data     []byte
	pos      int
	interval time.Duration
	done     <-chan struct{}
}

func (b *slowlorisBody) Read(p []byte) (int, error) {
	if b.pos >= len(b.data) {
		return 0, io.EOF
	}
	select {
	case <-time.After(b.interval):
		p[0] = b.data[b.pos]
		b.pos++
		return 1, nil
	case <-b.done:
		return 0, context.Canceled
	}
}

func (b *slowlorisBody) Close() error { return nil }

func TestDownloadSlowlorisStalls(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 2*chunkSize)
		n := newTestNetwork(data)
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			span := strings.Replace(r.Header.Get("Range"), "=", " ", 1)
			resp := respond(r, http.StatusPartialContent, nil, "Content-Range", fmt.Sprintf("%s/%d", span, len(data)))
			resp.ContentLength = -1
			resp.Body = &slowlorisBody{data: data[:chunkSize], interval: 5 * time.Second, done: r.Context().Done()}
			return resp, 0, nil
		}
		opts := n.options(t.TempDir())
		opts.MaxStreams = 1
		start := time.Now()
		err := Download(t.Context(), opts)
		if !errors.Is(err, errStalled) {
			t.Fatalf("got %v, want errStalled", err)
		}
		if got := time.Since(start); got < stallTimeout || got > stallTimeout+2*time.Minute {
			t.Errorf("gave up after %v, want near %v", got, stallTimeout)
		}
	})
}

func TestParseRetryAfterOverflow(t *testing.T) {
	if got := parseRetryAfter("99999999999999999"); got != patience {
		t.Errorf("parseRetryAfter(huge) = %v, want %v", got, patience)
	}
	if got := parseRetryAfter("-5"); got != 0 {
		t.Errorf("parseRetryAfter(-5) = %v, want 0", got)
	}
}

func TestDownloadDigestMismatchKeepsOtherBlobPartials(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		badData := testData(1, 2*chunkSize)
		goodData := testData(2, 16*chunkSize)
		n := newTestNetwork(badData, goodData)
		n.link = 1 << 20
		dir := t.TempDir()
		badBlob := testBlob(badData)
		goodBlob := testBlob(goodData)
		opts := n.options(dir, badBlob, goodBlob)
		opts.MaxStreams = 4

		// Corrupt one byte of badBlob once goodBlob has landed some bytes.
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			if path.Base(r.URL.Path) == badBlob.Digest {
				corrupt := bytes.Clone(badData)
				corrupt[0] ^= 0xff
				var from, to int
				fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &from, &to)
				return respond(r, http.StatusPartialContent, corrupt[from:to+1], "Content-Range", fmt.Sprintf("bytes %d-%d/%d", from, to, len(corrupt))), 0, nil
			}
			return nil, 0, nil
		}

		// Pre-seed a valid partial for goodBlob so it definitely has written ranges
		// when badBlob triggers ErrDigestMismatch.
		gb := &blob{Blob: goodBlob, path: filepath.Join(dir, digestToPath(goodBlob.Digest))}
		if err := os.WriteFile(gb.partial(), goodData[:4*chunkSize], 0o644); err != nil {
			t.Fatal(err)
		}
		gb.save([][2]int64{{0, 4 * chunkSize}})

		err := Download(t.Context(), opts)
		if !errors.Is(err, ErrDigestMismatch) {
			t.Fatalf("got %v, want ErrDigestMismatch", err)
		}
		// badBlob's partial must be gone, while goodBlob's healthy partial must remain.
		badMatches, _ := filepath.Glob(filepath.Join(dir, digestToPath(badBlob.Digest)+"-partial*"))
		if len(badMatches) != 0 {
			t.Errorf("corrupt blob kept partials: %v", badMatches)
		}
		goodMatches, _ := filepath.Glob(filepath.Join(dir, digestToPath(goodBlob.Digest)+"-partial*.json"))
		if len(goodMatches) == 0 {
			t.Errorf("healthy blob lost its partial download after another blob mismatched")
		}
	})
}

func TestWriteZeroDurationDoesNotSetInfRate(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dir := t.TempDir()
		b := &blob{Blob: Blob{Size: minPart}, path: filepath.Join(dir, "blob")}
		if err := b.open(nil, false); err != nil {
			t.Fatal(err)
		}
		defer b.abandon(true)
		d := &downloader{}
		b.grew.L = &d.mu
		p := &part{b: b, start: 0, off: 0, end: minPart, began: time.Now()}
		p.got.Store(minPart)
		done, err := d.write(p, make([]byte, minPart))
		if err != nil || !done {
			t.Fatalf("write() = %v, %v", done, err)
		}
		if math.IsInf(d.rate, 0) || math.IsNaN(d.rate) {
			t.Fatalf("d.rate = %v, want finite", d.rate)
		}
	})
}

func TestDownloadSmallBlobWithoutRangesWithPeerRate(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		big := testData(1, 4*chunkSize)
		small := testData(2, chunkSize)
		n := newTestNetwork(big, small)
		smallDigest := testBlob(small).Digest
		var smallAttempts atomic.Int32
		n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
			if path.Base(r.URL.Path) == smallDigest {
				if smallAttempts.Add(1) == 1 {
					// Trickle initially so another worker rescues it after big sets d.rate.
					return nil, 1 << 10, nil
				}
				// Server ignores Range and replies 200 OK with full small file.
				return respond(r, http.StatusOK, small), 0, nil
			}
			return nil, 0, nil
		}
		opts := n.options(t.TempDir(), testBlob(big), testBlob(small))
		opts.MaxStreams = 4
		if err := Download(t.Context(), opts); err != nil {
			t.Fatalf("Download() = %v", err)
		}
		checkFiles(t, opts.DestDir, big, small)
	})
}

func TestDownloadResumeBracketPath(t *testing.T) {
	smallChunks(t)
	synctest.Test(t, func(t *testing.T) {
		data := testData(1, 16*chunkSize)
		n := newTestNetwork(data)
		n.link = 1 << 20
		// Directory name containing glob metacharacters must still resume.
		dir := filepath.Join(t.TempDir(), "My Models [SSD]", "blobs")
		opts := n.options(dir)
		opts.MaxStreams = 4

		// Stop partway through the first pull so a -partial.<id> + .json remain.
		ctx, cancel := context.WithTimeout(t.Context(), 2500*time.Millisecond)
		defer cancel()
		if err := Download(ctx, opts); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("first Download() = %v, want DeadlineExceeded", err)
		}

		// Verify a partial was saved and measure how much is already on disk.
		bPath := filepath.Join(dir, digestToPath(opts.Blobs[0].Digest))
		cands, _ := scanPartialsForBlob(bPath)
		if len(cands) != 1 {
			t.Fatalf("found %d partial candidates in bracket dir, want 1: %v", len(cands), cands)
		}
		fi, err := os.Stat(cands[0])
		if err != nil {
			t.Fatal(err)
		}
		var had int64
		for _, w := range loadRecord(cands[0]+".json", opts.Blobs[0].Size, fi.Size()) {
			had += w[1] - w[0]
		}
		if had == 0 {
			t.Fatal("expected nonzero resumed bytes")
		}

		n.sent = 0
		if err := Download(t.Context(), opts); err != nil {
			t.Fatalf("resumed Download() = %v", err)
		}
		checkFiles(t, dir, data)
		if extra := n.sent - (opts.Blobs[0].Size - had); extra < 0 || extra > 4*bufferSize {
			t.Errorf("downloaded %d bytes with %d missing (failed to resume in bracket path)", n.sent, opts.Blobs[0].Size-had)
		}
	})
}

func TestScanPartialsSinglePass(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "My Models [SSD]")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Seed 500 cached blobs + 1 legacy partial + 1 random partial + 1 orphan record.
	for i := range 500 {
		name := fmt.Sprintf("sha256-%064x", i)
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	d1 := fmt.Sprintf("sha256-%064x", 999)
	d2 := fmt.Sprintf("sha256-%064x", 1000)
	for _, f := range []string{
		d1 + "-partial",
		d1 + "-partial.abcd1234",
		d1 + "-partial.abcd1234.json",
		d1 + "-partial.abcd1234.json.tmp",
		d2 + "-partial.json",
	} {
		if err := os.WriteFile(filepath.Join(dir, f), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	idx := scanPartials(dir)
	if len(idx.files) != 1 {
		t.Fatalf("indexed %d blobs with partials, want 1", len(idx.files))
	}
	wantFiles := []string{filepath.Join(dir, d1+"-partial"), filepath.Join(dir, d1+"-partial.abcd1234")}
	if !slices.Equal(idx.files[d1], wantFiles) {
		t.Errorf("files[%s] = %v, want %v", d1, idx.files[d1], wantFiles)
	}
	if !idx.records[d2] || idx.records[d1] {
		t.Errorf("records = %v, want only %s", idx.records, d2)
	}
}

// When pull A has a shared blob queued (not yet claimed) while pull B downloads
// part of that shared blob, saves a checkpoint, and cancels, pull A must pick
// up pull B's checkpoint with zero redundant bytes and zero leftover partials.
func TestDownloadOverlappingQueuedSharedLayerResumes(t *testing.T) {
	smallChunks(t)
	for _, tc := range []struct {
		name         string
		sharedChunks int64
		external     bool // simulate another OS process (no in-process recordAbandoned)
	}{
		{name: "in_process_large", sharedChunks: 16},
		{name: "in_process_small", sharedChunks: 1},
		{name: "external_process_large", sharedChunks: 16, external: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				first := testData(1, 16*chunkSize)
				shared := testData(2, tc.sharedChunks*chunkSize)
				if tc.sharedChunks == 1 {
					// Make shared strictly smaller than chunkSize so the
					// in-process abandonedPartials fast path is exercised
					// without any directory rescan.
					shared = testData(2, chunkSize/2)
				}
				n := newTestNetwork(first, shared)
				n.link = 1 << 20
				dir := t.TempDir()

				firstBlob := testBlob(first)
				sharedBlob := testBlob(shared)
				if tc.sharedChunks == 1 {
					// Throttle only sharedBlob so pull B saves partial progress
					// on a blob smaller than chunkSize without mutating n.link.
					n.answer = func(_ int, r *http.Request) (*http.Response, float64, error) {
						if path.Base(r.URL.Path) == sharedBlob.Digest {
							return nil, 16 << 10, nil
						}
						return nil, 0, nil
					}
				}

				// Pull A has MaxStreams=1 so sharedBlob stays queued in open.Go
				// while firstBlob is downloading.
				optsA := n.options(dir, firstBlob, sharedBlob)
				optsA.MaxStreams = 1

				errA := make(chan error, 1)
				go func() { errA <- Download(t.Context(), optsA) }()
				synctest.Wait()

				// While pull A is still downloading firstBlob (and sharedBlob
				// is queued), pull B downloads part of sharedBlob and cancels.
				optsB := n.options(dir, sharedBlob)
				optsB.MaxStreams = 2
				timeout := 2 * time.Second
				if tc.sharedChunks == 1 {
					timeout = 1 * time.Second
				}
				ctxB, cancelB := context.WithTimeout(t.Context(), timeout)
				defer cancelB()
				if err := Download(ctxB, optsB); !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("pull B = %v, want DeadlineExceeded", err)
				}

				sharedPath := filepath.Join(dir, digestToPath(sharedBlob.Digest))
				if tc.external {
					// Drop the in-process hint so pull A must find the
					// checkpoint on disk just like after an external process.
					clearAbandoned(sharedPath)
				}

				cands, _ := scanPartialsForBlob(sharedPath)
				if len(cands) != 1 {
					t.Fatalf("expected 1 saved partial from pull B, got %v", cands)
				}
				fi, err := os.Stat(cands[0])
				if err != nil {
					t.Fatal(err)
				}
				var savedByB int64
				for _, w := range loadRecord(cands[0]+".json", sharedBlob.Size, fi.Size()) {
					savedByB += w[1] - w[0]
				}
				if savedByB == 0 {
					t.Fatal("pull B saved 0 bytes")
				}

				// Pull A must finish cleanly, reuse pull B's saved bytes, and
				// leave zero leftover partial files.
				if err := <-errA; err != nil {
					t.Fatalf("pull A = %v", err)
				}
				checkFiles(t, dir, first, shared)
				entries, err := os.ReadDir(dir)
				if err != nil {
					t.Fatal(err)
				}
				for _, e := range entries {
					if strings.Contains(e.Name(), "-partial") {
						t.Errorf("leftover partial file: %s", e.Name())
					}
				}
				wantTotal := firstBlob.Size + sharedBlob.Size
				if extra := n.sent - wantTotal; extra > 4*bufferSize {
					t.Errorf("downloaded %d redundant bytes (pull B saved %d)", extra, savedByB)
				}
			})
		})
	}
}
