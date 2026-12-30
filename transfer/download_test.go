package transfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"maps"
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
			if err := b.open(); err != nil {
				t.Fatal(err)
			}
			defer b.file.Close()
			var off int64
			for _, p := range b.parts {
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
	if err := b.open(); err != nil {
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
		crash := make(chan []byte, 1)
		time.AfterFunc(4900*time.Millisecond, func() {
			record, _ := os.ReadFile(b.record())
			crash <- record
		})
		if err := Download(ctx, opts); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
		if err := os.WriteFile(b.record(), <-crash, 0o644); err != nil {
			t.Fatal(err)
		}
		var had int64
		for _, w := range b.load() {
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

// A valid digest for the expected prefix cannot vouch for extra bytes.
func TestDownloadOversizedPartial(t *testing.T) {
	data := testData(1, 4096)
	n := newTestNetwork(data)
	opts := n.options(t.TempDir())
	b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
	if err := os.WriteFile(b.partial(), append(data, 1), 0o644); err != nil {
		t.Fatal(err)
	}
	b.save([][2]int64{{0, b.Size}})
	if err := Download(t.Context(), opts); !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("got %v, want a size mismatch", err)
	}
	checkFiles(t, opts.DestDir)
}

func TestDownloadIgnoresBadRecords(t *testing.T) {
	smallChunks(t)
	for _, record := range []string{
		"", "{", "null", `{"size":1,"written":[[0,1]]}`,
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
			opts := newTestNetwork(data).options(t.TempDir())
			b := &blob{Blob: opts.Blobs[0], path: filepath.Join(opts.DestDir, digestToPath(opts.Blobs[0].Digest))}
			if err := os.MkdirAll(filepath.Join(b.partial(), "in-the-way"), 0o755); err != nil {
				t.Fatal(err)
			}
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
				if !refreshed || registry <= opts.MaxStreams || registry > 2*opts.MaxStreams {
					t.Errorf("refresh = %v, asked the registry %d times", refreshed, registry)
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

// Another process could be downloading the same blob. Its unfinished file can't
// be published in place of ours, but if it's done first, so are we.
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
				time.AfterFunc(2*time.Second, func() {
					if done {
						os.Rename(b.partial(), b.path)
						return
					}
					os.Remove(b.partial())
					os.WriteFile(b.partial(), []byte("unfinished"), 0o644)
				})
				err := Download(t.Context(), opts)
				if (err == nil) != done {
					t.Errorf("got %v", err)
				}
				if b.exists() != done {
					t.Errorf("published = %v, want %v", !done, done)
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
	for range 3 {
		b := &blob{}
		for i := range int64(4) {
			b.parts = append(b.parts, &part{b: b, start: i * chunkSize, end: (i + 1) * chunkSize})
		}
		d.queue = append(d.queue, b)
	}
	blobs := slices.Clone(d.queue)
	blobs[1].parts[1].resumed = true
	blobs[2].parts = blobs[2].parts[:2]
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
		at           int64 // where the rest starts, or 0 to leave it alone
	}{
		{"as fast as the last", 8 * mb, 2 * mb, 9 * mb},
		{"slower", 2 * mb, 6 * mb, 8 * mb},
		{"trickling", mb / 10, mb / 5, mb / 5},
		{"stuck", 0, 0, -1},
		{"nearly done", 15 * mb, 15 * mb, 0},
		{"too little left to share", 8 * mb, 14*mb + mb/10, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				b := &blob{next: 1}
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
						t.Fatalf("took over from %d", q.start)
					}
					return
				}
				if q == nil {
					t.Fatal("left it alone")
				}
				at := max(tt.at, 0)
				if q.start != at || q.end != 16*mb || p.end != at || len(b.parts) != 2 || b.parts[1] != q {
					t.Errorf("took over from %d to %d, leaving up to %d; want from %d", q.start, q.end, p.end, at)
				}
				if want := at == tt.claimed; canceled != want {
					t.Errorf("canceled = %v, want %v", canceled, want)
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
