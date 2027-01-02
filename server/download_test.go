package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/transfer"
	"github.com/ollama/ollama/types/model"
)

func TestDownloadChunkRedirects(t *testing.T) {
	for _, tc := range []struct {
		name     string
		location string
		insecure bool
		wantErr  string
		wantHits int32
	}{
		{name: "public", location: "https://8.8.8.8/data", wantHits: 2},
		{name: "private", location: "https://127.0.0.1/data", wantErr: "not allowed", wantHits: 1},
		{name: "downgrade", location: "http://8.8.8.8/data", wantErr: "not allowed", wantHits: 1},
		{name: "lookup", wantErr: "not allowed"},
		{name: "insecure", insecure: true, wantHits: 2},
		{name: "loop", location: "https://8.8.4.4/start", wantErr: "stopped after 10 redirects", wantHits: 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var hits atomic.Int32
			var location string
			server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				if r.URL.Path == "/start" {
					http.Redirect(w, r, location, http.StatusTemporaryRedirect)
					return
				}
				w.Write([]byte("x"))
			}))
			t.Cleanup(server.Close)
			location = tc.location
			if location == "" {
				location = server.URL + "/data"
			}
			client := transfer.NewRedirectClient("https://registry.example", tc.insecure)
			t.Cleanup(client.CloseIdleConnections)
			tr := server.Client().Transport.(*http.Transport).Clone()
			client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if err := transfer.ValidateRedirectTarget(req.Context(), req.URL, "https://registry.example", tc.insecure); err != nil {
					return nil, err
				}
				return tr.RoundTrip(req)
			})
			tr.TLSClientConfig.ServerName = "127.0.0.1"
			dial := tr.DialContext
			tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
				// Route only the public fixture addresses to the test server.
				if addr == "8.8.4.4:443" || addr == "8.8.8.8:443" || addr == "8.8.8.8:80" {
					return new(net.Dialer).DialContext(ctx, network, server.Listener.Addr().String())
				}
				return dial(ctx, network, addr)
			}
			requestURL, _ := url.Parse("https://8.8.4.4/start")
			if tc.name == "lookup" {
				requestURL, _ = url.Parse(strings.Replace(server.URL, "127.0.0.1", "localhost", 1) + "/data")
			}
			download := &blobDownload{Name: filepath.Join(t.TempDir(), "blob")}
			part := &blobDownloadPart{Size: 1, blobDownload: download}
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			var body bytes.Buffer
			err := download.downloadChunk(ctx, client, requestURL, &body, part)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("downloadChunk() error = %v, want %q", err, tc.wantErr)
				}
			} else if err != nil || body.String() != "x" {
				t.Fatalf("downloadChunk() = %q, %v, want x, nil", body.String(), err)
			}
			if got := hits.Load(); got != tc.wantHits {
				t.Errorf("requests = %d, want %d", got, tc.wantHits)
			}
		})
	}
}

func TestDownloadDiscoveryRedirectOrigin(t *testing.T) {
	t.Run("same origin", func(t *testing.T) {
		var hits atomic.Int32
		registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			if r.URL.Path == "/start" {
				http.Redirect(w, r, "/data", http.StatusTemporaryRedirect)
				return
			}
			fmt.Fprint(w, "ok")
		}))
		defer registry.Close()
		base, _ := url.Parse(registry.URL)
		client := &http.Client{CheckRedirect: downloadDiscoveryRedirect(base)}
		resp, err := client.Get(registry.URL + "/start")
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || hits.Load() != 2 {
			t.Fatalf("same-origin redirect: status %d, hits %d", resp.StatusCode, hits.Load())
		}
	})

	t.Run("different port", func(t *testing.T) {
		var targetHits atomic.Int32
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			targetHits.Add(1)
		}))
		defer target.Close()
		registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, target.URL+"/private", http.StatusFound)
		}))
		defer registry.Close()
		base, _ := url.Parse(registry.URL)
		client := &http.Client{CheckRedirect: downloadDiscoveryRedirect(base)}
		resp, err := client.Get(registry.URL + "/start")
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusFound || targetHits.Load() != 0 {
			t.Fatalf("different-port redirect: status %d, target hits %d", resp.StatusCode, targetHits.Load())
		}
	})

	t.Run("https downgrade", func(t *testing.T) {
		var registryURL string
		registry := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			loc := strings.Replace(registryURL, "https://", "http://", 1) + "/data"
			http.Redirect(w, r, loc, http.StatusTemporaryRedirect)
		}))
		defer registry.Close()
		registryURL = registry.URL
		base, _ := url.Parse(registry.URL)
		client := registry.Client()
		client.CheckRedirect = downloadDiscoveryRedirect(base)
		resp, err := client.Get(registry.URL + "/start")
		if err == nil {
			resp.Body.Close()
		}
		if err == nil || !strings.Contains(err.Error(), "not allowed") {
			t.Fatalf("HTTPS downgrade was followed: %v", err)
		}
	})
}

func TestDownloadRedirect(t *testing.T) {
	var hits atomic.Int32
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Write([]byte("x"))
	}))
	t.Cleanup(cdn.Close)
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, cdn.URL, http.StatusTemporaryRedirect)
	}))
	t.Cleanup(registry.Close)
	requestURL, _ := url.Parse(strings.Replace(registry.URL, "127.0.0.1", "localhost", 1))
	for _, insecure := range []bool{false, true} {
		download := &blobDownload{
			Name: filepath.Join(t.TempDir(), "blob"), Total: 1,
			Digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000",
		}
		if err := download.newPart(0, 1); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		err := download.run(ctx, requestURL, &registryOptions{Insecure: insecure})
		cancel()
		if insecure {
			if err != nil || hits.Load() != 1 {
				t.Fatalf("insecure download: error = %v, requests = %d, want nil, 1", err, hits.Load())
			}
		} else if err == nil || !strings.Contains(err.Error(), "not allowed") || hits.Load() != 0 {
			t.Fatalf("download: error = %v, requests = %d, want rejection before request", err, hits.Load())
		}
	}
}

func BenchmarkDownloadChunkCompletion(b *testing.B) {
	data := make([]byte, 1024*1024)
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", fmt.Sprint(len(data)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(data)
	}))
	b.Cleanup(server.Close)

	requestURL, err := url.Parse(server.URL)
	if err != nil {
		b.Fatal(err)
	}
	downloadPath := filepath.Join(b.TempDir(), "blob")

	b.SetBytes(int64(len(data)))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		download := &blobDownload{Name: downloadPath, Digest: digest}
		part := &blobDownloadPart{Size: int64(len(data)), blobDownload: download}
		if err := download.downloadChunk(b.Context(), server.Client(), requestURL, io.Discard, part); err != nil {
			b.Fatal(err)
		}
	}
}

func TestDownloadChunkReturnsWhenTransferCompletes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "1")
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write([]byte{0})
	}))
	t.Cleanup(server.Close)

	requestURL, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}

	download := &blobDownload{
		Name:   filepath.Join(t.TempDir(), "blob"),
		Digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000",
	}
	part := &blobDownloadPart{Size: 1, blobDownload: download}
	ctx, cancel := context.WithTimeout(t.Context(), 250*time.Millisecond)
	defer cancel()

	if err := download.downloadChunk(ctx, server.Client(), requestURL, io.Discard, part); err != nil {
		t.Fatalf("downloadChunk() error = %v, want nil", err)
	}
}

func TestTransferErrorsNameOnlyTheHost(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic(http.ErrAbortHandler)
	}))
	t.Cleanup(server.Close)

	signedURL, err := url.Parse(server.URL + "/blob?X-Amz-Signature=secret")
	if err != nil {
		t.Fatal(err)
	}

	download := &blobDownload{Name: filepath.Join(t.TempDir(), "blob")}
	part := &blobDownloadPart{Size: 1, blobDownload: download}
	downloadErr := download.downloadChunk(t.Context(), server.Client(), signedURL, io.Discard, part)
	_, uploadErr := makeRequest(t.Context(), http.MethodPut, signedURL, nil, nil, &registryOptions{}) //nolint:bodyclose

	for name, err := range map[string]error{"download": downloadErr, "upload": uploadErr} {
		if err == nil || !strings.Contains(err.Error(), `"`+server.URL+`"`) {
			t.Errorf("%s error = %v, want only the host", name, err)
		}
	}
}

func TestDownloadChunkDetectsStallBeforeFirstByte(t *testing.T) {
	requestStarted := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(requestStarted)
		w.Header().Set("Content-Length", "1")
		w.WriteHeader(http.StatusPartialContent)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	t.Cleanup(server.Close)

	requestURL, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}

	download := &blobDownload{Digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000"}
	part := &blobDownloadPart{Size: 1, blobDownload: download}
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()

	originalStallTimeout := downloadStallTimeout
	downloadStallTimeout = 50 * time.Millisecond
	t.Cleanup(func() {
		downloadStallTimeout = originalStallTimeout
	})

	started := time.Now()
	err = download.downloadChunk(ctx, server.Client(), requestURL, io.Discard, part)
	elapsed := time.Since(started)

	select {
	case <-requestStarted:
	default:
		t.Fatal("download request did not start")
	}
	if !errors.Is(err, errPartStalled) {
		t.Fatalf("downloadChunk() error = %v after %v, want %v", err, elapsed, errPartStalled)
	}
	if elapsed >= 5*downloadStallTimeout {
		t.Fatalf("downloadChunk() detected the stall after %v, want less than %v", elapsed, 5*downloadStallTimeout)
	}
}

func TestDownloadBlobPanicInPrepareReleasesDigest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/elsewhere", http.StatusFound)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	n := model.ParseName(u.Host + "/library/m:latest")
	n.ProtocolScheme = "http"
	digest := "sha256:" + strings.Repeat("1", 64)

	func() {
		defer func() { _ = recover() }()
		_, _ = downloadBlob(t.Context(), downloadOpts{
			n:      n,
			digest: digest,
			regOpts: &registryOptions{Insecure: true, CheckRedirect: func(*http.Request, []*http.Request) error {
				panic("boom")
			}},
			fn: func(api.ProgressResponse) {},
		})
	}()

	if _, ok := blobDownloadManager.Load(digest); ok {
		t.Fatal("digest still registered after Prepare panicked; later pulls of it would hang")
	}
}

func TestDownloadBlobPrepareFailureUnblocksWaiter(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	headStarted := make(chan struct{})
	releaseHead := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			close(headStarted)
			<-releaseHead
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	n := model.ParseName(u.Host + "/library/m:latest")
	n.ProtocolScheme = "http"
	digest := "sha256:" + strings.Repeat("2", 64)
	opts := downloadOpts{
		n:       n,
		digest:  digest,
		regOpts: &registryOptions{Insecure: true},
		fn:      func(api.ProgressResponse) {},
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	err1Ch := make(chan error, 1)
	go func() {
		_, err := downloadBlob(ctx, opts)
		err1Ch <- err
	}()

	<-headStarted
	err2Ch := make(chan error, 1)
	go func() {
		_, err := downloadBlob(ctx, opts)
		err2Ch <- err
	}()

	deadline := time.Now().Add(2 * time.Second)
	for {
		v, ok := blobDownloadManager.Load(digest)
		if ok && v.(*blobDownload).references.Load() == 1 {
			break
		}
		if time.Now().After(deadline) {
			close(releaseHead)
			t.Fatal("second caller did not join blobDownload.Wait during Prepare")
		}
		time.Sleep(time.Millisecond)
	}

	close(releaseHead)

	err1 := <-err1Ch
	err2 := <-err2Ch
	if err1 == nil {
		t.Fatal("first caller error = nil, want Prepare error")
	}
	if err2 == nil {
		t.Fatal("second caller error = nil, want Prepare error")
	}
	if errors.Is(err2, context.DeadlineExceeded) {
		t.Fatalf("second caller hung waiting for failed Prepare: %v", err2)
	}
	if _, ok := blobDownloadManager.Load(digest); ok {
		t.Fatal("digest still registered after Prepare failed")
	}
}

func TestDownloadBlobPreparePanicUnblocksWaiter(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	headStarted := make(chan struct{})
	releaseHead := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			close(headStarted)
			<-releaseHead
			http.Redirect(w, r, "/elsewhere", http.StatusFound)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	n := model.ParseName(u.Host + "/library/m:latest")
	n.ProtocolScheme = "http"
	digest := "sha256:" + strings.Repeat("3", 64)
	opts := downloadOpts{
		n:      n,
		digest: digest,
		regOpts: &registryOptions{Insecure: true, CheckRedirect: func(*http.Request, []*http.Request) error {
			panic("boom")
		}},
		fn: func(api.ProgressResponse) {},
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	panicked := make(chan struct{})
	go func() {
		defer close(panicked)
		defer func() { _ = recover() }()
		_, _ = downloadBlob(ctx, opts)
	}()

	<-headStarted
	err2Ch := make(chan error, 1)
	go func() {
		_, err := downloadBlob(ctx, opts)
		err2Ch <- err
	}()

	deadline := time.Now().Add(2 * time.Second)
	for {
		v, ok := blobDownloadManager.Load(digest)
		if ok && v.(*blobDownload).references.Load() == 1 {
			break
		}
		if time.Now().After(deadline) {
			close(releaseHead)
			t.Fatal("second caller did not join blobDownload.Wait during Prepare")
		}
		time.Sleep(time.Millisecond)
	}

	close(releaseHead)
	<-panicked
	err2 := <-err2Ch
	if !errors.Is(err2, errPrepareAborted) {
		t.Fatalf("second caller error = %v, want %v", err2, errPrepareAborted)
	}
	if _, ok := blobDownloadManager.Load(digest); ok {
		t.Fatal("digest still registered after Prepare panicked")
	}
}

func TestDownloadBlobWaiterTakesOverAfterLeaderCancelDuringPrepare(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	headStarted := make(chan struct{}, 2)
	var headCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			call := headCalls.Add(1)
			headStarted <- struct{}{}
			if call == 1 {
				<-r.Context().Done()
				return
			}
			w.WriteHeader(http.StatusTeapot)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	u, _ := url.Parse(srv.URL)
	n := model.ParseName(u.Host + "/library/m:latest")
	n.ProtocolScheme = "http"
	digest := "sha256:" + strings.Repeat("4", 64)
	opts := downloadOpts{
		n:       n,
		digest:  digest,
		regOpts: &registryOptions{Insecure: true},
		fn:      func(api.ProgressResponse) {},
	}

	ctx1, cancel1 := context.WithCancel(t.Context())
	defer cancel1()
	ctx2, cancel2 := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel2()

	err1Ch := make(chan error, 1)
	go func() {
		_, err := downloadBlob(ctx1, opts)
		err1Ch <- err
	}()

	<-headStarted
	err2Ch := make(chan error, 1)
	go func() {
		_, err := downloadBlob(ctx2, opts)
		err2Ch <- err
	}()

	deadline := time.Now().Add(2 * time.Second)
	for {
		v, ok := blobDownloadManager.Load(digest)
		if ok && v.(*blobDownload).references.Load() == 1 {
			break
		}
		if time.Now().After(deadline) {
			cancel1()
			t.Fatal("second caller did not join blobDownload.Wait during Prepare")
		}
		time.Sleep(time.Millisecond)
	}

	cancel1()

	err1 := <-err1Ch
	err2 := <-err2Ch
	if !errors.Is(err1, context.Canceled) {
		t.Fatalf("first caller error = %v, want context.Canceled", err1)
	}
	if errors.Is(err2, context.Canceled) {
		t.Fatalf("second caller inherited leader cancellation instead of taking over: %v", err2)
	}
	if err2 == nil || !strings.Contains(err2.Error(), "418") {
		t.Fatalf("second caller error = %v, want retry response (418)", err2)
	}
	if got := headCalls.Load(); got != 2 {
		t.Fatalf("HEAD calls = %d, want 2", got)
	}
	if _, ok := blobDownloadManager.Load(digest); ok {
		t.Fatal("digest still registered after retry Prepare failed")
	}
}
