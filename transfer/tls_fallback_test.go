package transfer

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/internal/tlsfallback"
)

// fallbackTestClient returns a checked client for host whose transport dials
// through dial and trusts the test server certificate.
func fallbackTestClient(t *testing.T, host string, dial func(context.Context, string, string) (net.Conn, error), pool *x509.CertPool) (*http.Client, *checkedTransport) {
	t.Helper()
	client := checkedClient("https://"+host, false)
	ct := client.Transport.(*checkedTransport)
	ct.direct.DialContext = dial
	ct.direct.TLSHandshakeTimeout = 100 * time.Millisecond
	ct.direct.TLSClientConfig = &tls.Config{RootCAs: pool, ServerName: "example.com"}
	t.Cleanup(client.CloseIdleConnections)
	return client, ct
}

func TestCheckedClientRetriesTLSHandshakeTimeoutWithClassicalCurves(t *testing.T) {
	t.Parallel()

	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "ok")
	}))
	defer srv.Close()
	pool := x509.NewCertPool()
	pool.AddCert(srv.Certificate())

	const host = "pq-fallback.registry.test"
	if got := checkedClient("https://"+host, false).Transport.(*checkedTransport).direct.TLSHandshakeTimeout; got <= 0 {
		t.Fatalf("transfer transport TLSHandshakeTimeout = %v, want a positive timeout", got)
	}

	// The first dial stalls before replying, which surfaces as the net/http
	// TLS handshake timeout.
	stalled, peer := net.Pipe()
	defer peer.Close()
	go io.Copy(io.Discard, peer)
	var dials atomic.Int32
	dial := func(ctx context.Context, network, addr string) (net.Conn, error) {
		if dials.Add(1) == 1 {
			return stalled, nil
		}
		return (&net.Dialer{}).DialContext(ctx, network, srv.Listener.Addr().String())
	}

	client, ct := fallbackTestClient(t, host, dial, pool)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, "https://"+host+"/v2/library/model/blobs/sha256:abc", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Do(client, req)
	if err != nil {
		t.Fatalf("first request: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "ok" {
		t.Fatalf("body = %q, want ok", body)
	}
	if dials.Load() != 2 {
		t.Fatalf("dials = %d, want 2 (timed-out attempt + classical retry)", dials.Load())
	}
	if !tlsfallback.IsClassical(host) {
		t.Fatal("host was not marked classical after a handshake timeout")
	}
	for _, c := range ct.classicalTransport(ct.direct).TLSClientConfig.CurvePreferences {
		switch c {
		case tls.X25519MLKEM768, tls.SecP256r1MLKEM768, tls.SecP384r1MLKEM1024:
			t.Fatalf("classical transport still offers hybrid curve %v", c)
		}
	}

	// Sticky across clients: a new client for the same host goes straight to
	// its classical transport without the stalled primary dial.
	client2, _ := fallbackTestClient(t, host, dial, pool)
	req2, err := http.NewRequestWithContext(t.Context(), http.MethodGet, "https://"+host+"/v2/library/model/blobs/sha256:def", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp2, err := Do(client2, req2)
	if err != nil {
		t.Fatalf("second request: %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if string(body2) != "ok" {
		t.Fatalf("second body = %q, want ok", body2)
	}
	if dials.Load() != 3 {
		t.Fatalf("dials = %d, want 3 (sticky classical skips the stalled primary)", dials.Load())
	}
}

func TestCheckedClientReplaysBodyOnClassicalRetry(t *testing.T) {
	t.Parallel()

	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		w.Write(data)
	}))
	defer srv.Close()
	pool := x509.NewCertPool()
	pool.AddCert(srv.Certificate())

	const host = "pq-fallback-body.registry.test"
	stalled, peer := net.Pipe()
	defer peer.Close()
	go io.Copy(io.Discard, peer)
	var dials atomic.Int32
	dial := func(ctx context.Context, network, addr string) (net.Conn, error) {
		if dials.Add(1) == 1 {
			return stalled, nil
		}
		return (&net.Dialer{}).DialContext(ctx, network, srv.Listener.Addr().String())
	}

	client, _ := fallbackTestClient(t, host, dial, pool)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPut, "https://"+host+"/v2/library/model/blobs/uploads/1", bytes.NewReader([]byte("payload")))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Do(client, req)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "payload" {
		t.Fatalf("server saw body %q, want payload", body)
	}
	if dials.Load() != 2 {
		t.Fatalf("dials = %d, want 2", dials.Load())
	}
}

func TestCheckedClientDoesNotRetryNonReplayableBody(t *testing.T) {
	t.Parallel()

	const host = "no-replay.registry.test"
	stalled, peer := net.Pipe()
	defer peer.Close()
	go io.Copy(io.Discard, peer)
	var dials atomic.Int32
	dial := func(context.Context, string, string) (net.Conn, error) {
		dials.Add(1)
		return stalled, nil
	}

	client, _ := fallbackTestClient(t, host, dial, x509.NewCertPool())
	nonReplayable := struct{ io.Reader }{strings.NewReader("upload")}
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPut, "https://"+host+"/v2/library/model/blobs/uploads/1", nonReplayable)
	if err != nil {
		t.Fatal(err)
	}
	_, err = Do(client, req)
	if err == nil || !strings.Contains(err.Error(), "TLS handshake timeout") {
		t.Fatalf("error = %v, want TLS handshake timeout", err)
	}
	if dials.Load() != 1 {
		t.Fatalf("dials = %d, want 1 (no retry without GetBody)", dials.Load())
	}
	if tlsfallback.IsClassical(host) {
		t.Fatal("host marked classical even though the body could not be replayed")
	}
}

func TestCheckedClientDoesNotRetryNonHandshakeErrors(t *testing.T) {
	t.Parallel()

	const host = "refused-fallback.registry.test"
	refused := errors.New("connection refused")
	var dials atomic.Int32
	client := checkedClient("https://"+host, false)
	client.Transport.(*checkedTransport).direct.DialContext = func(context.Context, string, string) (net.Conn, error) {
		dials.Add(1)
		return nil, refused
	}
	t.Cleanup(client.CloseIdleConnections)

	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, "https://"+host+"/v2/", nil)
	if err != nil {
		t.Fatal(err)
	}
	_, err = Do(client, req)
	if err == nil || !strings.Contains(err.Error(), "connection refused") {
		t.Fatalf("error = %v, want connection refused", err)
	}
	if dials.Load() != 1 {
		t.Fatalf("dials = %d, want 1 (no retry for non-handshake errors)", dials.Load())
	}
	if tlsfallback.IsClassical(host) {
		t.Fatal("host marked classical for a non-handshake error")
	}
}
