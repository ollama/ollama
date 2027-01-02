package server

import (
	"bytes"
	"crypto/tls"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/internal/tlsfallback"
)

var errTestTLSHandshakeTimeout = errors.New(`Get "https://registry.test/v2/library/model/manifests/latest": net/http: TLS handshake timeout`)

func okResponse(body string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Body:       io.NopCloser(strings.NewReader(body)),
		Header:     make(http.Header),
	}
}

func TestClassicalCurvePreferencesExcludeHybrids(t *testing.T) {
	hybrids := []tls.CurveID{tls.X25519MLKEM768, tls.SecP256r1MLKEM768, tls.SecP384r1MLKEM1024}
	for _, h := range hybrids {
		for _, c := range tlsfallback.ClassicalCurvePreferences {
			if c == h {
				t.Fatalf("ClassicalCurvePreferences contains hybrid curve %v", h)
			}
		}
	}
	for _, want := range []tls.CurveID{tls.X25519, tls.CurveP256, tls.CurveP384, tls.CurveP521} {
		found := false
		for _, c := range tlsfallback.ClassicalCurvePreferences {
			if c == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("ClassicalCurvePreferences missing %v", want)
		}
	}

	tr := classicalRegistryTransport()
	if tr.TLSClientConfig == nil {
		t.Fatal("classicalRegistryTransport TLSClientConfig is nil")
	}
	for _, c := range tr.TLSClientConfig.CurvePreferences {
		for _, h := range hybrids {
			if c == h {
				t.Fatalf("classical transport still offers hybrid curve %v", c)
			}
		}
	}
}

func TestDoRegistryRequestRetriesOnceWithClassicalCurves(t *testing.T) {
	const host = "retry-hybrid.registry.test"

	primaryCalls, fallbackCalls := 0, 0
	buildReq := func() (*http.Request, error) {
		return http.NewRequest(http.MethodGet, "https://"+host+"/v2/library/model/manifests/latest", nil)
	}
	primary := func(*http.Request) (*http.Response, error) {
		primaryCalls++
		return nil, errTestTLSHandshakeTimeout
	}
	fallback := func(*http.Request) (*http.Response, error) {
		fallbackCalls++
		return okResponse("{}"), nil
	}

	resp, err := doRegistryRequest(host, buildReq, nil, primary, fallback)
	if err != nil {
		t.Fatalf("doRegistryRequest error = %v", err)
	}
	resp.Body.Close()
	if primaryCalls != 1 || fallbackCalls != 1 {
		t.Fatalf("calls primary=%d fallback=%d, want 1/1", primaryCalls, fallbackCalls)
	}
	if !tlsfallback.IsClassical(host) {
		t.Fatal("host was not marked classical after handshake timeout")
	}

	// Sticky: the next request to the same host goes straight to the fallback.
	resp, err = doRegistryRequest(host, buildReq, nil, primary, fallback)
	if err != nil {
		t.Fatalf("second doRegistryRequest error = %v", err)
	}
	resp.Body.Close()
	if primaryCalls != 1 || fallbackCalls != 2 {
		t.Fatalf("sticky calls primary=%d fallback=%d, want 1/2", primaryCalls, fallbackCalls)
	}
}

func TestDoRegistryRequestRewindsBody(t *testing.T) {
	const host = "body-replay.registry.test"

	body := bytes.NewReader([]byte("manifest-bytes"))
	var fallbackBody string
	buildReq := func() (*http.Request, error) {
		return http.NewRequest(http.MethodPut, "https://"+host+"/v2/library/model/manifests/latest", body)
	}
	primary := func(req *http.Request) (*http.Response, error) {
		// Consume the body like a partial attempt would before failing.
		if _, err := io.ReadAll(req.Body); err != nil {
			t.Fatalf("primary read body: %v", err)
		}
		return nil, errTestTLSHandshakeTimeout
	}
	fallback := func(req *http.Request) (*http.Response, error) {
		data, err := io.ReadAll(req.Body)
		if err != nil {
			t.Fatalf("fallback read body: %v", err)
		}
		fallbackBody = string(data)
		return okResponse("{}"), nil
	}

	resp, err := doRegistryRequest(host, buildReq, seekRewind(body), primary, fallback)
	if err != nil {
		t.Fatalf("doRegistryRequest error = %v", err)
	}
	resp.Body.Close()
	if fallbackBody != "manifest-bytes" {
		t.Fatalf("fallback saw body %q, want %q", fallbackBody, "manifest-bytes")
	}
}

func TestDoRegistryRequestNoReplayWithoutSeeker(t *testing.T) {
	const host = "no-seeker.registry.test"

	nonSeeker := struct{ io.Reader }{strings.NewReader("upload-part")}
	fallbackCalled := false
	buildReq := func() (*http.Request, error) {
		return http.NewRequest(http.MethodPut, "https://"+host+"/v2/library/model/blobs/uploads/1", nonSeeker)
	}
	primary := func(*http.Request) (*http.Response, error) {
		return nil, errTestTLSHandshakeTimeout
	}
	fallback := func(*http.Request) (*http.Response, error) {
		fallbackCalled = true
		return okResponse("{}"), nil
	}

	_, err := doRegistryRequest(host, buildReq, seekRewind(nonSeeker), primary, fallback)
	if err == nil {
		t.Fatal("expected error for non-seekable body on handshake timeout")
	}
	if fallbackCalled {
		t.Fatal("fallback must not replay a non-seekable body")
	}
	if !strings.Contains(err.Error(), host) || !strings.Contains(err.Error(), "GODEBUG=tlsmlkem=0") {
		t.Fatalf("error = %q, want host and GODEBUG hint", err)
	}
	if !errors.Is(err, errTestTLSHandshakeTimeout) {
		t.Fatalf("error = %v does not wrap the original timeout", err)
	}
}

func TestDoRegistryRequestSkipsRetryForNonHandshakeErrors(t *testing.T) {
	const host = "other-error.registry.test"

	refused := errors.New("dial tcp 127.0.0.1:443: connection refused")
	fallbackCalled := false
	buildReq := func() (*http.Request, error) {
		return http.NewRequest(http.MethodGet, "https://"+host+"/v2/", nil)
	}
	primary := func(*http.Request) (*http.Response, error) {
		return nil, refused
	}
	fallback := func(*http.Request) (*http.Response, error) {
		fallbackCalled = true
		return okResponse("{}"), nil
	}

	_, err := doRegistryRequest(host, buildReq, nil, primary, fallback)
	if !errors.Is(err, refused) {
		t.Fatalf("error = %v, want refused error", err)
	}
	if fallbackCalled {
		t.Fatal("fallback called for a non-handshake error")
	}
	if tlsfallback.IsClassical(host) {
		t.Fatal("host marked classical for a non-handshake error")
	}
}

func TestTLSHandshakeHintNamesHostAndWorkaround(t *testing.T) {
	err := tlsHandshakeHint("registry.ollama.ai", errTestTLSHandshakeTimeout)
	if !strings.Contains(err.Error(), "registry.ollama.ai") {
		t.Errorf("error = %q, want host name", err)
	}
	if !strings.Contains(err.Error(), "GODEBUG=tlsmlkem=0") {
		t.Errorf("error = %q, want GODEBUG workaround hint", err)
	}
	if !errors.Is(err, errTestTLSHandshakeTimeout) {
		t.Errorf("error %v does not wrap original", err)
	}
}
