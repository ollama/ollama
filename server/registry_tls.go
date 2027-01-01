package server

import (
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"sync"

	"github.com/ollama/ollama/internal/tlsfallback"
)

// tlsHandshakeHint wraps a TLS handshake timeout error with the request host
// and the workaround for networks that filter post-quantum TLS ClientHellos.
func tlsHandshakeHint(host string, err error) error {
	return fmt.Errorf("TLS handshake with %s timed out: %w (some networks drop TLS ClientHello messages that advertise post-quantum key shares; setting GODEBUG=tlsmlkem=0 works around this)", host, err)
}

var (
	classicalTransportMu sync.Mutex
	classicalTransport   *http.Transport
)

// classicalRegistryTransport returns a shared transport that offers only
// classical key exchange groups, so downgraded hosts keep connection reuse.
// When testMakeRequestDialContext is set (tests redirect registry hosts to
// local servers), a transport is built per call to pick up the current hook.
func classicalRegistryTransport() *http.Transport {
	if testMakeRequestDialContext != nil {
		tr := http.DefaultTransport.(*http.Transport).Clone()
		tr.DialContext = testMakeRequestDialContext
		return tlsfallback.ApplyClassicalCurves(tr)
	}
	classicalTransportMu.Lock()
	defer classicalTransportMu.Unlock()
	if classicalTransport == nil {
		classicalTransport = tlsfallback.ApplyClassicalCurves(http.DefaultTransport.(*http.Transport).Clone())
	}
	return classicalTransport
}

// registryRequestAttempt performs one HTTP request attempt.
type registryRequestAttempt func(*http.Request) (*http.Response, error)

// doRegistryRequest sends a registry request, retrying once with classical TLS
// curves when the primary attempt fails with a TLS handshake timeout. A host
// that needed the classical retry is remembered so later requests go straight
// to the fallback transport. buildReq must return a request with a fresh body;
// rewind, when non-nil, resets the body before buildReq is called again.
func doRegistryRequest(host string, buildReq func() (*http.Request, error), rewind func() error, primary, fallback registryRequestAttempt) (*http.Response, error) {
	req, err := buildReq()
	if err != nil {
		return nil, err
	}

	if tlsfallback.IsClassical(host) {
		return fallback(req)
	}

	resp, err := primary(req)
	if err == nil || !tlsfallback.IsHandshakeTimeout(err) {
		return resp, err
	}

	if rewind != nil {
		if rerr := rewind(); rerr != nil {
			return nil, tlsHandshakeHint(host, err)
		}
	}

	if tlsfallback.MarkClassical(host) {
		slog.Info("registry TLS handshake timed out; retrying with classical curves", "host", host)
	}

	req, berr := buildReq()
	if berr != nil {
		return nil, tlsHandshakeHint(host, err)
	}
	resp, err = fallback(req)
	if err != nil && tlsfallback.IsHandshakeTimeout(err) {
		return nil, tlsHandshakeHint(host, err)
	}
	return resp, err
}

// seekRewind returns a rewind function for body when it can be seeked back to
// the start for a retry. A non-nil body that cannot seek cannot be replayed.
func seekRewind(body io.Reader) func() error {
	if body == nil {
		return nil
	}
	rs, ok := body.(io.Seeker)
	if !ok {
		return func() error { return fmt.Errorf("request body is not seekable") }
	}
	return func() error {
		_, err := rs.Seek(0, io.SeekStart)
		return err
	}
}
