package server

import (
	"crypto/tls"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"sync"
)

// classicalCurvePreferences lists only the classical ECDHE key exchanges, so a
// TLS ClientHello built from it omits the post-quantum hybrid key shares that
// Go offers by default since Go 1.24 (X25519MLKEM768, and since Go 1.26 also
// SecP256r1MLKEM768 and SecP384r1MLKEM1024). Some networks silently drop
// ClientHellos that carry those key shares; retrying with this list lets
// registry requests reach hosts on those networks without disabling
// post-quantum key exchange anywhere else.
var classicalCurvePreferences = []tls.CurveID{
	tls.X25519,
	tls.CurveP256,
	tls.CurveP384,
	tls.CurveP521,
}

type tlsFallbackState struct {
	mu        sync.Mutex
	classical map[string]bool
}

func newTLSFallbackState() *tlsFallbackState {
	return &tlsFallbackState{classical: make(map[string]bool)}
}

func (s *tlsFallbackState) isClassical(host string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.classical[host]
}

// markClassical remembers that host needs classical TLS curves. It reports
// true only for the first caller, so the downgrade is logged once per host.
func (s *tlsFallbackState) markClassical(host string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.classical[host] {
		return false
	}
	s.classical[host] = true
	return true
}

var registryTLSFallback = newTLSFallbackState()

// isTLSHandshakeTimeout reports whether err is the error net/http returns when
// the TLS handshake does not complete in time.
func isTLSHandshakeTimeout(err error) bool {
	return err != nil && strings.Contains(err.Error(), "TLS handshake timeout")
}

// tlsHandshakeHint wraps a TLS handshake timeout error with the request host
// and the workaround for networks that filter post-quantum TLS ClientHellos.
func tlsHandshakeHint(host string, err error) error {
	return fmt.Errorf("TLS handshake with %s timed out: %w (some networks drop TLS ClientHello messages that advertise post-quantum key shares; setting GODEBUG=tlsmlkem=0 works around this)", host, err)
}

func applyClassicalCurves(tr *http.Transport) *http.Transport {
	if tr.TLSClientConfig == nil {
		tr.TLSClientConfig = &tls.Config{CurvePreferences: classicalCurvePreferences}
		return tr
	}
	cfg := tr.TLSClientConfig.Clone()
	cfg.CurvePreferences = classicalCurvePreferences
	tr.TLSClientConfig = cfg
	return tr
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
		return applyClassicalCurves(tr)
	}
	classicalTransportMu.Lock()
	defer classicalTransportMu.Unlock()
	if classicalTransport == nil {
		classicalTransport = applyClassicalCurves(http.DefaultTransport.(*http.Transport).Clone())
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

	if registryTLSFallback.isClassical(host) {
		return fallback(req)
	}

	resp, err := primary(req)
	if err == nil || !isTLSHandshakeTimeout(err) {
		return resp, err
	}

	if rewind != nil {
		if rerr := rewind(); rerr != nil {
			return nil, tlsHandshakeHint(host, err)
		}
	}

	if registryTLSFallback.markClassical(host) {
		slog.Info("registry TLS handshake timed out; retrying with classical curves", "host", host)
	}

	req, berr := buildReq()
	if berr != nil {
		return nil, tlsHandshakeHint(host, err)
	}
	resp, err = fallback(req)
	if err != nil && isTLSHandshakeTimeout(err) {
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
