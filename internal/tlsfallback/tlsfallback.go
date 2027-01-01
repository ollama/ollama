// Package tlsfallback retries TLS connections with classical ECDHE curves when
// a network silently drops ClientHellos that advertise post-quantum key shares.
package tlsfallback

import (
	"crypto/tls"
	"net/http"
	"strings"
	"sync"
)

// ClassicalCurvePreferences lists only the classical ECDHE key exchanges, so a
// TLS ClientHello built from it omits the post-quantum hybrid key shares that
// Go offers by default since Go 1.24 (X25519MLKEM768, and since Go 1.26 also
// SecP256r1MLKEM768 and SecP384r1MLKEM1024). Some networks silently drop
// ClientHellos that carry those key shares; retrying with this list lets
// requests reach hosts on those networks without disabling post-quantum key
// exchange anywhere else.
var ClassicalCurvePreferences = []tls.CurveID{
	tls.X25519,
	tls.CurveP256,
	tls.CurveP384,
	tls.CurveP521,
}

var (
	mu        sync.Mutex
	classical = make(map[string]bool)
)

// IsClassical reports whether host previously needed a classical-curve retry.
func IsClassical(host string) bool {
	mu.Lock()
	defer mu.Unlock()
	return classical[host]
}

// MarkClassical remembers that host needs classical TLS curves. It reports
// true only for the first caller, so the downgrade is logged once per host.
func MarkClassical(host string) bool {
	mu.Lock()
	defer mu.Unlock()
	if classical[host] {
		return false
	}
	classical[host] = true
	return true
}

// IsHandshakeTimeout reports whether err is the error net/http returns when
// the TLS handshake does not complete in time.
func IsHandshakeTimeout(err error) bool {
	return err != nil && strings.Contains(err.Error(), "TLS handshake timeout")
}

// ApplyClassicalCurves makes tr offer only classical curves, cloning any
// existing TLS configuration so settings such as root CAs and SNI are kept.
func ApplyClassicalCurves(tr *http.Transport) *http.Transport {
	if tr.TLSClientConfig == nil {
		tr.TLSClientConfig = &tls.Config{CurvePreferences: ClassicalCurvePreferences}
		return tr
	}
	cfg := tr.TLSClientConfig.Clone()
	cfg.CurvePreferences = ClassicalCurvePreferences
	tr.TLSClientConfig = cfg
	return tr
}
