package server

import (
	"errors"
	"net/url"
	"strings"
	"testing"

	"github.com/ollama/ollama/transfer"
)

func TestGetAuthorizationTokenRejectsCrossDomain(t *testing.T) {
	// With no signing key the matching-host cases stop before making a request.
	setTestHome(t, t.TempDir())
	tests := []struct {
		realm        string
		originalURL  string
		wantRejected bool
	}{
		{"https://example.com/token", "https://example.com/v2/", false},
		{"https://example.com/token", "https://other.com/v2/", true},
		{"https://example.com/token", "https://localhost:8000/v2/", true},
		{"https://localhost:5000/token", "https://localhost:5000/v2/", false},
		{"https://localhost:5000/token", "https://localhost:6000/v2/", true},
		// Scheme downgrade on the same host must be rejected too.
		{"http://example.com/token", "https://example.com/v2/", true},
		{"file:///etc/passwd", "https://example.com/v2/", true},
	}

	for _, tt := range tests {
		t.Run(tt.realm+"_vs_"+tt.originalURL, func(t *testing.T) {
			orig, err := url.Parse(tt.originalURL)
			if err != nil {
				t.Fatal(err)
			}
			challenge := registryChallenge{Realm: tt.realm, Service: "test", Scope: "repo:x:pull"}
			_, err = getAuthorizationToken(t.Context(), challenge, orig)

			isRejected := errors.Is(err, transfer.ErrAuth)
			if tt.wantRejected && !isRejected {
				t.Errorf("expected ErrAuth rejection, got: %v", err)
			}
			if !tt.wantRejected && isRejected {
				t.Errorf("unexpected ErrAuth rejection: %v", err)
			}
			if tt.wantRejected && err != nil && strings.Contains(tt.realm, "http://") && !strings.Contains(err.Error(), "not allowed") {
				t.Errorf("expected scheme downgrade rejection, got: %v", err)
			}
		})
	}
}

func TestParseRegistryChallenge(t *testing.T) {
	tests := []struct {
		input                             string
		wantRealm, wantService, wantScope string
	}{
		{
			`Bearer realm="https://auth.example.com/token",service="registry",scope="repo:foo:pull"`,
			"https://auth.example.com/token", "registry", "repo:foo:pull",
		},
		{
			`Bearer realm="https://r.ollama.ai/v2/token",service="ollama",scope="-"`,
			"https://r.ollama.ai/v2/token", "ollama", "-",
		},
		{"", "", "", ""},
		// Truncated unquoted values that previously panicked with slice bounds out of range
		{"Bearer realm=", "", "", ""},
		{"Bearer scope=", "", "", ""},
		{"Bearer service=", "", "", ""},
		{`Bearer realm="https://auth.example.com/token",scope=`, "https://auth.example.com/token", "", ""},
		// Empty, unterminated, and inner-quote / comma-containing quoted values
		{`Bearer realm="`, "", "", ""},
		{`Bearer realm=""`, "", "", ""},
		{`Bearer realm="",service="registry"`, "", "registry", ""},
		{`Bearer realm="https://auth.example.com/token`, "https://auth.example.com/token", "", ""},
		{`Bearer realm="https://a/t",scope="repository:foo:pull,push"`, "https://a/t", "", "repository:foo:pull,push"},
		{`Bearer realm="a"b",service="x"`, `a"b`, "x", ""},
		// Unquoted values
		{`Bearer realm=https://auth.example.com/token,service=registry,scope=repo:foo:pull`, "https://auth.example.com/token", "registry", "repo:foo:pull"},
		{`Bearer realm=,service="registry"`, "", "registry", ""},
		{`Bearer realm=a`, "a", "", ""},
	}

	for _, tt := range tests {
		result := parseRegistryChallenge(tt.input)
		if result.Realm != tt.wantRealm || result.Service != tt.wantService || result.Scope != tt.wantScope {
			t.Errorf("parseRegistryChallenge(%q) = {%q, %q, %q}, want {%q, %q, %q}",
				tt.input, result.Realm, result.Service, result.Scope,
				tt.wantRealm, tt.wantService, tt.wantScope)
		}
	}
}

func TestRegistryChallengeURL(t *testing.T) {
	challenge := registryChallenge{
		Realm:   "https://auth.example.com/token",
		Service: "registry",
		Scope:   "repo:foo:pull repo:bar:push",
	}

	u, err := challenge.URL()
	if err != nil {
		t.Fatalf("URL() error: %v", err)
	}

	if u.Host != "auth.example.com" {
		t.Errorf("host = %q, want %q", u.Host, "auth.example.com")
	}
	if u.Path != "/token" {
		t.Errorf("path = %q, want %q", u.Path, "/token")
	}

	q := u.Query()
	if q.Get("service") != "registry" {
		t.Errorf("service = %q, want %q", q.Get("service"), "registry")
	}
	if scopes := q["scope"]; len(scopes) != 2 {
		t.Errorf("scope count = %d, want 2", len(scopes))
	}
	if q.Get("ts") == "" {
		t.Error("missing ts")
	}
	if q.Get("nonce") == "" {
		t.Error("missing nonce")
	}

	// Nonces should differ between calls
	u2, _ := challenge.URL()
	if q.Get("nonce") == u2.Query().Get("nonce") {
		t.Error("nonce should be unique per call")
	}
}

func TestRegistryChallengeURLInvalid(t *testing.T) {
	challenge := registryChallenge{Realm: "://invalid"}
	if _, err := challenge.URL(); err == nil {
		t.Error("expected error for invalid URL")
	}
}

func FuzzParseRegistryChallenge(f *testing.F) {
	f.Add(`Bearer realm="https://auth.example.com/token",service="registry",scope="repo:foo:pull"`)
	f.Add("Bearer realm=")
	f.Add(`Bearer realm="`)
	f.Add("Bearer realm=a,scope=")
	f.Fuzz(func(t *testing.T, header string) {
		parseRegistryChallenge(header)
	})
}
