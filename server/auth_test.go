package server

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestGetAuthorizationTokenRejectsCrossDomain(t *testing.T) {
	tests := []struct {
		realm        string
		originalHost string
		wantMismatch bool
	}{
		{"https://example.com/token", "example.com", false},
		{"https://example.com/token", "other.com", true},
		{"https://example.com/token", "localhost:8000", true},
		{"https://localhost:5000/token", "localhost:5000", false},
		{"https://localhost:5000/token", "localhost:6000", true},
		// The default registry serves its API from registry.ollama.ai but
		// issues tokens from ollama.com, so that delegation is allowed.
		{"https://ollama.com/token", "registry.ollama.ai", false},
		// An arbitrary realm host is still rejected for the default registry.
		{"https://evil.com/token", "registry.ollama.ai", true},
	}

	for _, tt := range tests {
		t.Run(tt.originalHost, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
			defer cancel()

			challenge := registryChallenge{Realm: tt.realm, Service: "test", Scope: "repo:x:pull"}
			_, err := getAuthorizationToken(ctx, challenge, tt.originalHost)

			isMismatch := err != nil && strings.Contains(err.Error(), "does not match")
			if tt.wantMismatch && !isMismatch {
				t.Errorf("expected domain mismatch error, got: %v", err)
			}
			if !tt.wantMismatch && isMismatch {
				t.Errorf("unexpected domain mismatch error: %v", err)
			}
		})
	}
}

func TestRealmHostAllowed(t *testing.T) {
	tests := []struct {
		originalHost string
		realmHost    string
		want         bool
	}{
		{"registry.ollama.ai", "ollama.com", true},
		{"registry.ollama.ai", "registry.ollama.ai", false}, // same host handled by the caller, not the allowlist
		{"registry.ollama.ai", "evil.com", false},
		{"example.com", "ollama.com", false},
		{"example.com", "auth.example.com", false},
	}

	for _, tt := range tests {
		t.Run(tt.originalHost+"->"+tt.realmHost, func(t *testing.T) {
			if got := realmHostAllowed(tt.originalHost, tt.realmHost); got != tt.want {
				t.Errorf("realmHostAllowed(%q, %q) = %v, want %v", tt.originalHost, tt.realmHost, got, tt.want)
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
