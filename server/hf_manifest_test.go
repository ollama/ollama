package server

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestHFManifestRateLimit(t *testing.T) {
	for _, tc := range []struct {
		name, host, retryAfter, rateLimit string
		limit, wantAttempts               int32
		wantMessage                       string
		wait                              bool
	}{
		{"recovers", "hf.co", "1", "", 1, 2, "", true},
		{"at_most_once", "huggingface.co", "1", "", 2, 2, "retry after 1 second", true},
		{"long_cooldown", "hf.co", "120", "", 1, 1, "retry after 120 seconds", false},
		{"hf_reset_recovers", "hf.co", "", `"resolvers";r=0;t=1`, 1, 2, "", true},
		{"longer_hf_reset", "hf.co", "1", `"api";r=0;t=30`, 1, 1, "retry after 30 seconds", false},
		{"missing_header", "hf.co", "", "", 1, 1, "retry later", false},
		{"zero", "hf.co", "0", "", 1, 1, "retry later", false},
		{"invalid_header", "hf.co", "-1", "", 1, 1, "retry later", false},
		{"other_registry", "hf.co.example.org", "1", "", 1, 1, "upstream raw message", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			var attempts atomic.Int32
			requestTimes := make(chan time.Time, 3)
			r := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Method != http.MethodGet || req.URL.Path != "/v2/owner/item/manifests/latest" {
					t.Errorf("unexpected request %s %s", req.Method, req.URL.Path)
					http.NotFound(w, req)
					return
				}
				requestTimes <- time.Now()
				if attempts.Add(1) <= tc.limit {
					if tc.retryAfter != "" {
						w.Header().Set("Retry-After", tc.retryAfter)
					}
					if tc.rateLimit != "" {
						w.Header().Set("RateLimit", tc.rateLimit)
					}
					http.Error(w, "upstream raw message", http.StatusTooManyRequests)
					return
				}
				w.Write([]byte(`{"schemaVersion":2}`))
			}))
			defer r.Close()
			prev := testMakeRequestDialContext
			testMakeRequestDialContext = func(ctx context.Context, network, _ string) (net.Conn, error) {
				return (&net.Dialer{}).DialContext(ctx, network, r.Listener.Addr().String())
			}
			defer func() { testMakeRequestDialContext = prev }()
			// Follow the same manifest branch used by /api/pull and the CLI.
			_, _, err := pullModelManifest(t.Context(), model.ParseName(tc.host+"/owner/item:latest"), &registryOptions{Insecure: true})
			if tc.wantMessage == "" {
				if err != nil {
					t.Fatalf("pull failed: %v", err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantMessage) {
				t.Errorf("error = %v; want %q", err, tc.wantMessage)
			}
			if n := attempts.Load(); n != tc.wantAttempts {
				t.Fatalf("attempts = %d; want %d", n, tc.wantAttempts)
			}
			if tc.wait {
				first, second := <-requestTimes, <-requestTimes
				if second.Sub(first) < time.Second {
					t.Errorf("retried too early: %s", second.Sub(first))
				}
			}
		})
	}
}

func TestHFManifestRateLimitPullAPI(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var requests atomic.Int32
	r := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		requests.Add(1)
		w.Header().Set("Retry-After", "45")
		http.Error(w, `{"error":"You must pass a HF_TOKEN"}`, http.StatusTooManyRequests)
	}))
	defer r.Close()
	prev := testMakeRequestDialContext
	testMakeRequestDialContext = func(ctx context.Context, network, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, network, r.Listener.Addr().String())
	}
	defer func() { testMakeRequestDialContext = prev }()
	s := new(Server)
	rec := createRequest(t, s.PullHandler, api.PullRequest{Model: "hf.co/owner/item:latest", Insecure: true})
	if got := rec.Body.String(); !strings.Contains(got, "pull model manifest: 429: Hugging Face rate limited the manifest request; retry after 45 seconds") || strings.Contains(got, "HF_TOKEN") {
		t.Errorf("unexpected stream: %s", got)
	}
	if got := requests.Load(); got != 1 {
		t.Errorf("requests = %d; want 1", got)
	}
}

func TestHFManifestRateLimitCancel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var requests atomic.Int32
	r := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests.Add(1)
		w.Header().Set("Retry-After", "5")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer r.Close()
	prev := testMakeRequestDialContext
	testMakeRequestDialContext = func(ctx context.Context, network, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, network, r.Listener.Addr().String())
	}
	defer func() { testMakeRequestDialContext = prev }()
	ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer cancel()
	_, _, err := pullModelManifest(ctx, model.ParseName("hf.co/owner/item:latest"), &registryOptions{Insecure: true})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("error = %v; want context deadline", err)
	}
	if got := requests.Load(); got != 1 {
		t.Errorf("requests = %d; want 1", got)
	}
}

func TestHFManifestRetryAfterDate(t *testing.T) {
	now := time.Date(2026, 1, 20, 0, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		value string
		want  time.Duration
	}{
		{now.Add(4 * time.Second).Format(http.TimeFormat), 4 * time.Second},
		{now.Add(-time.Second).Format(http.TimeFormat), 0},
		{"9223372036854775807", time.Duration(1<<63 - 1)},
		{"0.5", 0},
	} {
		if got := hfManifestRetryAfter(tc.value, now); got != tc.want {
			t.Errorf("retry-after %q = %v; want %v", tc.value, got, tc.want)
		}
	}
}

// Regression: even on the last request, the existing registry auth flow
// processes the challenge and returns an error from the second token lookup.
func TestMakeRequestRepeatedUnauthorizedPreservesTokenError(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	writeTestOllamaPrivateKey(t, home)
	var requests, lookups atomic.Int32
	r := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/token":
			if lookups.Add(1) == 1 {
				w.Write([]byte(`{"token":"first-token"}`))
				return
			}
			http.Error(w, "second registry token lookup failed", http.StatusServiceUnavailable)
		case "/v2/owner/item/blobs/layer":
			if requests.Add(1) == 2 && req.Header.Get("Authorization") != "Bearer first-token" {
				t.Error("second registry request did not use the first token")
			}
			w.Header().Set("WWW-Authenticate", `Bearer realm="http://`+req.Host+`/token"`)
			w.WriteHeader(http.StatusUnauthorized)
		default:
			http.NotFound(w, req)
		}
	}))
	defer r.Close()
	u, err := url.Parse(r.URL + "/v2/owner/item/blobs/layer")
	if err != nil {
		t.Fatal(err)
	}
	resp, err := makeRequestWithRetry(t.Context(), http.MethodHead, u, make(http.Header), nil, &registryOptions{})
	if resp != nil {
		resp.Body.Close()
	}
	if err == nil || !strings.Contains(err.Error(), "503: second registry token lookup failed") {
		t.Errorf("error = %v; want the second token lookup error", err)
	}
	if got := requests.Load(); got != 2 {
		t.Errorf("registry requests = %d; want 2", got)
	}
	if got := lookups.Load(); got != 2 {
		t.Errorf("token lookups = %d; want 2", got)
	}
}
