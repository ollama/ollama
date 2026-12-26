package api

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
)

func TestClientListErrorStatus(t *testing.T) {
	t.Setenv("OLLAMA_AUTH", "false")
	tests := []struct {
		name      string
		status    int
		body      string
		wantError string
		signinURL string
	}{
		{
			name:      "empty unauthorized response",
			status:    http.StatusUnauthorized,
			wantError: "401 Unauthorized",
		},
		{
			name:      "unauthorized response retains sign in URL",
			status:    http.StatusUnauthorized,
			body:      `{"signin_url":"https://ollama.com/signin/example"}`,
			wantError: "401 Unauthorized",
			signinURL: "https://ollama.com/signin/example",
		},
		{
			name:      "empty server error",
			status:    http.StatusServiceUnavailable,
			wantError: "503 Service Unavailable",
		},
		{
			name:      "JSON error message",
			status:    http.StatusTooManyRequests,
			body:      `{"error":"rate limit exceeded"}`,
			wantError: "rate limit exceeded",
		},
		{
			name:      "plain text proxy error",
			status:    http.StatusBadGateway,
			body:      "upstream unavailable",
			wantError: "upstream unavailable",
		},
		{
			name:   "successful response",
			status: http.StatusOK,
			body:   `{"models":[]}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodGet || r.URL.Path != "/api/tags" {
					t.Errorf("request = %s %s, want GET /api/tags", r.Method, r.URL.Path)
				}
				w.WriteHeader(tt.status)
				io.WriteString(w, tt.body)
			}))
			defer server.Close()
			base, err := url.Parse(server.URL)
			if err != nil {
				t.Fatal(err)
			}
			_, err = NewClient(base, server.Client()).List(t.Context())
			if tt.wantError == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || err.Error() != tt.wantError {
				t.Fatalf("error = %v, want %q", err, tt.wantError)
			}
			if tt.status == http.StatusUnauthorized {
				var authErr AuthorizationError
				if !errors.As(err, &authErr) || authErr.StatusCode != tt.status || authErr.SigninURL != tt.signinURL {
					t.Fatalf("authorization error = %#v", err)
				}
				return
			}
			var statusErr StatusError
			if !errors.As(err, &statusErr) || statusErr.StatusCode != tt.status {
				t.Fatalf("status error = %#v", err)
			}
		})
	}
}
