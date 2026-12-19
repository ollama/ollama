package server

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestReadOnlyRoutes(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_READ_ONLY", "true")

	const digest = "sha256-0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

	router, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatalf("failed to generate routes: %v", err)
	}

	blocked := []struct {
		method string
		path   string
	}{
		{http.MethodPost, "/api/pull"},
		{http.MethodPost, "/api/push"},
		{http.MethodPost, "/api/create"},
		{http.MethodPost, "/api/copy"},
		{http.MethodPost, "/api/blobs/" + digest},
		{http.MethodPost, "/api/signout"},
		{http.MethodDelete, "/api/delete"},
		{http.MethodDelete, "/api/user/keys/abc"},
	}
	for _, tt := range blocked {
		t.Run(tt.method+" "+tt.path, func(t *testing.T) {
			w := httptest.NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(tt.method, tt.path, nil))
			if w.Code != http.StatusForbidden {
				t.Fatalf("status = %d, want %d", w.Code, http.StatusForbidden)
			}
		})
	}

	// Listing and blob existence checks stay available.
	allowed := []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/api/tags"},
		{http.MethodHead, "/api/blobs/" + digest},
	}
	for _, tt := range allowed {
		t.Run(tt.method+" "+tt.path, func(t *testing.T) {
			w := httptest.NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(tt.method, tt.path, nil))
			if w.Code == http.StatusForbidden {
				t.Fatalf("%s %s was rejected in read-only mode", tt.method, tt.path)
			}
		})
	}
}
