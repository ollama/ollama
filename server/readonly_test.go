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

	for _, tt := range []struct {
		method string
		path   string
		want   int
	}{
		{http.MethodPost, "/api/pull", http.StatusForbidden},
		{http.MethodPost, "/api/push", http.StatusForbidden},
		{http.MethodPost, "/api/create", http.StatusForbidden},
		{http.MethodPost, "/api/copy", http.StatusForbidden},
		{http.MethodPost, "/api/blobs/" + digest, http.StatusForbidden},
		{http.MethodPost, "/api/signout", http.StatusForbidden},
		{http.MethodDelete, "/api/delete", http.StatusForbidden},
		{http.MethodDelete, "/api/user/keys/abc", http.StatusForbidden},
		{http.MethodGet, "/api/tags", http.StatusOK},
		{http.MethodHead, "/api/blobs/" + digest, http.StatusNotFound},
		{http.MethodPost, "/api/generate", http.StatusBadRequest},
		{http.MethodPost, "/api/embed", http.StatusBadRequest},
	} {
		t.Run(tt.method+" "+tt.path, func(t *testing.T) {
			w := httptest.NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(tt.method, tt.path, nil))
			if w.Code != tt.want {
				t.Fatalf("status = %d, want %d", w.Code, tt.want)
			}
		})
	}

	t.Run("disabled", func(t *testing.T) {
		t.Setenv("OLLAMA_READ_ONLY", "false")
		w := httptest.NewRecorder()
		router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/api/create", nil))
		if w.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want %d", w.Code, http.StatusBadRequest)
		}
	})
}
