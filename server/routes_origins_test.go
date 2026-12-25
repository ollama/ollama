package server

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestGenerateRoutesOriginsWithSpaces(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_ORIGINS", "http://a.example, http://b.example")

	handler, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodOptions, "http://127.0.0.1/api/version", nil)
	req.Header.Set("Origin", "http://b.example")
	req.Header.Set("Access-Control-Request-Method", http.MethodGet)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "http://b.example" {
		t.Fatalf("Access-Control-Allow-Origin = %q, want %q", got, "http://b.example")
	}
}
