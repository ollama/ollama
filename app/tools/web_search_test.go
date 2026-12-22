//go:build windows || darwin

package tools

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"encoding/pem"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/crypto/ssh"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func writeTestSigningKey(t *testing.T) {
	t.Helper()

	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)

	_, privateKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate signing key: %v", err)
	}

	block, err := ssh.MarshalPrivateKey(privateKey, "ollama-test")
	if err != nil {
		t.Fatalf("marshal signing key: %v", err)
	}

	keyDir := filepath.Join(home, ".ollama")
	if err := os.MkdirAll(keyDir, 0o700); err != nil {
		t.Fatalf("create key directory: %v", err)
	}
	if err := os.WriteFile(filepath.Join(keyDir, "id_ed25519"), pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatalf("write signing key: %v", err)
	}
}

func TestWebSearchExecuteBoundsResultContent(t *testing.T) {
	writeTestSigningKey(t)

	status := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/status" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"cloud":{"disabled":false,"source":"none"}}`))
	}))
	t.Cleanup(status.Close)
	t.Setenv("OLLAMA_HOST", status.URL)

	// Match the bug report: one result carries roughly 1MB of page content.
	// The fake transport avoids the real web search service while still
	// exercising performWebSearch and WebSearch.Execute end to end.
	const resultContentBytes = 1_000_046
	hugeContent := strings.Repeat("a", resultContentBytes)
	searchResponse := SearchResponse{Results: []SearchResult{{
		Title:   "Electricity generation",
		URL:     "https://example.com/eia",
		Content: hugeContent,
	}}}
	searchBody, err := json.Marshal(searchResponse)
	if err != nil {
		t.Fatalf("marshal search response: %v", err)
	}

	originalTransport := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = originalTransport })
	http.DefaultTransport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.URL.Host != "ollama.com" {
			return originalTransport.RoundTrip(req)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(bytes.NewReader(searchBody)),
			Request:    req,
		}, nil
	})

	result, _, err := (&WebSearch{}).Execute(context.Background(), map[string]any{
		"query":       "largest electricity sources",
		"max_results": float64(1),
	})
	if err != nil {
		t.Fatalf("web search execute: %v", err)
	}

	searchResults, ok := result.(*SearchResponse)
	if !ok {
		t.Fatalf("unexpected result type %T", result)
	}
	if len(searchResults.Results) != 1 {
		t.Fatalf("got %d results, want 1", len(searchResults.Results))
	}

	got := searchResults.Results[0]
	if got.Title != "Electricity generation" {
		t.Errorf("title = %q, want %q", got.Title, "Electricity generation")
	}
	if got.URL != "https://example.com/eia" {
		t.Errorf("url = %q, want %q", got.URL, "https://example.com/eia")
	}
	if got.Content == "" {
		t.Error("content was dropped entirely")
	}
	if len(got.Content) >= resultContentBytes {
		t.Errorf("content length = %d, want less than the original %d", len(got.Content), resultContentBytes)
	}
	if max := 8000; len(got.Content) > max {
		t.Errorf("content length = %d, want at most %d bytes to fit the model context", len(got.Content), max)
	}
}

func TestWebSearchExecutePreservesShortResultContent(t *testing.T) {
	writeTestSigningKey(t)

	status := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/status" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"cloud":{"disabled":false,"source":"none"}}`))
	}))
	t.Cleanup(status.Close)
	t.Setenv("OLLAMA_HOST", status.URL)

	const shortContent = "The EIA reports natural gas as the largest source."
	searchBody, err := json.Marshal(SearchResponse{Results: []SearchResult{{
		Title:   "EIA",
		URL:     "https://example.com/short",
		Content: shortContent,
	}}})
	if err != nil {
		t.Fatalf("marshal search response: %v", err)
	}

	originalTransport := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = originalTransport })
	http.DefaultTransport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.URL.Host != "ollama.com" {
			return originalTransport.RoundTrip(req)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(bytes.NewReader(searchBody)),
			Request:    req,
		}, nil
	})

	result, _, err := (&WebSearch{}).Execute(context.Background(), map[string]any{
		"query": "electricity sources",
	})
	if err != nil {
		t.Fatalf("web search execute: %v", err)
	}

	searchResults, ok := result.(*SearchResponse)
	if !ok {
		t.Fatalf("unexpected result type %T", result)
	}
	if len(searchResults.Results) != 1 {
		t.Fatalf("got %d results, want 1", len(searchResults.Results))
	}
	if got := searchResults.Results[0].Content; got != shortContent {
		t.Errorf("content = %q, want %q", got, shortContent)
	}
}
