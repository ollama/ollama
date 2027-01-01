package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/klauspost/compress/zstd"
)

func TestCopyProxyRequestHeaders_StripsConnectionTokenHeaders(t *testing.T) {
	src := http.Header{}
	src.Add("Connection", "keep-alive, X-Trace-Hop, x-alt-hop")
	src.Add("X-Trace-Hop", "drop-me")
	src.Add("X-Alt-Hop", "drop-me-too")
	src.Add("Keep-Alive", "timeout=5")
	src.Add("X-End-To-End", "keep-me")

	dst := http.Header{}
	copyProxyHeaders(dst, src)

	if got := dst.Get("Connection"); got != "" {
		t.Fatalf("expected Connection to be stripped, got %q", got)
	}
	if got := dst.Get("Keep-Alive"); got != "" {
		t.Fatalf("expected Keep-Alive to be stripped, got %q", got)
	}
	if got := dst.Get("X-Trace-Hop"); got != "" {
		t.Fatalf("expected X-Trace-Hop to be stripped via Connection token, got %q", got)
	}
	if got := dst.Get("X-Alt-Hop"); got != "" {
		t.Fatalf("expected X-Alt-Hop to be stripped via Connection token, got %q", got)
	}
	if got := dst.Get("X-End-To-End"); got != "keep-me" {
		t.Fatalf("expected X-End-To-End to be forwarded, got %q", got)
	}
}

func TestCloudProxyDoesNotForwardPrivateHeaders(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	private := map[string]string{
		"Cookie":      "session=synthetic",
		"Traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
		"Tracestate":  "vendor=synthetic",
		"Baggage":     "user=synthetic",
	}
	required := map[string]string{
		"Content-Type":      "application/json",
		"Accept":            "application/json",
		"User-Agent":        "test-client/1.0",
		"Anthropic-Version": "2023-06-01",
		"Anthropic-Beta":    "test-beta",
		"X-Test-Header":     "kept",
	}

	var upstreamHeader http.Header
	var upstreamPath string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/show" {
			upstreamPath, upstreamHeader = r.URL.Path, r.Header.Clone()
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"model":"kimi-k2.5","message":{"role":"assistant","content":"ok"},"done":true,"done_reason":"stop"}`)
	}))
	defer upstream.Close()

	originalBaseURL, originalSigner := cloudProxyBaseURL, cloudProxySignRequest
	cloudProxyBaseURL = upstream.URL
	cloudProxySignRequest = func(_ context.Context, req *http.Request) error {
		req.Header.Set("Authorization", "test-signature")
		return nil
	}
	t.Cleanup(func() { cloudProxyBaseURL, cloudProxySignRequest = originalBaseURL, originalSigner })

	router, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	local := httptest.NewServer(router)
	defer local.Close()

	const chat = `{"model":"kimi-k2.5:cloud","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":false}`
	tests := []struct {
		name, method, path, body, upstreamPath string
	}{
		{"native", http.MethodPost, "/api/chat", chat, "/api/chat"},
		{"openai", http.MethodPost, "/v1/chat/completions", chat, "/v1/chat/completions"},
		{"openai model", http.MethodGet, "/v1/models/kimi-k2.5:cloud", "", "/v1/models/kimi-k2.5"},
		{"anthropic", http.MethodPost, "/v1/messages", chat, "/v1/messages"},
		{"anthropic web search", http.MethodPost, "/v1/messages", strings.TrimSuffix(chat, "}") + `,"tools":[{"type":"web_search_20250305","name":"web_search"}]}`, "/api/chat"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstreamPath, upstreamHeader = "", nil
			req, err := http.NewRequestWithContext(t.Context(), tt.method, local.URL+tt.path, strings.NewReader(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			for _, headers := range []map[string]string{private, required} {
				for name, value := range headers {
					req.Header.Set(name, value)
				}
			}

			resp, err := local.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			if err != nil || resp.StatusCode != http.StatusOK || upstreamPath != tt.upstreamPath {
				t.Fatalf("status %d, upstream path %q, body %q, error %v", resp.StatusCode, upstreamPath, body, err)
			}

			for name := range private {
				if got := upstreamHeader.Values(name); len(got) != 0 {
					t.Errorf("%s was forwarded: %q", name, got)
				}
			}
			for name, want := range required {
				if got := upstreamHeader.Get(name); got != want {
					t.Errorf("%s = %q, want %q", name, got, want)
				}
			}
			if got := upstreamHeader.Get("Authorization"); got != "test-signature" {
				t.Errorf("Authorization = %q, want the proxy signature", got)
			}
		})
	}
}

func TestCopyProxyResponseHeaders_StripsConnectionTokenHeaders(t *testing.T) {
	src := http.Header{}
	src.Add("Connection", "X-Upstream-Hop")
	src.Add("X-Upstream-Hop", "drop-me")
	src.Add("Content-Type", "application/json")
	src.Add("X-Server-Trace", "keep-me")

	dst := http.Header{}
	copyProxyHeaders(dst, src)

	if got := dst.Get("Connection"); got != "" {
		t.Fatalf("expected Connection to be stripped, got %q", got)
	}
	if got := dst.Get("X-Upstream-Hop"); got != "" {
		t.Fatalf("expected X-Upstream-Hop to be stripped via Connection token, got %q", got)
	}
	if got := dst.Get("Content-Type"); got != "application/json" {
		t.Fatalf("expected Content-Type to be forwarded, got %q", got)
	}
	if got := dst.Get("X-Server-Trace"); got != "keep-me" {
		t.Fatalf("expected X-Server-Trace to be forwarded, got %q", got)
	}
}

func TestResolveCloudProxyBaseURL_Default(t *testing.T) {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL("", gin.ReleaseMode)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if overridden {
		t.Fatal("expected override=false for empty input")
	}
	if baseURL != defaultCloudProxyBaseURL {
		t.Fatalf("expected default base URL %q, got %q", defaultCloudProxyBaseURL, baseURL)
	}
	if signingHost != defaultCloudProxySigningHost {
		t.Fatalf("expected default signing host %q, got %q", defaultCloudProxySigningHost, signingHost)
	}
}

func TestResolveCloudProxyBaseURL_ReleaseAllowsLoopback(t *testing.T) {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL("http://localhost:8080", gin.ReleaseMode)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !overridden {
		t.Fatal("expected override=true")
	}
	if baseURL != "http://localhost:8080" {
		t.Fatalf("unexpected base URL: %q", baseURL)
	}
	if signingHost != "localhost" {
		t.Fatalf("unexpected signing host: %q", signingHost)
	}
}

func TestResolveCloudProxyBaseURL_ReleaseRejectsNonLoopback(t *testing.T) {
	_, _, _, err := resolveCloudProxyBaseURL("https://example.com", gin.ReleaseMode)
	if err == nil {
		t.Fatal("expected error for non-loopback override in release mode")
	}
}

func TestResolveCloudProxyBaseURL_DevAllowsNonLoopbackHTTPS(t *testing.T) {
	baseURL, signingHost, overridden, err := resolveCloudProxyBaseURL("https://example.com:8443", gin.DebugMode)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !overridden {
		t.Fatal("expected override=true")
	}
	if baseURL != "https://example.com:8443" {
		t.Fatalf("unexpected base URL: %q", baseURL)
	}
	if signingHost != "example.com" {
		t.Fatalf("unexpected signing host: %q", signingHost)
	}
}

func TestResolveCloudProxyBaseURL_DevRejectsNonLoopbackHTTP(t *testing.T) {
	_, _, _, err := resolveCloudProxyBaseURL("http://example.com", gin.DebugMode)
	if err == nil {
		t.Fatal("expected error for non-loopback http override in dev mode")
	}
}

func TestBuildCloudSignatureChallengeIncludesExistingQuery(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://ollama.com/v1/messages?beta=true&foo=bar", nil)
	if err != nil {
		t.Fatalf("failed to create request: %v", err)
	}

	got := buildCloudSignatureChallenge(req, "123")
	want := "POST,/v1/messages?beta=true&foo=bar&ts=123"
	if got != want {
		t.Fatalf("challenge mismatch: got %q want %q", got, want)
	}
	if req.URL.RawQuery != "beta=true&foo=bar&ts=123" {
		t.Fatalf("unexpected signed query: %q", req.URL.RawQuery)
	}
}

func TestCloudPassthroughMiddleware_ZstdBody(t *testing.T) {
	gin.SetMode(gin.TestMode)

	plainBody := []byte(`{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`)
	var compressed bytes.Buffer
	w, err := zstd.NewWriter(&compressed)
	if err != nil {
		t.Fatalf("zstd writer: %v", err)
	}
	if _, err := w.Write(plainBody); err != nil {
		t.Fatalf("zstd write: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("zstd close: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(compressed.Bytes()))
	req.Header.Set("Content-Encoding", "zstd")
	rec := httptest.NewRecorder()

	// Track whether the middleware detected the cloud model by checking
	// if c.Next() was called (non-cloud path) vs c.Abort() (cloud path).
	nextCalled := false

	r := gin.New()
	r.POST("/v1/responses", cloudPassthroughMiddleware("test"), func(c *gin.Context) {
		nextCalled = true
		// Verify the body is decompressed and Content-Encoding is removed.
		body, err := io.ReadAll(c.Request.Body)
		if err != nil {
			t.Fatalf("read body: %v", err)
		}
		model, ok := extractModelField(body)
		if !ok {
			t.Fatal("expected to extract model from decompressed body")
		}
		if model != "test-model:cloud" {
			t.Fatalf("expected model %q, got %q", "test-model:cloud", model)
		}
		if enc := c.GetHeader("Content-Encoding"); enc != "" {
			t.Fatalf("expected Content-Encoding to be removed, got %q", enc)
		}
		c.Status(http.StatusOK)
	})
	r.ServeHTTP(rec, req)

	// The cloud passthrough middleware should detect the cloud model and
	// proxy (abort), so the next handler should NOT be called.
	// However, since there's no actual cloud server to proxy to, the
	// middleware will attempt to proxy and fail. We just verify it didn't
	// fall through to c.Next() due to failure to read the compressed body.
	if nextCalled {
		t.Fatal("expected cloud passthrough to detect cloud model from zstd body, but it fell through to next handler")
	}
}

func TestCloudPassthroughMiddleware_ZstdBodyTooLarge(t *testing.T) {
	gin.SetMode(gin.TestMode)

	oversized := bytes.Repeat([]byte("A"), maxDecompressedBodySize+1024)

	var compressed bytes.Buffer
	w, err := zstd.NewWriter(&compressed)
	if err != nil {
		t.Fatalf("zstd writer: %v", err)
	}
	if _, err := w.Write(oversized); err != nil {
		t.Fatalf("zstd write: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("zstd close: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(compressed.Bytes()))
	req.Header.Set("Content-Encoding", "zstd")
	rec := httptest.NewRecorder()

	r := gin.New()
	r.POST("/v1/responses", cloudPassthroughMiddleware("test"), func(c *gin.Context) {
		t.Fatal("handler should not be reached for oversized body")
	})
	r.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected status 400, got %d", rec.Code)
	}
}

func TestCloudProxyPreservesHTMLCharacters(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	var forwarded []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		forwarded, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	}))
	defer upstream.Close()

	original := cloudProxyBaseURL
	cloudProxyBaseURL = upstream.URL
	t.Cleanup(func() { cloudProxyBaseURL = original })

	s := &Server{}
	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}

	content := `<b>Tom & Jerry</b> if (a < b && c > d)`
	cases := []struct {
		name string
		path string
		body string
	}{
		{"v1 passthrough", "/v1/chat/completions", `{"model":"test-model:cloud","messages":[{"role":"user","content":"` + content + `"}]}`},
		{"api re-encode", "/api/generate", `{"model":"test-model:cloud","prompt":"` + content + `","stream":false}`},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			forwarded = nil
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, tt.path, bytes.NewBufferString(tt.body)))

			if rec.Code != http.StatusOK {
				t.Fatalf("expected status 200, got %d (%s)", rec.Code, rec.Body.String())
			}
			if model, _ := extractModelField(forwarded); model != "test-model" {
				t.Fatalf("expected normalized model %q, got %q", "test-model", model)
			}
			if !bytes.Contains(forwarded, []byte(content)) {
				t.Fatalf("expected content to be forwarded unescaped, got %s", forwarded)
			}
		})
	}
}

func TestBuildCloudSignatureChallengeOverwritesExistingTimestamp(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://ollama.com/v1/messages?beta=true&ts=999", nil)
	if err != nil {
		t.Fatalf("failed to create request: %v", err)
	}

	got := buildCloudSignatureChallenge(req, "123")
	want := "POST,/v1/messages?beta=true&ts=123"
	if got != want {
		t.Fatalf("challenge mismatch: got %q want %q", got, want)
	}
	if req.URL.RawQuery != "beta=true&ts=123" {
		t.Fatalf("unexpected signed query: %q", req.URL.RawQuery)
	}
}

func TestBuildCloudSignatureChallengePreservesMalformedQuery(t *testing.T) {
	for _, rawQuery := range []string{
		"range=24h;",
		"range=24h&scope=%zz",
		"ts=999&range=24h;",
		"ts=%zz&range=24h",
	} {
		t.Run(rawQuery, func(t *testing.T) {
			req := httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/api/usage?"+rawQuery, nil)
			challenge := buildCloudSignatureChallenge(req, "123")
			wantQuery := "ts=123&" + rawQuery
			if got := req.URL.RawQuery; got != wantQuery {
				t.Errorf("signed query = %q, want %q", got, wantQuery)
			}
			if want := "GET,/api/usage?" + wantQuery; challenge != want {
				t.Errorf("challenge = %q, want %q", challenge, want)
			}
			if got := req.URL.Query().Get("ts"); got != "123" {
				t.Errorf("verifier timestamp = %q, want 123", got)
			}
		})
	}
}

func TestCopyCloudChatResponse(t *testing.T) {
	rec := &chunkRecorder{header: http.Header{}}
	payload := "{\"message\":{\"content\":\"first\"}}\n\n{\"done\":true}"
	if err := copyCloudChatResponse(rec, strings.NewReader(payload), true); err != nil {
		t.Fatal(err)
	}

	if len(rec.chunks) != 2 {
		t.Fatalf("expected 2 framed writes, got %d", len(rec.chunks))
	}
	if got := string(rec.chunks[0]); got != `{"message":{"content":"first"}}` {
		t.Fatalf("first chunk mismatch: got %q", got)
	}
	if got := string(rec.chunks[1]); got != `{"done":true}` {
		t.Fatalf("second chunk mismatch: got %q", got)
	}
}

type chunkRecorder struct {
	header http.Header
	chunks [][]byte
}

func (r *chunkRecorder) Header() http.Header {
	return r.header
}

func (*chunkRecorder) WriteHeader(int) {}

func (r *chunkRecorder) Write(p []byte) (int, error) {
	cp := append([]byte(nil), p...)
	r.chunks = append(r.chunks, cp)
	return len(p), nil
}

func TestCloudProxyAbortsInterruptedResponse(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	cases := []struct {
		name        string
		path        string
		body        string
		contentType string
		encoding    string
		length      string
		http2       bool
		upstream    string
		cut         bool
		wantStatus  int
	}{
		{
			name:        "native stream",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`,
			contentType: "application/x-ndjson",
			upstream:    `{"message":{"role":"assistant","content":"Hel"},"done":false}` + "\n" + `{"message":`,
			cut:         true,
		},
		{
			name:        "http2 sse stream",
			http2:       true,
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: "text/event-stream",
			upstream:    `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hel"}}]}` + "\n\n" + `data: {"id":"c1"`,
			cut:         true,
		},
		{
			name:        "before the body",
			path:        "/v1/messages",
			body:        `{"model":"test-model:cloud","stream":true,"max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: "text/event-stream",
			encoding:    "gzip",
			length:      "4096",
			cut:         true,
			wantStatus:  http.StatusBadGateway,
		},
		{
			name:        "complete stream",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: "text/event-stream",
			upstream:    `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hello"}}]}` + "\n\n" + "data: [DONE]\n\n",
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tt.contentType)
				if tt.encoding != "" {
					w.Header().Set("Content-Encoding", tt.encoding)
				}
				if tt.length != "" {
					w.Header().Set("Content-Length", tt.length)
				}
				_, _ = io.WriteString(w, tt.upstream)
				w.(http.Flusher).Flush()
				if tt.cut {
					panic(http.ErrAbortHandler)
				}
			}))
			defer upstream.Close()
			withCloudProxyBaseURL(t, upstream.URL)

			router, err := (&Server{}).GenerateRoutes()
			if err != nil {
				t.Fatal(err)
			}
			proxy := httptest.NewUnstartedServer(router)
			proxy.EnableHTTP2 = tt.http2
			proxy.StartTLS()
			defer proxy.Close()

			resp, err := proxy.Client().Post(proxy.URL+tt.path, "application/json", strings.NewReader(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if tt.http2 && resp.ProtoMajor != 2 {
				t.Fatalf("expected an HTTP/2 response, got %s", resp.Proto)
			}
			got, err := io.ReadAll(resp.Body)
			if tt.wantStatus != 0 {
				// Nothing was sent yet, so the client gets a status it can retry.
				var payload struct {
					Error string `json:"error"`
				}
				if err != nil || resp.StatusCode != tt.wantStatus || resp.Header.Get("Content-Type") != "application/json" ||
					json.Unmarshal(got, &payload) != nil || !strings.HasPrefix(payload.Error, "failed to read cloud response: ") {
					t.Fatalf("expected a %d JSON error, got %d %q %q (read error %v)", tt.wantStatus, resp.StatusCode, resp.Header.Get("Content-Type"), got, err)
				}
				return
			}
			if string(got) != tt.upstream {
				t.Errorf("expected the upstream bytes %q, got %q", tt.upstream, got)
			}
			if tt.cut && err == nil {
				t.Fatal("expected a read error for a response cut off upstream")
			}
			if !tt.cut && err != nil {
				t.Fatalf("unexpected read error for a complete response: %v", err)
			}
		})
	}
}
