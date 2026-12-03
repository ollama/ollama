package server

import (
	"bytes"
	"compress/gzip"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/llm"
)

func TestRequestUsageWindows(t *testing.T) {
	now := time.Date(2026, 12, 1, 12, 30, 0, 0, time.UTC)
	u := newRequestUsage()
	u.now = func() time.Time { return now }

	u.record("a")
	u.record("a")
	u.record("b")

	// 59 minutes later the first minute is still inside the hour.
	now = now.Add(59 * time.Minute)
	u.record("b")
	want := []ModelRequestUsage{
		{Name: "a", Requests1h: 2, Requests24h: 2},
		{Name: "b", Requests1h: 2, Requests24h: 2},
	}
	if diff := cmp.Diff(want, u.snapshot()); diff != "" {
		t.Errorf("within the hour (-want +got):\n%s", diff)
	}

	// One more minute moves the first requests out of the hour, not the day.
	now = now.Add(time.Minute)
	want = []ModelRequestUsage{
		{Name: "a", Requests1h: 0, Requests24h: 2},
		{Name: "b", Requests1h: 1, Requests24h: 2},
	}
	if diff := cmp.Diff(want, u.snapshot()); diff != "" {
		t.Errorf("after the hour (-want +got):\n%s", diff)
	}

	// 24 hours after the first requests they drop out, and the reused bucket
	// starts over.
	now = time.Date(2026, 12, 2, 12, 30, 0, 0, time.UTC)
	u.record("b")
	want = []ModelRequestUsage{{Name: "b", Requests1h: 1, Requests24h: 2}}
	if diff := cmp.Diff(want, u.snapshot()); diff != "" {
		t.Errorf("after the day (-want +got):\n%s", diff)
	}

	var disabled *requestUsage
	disabled.record("a")
	if got := disabled.snapshot(); len(got) != 0 {
		t.Errorf("nil usage snapshot = %v, want empty", got)
	}
}

func TestRequestUsageCountsCloudPassthrough(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if strings.Contains(string(body), "fail-x") {
			http.Error(w, `{"error":"unauthorized"}`, http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/v1/chat/completions":
			// Like OpenAI, send usage only when the request asks for it.
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
			if strings.Contains(string(body), `"include_usage":true`) {
				_, _ = io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":5}}\n\n")
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		case "/v1/messages":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":40,\"cache_read_input_tokens\":10,\"output_tokens\":1}}}\n\n"+
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":7}}\n\n")
		case "/api/embed":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"embeddings":[[0.1]],"prompt_eval_count":4}`)
		default:
			w.Header().Set("Content-Type", "application/x-ndjson")
			_, _ = io.WriteString(w, `{"done":false}`+"\n"+`{"done":true,"prompt_eval_count":12,"eval_count":3}`+"\n")
		}
	}))
	defer upstream.Close()
	original := cloudProxyBaseURL
	cloudProxyBaseURL = upstream.URL
	t.Cleanup(func() { cloudProxyBaseURL = original })

	s := &Server{requestUsage: newRequestUsage()}
	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	local := httptest.NewServer(router)
	defer local.Close()

	post := func(path, body string) (int, string) {
		t.Helper()
		resp, err := local.Client().Post(local.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(b)
	}
	for _, call := range []struct{ path, body string }{
		{"/api/chat", `{"model":"kimi-k2.5:cloud","messages":[{"role":"user","content":"hi"}]}`},
		{"/api/generate", `{"model":"kimi-k2.5:cloud","prompt":"hi"}`},
		{"/v1/messages", `{"model":"claude-x:cloud","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}`},
		{"/api/embed", `{"model":"embed-x:cloud","input":"hi"}`},
	} {
		if status, body := post(call.path, call.body); status != http.StatusOK {
			t.Errorf("%s: status %d: %s", call.path, status, body)
		}
	}

	// A client that didn't ask for usage never sees the chunk the proxy
	// requested to count tokens; one that asked still gets it.
	_, plain := post("/v1/chat/completions", `{"model":"kimi-k2.5:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if strings.Contains(plain, "usage") || !strings.Contains(plain, `"content":"hi"`) || !strings.Contains(plain, "[DONE]") {
		t.Errorf("stream without include_usage = %q, want content and [DONE] but no usage chunk", plain)
	}
	_, asked := post("/v1/chat/completions", `{"model":"kimi-k2.5:cloud","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`)
	if !strings.Contains(asked, `"usage"`) {
		t.Errorf("stream with include_usage = %q, want the usage chunk", asked)
	}

	// Failed upstream calls aren't counted.
	if status, _ := post("/api/chat", `{"model":"fail-x:cloud","messages":[{"role":"user","content":"hi"}]}`); status != http.StatusUnauthorized {
		t.Errorf("failing call status = %d, want 401", status)
	}

	// kimi: 15 + 15 (native) + 35 + 35 (OpenAI). claude: 40 + 10 cached + 7.
	want := []ModelRequestUsage{
		{Name: "kimi-k2.5:cloud", Requests1h: 4, Requests24h: 4, Tokens1h: 100, Tokens24h: 100},
		{Name: "claude-x:cloud", Requests1h: 1, Requests24h: 1, Tokens1h: 57, Tokens24h: 57},
		{Name: "embed-x:cloud", Requests1h: 1, Requests24h: 1, Tokens1h: 4, Tokens24h: 4},
	}
	if diff := cmp.Diff(want, s.requestUsage.snapshot()); diff != "" {
		t.Errorf("cloud usage (-want +got):\n%s", diff)
	}
}

func TestTokenUsageReader(t *testing.T) {
	gz := func(s string) []byte {
		var b bytes.Buffer
		w := gzip.NewWriter(&b)
		_, _ = w.Write([]byte(s))
		_ = w.Close()
		return b.Bytes()
	}
	cases := []struct {
		name, encoding string
		body           []byte
		want           int
	}{
		{"native stream", "", []byte(`{"done":false}` + "\n" + `{"done":true,"prompt_eval_count":100,"eval_count":20}` + "\n"), 120},
		{"native without trailing newline", "", []byte(`{"prompt_eval_count":7,"eval_count":2}`), 9},
		{"openai non-streaming", "", []byte(`{"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}`), 15},
		{"openai responses", "", []byte("data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":9,\"output_tokens\":3}}}\n"), 12},
		{"no usage", "", []byte(`{"error":"nope"}`), 0},
		{"gzip native", "gzip", gz(`{"done":true,"prompt_eval_count":50,"eval_count":5}` + "\n"), 55},
		{"corrupt gzip", "gzip", []byte("not gzip"), 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := newTokenUsageReader(tc.encoding)
			// Feed in small pieces so lines span writes.
			for b := tc.body; len(b) > 0; {
				n := min(7, len(b))
				if _, err := r.Write(b[:n]); err != nil {
					t.Fatal(err)
				}
				b = b[n:]
			}
			if got := r.Close(); got != tc.want {
				t.Errorf("tokens = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestRequestUsageCountsLocalTokens(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")

	mock := mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, yield func(llm.CompletionResponse)) error {
		yield(llm.CompletionResponse{Content: "hel"})
		yield(llm.CompletionResponse{Content: "lo", Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 12, EvalCount: 3})
		return nil
	}}
	s := newServerWithMockRunner(t, &mock)
	s.requestUsage = newRequestUsage()
	createMinimalGGUFModel(t, s, "test-model", nil, `{{ .Prompt }}`, nil)

	router := gin.New()
	router.POST("/api/generate", s.GenerateHandler)
	router.POST("/api/chat", s.ChatHandler)
	for _, call := range []struct{ path, body string }{
		{"/api/generate", `{"model":"test-model","prompt":"hi","stream":false}`},
		{"/api/chat", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`},
	} {
		w := NewRecorder() // streaming needs CloseNotify
		router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, call.path, strings.NewReader(call.body)))
		if w.Code != http.StatusOK {
			t.Fatalf("%s: status %d: %s", call.path, w.Code, w.Body.String())
		}
	}

	// Each request counts once and adds its prompt plus generated tokens; the
	// partial chunk before Done adds nothing.
	want := []ModelRequestUsage{{Name: "test-model:latest", Requests1h: 2, Requests24h: 2, Tokens1h: 30, Tokens24h: 30}}
	if diff := cmp.Diff(want, s.requestUsage.snapshot()); diff != "" {
		t.Errorf("local usage (-want +got):\n%s", diff)
	}
}
