package server

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func newMetricsServer(t *testing.T, s *Server) *httptest.Server {
	t.Helper()
	gin.SetMode(gin.TestMode)
	h, err := s.GenerateRoutes()
	require.NoError(t, err)
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return srv
}

func scrapeMetrics(t *testing.T, srv *httptest.Server) (map[string]float64, string) {
	t.Helper()
	client := http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get(srv.URL + "/metrics")
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)

	values := make(map[string]float64)
	lines := bufio.NewScanner(strings.NewReader(string(body)))
	for lines.Scan() {
		if strings.HasPrefix(lines.Text(), "#") {
			continue
		}
		i := strings.LastIndex(lines.Text(), " ") // label values can have spaces
		require.Positive(t, i, lines.Text())
		name, value := lines.Text()[:i], lines.Text()[i+1:]
		values[name], err = strconv.ParseFloat(value, 64)
		require.NoError(t, err)
	}
	return values, string(body)
}

func post(t *testing.T, ctx context.Context, url, body string) (int, string) {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set("Authorization", "Bearer secret-key")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, ""
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(data)
}

func TestMetricsRevealNothing(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createParserModel(t, &Server{}, "secret-model", "")
	s := newServerWithMockRunner(t, &mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
		fn(llm.CompletionResponse{Content: "secret-output"})
		return errors.New("secret-error")
	}})
	srv := newMetricsServer(t, s)
	before, _ := scrapeMetrics(t, srv)
	require.Len(t, before, 84)

	post(t, t.Context(), srv.URL+"/api/generate", `{"model":"secret-model","prompt":"secret-prompt"}`)
	for i := range 1000 {
		path := []string{"/api/generate", "/api/chat", "/api/embed", "/v1/chat/completions", "/v1/messages"}[i%5]
		post(t, t.Context(), srv.URL+path, fmt.Sprintf(`{"model":"secret-%d","prompt":"secret","messages":[{"role":"user","content":"secret"}],"max_tokens":1}`, i))
	}

	after, body := scrapeMetrics(t, srv)
	// Series for routes and statuses appear when first used.
	maps.DeleteFunc(after, func(name string, _ float64) bool { return strings.HasPrefix(name, "http_requests_total{") })
	require.Equal(t, slices.Sorted(maps.Keys(before)), slices.Sorted(maps.Keys(after)))
	require.EqualValues(t, 1000, after[`ollama_requests_total{status="404"}`])
	require.NotContains(t, body, "secret")
}

func TestMetricsNeverWaits(t *testing.T) {
	s := &Server{sched: InitScheduler(t.Context())}
	var untouchable struct{ llm.LlamaServer }
	loading := &runnerRef{llama: untouchable, loading: true}
	s.sched.loaded["loading"] = loading
	loading.refMu.Lock()
	defer loading.refMu.Unlock()
	s.sched.loadedMu.Lock()
	defer s.sched.loadedMu.Unlock()

	scrapeMetrics(t, newMetricsServer(t, s))
}

func TestMetricsHostCheck(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := &Server{addr: &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 11434}}
	h, err := s.GenerateRoutes()
	require.NoError(t, err)
	for host, want := range map[string]int{"localhost:11434": http.StatusOK, "example.com": http.StatusForbidden} {
		req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
		req.Host = host
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		require.Equal(t, want, w.Code, host)
	}
}

func TestMetricsRequests(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createParserModel(t, &Server{}, "test", "")

	succeed := func(_ context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
		fn(llm.CompletionResponse{Content: "hi"})
		fn(llm.CompletionResponse{Done: true, PromptEvalCount: 10, PromptEvalCachedCount: testIntPtr(4), EvalCount: 5, EvalDuration: time.Second})
		return nil
	}
	failAfter := func(content string) func(context.Context, llm.CompletionRequest, func(llm.CompletionResponse)) error {
		return func(_ context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
			if content != "" {
				fn(llm.CompletionResponse{Content: content})
			}
			return errors.New("failed")
		}
	}

	for _, tt := range []struct {
		name, path, body string
		run              func(context.Context, llm.CompletionRequest, func(llm.CompletionResponse)) error
		sent             int
		want             string
		tokens           float64
	}{
		{name: "stream", path: "/api/generate", body: `{"model":"test","prompt":"hi"}`, run: succeed, sent: 200, want: "200", tokens: 5},
		{name: "no stream", path: "/api/generate", body: `{"model":"test","prompt":"hi","stream":false}`, run: succeed, sent: 200, want: "200", tokens: 5},
		{name: "openai", path: "/v1/completions", body: `{"model":"test","prompt":"hi","stream":true}`, run: succeed, sent: 200, want: "200", tokens: 5},
		{name: "fails before output", path: "/api/generate", body: `{"model":"test","prompt":"hi"}`, run: failAfter(""), sent: 500, want: "500"},
		{name: "fails partway", path: "/api/generate", body: `{"model":"test","prompt":"hi"}`, run: failAfter("hi"), sent: 200, want: "500"},
		{name: "openai fails partway", path: "/v1/completions", body: `{"model":"test","prompt":"hi","stream":true}`, run: failAfter("hi"), sent: 200, want: "500"},
		{name: "invalid", path: "/api/generate", body: `{`, sent: 400, want: "400"},
		{name: "missing model", path: "/api/generate", body: `{"model":"other","prompt":"hi"}`, sent: 404, want: "404"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			srv := newMetricsServer(t, newServerWithMockRunner(t, &mockRunner{CompletionFn: tt.run}))
			sent, _ := post(t, t.Context(), srv.URL+tt.path, tt.body)
			require.Equal(t, tt.sent, sent)

			var got map[string]float64
			require.Eventually(t, func() bool {
				got, _ = scrapeMetrics(t, srv)
				return got[`ollama_requests_total{status="`+tt.want+`"}`] == 1
			}, 5*time.Second, time.Millisecond, "status %s", tt.want)
			require.Equal(t, tt.tokens, got["ollama_completion_tokens_total"])
			require.Equal(t, tt.tokens*2, got["ollama_prompt_tokens_total"])
			require.Equal(t, tt.tokens > 0, got["ollama_request_duration_seconds_count"] == 1)
			require.Zero(t, got["ollama_requests_running"])
			require.Zero(t, got["ollama_requests_waiting"])
		})
	}
}

func TestMetricsKeepUploadCleanup(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"TMPDIR", "TMP", "TEMP"} {
		t.Setenv(name, dir)
	}
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	srv := newMetricsServer(t, &Server{sched: InitScheduler(t.Context())})

	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	require.NoError(t, form.WriteField("model", "missing"))
	file, err := form.CreateFormFile("file", "audio.wav")
	require.NoError(t, err)
	_, err = file.Write(make([]byte, 48<<20))
	require.NoError(t, err)
	require.NoError(t, form.Close())
	resp, err := http.Post(srv.URL+"/v1/audio/transcriptions", form.FormDataContentType(), &body)
	require.NoError(t, err)
	resp.Body.Close()
	require.Equal(t, http.StatusNotFound, resp.StatusCode)

	require.Eventually(t, func() bool {
		files, err := os.ReadDir(dir)
		return err == nil && len(files) == 0
	}, 5*time.Second, time.Millisecond)
}

func TestMetricsCanceled(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createParserModel(t, &Server{}, "test", "")
	srv := newMetricsServer(t, newServerWithMockRunner(t, &mockRunner{CompletionFn: func(ctx context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
		fn(llm.CompletionResponse{Content: "hi"})
		<-ctx.Done()
		return ctx.Err()
	}}))

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() {
		defer close(done)
		post(t, ctx, srv.URL+"/api/generate", `{"model":"test","prompt":"hi"}`)
	}()
	require.Eventually(t, func() bool {
		got, _ := scrapeMetrics(t, srv)
		return got["ollama_requests_running"] == 1 && got["ollama_time_to_first_token_seconds_count"] == 1
	}, 5*time.Second, time.Millisecond)
	cancel()
	<-done
	require.Eventually(t, func() bool {
		got, _ := scrapeMetrics(t, srv)
		return got[`ollama_requests_total{status="499"}`] == 1 && got["ollama_requests_running"] == 0
	}, 5*time.Second, time.Millisecond)
}

func TestMetricsLoads(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createParserModel(t, &Server{}, "test", "")

	var loadErr error
	s := &Server{sched: InitScheduler(t.Context())}
	s.sched.waitForRecovery = 0
	s.sched.getGpuFn = getGpuFn
	s.sched.getSystemInfoFn = getSystemInfoFn
	s.sched.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, path string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: path, totalSize: 100, vramSize: 70}, loadErr
	}
	s.sched.Run(t.Context())
	srv := newMetricsServer(t, s)

	status, body := post(t, t.Context(), srv.URL+"/api/generate", `{"model":"test"}`)
	require.Equal(t, http.StatusOK, status, body)
	got, _ := scrapeMetrics(t, srv)
	require.EqualValues(t, 1, got[`ollama_model_loads_total{outcome="success"}`])
	require.EqualValues(t, 70, got[`ollama_memory_bytes{device="gpu"}`])
	require.EqualValues(t, 30, got[`ollama_memory_bytes{device="cpu"}`])
	require.EqualValues(t, 70, got[`ollama_model_memory_bytes{model="test:latest",device="gpu"}`])
	require.EqualValues(t, 30, got[`ollama_model_memory_bytes{model="test:latest",device="cpu"}`])

	post(t, t.Context(), srv.URL+"/api/generate", `{"model":"test","keep_alive":0}`)
	require.Eventually(t, func() bool {
		got, body := scrapeMetrics(t, srv)
		return got[`ollama_memory_bytes{device="gpu"}`] == 0 && !strings.Contains(body, "ollama_model_memory_bytes{")
	}, 5*time.Second, time.Millisecond)

	loadErr = errors.New("failed")
	status, _ = post(t, t.Context(), srv.URL+"/api/generate", `{"model":"test"}`)
	require.Equal(t, http.StatusInternalServerError, status)
	got, _ = scrapeMetrics(t, srv)
	require.EqualValues(t, 1, got[`ollama_model_loads_total{outcome="error"}`])
}

type embedRunner struct{ llm.LlamaServer }

func (embedRunner) Embedding(context.Context, string, [][]byte) ([]float32, int, error) {
	return []float32{1}, 7, nil
}

func TestMetricsByModel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createParserModel(t, &Server{}, "native", "")
	createParserModel(t, &Server{}, "rendered", "qwen3")

	srv := newMetricsServer(t, newServerWithMockRunner(t, &mockRunner{
		LlamaServer: embedRunner{},
		CompletionFn: func(_ context.Context, _ llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
			fn(llm.CompletionResponse{Done: true, DoneReason: llm.DoneReasonLength, PromptEvalCount: 10, PromptEvalCachedCount: testIntPtr(4), PromptEvalDuration: 2 * time.Second, EvalCount: 5, EvalDuration: time.Second})
			return nil
		},
		ChatFn: func(_ context.Context, _ llm.ChatRequest, fn func(llm.ChatResponse)) error {
			fn(llm.ChatResponse{Done: true, PromptEvalCount: 20, PromptEvalDuration: 4 * time.Second, EvalCount: 6, EvalDuration: 3 * time.Second})
			return nil
		},
	}))
	for _, r := range []struct{ path, body string }{
		{"/api/generate", `{"model":"rendered","prompt":"hi","raw":true}`},
		{"/api/chat", `{"model":"rendered:latest","messages":[{"role":"user","content":"hi"}]}`},
		{"/api/chat", `{"model":"native","messages":[{"role":"user","content":"hi"}]}`},
		{"/api/embed", `{"model":"native","input":"hi"}`},
	} {
		status, body := post(t, t.Context(), srv.URL+r.path, r.body)
		require.Equal(t, http.StatusOK, status, body)
	}

	got, _ := scrapeMetrics(t, srv)
	for name, want := range map[string]float64{
		`ollama_prompt_eval_total{model="rendered:latest",reason="length"}`:                  20,
		`ollama_prompt_eval_duration_seconds_total{model="rendered:latest",reason="length"}`: 4,
		`ollama_eval_total{model="rendered:latest",reason="length"}`:                         10,
		`ollama_eval_duration_seconds_total{model="rendered:latest",reason="length"}`:        2,
		`ollama_prompt_eval_total{model="native:latest",reason="stop"}`:                      20,
		`ollama_prompt_eval_duration_seconds_total{model="native:latest",reason="stop"}`:     4,
		`ollama_eval_total{model="native:latest",reason="stop"}`:                             6,
		`ollama_eval_duration_seconds_total{model="native:latest",reason="stop"}`:            3,
		`ollama_prompt_eval_cached_total{model="rendered:latest",reason="length"}`:           8,
		`ollama_prompt_eval_cached_total{model="native:latest",reason="stop"}`:               0,
		`ollama_prompt_eval_total{model="native:latest",reason=""}`:                          7,
	} {
		require.Equal(t, want, got[name], name)
	}
	for _, series := range []string{`model="rendered:latest",reason="length"`, `model="native:latest",reason="stop"`, `model="native:latest",reason=""`} {
		require.Positive(t, got["ollama_total_duration_seconds_total{"+series+"}"], series)
		require.Positive(t, got["ollama_load_duration_seconds_total{"+series+"}"], series)
	}
}

func TestMetricsHTTPRequests(t *testing.T) {
	srv := newMetricsServer(t, &Server{sched: InitScheduler(t.Context())})
	for _, path := range []string{"/", "/api/version", "/unknown/secret"} {
		resp, err := http.Get(srv.URL + path)
		require.NoError(t, err)
		resp.Body.Close()
	}
	post(t, t.Context(), srv.URL+"/v1/chat/completions", "{")

	got, body := scrapeMetrics(t, srv)
	for name, want := range map[string]float64{
		`http_requests_total{action="all",status="OK",status_code="200"}`:           2,
		`http_requests_total{action="all",status="Not Found",status_code="404"}`:    1,
		`http_requests_total{action="all",status="Bad Request",status_code="400"}`:  1,
		`http_requests_total{action="head",status="OK",status_code="200"}`:          1,
		`http_requests_total{action="version",status="OK",status_code="200"}`:       1,
		`http_requests_total{action="chat",status="Bad Request",status_code="400"}`: 1,
	} {
		require.Equal(t, want, got[name], name)
	}
	require.NotContains(t, body, "secret")
}
