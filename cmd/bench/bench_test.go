package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
)

func testIntPtr(v int) *int {
	return &v
}

func createTestFlagOptions() flagOptions {
	models := "test-model"
	format := "benchstat"
	epochs := 1
	maxTokens := 50
	temperature := 0.7
	seed := 42
	timeout := 30
	prompt := "test prompt"
	imageFile := ""
	keepAlive := 0.0
	verbose := false
	debug := false
	warmup := 0
	promptTokens := 0
	numCtx := 0
	openaiURL := ""
	apiKey := ""

	return flagOptions{
		concurrency:  testIntPtr(1),
		retries:      testIntPtr(maxShortResponseRetries),
		models:       &models,
		format:       &format,
		epochs:       &epochs,
		maxTokens:    &maxTokens,
		temperature:  &temperature,
		seed:         &seed,
		timeout:      &timeout,
		prompt:       &prompt,
		imageFile:    &imageFile,
		keepAlive:    &keepAlive,
		verbose:      &verbose,
		debug:        &debug,
		warmup:       &warmup,
		promptTokens: &promptTokens,
		numCtx:       &numCtx,
		openaiURL:    &openaiURL,
		apiKey:       &apiKey,
	}
}

func captureOutput(f func()) string {
	oldStdout := os.Stdout
	oldStderr := os.Stderr
	defer func() {
		os.Stdout = oldStdout
		os.Stderr = oldStderr
	}()

	r, w, _ := os.Pipe()
	os.Stdout = w
	os.Stderr = w

	f()

	w.Close()
	var buf bytes.Buffer
	io.Copy(&buf, r)
	return buf.String()
}

type mockServerOptions struct {
	chatResponses []api.ChatResponse
	showResponse  *api.ShowResponse
	psResponse    *api.ProcessResponse
	// onChat, when set, is called with each decoded chat request.
	onChat func(req api.ChatRequest)
	// promptEvalCount, when set, simulates model-specific prompt tokenization.
	promptEvalCount func(req api.ChatRequest) int
}

// mockPromptEvalCount stands in for a real tokenizer well enough for
// calibration tests. It reproduces the two properties calibration relies on:
// a single character costs exactly one token (so pad letters move the count by
// one), and code words cost roughly one token per four characters, which puts
// HumanEval near the 2.0-2.5 tokens/word real tokenizers charge. The trailing
// constant stands in for the chat template.
func mockPromptEvalCount(req api.ChatRequest) int {
	tokens := 0
	for _, m := range req.Messages {
		for field := range strings.FieldsSeq(m.Content) {
			if len(field) == 1 {
				tokens++
				continue
			}
			tokens += 1 + len(field)/4
		}
	}
	return tokens + 25
}

func writeJSON(w http.ResponseWriter, v any) {
	jsonData, err := json.Marshal(v)
	if err != nil {
		return
	}
	w.Write(jsonData)
	w.Write([]byte("\n"))
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

func createMockOllamaServer(t *testing.T, opts mockServerOptions) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")

		switch r.URL.Path {
		case "/api/chat":
			if r.Method != "POST" {
				t.Errorf("Expected POST method for /api/chat, got %s", r.Method)
				http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
				return
			}

			var req api.ChatRequest
			body, _ := io.ReadAll(r.Body)
			json.Unmarshal(body, &req)

			if opts.onChat != nil {
				opts.onChat(req)
			}

			w.WriteHeader(http.StatusOK)
			for _, resp := range opts.chatResponses {
				resp.Model = req.Model
				if resp.Done && opts.promptEvalCount != nil {
					resp.Metrics.PromptEvalCount = opts.promptEvalCount(req)
				}
				writeJSON(w, resp)
				time.Sleep(10 * time.Millisecond)
			}

		case "/api/generate":
			// Only used by unloadModel
			w.WriteHeader(http.StatusOK)
			writeJSON(w, api.GenerateResponse{Done: true})

		case "/api/show":
			if opts.showResponse != nil {
				json.NewEncoder(w).Encode(opts.showResponse)
			} else {
				json.NewEncoder(w).Encode(api.ShowResponse{
					Details: api.ModelDetails{
						ParameterSize:     "4.3B",
						QuantizationLevel: "Q4_K_M",
						Family:            "testfamily",
					},
				})
			}

		case "/api/ps":
			if opts.psResponse != nil {
				json.NewEncoder(w).Encode(opts.psResponse)
			} else {
				json.NewEncoder(w).Encode(api.ProcessResponse{
					Models: []api.ProcessModelResponse{
						{
							Name:     "test-model",
							Model:    "test-model",
							Size:     4080218931, // ~3.80 GB total
							SizeVRAM: 4080218931, // ~3.80 GB on GPU
						},
					},
				})
			}

		default:
			http.Error(w, "Not found", http.StatusNotFound)
		}
	}))
}

func defaultChatResponses() []api.ChatResponse {
	return []api.ChatResponse{
		{
			Model:   "test-model",
			Message: api.Message{Role: "assistant", Content: "test response part 1"},
			Done:    false,
		},
		{
			Model:   "test-model",
			Message: api.Message{Role: "assistant", Content: "test response part 2"},
			Done:    true,
			Metrics: api.Metrics{
				PromptEvalCount:    10,
				PromptEvalDuration: 100 * time.Millisecond,
				EvalCount:          50,
				EvalDuration:       500 * time.Millisecond,
				TotalDuration:      600 * time.Millisecond,
				LoadDuration:       50 * time.Millisecond,
			},
		},
	}
}

func TestBenchmarkChatRequestsKeepAlivePause(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				opts := createTestFlagOptions()
				*opts.epochs, *opts.keepAlive = 3, 0.5
				wantElapsed := 3*time.Second + 2*700*time.Millisecond
				if transport == "openai" {
					*opts.openaiURL = "http://example.invalid/v1"
					wantElapsed = 3 * time.Second
				}
				calls := 0
				var out bytes.Buffer
				diagnostics := captureOutput(func() {
					err := benchmarkChatRequests(opts, "model", &out, func(context.Context, int) chatSample {
						calls++
						<-time.After(time.Second)
						return chatSample{PromptTokens: 10, OutputTokens: *opts.maxTokens}
					})
					if err != nil {
						t.Error(err)
					}
				})
				if calls != *opts.epochs {
					t.Fatalf("requests=%d, want %d", calls, *opts.epochs)
				}
				assertReportFields(t, reportSummary(t, diagnostics), map[string]any{
					"complete": true, "completed_requests": float64(*opts.epochs),
					"elapsed_ns":          float64(wantElapsed),
					"requests_per_second": float64(*opts.epochs) / wantElapsed.Seconds(),
				})
			})
		})
	}
}

func TestBenchmarkOpenAISerialKeepAlive(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected endpoint: %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var body struct {
			KeepAlive *float64 `json:"keep_alive"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		want := float64(-1)
		if calls.Add(1) == 4 { // One warmup followed by three timed requests.
			want = 0
		}
		if body.KeepAlive == nil || *body.KeepAlive != want {
			t.Errorf("keep_alive=%v, want %v", body.KeepAlive, want)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":50}}\n\ndata: [DONE]")
	}))
	t.Cleanup(server.Close)
	opts := createTestFlagOptions()
	*opts.openaiURL = server.URL
	*opts.epochs, *opts.warmup, *opts.keepAlive = 3, 1, 0.5
	var out bytes.Buffer
	diagnostics := captureOutput(func() {
		if err := benchmarkOpenAI(opts, []string{"model"}, &out); err != nil {
			t.Error(err)
		}
	})
	if calls.Load() != 4 {
		t.Fatalf("requests=%d, want 4", calls.Load())
	}
	assertReportFields(t, reportSummary(t, diagnostics), map[string]any{
		"complete": true, "completed_requests": float64(3), "attempts": float64(3),
	})
}

func TestBenchmarkChatConcurrency(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			var active, peak, calls, unloaded atomic.Int32
			var mu sync.Mutex
			prompts := make(map[string]bool)
			both := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/show", "/api/ps":
					fmt.Fprintln(w, `{}`)
					return
				case "/api/generate":
					if active.Load() != 0 || calls.Load() != 4 {
						t.Errorf("unload before workers finished: active=%d calls=%d", active.Load(), calls.Load())
					}
					unloaded.Add(1)
					writeJSON(w, api.GenerateResponse{Done: true})
					return
				case "/api/chat", "/chat/completions":
				default:
					t.Errorf("unexpected endpoint: %s", r.URL.Path)
					http.NotFound(w, r)
					return
				}
				var body struct {
					Messages  []api.Message `json:"messages"`
					KeepAlive *float64      `json:"keep_alive"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body.Messages) != 1 {
					t.Errorf("invalid request: %+v, %v", body, err)
					http.Error(w, "bad request", http.StatusBadRequest)
					return
				}
				if transport == "openai" && body.KeepAlive != nil {
					t.Error("OpenAI worker sent keep_alive; residency must be endpoint-managed")
				} else if body.KeepAlive != nil && *body.KeepAlive == 0 {
					t.Error("worker requested early unload")
				}
				mu.Lock()
				if prompts[body.Messages[0].Content] {
					t.Error("reused prompt")
				}
				prompts[body.Messages[0].Content] = true
				mu.Unlock()
				n := active.Add(1)
				defer active.Add(-1)
				for old := peak.Load(); n > old && !peak.CompareAndSwap(old, n); old = peak.Load() {
				}
				if calls.Add(1) == 2 {
					close(both)
				}
				select {
				case <-both:
				case <-r.Context().Done():
					return
				}
				if transport == "native" {
					for _, response := range defaultChatResponses() {
						writeJSON(w, response)
					}
				} else {
					fmt.Fprintln(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"length\"}]}\n\ndata: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":50}}\n\ndata: [DONE]")
				}
			}))
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			opts.concurrency = testIntPtr(2)
			*opts.epochs, *opts.timeout = 4, 1
			if transport == "openai" {
				*opts.openaiURL = server.URL
			}
			output := captureOutput(func() {
				if err := BenchmarkModel(opts); err != nil {
					t.Errorf("benchmark failed: %v", err)
				}
			})
			assertReportFields(t, reportSummary(t, output), map[string]any{
				"complete": true, "concurrency": float64(2), "peak_in_flight": float64(2),
				"completed_requests": float64(*opts.epochs), "attempts": float64(*opts.epochs),
				"output_tokens": float64(*opts.epochs * *opts.maxTokens),
			})
			if peak.Load() != 2 || calls.Load() != 4 {
				t.Fatalf("peak=%d requests=%d, want 2 and 4", peak.Load(), calls.Load())
			}
			if transport == "native" && unloaded.Load() != 1 {
				t.Fatalf("unloads=%d, want 1", unloaded.Load())
			}
			if transport == "openai" && unloaded.Load() != 0 {
				t.Fatalf("OpenAI unloads=%d, want 0", unloaded.Load())
			}
		})
	}
}

func TestBenchmarkChatCancelsPeers(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			var calls atomic.Int32
			started, canceled := make(chan struct{}), make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/api/chat" && r.URL.Path != "/chat/completions" {
					fmt.Fprintln(w, `{}`)
					return
				}
				_, _ = io.Copy(io.Discard, r.Body)
				if calls.Add(1) == 1 {
					close(started)
					select {
					case <-r.Context().Done():
						close(canceled)
					case <-t.Context().Done():
					}
					return
				}
				<-started
				http.Error(w, "runner failed", http.StatusInternalServerError)
			}))
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			*opts.concurrency, *opts.epochs, *opts.timeout = 2, 20, 2
			if transport == "openai" {
				*opts.openaiURL = server.URL
			}
			captureOutput(func() {
				if err := BenchmarkModel(opts); err == nil || !strings.Contains(err.Error(), "runner failed") {
					t.Errorf("original failure lost: %v", err)
				}
			})
			if calls.Load() != 2 {
				t.Fatalf("requests=%d, want only the two in flight", calls.Load())
			}
			select {
			case <-canceled:
			case <-time.After(2 * time.Second):
				t.Fatal("peer was not canceled")
			}
		})
	}
}

func TestBenchmarkChatWarmupPhases(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			var calls, finished atomic.Int32
			both := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/api/chat" && r.URL.Path != "/chat/completions" {
					fmt.Fprintln(w, `{}`)
					return
				}
				_, _ = io.Copy(io.Discard, r.Body)
				index := calls.Add(1)
				if index == 2 {
					close(both)
				}
				if index <= 2 {
					select {
					case <-both:
					case <-r.Context().Done():
						return
					}
					finished.Add(1)
				} else if finished.Load() != 2 {
					t.Error("timing started before warmups finished")
				}
				if transport == "native" {
					for _, response := range defaultChatResponses() {
						writeJSON(w, response)
					}
				} else {
					fmt.Fprintln(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":50}}\n\ndata: [DONE]")
				}
			}))
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			*opts.concurrency, *opts.epochs, *opts.warmup, *opts.timeout = 2, 2, 2, 2
			if transport == "openai" {
				*opts.openaiURL = server.URL
			}
			output := captureOutput(func() {
				if err := BenchmarkModel(opts); err != nil {
					t.Error(err)
				}
			})
			if calls.Load() != 4 {
				t.Fatalf("requests=%d, want 4", calls.Load())
			}
			if strings.Count(output, "/step=total") != 2 {
				t.Fatalf("warmup leaked into measured rows: %s", output)
			}
		})
	}
}

func TestBenchmarkChatWarmupContinuesAfterFailure(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/api/chat" && r.URL.Path != "/chat/completions" {
					fmt.Fprintln(w, `{}`)
					return
				}
				if calls.Add(1) == 1 {
					http.Error(w, "transient warmup failure", http.StatusInternalServerError)
					return
				}
				if transport == "native" {
					for _, response := range defaultChatResponses() {
						writeJSON(w, response)
					}
				} else {
					fmt.Fprintln(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":50}}\n\ndata: [DONE]")
				}
			}))
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			*opts.warmup = 2
			*opts.retries = 0
			*opts.debug = true
			if transport == "openai" {
				*opts.openaiURL = server.URL
			}
			output := captureOutput(func() {
				if err := BenchmarkModel(opts); err != nil {
					t.Errorf("warmup failure stopped benchmark: %v", err)
				}
			})
			if calls.Load() != 3 {
				t.Errorf("requests=%d, want two warmups and one measured request", calls.Load())
			}
			if !strings.Contains(output, "WARNING: Warmup 1/2 for test-model failed:") {
				t.Errorf("missing warmup failure warning: %s", output)
			}
			if !strings.Contains(output, "Warmup 2/2 for test-model complete") {
				t.Errorf("remaining warmup did not run: %s", output)
			}
			if !strings.Contains(output, `"complete":true`) {
				t.Errorf("measured request did not complete: %s", output)
			}
		})
	}
}

func TestBenchCLI(t *testing.T) {
	if os.Getenv("OLLAMA_BENCH_TEST_MAIN") == "1" {
		separator := slices.Index(os.Args, "--")
		os.Args = append([]string{"bench"}, os.Args[separator+1:]...)
		flag.CommandLine = flag.NewFlagSet("bench", flag.ExitOnError)
		main()
		return
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/chat":
			for _, response := range defaultChatResponses() {
				writeJSON(w, response)
			}
		case "/chat/completions":
			fmt.Fprintln(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"length\"}]}\n\ndata: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":50}}\n\ndata: [DONE]")
		default:
			fmt.Fprintln(w, `{}`)
		}
	}))
	t.Cleanup(server.Close)
	t.Setenv("OLLAMA_HOST", server.URL)
	for _, tc := range []struct {
		name      string
		args      []string
		wantError string
	}{
		{"native", []string{"-concurrency", "2", "-epochs", "2", "-retries", "0"}, ""},
		{"openai", []string{"-openai", server.URL, "-concurrency", "2", "-epochs", "2", "-retries", "0"}, ""},
		{"serial", []string{"-concurrency", "1", "-retries", "0"}, ""},
		{"zero", []string{"-concurrency", "0"}, "positive"},
		{"too few", []string{"-concurrency", "2", "-epochs", "1"}, "-epochs"},
		{"cold", []string{"-concurrency", "2", "-k", "1"}, "cold-load"},
		{"decision retries", []string{"-decision", "not-read.jsonl", "-retries", "0"}, "does not apply"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := []string{"-test.run=^TestBenchCLI$", "--", "-model", "test-model", "-warmup", "0", "-max-tokens", "50", "-timeout", "2"}
			cmd := exec.CommandContext(t.Context(), os.Args[0], append(args, tc.args...)...)
			cmd.Env = append(os.Environ(), "OLLAMA_BENCH_TEST_MAIN=1")
			output, err := cmd.CombinedOutput()
			if tc.wantError == "" {
				if err != nil {
					t.Fatalf("CLI: %v\n%s", err, output)
				}
			} else if err == nil || !strings.Contains(string(output), tc.wantError) {
				t.Fatalf("error=%v output=%s, want %q", err, output, tc.wantError)
			}
		})
	}
}

func TestBenchmarkChatMissingTTFT(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/chat":
					response := defaultChatResponses()[1]
					response.Message = api.Message{}
					writeJSON(w, response)
				case "/chat/completions":
					fmt.Fprintln(w, "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":50}}\n\ndata: [DONE]")
				default:
					fmt.Fprintln(w, `{}`)
				}
			}))
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			if transport == "openai" {
				*opts.openaiURL = server.URL
			}
			output := captureOutput(func() {
				if err := BenchmarkModel(opts); err != nil {
					t.Error(err)
				}
			})
			if strings.Contains(output, "/step=ttft") {
				t.Errorf("missing first content reported as a zero TTFT: %s", output)
			}
			assertReportFields(t, reportSummary(t, output), map[string]any{"complete": true, "ttft_samples": float64(0), "ttft_p50_ms": nil})
		})
	}
}

func TestBenchmarkOutputReplacesFile(t *testing.T) {
	file, err := os.CreateTemp(t.TempDir(), "results-*.csv")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := file.WriteString(strings.Repeat("STALE_BENCHMARK_ROW\n", 1000)); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	server := createMockOllamaServer(t, mockServerOptions{chatResponses: defaultChatResponses()})
	t.Cleanup(server.Close)
	t.Setenv("OLLAMA_HOST", server.URL)
	opts := createTestFlagOptions()
	path := file.Name()
	opts.outputFile = &path
	captureOutput(func() {
		if err := BenchmarkModel(opts); err != nil {
			t.Fatal(err)
		}
	})
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(data, []byte("STALE_BENCHMARK_ROW")) {
		t.Fatal("previous run's rows remain in output")
	}
}

func TestBenchmarkChatValidation(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(flagOptions)
	}{
		{"zero concurrency", func(o flagOptions) { *o.concurrency = 0 }},
		{"negative concurrency", func(o flagOptions) { *o.concurrency = -1 }},
		{"too few epochs", func(o flagOptions) { *o.concurrency = 2 }},
		{"zero epochs", func(o flagOptions) { *o.epochs = 0 }},
		{"negative warmup", func(o flagOptions) { *o.warmup = -1 }},
		{"zero timeout", func(o flagOptions) { *o.timeout = 0 }},
		{"negative retries", func(o flagOptions) { *o.retries = -1 }},
		{"concurrent cold", func(o flagOptions) { *o.concurrency, *o.epochs, *o.keepAlive = 2, 2, 0.001 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var requests atomic.Int32
			server := createMockOllamaServer(t, mockServerOptions{
				chatResponses: defaultChatResponses(),
				onChat:        func(api.ChatRequest) { requests.Add(1) },
			})
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			tc.change(opts)
			captureOutput(func() {
				if err := BenchmarkModel(opts); err == nil {
					t.Error("invalid options were accepted")
				}
			})
			if requests.Load() != 0 {
				t.Fatalf("validation dispatched %d requests", requests.Load())
			}
		})
	}
}

func TestBenchmarkChatRetriesDisabled(t *testing.T) {
	for _, transport := range []string{"native", "openai"} {
		t.Run(transport, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/chat":
					calls.Add(1)
					r := defaultChatResponses()[1]
					r.EvalCount = 2
					writeJSON(w, r)
				case "/chat/completions":
					calls.Add(1)
					fmt.Fprintln(w, "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\ndata: [DONE]")
				default:
					fmt.Fprintln(w, `{}`)
				}
			}))
			t.Cleanup(server.Close)
			t.Setenv("OLLAMA_HOST", server.URL)
			opts := createTestFlagOptions()
			*opts.retries = 0
			if transport == "openai" {
				*opts.openaiURL = server.URL
			}
			captureOutput(func() {
				if err := BenchmarkModel(opts); err != nil {
					t.Error(err)
				}
			})
			if calls.Load() != 1 {
				t.Fatalf("requests=%d, want 1", calls.Load())
			}
		})
	}
}

func TestBenchmarkModel_Success(t *testing.T) {
	fOpt := createTestFlagOptions()

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if !strings.Contains(output, "BenchmarkModel/name=test-model/step=prefill") {
		t.Errorf("Expected output to contain prefill metrics, got: %s", output)
	}
	if !strings.Contains(output, "BenchmarkModel/name=test-model/step=generate") {
		t.Errorf("Expected output to contain generate metrics, got: %s", output)
	}
	if !strings.Contains(output, "ns/token") {
		t.Errorf("Expected output to contain ns/token metric, got: %s", output)
	}
	if !strings.Contains(output, "BenchmarkModel/name=test-model/step=ttft") {
		t.Errorf("Expected output to contain ttft metrics, got: %s", output)
	}
}

func TestBenchmarkModel_ServerError(t *testing.T) {
	fOpt := createTestFlagOptions()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "Internal server error", http.StatusInternalServerError)
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err == nil {
			t.Error("Expected server failure to be returned")
		}
	})

	if !strings.Contains(output, "ERROR: Couldn't generate with model") {
		t.Errorf("Expected error message about generate failure, got: %s", output)
	}
}

func TestBenchmarkModel_Timeout(t *testing.T) {
	fOpt := createTestFlagOptions()
	shortTimeout := 1
	fOpt.timeout = &shortTimeout

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/show" || r.URL.Path == "/api/ps" || r.URL.Path == "/api/generate" {
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(map[string]any{})
			return
		}
		// Simulate a long delay that will cause timeout
		time.Sleep(2 * time.Second)

		w.Header().Set("Content-Type", "application/json")
		writeJSON(w, api.ChatResponse{
			Model:   "test-model",
			Message: api.Message{Role: "assistant", Content: "test response"},
			Done:    true,
			Metrics: api.Metrics{
				PromptEvalCount:    10,
				PromptEvalDuration: 100 * time.Millisecond,
				EvalCount:          50,
				EvalDuration:       500 * time.Millisecond,
				TotalDuration:      600 * time.Millisecond,
				LoadDuration:       50 * time.Millisecond,
			},
		})
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err == nil {
			t.Error("Expected timeout to be returned")
		}
	})

	if !strings.Contains(output, "ERROR: Request timed out") {
		t.Errorf("Expected timeout error message, got: %s", output)
	}
}

func TestBenchmarkModel_NoMetrics(t *testing.T) {
	fOpt := createTestFlagOptions()

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: []api.ChatResponse{
			{
				Model:   "test-model",
				Message: api.Message{Role: "assistant", Content: "test response"},
				Done:    false, // Never sends Done=true
			},
		},
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err == nil || !strings.Contains(err.Error(), "incomplete response stream") {
			t.Errorf("Expected incomplete stream error, got %v", err)
		}
	})

	if !strings.Contains(output, "No metrics received") {
		t.Errorf("Expected no metrics error message, got: %s", output)
	}
}

func TestBenchmarkModel_MultipleModels(t *testing.T) {
	fOpt := createTestFlagOptions()
	models := "model1,model2"
	epochs := 2
	fOpt.models = &models
	fOpt.epochs = &epochs

	chatCallCount := 0
	server := createMockOllamaServer(t, mockServerOptions{
		onChat:        func(req api.ChatRequest) { chatCallCount++ },
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	// Should be called 4 times (2 models x 2 epochs)
	if chatCallCount != 4 {
		t.Errorf("Expected 4 API calls, got %d", chatCallCount)
	}

	if !strings.Contains(output, "BenchmarkModel/name=model1") || !strings.Contains(output, "BenchmarkModel/name=model2") {
		t.Errorf("Expected output for both models, got: %s", output)
	}
}

func TestBenchmarkModel_WithImage(t *testing.T) {
	fOpt := createTestFlagOptions()

	tmpfile, err := os.CreateTemp(t.TempDir(), "testimage")
	if err != nil {
		t.Fatalf("Failed to create temp file: %v", err)
	}
	defer os.Remove(tmpfile.Name())

	content := []byte("fake image data")
	if _, err := tmpfile.Write(content); err != nil {
		t.Fatalf("Failed to write to temp file: %v", err)
	}
	tmpfile.Close()

	tmpfileName := tmpfile.Name()
	fOpt.imageFile = &tmpfileName

	server := createMockOllamaServer(t, mockServerOptions{
		onChat: func(req api.ChatRequest) {
			if len(req.Messages) == 0 || len(req.Messages[0].Images) == 0 {
				t.Error("Expected request to contain images")
			}
		},
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if !strings.Contains(output, "BenchmarkModel/name=test-model") {
		t.Errorf("Expected benchmark output, got: %s", output)
	}
}

func TestBenchmarkModel_ImageError(t *testing.T) {
	randFileName := func() string {
		const charset = "abcdefghijklmnopqrstuvwxyz0123456789"
		const length = 8

		result := make([]byte, length)
		rand.Read(result)

		for i := range result {
			result[i] = charset[result[i]%byte(len(charset))]
		}

		return string(result) + ".txt"
	}

	fOpt := createTestFlagOptions()
	imageFile := randFileName()
	fOpt.imageFile = &imageFile

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err == nil {
			t.Error("Expected error from image reading, got nil")
		}
	})

	if !strings.Contains(output, "ERROR: Couldn't read image") {
		t.Errorf("Expected image read error message, got: %s", output)
	}
}

func TestReadImage_Success(t *testing.T) {
	tmpfile, err := os.CreateTemp(t.TempDir(), "testimage")
	if err != nil {
		t.Fatalf("Failed to create temp file: %v", err)
	}
	defer os.Remove(tmpfile.Name())

	content := []byte("fake image data for testing")
	if _, err := tmpfile.Write(content); err != nil {
		t.Fatalf("Failed to write to temp file: %v", err)
	}
	tmpfile.Close()

	imgData, err := readImage(tmpfile.Name())
	if err != nil {
		t.Fatalf("Expected no error, got %v", err)
	}

	if len(imgData) != len(content) {
		t.Errorf("Expected image data length %d, got %d", len(content), len(imgData))
	}
}

func TestReadImage_FileNotFound(t *testing.T) {
	_, err := readImage("/nonexistent/path/to/image.png")
	if err == nil {
		t.Error("Expected error for non-existent file, got nil")
	}
}

func TestOptionsMapCreation(t *testing.T) {
	fOpt := createTestFlagOptions()

	options := benchmarkOptions(fOpt)

	if options["num_predict"] != *fOpt.maxTokens {
		t.Errorf("Expected num_predict %d, got %v", *fOpt.maxTokens, options["num_predict"])
	}
	if options["temperature"] != *fOpt.temperature {
		t.Errorf("Expected temperature %f, got %v", *fOpt.temperature, options["temperature"])
	}
	if options["seed"] != *fOpt.seed {
		t.Errorf("Expected seed %d, got %v", *fOpt.seed, options["seed"])
	}
}

// --- Feature tests ---

func TestBenchmarkModel_Warmup(t *testing.T) {
	fOpt := createTestFlagOptions()
	warmup := 2
	fOpt.warmup = &warmup
	debug := true
	fOpt.debug = &debug

	chatCallCount := 0
	server := createMockOllamaServer(t, mockServerOptions{
		onChat:        func(req api.ChatRequest) { chatCallCount++ },
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	// 2 warmup + 1 epoch = 3 total chat calls
	if chatCallCount != 3 {
		t.Errorf("Expected 3 chat calls (2 warmup + 1 epoch), got %d", chatCallCount)
	}

	if !strings.Contains(output, "Warmup 1/2 for test-model complete") {
		t.Errorf("Expected warmup debug output, got: %s", output)
	}
	if !strings.Contains(output, "Warmup 2/2 for test-model complete") {
		t.Errorf("Expected warmup debug output for 2/2, got: %s", output)
	}
}

func TestBenchmarkModel_TTFTAfterEmptyFrame(t *testing.T) {
	fOpt := createTestFlagOptions()
	*fOpt.format = "csv"
	responses := append([]api.ChatResponse{{Message: api.Message{Role: "assistant"}}}, defaultChatResponses()...)
	responses[1].Message.Thinking, responses[1].Message.Content = "thinking", ""
	server := createMockOllamaServer(t, mockServerOptions{chatResponses: responses})
	t.Cleanup(server.Close)
	t.Setenv("OLLAMA_HOST", server.URL)
	output := captureOutput(func() {
		if err := BenchmarkModel(fOpt); err != nil {
			t.Fatal(err)
		}
	})
	for line := range strings.SplitSeq(output, "\n") {
		if strings.HasPrefix(line, "test-model,ttft,") {
			elapsed, err := strconv.ParseInt(strings.Split(line, ",")[3], 10, 64)
			if err != nil || elapsed <= 0 {
				t.Fatalf("first content after empty frame was not timed: %q", line)
			}
			return
		}
	}
	t.Fatalf("missing TTFT row: %s", output)
}

func TestBenchmarkModel_TTFT(t *testing.T) {
	fOpt := createTestFlagOptions()

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if !strings.Contains(output, "step=ttft") {
		t.Errorf("Expected TTFT metric in output, got: %s", output)
	}
}

func TestBenchmarkModel_ModelInfo(t *testing.T) {
	fOpt := createTestFlagOptions()

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
		showResponse: &api.ShowResponse{
			Details: api.ModelDetails{
				ParameterSize:     "4.3B",
				QuantizationLevel: "Q4_K_M",
				Family:            "gemma3",
			},
		},
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if !strings.Contains(output, "Params: 4.3B") {
		t.Errorf("Expected model info with parameter size, got: %s", output)
	}
	if !strings.Contains(output, "Quant: Q4_K_M") {
		t.Errorf("Expected model info with quant level, got: %s", output)
	}
	if !strings.Contains(output, "Family: gemma3") {
		t.Errorf("Expected model info with family, got: %s", output)
	}
}

func TestBenchmarkModel_VRAM(t *testing.T) {
	fOpt := createTestFlagOptions()

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
		psResponse: &api.ProcessResponse{
			Models: []api.ProcessModelResponse{
				{
					Name:     "test-model",
					Model:    "test-model",
					Size:     4080218931,
					SizeVRAM: 4080218931,
				},
			},
		},
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	// VRAM should appear in model info header
	if !strings.Contains(output, "VRAM: 4080218931") {
		t.Errorf("Expected VRAM in model info header, got: %s", output)
	}
}

func TestBenchmarkModel_PromptTokens(t *testing.T) {
	fOpt := createTestFlagOptions()
	promptTokens := 1000
	fOpt.promptTokens = &promptTokens

	var receivedContents []string
	server := createMockOllamaServer(t, mockServerOptions{
		onChat: func(req api.ChatRequest) {
			if len(req.Messages) > 0 {
				receivedContents = append(receivedContents, req.Messages[0].Content)
			}
		},
		chatResponses:   defaultChatResponses(),
		promptEvalCount: mockPromptEvalCount,
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if len(receivedContents) == 0 {
		t.Fatal("Expected at least one chat request")
	}
	content := receivedContents[len(receivedContents)-1]

	if !strings.HasPrefix(content, "# -*- coding: utf-8 -*-") {
		t.Errorf("Expected generated code prompt, got: %.80s...", content)
	}
	if strings.Contains(content, "test prompt") {
		t.Error("Expected generated prompt when promptTokens is set")
	}
	if !strings.Contains(content, "def ") {
		t.Error("Expected HumanEval function signatures in generated prompt")
	}
	if got := mockPromptEvalCount(api.ChatRequest{Messages: []api.Message{{Content: content}}}); got != promptTokens {
		t.Errorf("timed request measured %d prompt tokens, want exactly %d", got, promptTokens)
	}
}

// TestBenchmarkModel_PromptTokensExact pins the contract -prompt-tokens now
// carries: the target is a ceiling that every benchmark request lands on
// exactly, so a run can be placed on a kernel tile boundary instead of drifting
// a few percent past one.
func TestBenchmarkModel_PromptTokensExact(t *testing.T) {
	for _, target := range []int{256, 512, 1024, 4096, 4097} {
		t.Run(strconv.Itoa(target), func(t *testing.T) {
			fOpt := createTestFlagOptions()
			epochs, warmups := 3, 1
			fOpt.epochs = &epochs
			fOpt.warmup = &warmups
			fOpt.promptTokens = &target

			var counts []int
			server := createMockOllamaServer(t, mockServerOptions{
				onChat: func(req api.ChatRequest) {
					counts = append(counts, mockPromptEvalCount(req))
				},
				chatResponses:   defaultChatResponses(),
				promptEvalCount: mockPromptEvalCount,
			})
			defer server.Close()

			t.Setenv("OLLAMA_HOST", server.URL)

			output := captureOutput(func() {
				if err := BenchmarkModel(fOpt); err != nil {
					t.Fatalf("BenchmarkModel() error = %v", err)
				}
			})

			// Calibration probes are free to overshoot; the warmup and timed
			// requests that follow are not.
			benchmarked := warmups + epochs
			if len(counts) < benchmarked {
				t.Fatalf("got %d chat requests, want at least %d", len(counts), benchmarked)
			}
			for i, count := range counts[len(counts)-benchmarked:] {
				if count != target {
					t.Errorf("benchmark request %d measured %d prompt tokens, want exactly %d", i, count, target)
				}
			}
			if strings.Contains(output, "prompt size other than the requested") {
				t.Errorf("unexpected off-target warning: %s", output)
			}
		})
	}
}

// TestBenchmarkModel_PromptSizeDriftWarning covers the safety net: the plan is
// calibrated once, so a size that moves afterwards must be reported rather than
// silently benchmarked.
func TestBenchmarkModel_PromptSizeDriftWarning(t *testing.T) {
	fOpt := createTestFlagOptions()
	epochs, warmups, promptTokens := 2, 0, 1024
	fOpt.epochs = &epochs
	fOpt.warmup = &warmups
	fOpt.promptTokens = &promptTokens

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
		promptEvalCount: func(req api.ChatRequest) int {
			count := mockPromptEvalCount(req)
			// Calibration probes ask for a single token; drift the count only
			// for the benchmark requests that follow them.
			if predict, ok := req.Options["num_predict"].(float64); !ok || predict != 1 {
				count++
			}
			return count
		},
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		if err := BenchmarkModel(fOpt); err != nil {
			t.Fatalf("BenchmarkModel() error = %v", err)
		}
	})

	if !strings.Contains(output, "prompt size other than the requested 1024 tokens") {
		t.Errorf("Expected off-target warning, got: %s", output)
	}
}

func TestBenchmarkModel_GeneratedPromptVariesByRequest(t *testing.T) {
	fOpt := createTestFlagOptions()
	epochs := 3
	warmups := 1
	promptTokens := 1000
	fOpt.epochs = &epochs
	fOpt.warmup = &warmups
	fOpt.promptTokens = &promptTokens

	var receivedContents []string
	server := createMockOllamaServer(t, mockServerOptions{
		onChat: func(req api.ChatRequest) {
			if len(req.Messages) > 0 {
				receivedContents = append(receivedContents, req.Messages[0].Content)
			}
		},
		chatResponses:   defaultChatResponses(),
		promptEvalCount: mockPromptEvalCount,
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	captureOutput(func() {
		if err := BenchmarkModel(fOpt); err != nil {
			t.Fatalf("BenchmarkModel() error = %v", err)
		}
	})

	requestCount := warmups + epochs
	if len(receivedContents) < requestCount {
		t.Fatalf("got %d chat requests, want at least %d", len(receivedContents), requestCount)
	}

	seen := make(map[string]bool)
	for i, content := range receivedContents[len(receivedContents)-requestCount:] {
		_, body, ok := strings.Cut(content, "\n\n\n")
		if !ok {
			t.Fatalf("request %d has no generated prompt body", i)
		}
		if seen[body] {
			t.Errorf("request %d reused a HumanEval window", i)
		}
		seen[body] = true
	}
}

func TestBenchmarkModel_PromptCalibrationFailure(t *testing.T) {
	fOpt := createTestFlagOptions()
	promptTokens := 2000
	fOpt.promptTokens = &promptTokens

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			json.NewEncoder(w).Encode(api.ShowResponse{})
		case "/api/chat":
			http.Error(w, "calibration failed", http.StatusInternalServerError)
		default:
			http.Error(w, "not found", http.StatusNotFound)
		}
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err == nil {
			t.Error("Expected error when calibration chat fails")
		}
	})

	if !strings.Contains(output, "cannot measure prompt tokens") {
		t.Errorf("Expected prompt measurement error, got: %s", output)
	}
}

func TestBenchmarkModel_PromptBelowMinimum(t *testing.T) {
	fOpt := createTestFlagOptions()
	promptTokens := 2
	fOpt.promptTokens = &promptTokens

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err == nil {
			t.Error("Expected error for prompt target below minimum")
		}
	})

	if !strings.Contains(output, "below the minimum") {
		t.Errorf("Expected minimum-prompt error, got: %s", output)
	}
}

func TestBenchmarkModel_PromptAboveMaximum(t *testing.T) {
	fOpt := createTestFlagOptions()
	promptTokens := 50000
	fOpt.promptTokens = &promptTokens

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses:   defaultChatResponses(),
		promptEvalCount: mockPromptEvalCount,
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected run to proceed with full-set prompt, got %v", err)
		}
	})

	if !strings.Contains(output, "exceeds the problem set") {
		t.Errorf("Expected over-maximum warning, got: %s", output)
	}
}

func TestBenchmarkModel_ChatTransport(t *testing.T) {
	fOpt := createTestFlagOptions()

	chatCalls := 0
	server := createMockOllamaServer(t, mockServerOptions{
		onChat: func(req api.ChatRequest) {
			chatCalls++
			if len(req.Messages) != 1 || req.Messages[0].Role != "user" {
				t.Errorf("Expected a single user message, got %+v", req.Messages)
			}
		},
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if chatCalls == 0 {
		t.Error("Expected benchmark traffic on /api/chat")
	}
}

func TestBenchmarkModel_PromptUniquePerRequest(t *testing.T) {
	fOpt := createTestFlagOptions()
	epochs := 3
	fOpt.epochs = &epochs

	var receivedContents []string
	server := createMockOllamaServer(t, mockServerOptions{
		onChat: func(req api.ChatRequest) {
			if len(req.Messages) > 0 {
				receivedContents = append(receivedContents, req.Messages[0].Content)
			}
		},
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if len(receivedContents) != 3 {
		t.Fatalf("Expected 3 requests, got %d", len(receivedContents))
	}

	// Every request must carry a unique nonce so prefix caches cannot serve timed epochs
	for i := range receivedContents {
		if !strings.HasPrefix(receivedContents[i], "# -*- coding: utf-8 -*-") {
			t.Errorf("Expected nonce prefix on request %d, got: %.50s...", i, receivedContents[i])
		}
		for j := i + 1; j < len(receivedContents); j++ {
			if receivedContents[i] == receivedContents[j] {
				t.Errorf("Expected unique prompts for requests %d and %d", i, j)
			}
		}
		// ...while the measured workload stays identical
		if !strings.HasSuffix(receivedContents[i], "test prompt") {
			t.Errorf("Expected identical workload body across requests, got: %.50s", receivedContents[i])
		}
	}
}

func TestBenchmarkModel_ShortResponseRetry(t *testing.T) {
	fOpt := createTestFlagOptions()
	maxTokens := 100
	fOpt.maxTokens = &maxTokens

	chatCallCount := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")

		switch r.URL.Path {
		case "/api/chat":
			var req api.ChatRequest
			body, _ := io.ReadAll(r.Body)
			json.Unmarshal(body, &req)

			chatCallCount++

			// First 3 attempts return short responses, 4th returns full
			evalCount := 20
			if chatCallCount == 4 {
				evalCount = 100
			}

			writeJSON(w, api.ChatResponse{
				Model:   "test-model",
				Message: api.Message{Role: "assistant", Content: "response"},
				Done:    true,
				Metrics: api.Metrics{
					PromptEvalCount:    10,
					PromptEvalDuration: 100 * time.Millisecond,
					EvalCount:          evalCount,
					EvalDuration:       500 * time.Millisecond,
					TotalDuration:      600 * time.Millisecond,
					LoadDuration:       50 * time.Millisecond,
				},
			})

		case "/api/generate":
			writeJSON(w, api.GenerateResponse{Done: true})
		case "/api/show":
			json.NewEncoder(w).Encode(api.ShowResponse{})
		case "/api/ps":
			json.NewEncoder(w).Encode(api.ProcessResponse{})
		}
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	// 1 epoch: 3 short retries + 1 successful = 4 chat calls
	if chatCallCount != 4 {
		t.Errorf("Expected 4 chat calls (3 retries + 1 success), got %d", chatCallCount)
	}
}

func TestBenchmarkModel_ShortResponseWarning(t *testing.T) {
	fOpt := createTestFlagOptions()
	maxTokens := 100
	fOpt.maxTokens = &maxTokens

	// Always return short responses to trigger the warning
	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: []api.ChatResponse{
			{
				Model:   "test-model",
				Message: api.Message{Role: "assistant", Content: "response"},
				Done:    true,
				Metrics: api.Metrics{
					PromptEvalCount:    10,
					PromptEvalDuration: 100 * time.Millisecond,
					EvalCount:          20, // Always short
					EvalDuration:       500 * time.Millisecond,
					TotalDuration:      600 * time.Millisecond,
					LoadDuration:       50 * time.Millisecond,
				},
			},
		},
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	// Should still produce metrics (uses best attempt)
	if !strings.Contains(output, "BenchmarkModel/name=test-model") {
		t.Errorf("Expected benchmark output even with short responses, got: %s", output)
	}

	// Should warn about short responses
	if !strings.Contains(output, "WARNING") || !strings.Contains(output, "short responses") {
		t.Errorf("Expected warning about short responses, got: %s", output)
	}
}

func TestBenchmarkModel_NoRetryWhenMaxTokensZero(t *testing.T) {
	fOpt := createTestFlagOptions()
	maxTokens := 0
	fOpt.maxTokens = &maxTokens

	chatCallCount := 0
	server := createMockOllamaServer(t, mockServerOptions{
		onChat: func(req api.ChatRequest) { chatCallCount++ },
		chatResponses: []api.ChatResponse{
			{
				Model:   "test-model",
				Message: api.Message{Role: "assistant", Content: "response"},
				Done:    true,
				Metrics: api.Metrics{
					PromptEvalCount:    10,
					PromptEvalDuration: 100 * time.Millisecond,
					EvalCount:          5, // Very short, but maxTokens=0 so no retry
					EvalDuration:       500 * time.Millisecond,
					TotalDuration:      600 * time.Millisecond,
					LoadDuration:       50 * time.Millisecond,
				},
			},
		},
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	// With maxTokens=0, no retries should happen: exactly 1 call for 1 epoch
	if chatCallCount != 1 {
		t.Errorf("Expected 1 chat call (no retries when maxTokens=0), got %d", chatCallCount)
	}
}

func TestBenchmarkModel_CSVFormat(t *testing.T) {
	fOpt := createTestFlagOptions()
	format := "csv"
	fOpt.format = &format

	server := createMockOllamaServer(t, mockServerOptions{
		chatResponses: defaultChatResponses(),
	})
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		err := BenchmarkModel(fOpt)
		if err != nil {
			t.Errorf("Expected no error, got %v", err)
		}
	})

	if !strings.Contains(output, "NAME,STEP,COUNT,NS_PER_COUNT,TOKEN_PER_SEC,CACHED_PROMPT_COUNT") {
		t.Errorf("Expected CSV header, got: %s", output)
	}
	if !strings.Contains(output, "test-model,prefill,") {
		t.Errorf("Expected CSV prefill row, got: %s", output)
	}
	if !strings.Contains(output, "test-model,ttft,") {
		t.Errorf("Expected CSV ttft row, got: %s", output)
	}
}

func TestBenchmarkModel_PrefillExcludesCachedTokens(t *testing.T) {
	fOpt := createTestFlagOptions()
	format := "csv"
	fOpt.format = &format
	responses := defaultChatResponses()
	responses[len(responses)-1].Metrics.PromptEvalCachedCount = testIntPtr(4)

	server := createMockOllamaServer(t, mockServerOptions{chatResponses: responses})
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)

	output := captureOutput(func() {
		if err := BenchmarkModel(fOpt); err != nil {
			t.Errorf("BenchmarkModel: %v", err)
		}
	})
	wantPrefix := fmt.Sprintf("test-model,prefill,%d,", responses[len(responses)-1].Metrics.PromptEvalCount-*responses[len(responses)-1].Metrics.PromptEvalCachedCount)
	var prefillRow string
	for row := range strings.SplitSeq(output, "\n") {
		if strings.HasPrefix(row, wantPrefix) {
			prefillRow = row
			break
		}
	}
	if prefillRow == "" || !strings.HasSuffix(prefillRow, ",4") {
		t.Errorf("prefill row did not exclude cached prompt tokens:\n%s", output)
	}
}

// --- Unit tests for helper functions ---

func TestGenerateCodePrompt(t *testing.T) {
	prompt := generateCodePrompt(promptPlan{words: 800}, 0)

	if !strings.HasPrefix(prompt, "# -*- coding: utf-8 -*-\n# checksum: ") {
		t.Errorf("Expected session prefix, got: %.50s...", prompt)
	}
	if !strings.Contains(prompt, "def ") {
		t.Error("Expected HumanEval function signatures in prompt")
	}

	// The word budget covers the problems alone, and repeated best-fit packs to
	// within the smallest problem of it.
	_, body, _ := strings.Cut(prompt, "\n\n\n")
	if got, floor := len(strings.Fields(body)), 800-smallestCodePromptWords(); got > 800 || got <= floor {
		t.Errorf("body packed to %d words, want (%d, 800]", got, floor)
	}
}

func TestPromptNonce(t *testing.T) {
	for _, n := range []int{1, 12, 40} {
		fields := strings.Fields(promptNonce(n))
		if len(fields) != n {
			t.Errorf("promptNonce(%d) produced %d fields, want %d", n, len(fields), n)
		}
		// Single lowercase letters are what cost exactly one token each; any
		// wider unit would make the pad unable to hit the target.
		for _, field := range fields {
			if len(field) != 1 || field[0] < 'a' || field[0] > 'z' {
				t.Errorf("promptNonce(%d) field %q is not a single lowercase letter", n, field)
			}
		}
	}
	first, second := promptNonce(12), promptNonce(12)
	if first == second {
		t.Errorf("Expected a fresh nonce per call to defeat prefix caches, got %q twice", first)
	}
}

func TestGenerateCodePrompt_PadOnlyExtendsHeader(t *testing.T) {
	baseHeader, baseBody, _ := strings.Cut(generateCodePrompt(promptPlan{words: 800}, 0), "\n\n\n")
	padHeader, padBody, _ := strings.Cut(generateCodePrompt(promptPlan{words: 800, pad: 7}, 0), "\n\n\n")

	if baseBody != padBody {
		t.Error("pad changed the coding request; it must only extend the header nonce")
	}
	if got := len(strings.Fields(padHeader)) - len(strings.Fields(baseHeader)); got != 7 {
		t.Errorf("pad added %d header words, want 7", got)
	}
}

func TestGenerateCodePrompt_WholeProblemsOnly(t *testing.T) {
	problems := codePromptProblems(800, 0)
	if len(problems) == 0 {
		t.Fatal("expected at least one window problem")
	}
	seen := make(map[string]bool)
	for _, problem := range problems {
		if seen[problem.TaskID] {
			t.Fatal("prompt repeats a HumanEval problem")
		}
		seen[problem.TaskID] = true
	}
}

func TestGenerateCodePrompt_FullSetCap(t *testing.T) {
	problems := codePromptProblems(1<<20, 0)
	if len(problems) != len(humanEvalProblems()) {
		t.Fatalf("full-set prompt contains %d problems, want %d", len(problems), len(humanEvalProblems()))
	}
	seen := make(map[string]bool)
	for _, problem := range problems {
		if seen[problem.TaskID] {
			t.Fatal("full-set prompt repeats a HumanEval problem")
		}
		seen[problem.TaskID] = true
	}
}

func TestGenerateCodePrompt_TinyTarget(t *testing.T) {
	prompt := generateCodePrompt(promptPlan{words: 10}, 0)
	if !strings.HasPrefix(prompt, "# -*- coding: utf-8 -*-\n# checksum: ") {
		t.Errorf("Expected session prefix even for tiny targets, got: %.50s...", prompt)
	}
	if strings.Contains(prompt, "def ") {
		t.Error("Expected header-only prompt when no problem fits a tiny budget")
	}
}

func TestCodePromptBody_Deterministic(t *testing.T) {
	first, second := codePromptBody(800, 0), codePromptBody(800, 0)
	if first != second {
		t.Error("Expected identical bodies for identical inputs")
	}
}

func TestCodePromptBody_VariationsPreserveProblemSet(t *testing.T) {
	reference := codePromptBody(800, 0)
	want := codePromptProblems(800, 0)
	wantSet := make(map[string]bool)
	for _, problem := range want {
		wantSet[problem.TaskID] = true
	}
	seenPrompts := make(map[string]bool)
	for i := range 6 {
		prompt := codePromptBody(800, i)
		if seenPrompts[prompt] {
			t.Errorf("variation %d reused a prompt", i)
		}
		seenPrompts[prompt] = true

		problems := codePromptProblems(800, i)
		if len(problems) != len(wantSet) {
			t.Errorf("variation %d contains %d problems, want %d", i, len(problems), len(wantSet))
		}
		seen := make(map[string]bool)
		for _, problem := range problems {
			if !wantSet[problem.TaskID] {
				t.Errorf("variation %d changed the calibrated problem set", i)
			}
			if seen[problem.TaskID] {
				t.Errorf("variation %d repeats problem %s", i, problem.TaskID)
			}
			seen[problem.TaskID] = true
		}
		if got, want := len(strings.Fields(prompt)), len(strings.Fields(reference)); got != want {
			t.Errorf("variation %d contains %d words, want %d", i, got, want)
		}
	}
}

func TestBenchmarkPromptVariation(t *testing.T) {
	const (
		warmups = 2
		epochs  = 3
	)
	seen := make(map[int]bool)
	for epoch := range epochs {
		for attempt := range maxShortResponseRetries + 1 {
			variation := benchmarkPromptVariation(warmups, epochs, epoch, attempt)
			if variation < warmups {
				t.Errorf("benchmarkPromptVariation(%d, %d, %d, %d) = %d, overlaps warmups", warmups, epochs, epoch, attempt, variation)
			}
			if seen[variation] {
				t.Errorf("benchmarkPromptVariation(%d, %d, %d, %d) = %d, already used", warmups, epochs, epoch, attempt, variation)
			}
			seen[variation] = true
		}
	}
}

func TestGenerateCodePrompt_UniquePerRequest(t *testing.T) {
	plan := promptPlan{words: 800}
	first, second := generateCodePrompt(plan, 0), generateCodePrompt(plan, 0)
	if first == second {
		t.Error("Expected a fresh nonce per request to defeat prefix caches")
	}
}

func TestBuildChatRequest(t *testing.T) {
	fOpt := createTestFlagOptions()
	req := buildChatRequest("test-model", fOpt, nil, 0, promptPlan{})

	if req.Model != "test-model" {
		t.Errorf("Expected model 'test-model', got '%s'", req.Model)
	}
	if len(req.Messages) != 1 || req.Messages[0].Role != "user" {
		t.Fatalf("Expected single user message, got %+v", req.Messages)
	}
	if !strings.Contains(req.Messages[0].Content, "test prompt") {
		t.Errorf("Expected message to contain 'test prompt', got '%s'", req.Messages[0].Content)
	}
	if !strings.HasPrefix(req.Messages[0].Content, "# -*- coding: utf-8 -*-\n# checksum: ") {
		t.Errorf("Expected nonce prefix, got: %.50s...", req.Messages[0].Content)
	}
}

func TestBuildChatRequest_WithPromptTokens(t *testing.T) {
	fOpt := createTestFlagOptions()
	promptTokens := 2000
	fOpt.promptTokens = &promptTokens

	req := buildChatRequest("test-model", fOpt, nil, 0, promptPlan{words: 1500})
	content := req.Messages[0].Content

	if strings.Contains(content, "test prompt") {
		t.Error("Expected generated prompt when promptTokens is set")
	}
	if !strings.HasPrefix(content, "# -*- coding: utf-8 -*-") {
		t.Errorf("Expected code prompt, got: %.50s...", content)
	}
}

func TestBuildChatRequest_WithImage(t *testing.T) {
	fOpt := createTestFlagOptions()
	imgData := api.ImageData([]byte("fake image"))

	req := buildChatRequest("test-model", fOpt, imgData, 0, promptPlan{})
	if len(req.Messages[0].Images) != 1 {
		t.Errorf("Expected 1 image, got %d", len(req.Messages[0].Images))
	}
}

func TestBuildChatRequest_VariesByAttempt(t *testing.T) {
	fOpt := createTestFlagOptions()
	promptTokens := 2000
	fOpt.promptTokens = &promptTokens

	plan := promptPlan{words: 1500}
	_, body0, _ := strings.Cut(buildChatRequest("test-model", fOpt, nil, 0, plan).Messages[0].Content, "\n\n\n")
	_, body1, _ := strings.Cut(buildChatRequest("test-model", fOpt, nil, 1, plan).Messages[0].Content, "\n\n\n")

	if body0 == body1 {
		t.Error("Expected different prompts for different attempts")
	}
}

func TestOpenAIGenerateStreamValidation(t *testing.T) {
	for _, tc := range []struct {
		name, stream, wantError string
		wantTokens              int
	}{
		{"stream error", "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5}}\n\ndata: {\"error\":{\"message\":\"runner failed\"}}\n\ndata: [DONE]\n", "runner failed", 0},
		{"malformed event", "data: not-json\n\ndata: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5}}\n\ndata: [DONE]\n", "decode response", 0},
		{"missing usage", "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: [DONE]\n", "", 1},
		{"missing count", "data: {\"usage\":{\"prompt_tokens\":12}}\n\ndata: [DONE]\n", "usage", 0},
		{"unfinished", "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5}}\n", "incomplete", 0},
		{"negative count", "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":-1}}\n\ndata: [DONE]\n", "usage", 0},
		{"zero count", "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":0}}\n\ndata: [DONE]\n", "", 0},
		{"large frame", "data: {\"choices\":[{\"delta\":{\"content\":\"" + strings.Repeat("x", 70<<10) + "\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5}}\n\ndata: [DONE]\n", "", 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, tc.stream)
			}))
			t.Cleanup(server.Close)
			m, err := openaiGenerate(t.Context(), server.URL, "", "test-model", createTestFlagOptions(), 0, promptPlan{}, nil)
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("error = %v, want %q", err, tc.wantError)
				}
				return
			}
			if err != nil || m.CompletionTokens != tc.wantTokens {
				t.Fatalf("metrics=%+v error=%v", m, err)
			}
		})
	}
}

func TestOpenAIGenerateFinishReason(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"},\"finish_reason\":\"length\"}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5}}\n\ndata: [DONE]")
	}))
	t.Cleanup(server.Close)
	m, err := openaiGenerate(t.Context(), server.URL, "", "test-model", createTestFlagOptions(), 0, promptPlan{}, nil)
	if err != nil || m.FinishReason != "length" || m.TTFT <= 0 {
		t.Fatalf("metrics=%+v error=%v", m, err)
	}
}

func TestOpenAIGenerateReadFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Length", "10000")
		fmt.Fprintln(w, `data: {"usage":{"prompt_tokens":12,"completion_tokens":5}}`)
	}))
	t.Cleanup(server.Close)
	if _, err := openaiGenerate(t.Context(), server.URL, "", "test-model", createTestFlagOptions(), 0, promptPlan{}, nil); err == nil {
		t.Fatal("truncated HTTP body was accepted")
	}
}

func TestOpenAIGenerate(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("path = %q, want /v1/chat/completions", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer secret" {
			t.Errorf("Authorization = %q, want Bearer secret", got)
		}

		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if got := body["stream"]; got != true {
			t.Errorf("stream = %v, want true", got)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":2}},"timings":{"cache_n":2,"prompt_n":10,"prompt_ms":20,"predicted_n":5,"predicted_ms":50}}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()

	fOpt := createTestFlagOptions()
	metrics, err := openaiGenerate(t.Context(), server.URL+"/v1", "secret", "test-model", fOpt, 0, promptPlan{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if metrics.PromptTokens != 12 || metrics.CompletionTokens != 5 {
		t.Errorf("usage = (%d, %d), want (12, 5)", metrics.PromptTokens, metrics.CompletionTokens)
	}
	if !metrics.HasTimings || metrics.ServerPromptTokens != 10 || metrics.ServerPredictedTokens != 5 {
		t.Errorf("server timings = %+v", metrics)
	}
	if !metrics.HasCachedTokens || metrics.CachedTokens != 2 {
		t.Errorf("cached tokens = (%d, %t), want (2, true)", metrics.CachedTokens, metrics.HasCachedTokens)
	}
}

func TestOpenAICacheTelemetry(t *testing.T) {
	const timings = `{"prompt_n":12,"prompt_ms":24,"predicted_n":50,"predicted_ms":100}`
	const usageCache = `{"cached_tokens":2}`
	for _, tc := range []struct {
		name, details, timings, metrics string
		want                            *int
	}{
		{name: "absent"},
		{name: "empty usage details", details: `{}`},
		{name: "null usage details", details: `null`},
		{name: "null usage counter", details: `{"cached_tokens":null}`},
		{name: "zero usage counter", details: `{"cached_tokens":0}`, want: testIntPtr(0)},
		{name: "positive usage counter", details: usageCache, want: testIntPtr(2)},
		{name: "empty timings", timings: `{}`},
		{name: "null timings", timings: `null`},
		{name: "absent timings counter", timings: timings},
		{name: "null timings counter", timings: `{"cache_n":null}`},
		{name: "zero timings counter", timings: `{"cache_n":0}`, want: testIntPtr(0)},
		{name: "positive timings counter", timings: `{"cache_n":3}`, want: testIntPtr(3)},
		{name: "empty metrics", metrics: `{}`},
		{name: "null metrics", metrics: `null`},
		{name: "absent metrics cache", metrics: `{"request_latency":{}}`},
		{name: "empty metrics cache", metrics: `{"request_latency":{},"cache":{}}`},
		{name: "null metrics cache", metrics: `{"request_latency":{},"cache":null}`},
		{name: "null metrics counter", metrics: `{"request_latency":{},"cache":{"matched_tokens":null}}`},
		{name: "zero metrics counter", metrics: `{"request_latency":{},"cache":{"matched_tokens":0}}`, want: testIntPtr(0)},
		{name: "positive metrics counter", metrics: `{"request_latency":{},"cache":{"matched_tokens":4}}`, want: testIntPtr(4)},
		{name: "usage with empty timings", details: usageCache, timings: `{}`, want: testIntPtr(2)},
		{name: "usage with null timings", details: usageCache, timings: `null`, want: testIntPtr(2)},
		{name: "usage with absent timings counter", details: usageCache, timings: timings, want: testIntPtr(2)},
		{name: "usage with null timings counter", details: usageCache, timings: `{"cache_n":null}`, want: testIntPtr(2)},
		{name: "usage with empty metrics cache", details: usageCache, metrics: `{"request_latency":{},"cache":{}}`, want: testIntPtr(2)},
		{name: "usage with null metrics counter", details: usageCache, metrics: `{"request_latency":{},"cache":{"matched_tokens":null}}`, want: testIntPtr(2)},
		{name: "timings zero overrides usage", details: usageCache, timings: `{"cache_n":0}`, want: testIntPtr(0)},
		{name: "timings overrides usage", details: usageCache, timings: `{"cache_n":3}`, want: testIntPtr(3)},
		{name: "metrics zero overrides usage", details: usageCache, metrics: `{"request_latency":{},"cache":{"matched_tokens":0}}`, want: testIntPtr(0)},
		{name: "metrics overrides usage", details: usageCache, metrics: `{"request_latency":{},"cache":{"matched_tokens":4}}`, want: testIntPtr(4)},
		{name: "timings overrides both", details: usageCache, timings: `{"cache_n":3}`, metrics: `{"request_latency":{},"cache":{"matched_tokens":4}}`, want: testIntPtr(3)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			usage := map[string]any{"prompt_tokens": 12, "completion_tokens": 50}
			if tc.details != "" {
				usage["prompt_tokens_details"] = json.RawMessage(tc.details)
			}
			chunk := map[string]any{"usage": usage}
			if tc.timings != "" {
				chunk["timings"] = json.RawMessage(tc.timings)
			}
			if tc.metrics != "" {
				chunk["metrics"] = json.RawMessage(tc.metrics)
			}
			data, err := json.Marshal(chunk)
			if err != nil {
				t.Fatal(err)
			}
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n", data)
			}))
			t.Cleanup(server.Close)
			opts := createTestFlagOptions()
			*opts.openaiURL = server.URL
			t.Run("adapter", func(t *testing.T) {
				m, err := openaiGenerate(t.Context(), server.URL, "", "model", opts, 0, promptPlan{}, nil)
				if err != nil {
					t.Fatal(err)
				}
				if m.HasCachedTokens != (tc.want != nil) {
					t.Errorf("HasCachedTokens=%t, want %t", m.HasCachedTokens, tc.want != nil)
				}
				if tc.want != nil && m.CachedTokens != *tc.want {
					t.Errorf("CachedTokens=%d, want %d", m.CachedTokens, *tc.want)
				}
			})
			t.Run("summary", func(t *testing.T) {
				var out bytes.Buffer
				diagnostics := captureOutput(func() {
					if err := benchmarkOpenAI(opts, []string{"model"}, &out); err != nil {
						t.Error(err)
					}
				})
				var want any
				count := float64(0)
				if tc.want != nil {
					want, count = float64(*tc.want), 1
				}
				assertReportFields(t, reportSummary(t, diagnostics), map[string]any{
					"complete": true, "attempts": float64(1), "successful_attempts": float64(1),
					"cached_prompt_tokens": want, "cache_samples": count,
					"prompt_tokens": float64(12), "output_tokens": float64(50),
				})
			})
		})
	}
}

func TestOpenAIGenerateSplashMetrics(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5},"metrics":{"prefill":{"tokens":10},"decode":{"tokens":4},"request_latency":{"start_to_first_token_ms":20,"first_token_to_done_ms":40},"cache":{"matched_tokens":2}}}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()

	fOpt := createTestFlagOptions()
	metrics, err := openaiGenerate(t.Context(), server.URL, "", "test-model", fOpt, 0, promptPlan{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !metrics.HasTimings || metrics.ServerPromptTokens != 10 || metrics.ServerPromptMS != 20 {
		t.Errorf("Splash prompt metrics = %+v", metrics)
	}
	if metrics.ServerPredictedTokens != 4 || metrics.ServerPredictedMS != 40 {
		t.Errorf("Splash generation metrics = %+v", metrics)
	}
	if !metrics.HasCachedTokens || metrics.CachedTokens != 2 {
		t.Errorf("Splash cache metrics = %+v", metrics)
	}
}

func TestOpenAIGenerateUsageOnly(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5}}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()

	fOpt := createTestFlagOptions()
	metrics, err := openaiGenerate(t.Context(), server.URL, "", "test-model", fOpt, 0, promptPlan{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if metrics.PromptTokens != 12 || metrics.CompletionTokens != 5 {
		t.Errorf("usage = (%d, %d), want (12, 5)", metrics.PromptTokens, metrics.CompletionTokens)
	}
	if metrics.HasTimings {
		t.Errorf("standards-only response unexpectedly has server timings: %+v", metrics)
	}
}

func TestBenchmarkOpenAI(t *testing.T) {
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if got := body["keep_alive"]; got != float64(0) {
			t.Errorf("keep_alive = %v, want 0", got)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hello"}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":50},"timings":{"prompt_n":12,"prompt_ms":24,"predicted_n":50,"predicted_ms":100}}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()

	fOpt := createTestFlagOptions()
	openaiURL := server.URL
	fOpt.openaiURL = &openaiURL
	var out bytes.Buffer
	if err := benchmarkOpenAI(fOpt, []string{"test-model"}, &out); err != nil {
		t.Fatal(err)
	}
	if requests != 1 {
		t.Fatalf("requests = %d, want 1", requests)
	}
	for _, want := range []string{"Model: test-model", "step=prefill", "step=generate", "step=generate_server"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("output missing %q:\n%s", want, out.String())
		}
	}
}

func TestBenchmarkOpenAIMissingUsage(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"hel"}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"lo"}}]}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()

	opts := createTestFlagOptions()
	*opts.openaiURL = server.URL
	*opts.format = "csv"
	*opts.retries = 0
	output := captureOutput(func() {
		if err := BenchmarkModel(opts); err != nil {
			t.Errorf("missing usage stopped benchmark: %v", err)
		}
	})
	if calls.Load() != 1 {
		t.Errorf("requests=%d, want 1", calls.Load())
	}
	if !strings.Contains(output, "test-model,generate,2,") {
		t.Errorf("missing chunk-count fallback: %s", output)
	}
	if !strings.Contains(output, `"output_tokens":2`) || !strings.Contains(output, `"complete":true`) {
		t.Errorf("missing usage fallback summary: %s", output)
	}
}

func TestBenchmarkOpenAICalibrationFailureBeforeOutput(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":1}}`)
		fmt.Fprintln(w)
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer server.Close()

	fOpt := createTestFlagOptions()
	openaiURL := server.URL
	promptTokens := 100
	fOpt.openaiURL = &openaiURL
	fOpt.promptTokens = &promptTokens
	var out bytes.Buffer
	if err := benchmarkOpenAI(fOpt, []string{"test-model"}, &out); err == nil {
		t.Fatal("benchmarkOpenAI() succeeded, want calibration error")
	}
	if out.Len() != 0 {
		t.Errorf("output before calibration failure = %q, want empty", out.String())
	}
}

func TestOutputMetrics_Benchstat(t *testing.T) {
	var buf bytes.Buffer
	metrics := []Metrics{
		{Model: "m1", Step: "prefill", Count: 10, CachedPromptCount: testIntPtr(4), Duration: 100 * time.Millisecond},
		{Model: "m1", Step: "generate", Count: 50, Duration: 500 * time.Millisecond},
		{Model: "m1", Step: "ttft", Count: 1, Duration: 50 * time.Millisecond},
		{Model: "m1", Step: "load", Count: 1, Duration: 50 * time.Millisecond},
		{Model: "m1", Step: "total", Count: 1, Duration: 600 * time.Millisecond},
	}

	OutputMetrics(&buf, "benchstat", metrics, false)
	output := buf.String()

	if !strings.Contains(output, "step=prefill") {
		t.Errorf("Expected prefill in output, got: %s", output)
	}
	if !strings.Contains(output, "token/sec") {
		t.Errorf("Expected token/sec in output, got: %s", output)
	}
	if !strings.Contains(output, "ns/token") {
		t.Errorf("Expected ns/token in output, got: %s", output)
	}
	if !strings.Contains(output, "10 processed-prompt-token 4 cached-prompt-token") {
		t.Errorf("Expected prompt cache counts on prefill line, got: %s", output)
	}
}

func TestOutputMetrics_BenchstatFormat(t *testing.T) {
	var buf bytes.Buffer
	metrics := []Metrics{
		{Model: "m1", Step: "prefill", Count: 10, Duration: 100 * time.Millisecond},
	}

	OutputMetrics(&buf, "benchstat", metrics, false)
	output := buf.String()

	// Verify benchstat format: BenchmarkModel/name=m1/step=prefill 1 <ns/token> ns/token <tokens/sec> token/sec
	if !strings.Contains(output, "BenchmarkModel/name=m1/step=prefill 1") {
		t.Errorf("Expected benchstat format, got: %s", output)
	}
	if !strings.Contains(output, "10000000.00 ns/token") {
		t.Errorf("Expected correct ns/token value, got: %s", output)
	}
	if !strings.Contains(output, "100.00 token/sec") {
		t.Errorf("Expected correct token/sec value, got: %s", output)
	}
	if strings.Contains(output, "cached-prompt-token") {
		t.Errorf("unexpected cached prompt count when unavailable: %s", output)
	}
}

func TestOutputMetrics_CachedPromptAvailability(t *testing.T) {
	tests := []struct {
		name  string
		count *int
		want  string
	}{
		{name: "unavailable", want: "m1,prefill,10,10000000.00,100.00,"},
		{name: "zero", count: testIntPtr(0), want: "m1,prefill,10,10000000.00,100.00,0"},
		{name: "positive", count: testIntPtr(4), want: "m1,prefill,10,10000000.00,100.00,4"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var buf bytes.Buffer
			OutputMetrics(&buf, "csv", []Metrics{{
				Model:             "m1",
				Step:              "prefill",
				Count:             10,
				CachedPromptCount: tt.count,
				Duration:          100 * time.Millisecond,
			}}, false)
			if got := strings.TrimSpace(buf.String()); got != tt.want {
				t.Errorf("output = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestOutputModelInfo(t *testing.T) {
	var buf bytes.Buffer
	info := ModelInfo{
		Name:              "test-model",
		ParameterSize:     "7B",
		QuantizationLevel: "Q4_0",
		Family:            "llama",
		SizeBytes:         4000000000,
		VRAMBytes:         3800000000,
		NumCtx:            8192,
	}

	outputModelInfo(&buf, "benchstat", info)
	output := buf.String()

	if !strings.Contains(output, "test-model") {
		t.Errorf("Expected model name in output, got: %s", output)
	}
	if !strings.Contains(output, "7B") {
		t.Errorf("Expected parameter size in output, got: %s", output)
	}
	if !strings.Contains(output, "Size: 4000000000") {
		t.Errorf("Expected memory size in output, got: %s", output)
	}
	if !strings.Contains(output, "VRAM: 3800000000") {
		t.Errorf("Expected VRAM in output, got: %s", output)
	}
	if !strings.Contains(output, "NumCtx: 8192") {
		t.Errorf("Expected context length in output, got: %s", output)
	}
}

func TestOutputModelInfo_Unknown(t *testing.T) {
	var buf bytes.Buffer
	info := ModelInfo{Name: "test-model"}

	outputModelInfo(&buf, "benchstat", info)
	output := buf.String()

	if !strings.Contains(output, "unknown") {
		t.Errorf("Expected 'unknown' for missing fields, got: %s", output)
	}
}

func TestFetchMemoryUsage_PrefixMatch(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/api/ps" {
			json.NewEncoder(w).Encode(api.ProcessResponse{
				Models: []api.ProcessModelResponse{
					{
						Name:     "gemma3:27b-it-qat",
						Model:    "gemma3:27b-it-qat",
						Size:     21634043438,
						SizeVRAM: 21634043438,
					},
				},
			})
		}
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	client, err := api.ClientFromEnvironment()
	if err != nil {
		t.Fatalf("Failed to create client: %v", err)
	}

	size, vram := fetchMemoryUsage(t.Context(), client, "gemma3:27b")

	if size != 21634043438 {
		t.Errorf("Expected size 21634043438, got %d", size)
	}
	if vram != 21634043438 {
		t.Errorf("Expected VRAM 21634043438, got %d", vram)
	}
}

func TestFetchMemoryUsage_CPUSpill(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/api/ps" {
			json.NewEncoder(w).Encode(api.ProcessResponse{
				Models: []api.ProcessModelResponse{
					{
						Name:     "qwen3-coder:30b-a3b-q4_K_M",
						Model:    "qwen3-coder:30b-a3b-q4_K_M",
						Size:     22000000000,
						SizeVRAM: 18000000000, // 4GB spilled to CPU
					},
				},
			})
		}
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	client, err := api.ClientFromEnvironment()
	if err != nil {
		t.Fatalf("Failed to create client: %v", err)
	}

	size, vram := fetchMemoryUsage(t.Context(), client, "qwen3-coder:30b-a3b-q4_K_M")

	if size != 22000000000 {
		t.Errorf("Expected total size 22000000000, got %d", size)
	}
	if vram != 18000000000 {
		t.Errorf("Expected VRAM 18000000000, got %d", vram)
	}
}

func TestOutputFormatHeader(t *testing.T) {
	tests := []struct {
		format   string
		verbose  bool
		contains []string
	}{
		{"csv", false, []string{"NAME,STEP,COUNT,NS_PER_COUNT,TOKEN_PER_SEC,CACHED_PROMPT_COUNT"}},
		{"benchstat", true, []string{"goos:", "goarch:"}},
		{"benchstat", false, []string{}},
	}

	for _, tt := range tests {
		t.Run(tt.format, func(t *testing.T) {
			var buf bytes.Buffer
			outputFormatHeader(&buf, tt.format, tt.verbose)
			output := buf.String()

			for _, expected := range tt.contains {
				if !strings.Contains(output, expected) {
					t.Errorf("Expected output to contain %q, got: %s", expected, output)
				}
			}
		})
	}
}
