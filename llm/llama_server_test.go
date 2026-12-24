package llm

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

func TestLlamaServerHealthParsing(t *testing.T) {
	tests := []struct {
		name       string
		body       string
		statusCode int
		wantStatus ServerStatus
		wantErr    bool
	}{
		{
			name:       "ready",
			body:       `{"status":"ok"}`,
			statusCode: 200,
			wantStatus: ServerStatusReady,
		},
		{
			name:       "loading",
			body:       `{"status":"loading model"}`,
			statusCode: 503,
			wantStatus: ServerStatusLoadingModel,
		},
		{
			name:       "loading error envelope",
			body:       `{"error":{"message":"Loading model","type":"unavailable_error","code":503}}`,
			statusCode: 503,
			wantStatus: ServerStatusLoadingModel,
		},
		{
			name:       "no slots",
			body:       `{"status":"no slot available"}`,
			statusCode: 503,
			wantStatus: ServerStatusNoSlotsAvailable,
		},
		{
			name:       "error status",
			body:       `{"status":"error","message":"out of memory"}`,
			statusCode: 500,
			wantStatus: ServerStatusError,
			wantErr:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/health" {
					t.Errorf("unexpected path: %s", r.URL.Path)
				}
				w.WriteHeader(tt.statusCode)
				fmt.Fprint(w, tt.body)
			}))
			defer srv.Close()

			// Parse the port from the test server
			parts := strings.Split(srv.URL, ":")
			port := parts[len(parts)-1]
			var portInt int
			fmt.Sscanf(port, "%d", &portInt)

			runner := &llamaServerRunner{
				port: portInt,
				cmd:  fakeRunningCmd(),
			}

			status, err := runner.getServerStatus(t.Context())
			if tt.wantErr && err == nil {
				t.Error("expected error, got nil")
			}
			if !tt.wantErr && err != nil {
				t.Errorf("unexpected error: %v", err)
			}
			if status != tt.wantStatus {
				t.Errorf("status = %v, want %v", status, tt.wantStatus)
			}
		})
	}
}

func TestBoundedNumPredict(t *testing.T) {
	tests := []struct {
		name       string
		numPredict int
		numCtx     int
		want       int
	}{
		{name: "open ended gets finite budget", numPredict: -1, numCtx: 2048, want: 20480},
		{name: "explicit under limit preserved", numPredict: 100, numCtx: 2048, want: 100},
		{name: "explicit over limit capped", numPredict: 30000, numCtx: 2048, want: 20480},
		{name: "unknown context unchanged", numPredict: -1, numCtx: 0, want: -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := boundedNumPredict(tt.numPredict, tt.numCtx); got != tt.want {
				t.Fatalf("boundedNumPredict(%d, %d) = %d, want %d", tt.numPredict, tt.numCtx, got, tt.want)
			}
		})
	}
}

func TestContextShiftPromptLimit(t *testing.T) {
	tests := []struct {
		name    string
		numCtx  int
		numKeep int
		want    int
	}{
		{name: "small context reserves half after keep", numCtx: 8, numKeep: 3, want: 6},
		{name: "issue 16618 context preserves generation headroom", numCtx: 4096, numKeep: 4, want: 2050},
		{name: "issue 16618 with implicit BOS keep", numCtx: 4096, numKeep: 5, want: 2051},
		{name: "keep is clamped below context", numCtx: 8, numKeep: 99, want: 7},
		{name: "negative keep is treated as zero", numCtx: 8, numKeep: -1, want: 4},
		{name: "invalid context has no prompt budget", numCtx: 1, numKeep: 0, want: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := contextShiftPromptLimit(tt.numCtx, tt.numKeep); got != tt.want {
				t.Fatalf("contextShiftPromptLimit(%d, %d) = %d, want %d", tt.numCtx, tt.numKeep, got, tt.want)
			}
		})
	}
}

func TestLlamaServerCompletionSSEParsing(t *testing.T) {
	// Simulate llama-server SSE streaming response
	sseLines := []string{
		`data: {"content":"Hello","stop":false,"error":null,"timings":{"cache_n":2,"prompt_n":3,"prompt_ms":10.5,"predicted_n":1,"predicted_ms":9.1}}`,
		``,
		`:`,
		`data: {"content":" world","stop":false,"timings":{"cache_n":2,"prompt_n":3,"prompt_ms":10.5,"predicted_n":2,"predicted_ms":20.3}}`,
		``,
		`:`,
		`data: {"content":"","stop":true,"stop_type":"eos","timings":{"cache_n":2,"prompt_n":3,"prompt_ms":10.5,"predicted_n":2,"predicted_ms":20.3}}`,
		``,
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		if r.URL.Path != "/completion" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}

		// Verify request body is valid
		var reqBody llamaServerCompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
			t.Errorf("invalid request body: %v", err)
			return
		}
		if reqBody.Prompt != "test prompt" {
			t.Errorf("prompt = %q, want %q", reqBody.Prompt, "test prompt")
		}
		if !reqBody.Stream {
			t.Error("stream should be true")
		}

		w.Header().Set("Content-Type", "text/event-stream")
		for _, line := range sseLines {
			fmt.Fprintln(w, line)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	var responses []CompletionResponse
	opts := api.DefaultOptions()
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "test prompt",
		Options: &opts,
	}, func(cr CompletionResponse) {
		responses = append(responses, cr)
	})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	if len(responses) != 3 {
		t.Fatalf("got %d responses, want 3", len(responses))
	}

	// First token
	if responses[0].Content != "Hello" {
		t.Errorf("response[0].Content = %q, want %q", responses[0].Content, "Hello")
	}
	if responses[0].Done {
		t.Error("response[0] should not be done")
	}

	// Second token
	if responses[1].Content != " world" {
		t.Errorf("response[1].Content = %q, want %q", responses[1].Content, " world")
	}

	// Final response
	if !responses[2].Done {
		t.Error("response[2] should be done")
	}
	if responses[2].DoneReason != DoneReasonStop {
		t.Errorf("DoneReason = %v, want %v", responses[2].DoneReason, DoneReasonStop)
	}
	if responses[2].PromptEvalCount != 5 {
		t.Errorf("PromptEvalCount = %d, want 5", responses[2].PromptEvalCount)
	}
	if got := responses[2].PromptEvalCachedCount; got == nil || *got != 2 {
		t.Errorf("PromptEvalCachedCount = %v, want 2", got)
	}
	if responses[2].EvalCount != 2 {
		t.Errorf("EvalCount = %d, want 2", responses[2].EvalCount)
	}
}

func TestLlamaServerStreamFailure(t *testing.T) {
	streams := []struct {
		name  string
		path  string
		chunk string
	}{
		{"completion", "/completion", `{"content":"partial","stop":false}`},
		{"chat", "/v1/chat/completions", `{"choices":[{"delta":{"content":"partial"}}]}`},
	}
	cases := []struct {
		name    string
		event   string
		wantErr string
		cancel  bool
	}{
		{"compute failure", `{"error":{"message":"Compute error."}}`, "Compute error.", false},
		{"string error", `{"error":"grammar stack is empty"}`, "grammar stack is empty", false},
		{"missing final chunk", "", "llama-server stream ended without a final response", false},
		{"canceled between events", "", "", true},
	}

	for _, stream := range streams {
		for _, tc := range cases {
			t.Run(stream.name+"/"+tc.name, func(t *testing.T) {
				streamFinished := make(chan struct{})
				mux := http.NewServeMux()
				mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
					fmt.Fprint(w, `{"status":"ok"}`)
				})
				mux.HandleFunc(stream.path, func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					if tc.cancel {
						// Leave the separator pending so the next Scan must read the body.
						fmt.Fprintf(w, "data: %s\n", stream.chunk)
						w.(http.Flusher).Flush()
						<-streamFinished
						return
					}
					fmt.Fprintf(w, "data: %s\n\n", stream.chunk)
					if tc.event != "" {
						fmt.Fprintf(w, "data: %s\n\n", tc.event)
					}
				})
				srv := httptest.NewServer(mux)
				defer srv.Close()
				defer close(streamFinished)
				ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
				defer cancel()

				status := &StatusWriter{}
				status.SetLastError("out of memory")
				runner := &llamaServerRunner{
					port:    srv.Listener.Addr().(*net.TCPAddr).Port,
					cmd:     fakeRunningCmd(),
					sem:     semaphore.NewWeighted(1),
					status:  status,
					options: api.Options{Runner: api.Runner{NumCtx: 2048}},
				}

				var content []string
				var done bool
				collect := func(text string, final bool) {
					content = append(content, text)
					done = done || final
					if tc.cancel {
						cancel()
					}
				}
				var err error
				if stream.name == "completion" {
					err = runner.Completion(ctx, CompletionRequest{Prompt: "test"}, func(cr CompletionResponse) {
						collect(cr.Content, cr.Done)
					})
				} else {
					err = runner.Chat(ctx, ChatRequest{
						Messages: []api.Message{{Role: "user", Content: "test"}},
					}, func(cr ChatResponse) {
						collect(cr.Message.Content, cr.Done)
					})
				}
				wantErr := tc.wantErr
				if tc.event != "" {
					wantErr = "llama-server " + stream.name + " error: " + wantErr
				}
				if tc.cancel {
					if !errors.Is(err, context.Canceled) {
						t.Fatalf("error = %v, want context.Canceled", err)
					}
				} else if err == nil || err.Error() != wantErr {
					t.Fatalf("error = %v, want %q", err, wantErr)
				}
				if done || !slices.Equal(content, []string{"partial"}) {
					t.Fatalf("content = %q, done = %t; want partial output without a final callback", content, done)
				}
			})
		}
	}
}

func TestLlamaServerCompletionPromptEvalCountIncludesCache(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/completion":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"","stop":true,"stop_type":"eos","timings":{"cache_n":12,"prompt_n":5,"prompt_ms":10,"predicted_n":2,"predicted_ms":20}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	var responses []CompletionResponse
	opts := api.DefaultOptions()
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "test prompt",
		Options: &opts,
	}, func(cr CompletionResponse) {
		responses = append(responses, cr)
	})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}
	if len(responses) != 1 {
		t.Fatalf("got %d responses, want 1", len(responses))
	}
	if responses[0].PromptEvalCount != 17 {
		t.Errorf("PromptEvalCount = %d, want 17", responses[0].PromptEvalCount)
	}
	if got := responses[0].PromptEvalCachedCount; got == nil || *got != 12 {
		t.Errorf("PromptEvalCachedCount = %v, want 12", got)
	}
	if responses[0].PromptEvalDuration != 10*time.Millisecond {
		t.Errorf("PromptEvalDuration = %s, want 10ms", responses[0].PromptEvalDuration)
	}
}

func TestLlamaServerChatPromptEvalCountIncludesCache(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"Hello"}}]}`)
			fmt.Fprintln(w, `:`)
			fmt.Fprintln(w, `data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":12,"prompt_n":5,"prompt_ms":10,"predicted_n":2,"predicted_ms":20}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	var responses []ChatResponse
	opts := api.DefaultOptions()
	err := runner.Chat(t.Context(), ChatRequest{
		Messages: []api.Message{{Role: "user", Content: "test prompt"}},
		Options:  &opts,
	}, func(cr ChatResponse) {
		responses = append(responses, cr)
	})
	if err != nil {
		t.Fatalf("Chat error: %v", err)
	}
	if len(responses) != 2 {
		t.Fatalf("got %d responses, want 2", len(responses))
	}
	if responses[1].PromptEvalCount != 17 {
		t.Errorf("PromptEvalCount = %d, want 17", responses[1].PromptEvalCount)
	}
	if got := responses[1].PromptEvalCachedCount; got == nil || *got != 12 {
		t.Errorf("PromptEvalCachedCount = %v, want 12", got)
	}
	if responses[1].PromptEvalDuration != 10*time.Millisecond {
		t.Errorf("PromptEvalDuration = %s, want 10ms", responses[1].PromptEvalDuration)
	}
}

func TestLlamaServerStreamsHandleLargeSSELines(t *testing.T) {
	tests := []struct {
		name       string
		chat       bool
		payloadLen int
		wantErr    bool
	}{
		{name: "completion over old scanner limit", payloadLen: 512*1024 + 1024},
		{name: "completion over bounded limit", payloadLen: llamaServerStreamMaxBufferSize + 1, wantErr: true},
		{name: "chat over old scanner limit", chat: true, payloadLen: 512*1024 + 1024},
		{name: "chat over bounded limit", chat: true, payloadLen: llamaServerStreamMaxBufferSize + 1, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			payload := strings.Repeat("x", tt.payloadLen)
			path := "/completion"
			if tt.chat {
				path = "/v1/chat/completions"
			}

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/health":
					fmt.Fprint(w, `{"status":"ok"}`)
				case path:
					w.Header().Set("Content-Type", "text/event-stream")
					writeLargeLlamaServerEvent(t, w, tt.chat, payload)
					if !tt.wantErr {
						if tt.chat {
							fmt.Fprintln(w, `data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`)
						} else {
							fmt.Fprintln(w, `data: {"content":"","stop":true}`)
						}
					}
				default:
					t.Errorf("unexpected path: %s", r.URL.Path)
				}
			}))
			defer srv.Close()

			parts := strings.Split(srv.URL, ":")
			var portInt int
			fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

			runner := &llamaServerRunner{
				port:    portInt,
				cmd:     fakeRunningCmd(),
				sem:     semaphore.NewWeighted(1),
				options: api.Options{Runner: api.Runner{NumCtx: 2048}},
			}

			var got string
			opts := api.DefaultOptions()
			var err error
			if tt.chat {
				err = runner.Chat(t.Context(), ChatRequest{
					Messages: []api.Message{{Role: "user", Content: "test prompt"}},
					Options:  &opts,
				}, func(cr ChatResponse) {
					got += cr.Message.Content
				})
			} else {
				err = runner.Completion(t.Context(), CompletionRequest{
					Prompt:  "test prompt",
					Options: &opts,
				}, func(cr CompletionResponse) {
					got += cr.Content
				})
			}

			if tt.wantErr {
				if err == nil {
					t.Fatal("expected oversized stream error")
				}
				if !strings.Contains(err.Error(), "stream event exceeded 8 MB limit") {
					t.Fatalf("expected stream limit error, got %v", err)
				}
				if strings.Contains(err.Error(), "bufio.Scanner") {
					t.Fatalf("expected wrapped stream limit error, got %v", err)
				}
				return
			}

			if err != nil {
				t.Fatal(err)
			}
			if got != payload {
				t.Fatalf("large payload length = %d, want %d", len(got), len(payload))
			}
		})
	}
}

func writeLargeLlamaServerEvent(t *testing.T, w io.Writer, chat bool, payload string) {
	t.Helper()

	fmt.Fprint(w, "data: ")
	var err error
	if chat {
		err = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"delta": map[string]any{"content": payload},
			}},
		})
	} else {
		err = json.NewEncoder(w).Encode(map[string]any{"content": payload, "stop": false})
	}
	if err != nil {
		t.Errorf("encoding large event: %v", err)
	}
}

// repeat_last_n reaches llama-server unchanged, except Ollama's -1 (the whole
// context), which llama-server rejects and so becomes the context size.
func TestLlamaServerForwardsRepeatLastN(t *testing.T) {
	var completionBody map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/completion":
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("reading completion request body: %v", err)
				return
			}
			if err := json.Unmarshal(body, &completionBody); err != nil {
				t.Errorf("invalid completion request body %q: %v", body, err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"","stop":true}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	for _, tt := range []struct{ repeatLastN, want int }{{0, 0}, {64, 64}, {-1, 2048}} {
		t.Run(fmt.Sprint(tt.repeatLastN), func(t *testing.T) {
			opts := api.DefaultOptions()
			opts.RepeatLastN = tt.repeatLastN

			completionBody = nil
			if err := runner.Completion(t.Context(), CompletionRequest{Prompt: "test prompt", Options: &opts}, func(CompletionResponse) {}); err != nil {
				t.Fatalf("Completion error: %v", err)
			}
			if value, ok := completionBody["repeat_last_n"]; !ok || value != float64(tt.want) {
				t.Errorf("completion repeat_last_n = %v (present %v), want %d", value, ok, tt.want)
			}

			chat, err := runner.llamaServerChatRequest(ChatRequest{Options: &opts}, false)
			if err != nil {
				t.Fatal(err)
			}
			if chat["repeat_last_n"] != tt.want {
				t.Errorf("chat repeat_last_n = %v, want %d", chat["repeat_last_n"], tt.want)
			}
		})
	}
}

func TestLlamaServerCompletionRejectsPromptOverContext(t *testing.T) {
	const wantError = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"

	var tokenizeReq struct {
		Content      string `json:"content"`
		AddSpecial   bool   `json:"add_special"`
		ParseSpecial *bool  `json:"parse_special"`
	}

	completionCalled := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/tokenize":
			if err := json.NewDecoder(r.Body).Decode(&tokenizeReq); err != nil {
				t.Errorf("invalid tokenize request body: %v", err)
				return
			}
			fmt.Fprint(w, `{"tokens":[0,1,2,3,4,5,6,7,8,9]}`)
		case "/completion":
			completionCalled = true
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":7,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 8}},
	}

	opts := api.DefaultOptions()
	opts.NumKeep = 3
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:   strings.Repeat("long prompt ", 2),
		Options:  &opts,
		Truncate: true,
	}, func(cr CompletionResponse) {})
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) {
		t.Fatalf("Completion error = %T %v, want api.StatusError", err, err)
	}
	if statusErr.StatusCode != http.StatusBadRequest {
		t.Fatalf("StatusCode = %d, want %d", statusErr.StatusCode, http.StatusBadRequest)
	}
	if statusErr.ErrorMessage != wantError {
		t.Fatalf("ErrorMessage = %q, want %q", statusErr.ErrorMessage, wantError)
	}

	if tokenizeReq.Content != strings.Repeat("long prompt ", 2) {
		t.Fatalf("tokenize content = %q", tokenizeReq.Content)
	}
	if !tokenizeReq.AddSpecial {
		t.Fatal("expected tokenize request to add special tokens")
	}
	if completionCalled {
		t.Fatal("completion endpoint was called")
	}
}

func TestLlamaServerCompletionContextShiftAllowsPromptWithHeadroom(t *testing.T) {
	var capturedReq llamaServerCompletionRequest
	var tokenizeReq struct {
		Content      string `json:"content"`
		AddSpecial   bool   `json:"add_special"`
		ParseSpecial *bool  `json:"parse_special"`
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/tokenize":
			if err := json.NewDecoder(r.Body).Decode(&tokenizeReq); err != nil {
				t.Errorf("invalid tokenize request body: %v", err)
				return
			}
			fmt.Fprint(w, `{"tokens":[0,1,2,3,4,5,6]}`)
		case "/completion":
			if err := json.NewDecoder(r.Body).Decode(&capturedReq); err != nil {
				t.Errorf("invalid completion request body: %v", err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":10,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 8}},
		launch: llamaServerLaunchConfig{
			config: LlamaServerConfig{ContextShift: true},
		},
	}

	opts := api.DefaultOptions()
	opts.NumKeep = 3
	prompt := strings.Repeat("long prompt ", 2)
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:   prompt,
		Options:  &opts,
		Truncate: true,
		Shift:    true,
	}, func(cr CompletionResponse) {})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	if tokenizeReq.Content != prompt {
		t.Fatalf("tokenize content = %q, want %q", tokenizeReq.Content, prompt)
	}
	if !tokenizeReq.AddSpecial {
		t.Fatal("expected tokenize request to add special tokens")
	}
	if capturedReq.Prompt != prompt {
		t.Fatalf("prompt = %q, want %q", capturedReq.Prompt, prompt)
	}
	if capturedReq.NKeep != opts.NumKeep {
		t.Fatalf("n_keep = %d, want %d", capturedReq.NKeep, opts.NumKeep)
	}
}

func TestLlamaServerCompletionContextShiftTruncatesPromptOverContext(t *testing.T) {
	var capturedReq llamaServerCompletionRequest
	var tokenizeReq struct {
		Content      string `json:"content"`
		AddSpecial   bool   `json:"add_special"`
		ParseSpecial *bool  `json:"parse_special"`
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/tokenize":
			if err := json.NewDecoder(r.Body).Decode(&tokenizeReq); err != nil {
				t.Errorf("invalid tokenize request body: %v", err)
				return
			}
			fmt.Fprint(w, `{"tokens":[0,1,2,3,4,5,6,7,8,9]}`)
		case "/completion":
			if err := json.NewDecoder(r.Body).Decode(&capturedReq); err != nil {
				t.Errorf("invalid completion request body: %v", err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":6,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 8}},
		launch: llamaServerLaunchConfig{
			config: LlamaServerConfig{ContextShift: true},
		},
	}

	opts := api.DefaultOptions()
	opts.NumKeep = 3
	prompt := strings.Repeat("long prompt ", 2)
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:   prompt,
		Options:  &opts,
		Truncate: true,
		Shift:    true,
	}, func(cr CompletionResponse) {})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	if tokenizeReq.Content != prompt {
		t.Fatalf("tokenize content = %q, want %q", tokenizeReq.Content, prompt)
	}
	if !tokenizeReq.AddSpecial {
		t.Fatal("expected tokenize request to add special tokens")
	}

	got, ok := capturedReq.Prompt.([]any)
	if !ok {
		t.Fatalf("completion prompt = %T, want token array", capturedReq.Prompt)
	}
	want := []int{0, 1, 2, 7, 8, 9}
	if len(got) != len(want) {
		t.Fatalf("token prompt len = %d, want %d: %#v", len(got), len(want), got)
	}
	for i, wantToken := range want {
		gotToken, ok := got[i].(float64)
		if !ok || int(gotToken) != wantToken {
			t.Fatalf("token prompt[%d] = %#v, want %d", i, got[i], wantToken)
		}
	}
	if capturedReq.NKeep != opts.NumKeep {
		t.Fatalf("n_keep = %d, want %d", capturedReq.NKeep, opts.NumKeep)
	}
}

func TestLlamaServerCompletionContextShiftAvoidsOneTokenHeadroomRegression(t *testing.T) {
	var capturedReq llamaServerCompletionRequest
	var tokenizeReq struct {
		Content      string `json:"content"`
		AddSpecial   bool   `json:"add_special"`
		ParseSpecial *bool  `json:"parse_special"`
	}
	tokens := make([]int, 5000)
	for i := range tokens {
		tokens[i] = i
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/tokenize":
			if err := json.NewDecoder(r.Body).Decode(&tokenizeReq); err != nil {
				t.Errorf("invalid tokenize request body: %v", err)
				return
			}
			if err := json.NewEncoder(w).Encode(map[string][]int{"tokens": tokens}); err != nil {
				t.Errorf("failed to encode tokenize response: %v", err)
			}
		case "/completion":
			if err := json.NewDecoder(r.Body).Decode(&capturedReq); err != nil {
				t.Errorf("invalid completion request body: %v", err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":2051,"prompt_ms":1,"predicted_n":32,"predicted_ms":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 4096}},
		metadata: loadTestGGUF(t, gguftest.KV{
			"general.architecture":         "gemma3",
			"tokenizer.ggml.add_bos_token": true,
		}),
		launch: llamaServerLaunchConfig{
			config: LlamaServerConfig{ContextShift: true},
		},
	}

	opts := api.DefaultOptions()
	opts.NumKeep = 4
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:   strings.Repeat("long prompt ", 500),
		Options:  &opts,
		Truncate: true,
		Shift:    true,
	}, func(cr CompletionResponse) {})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	got, ok := capturedReq.Prompt.([]any)
	if !ok {
		t.Fatalf("completion prompt = %T, want token array", capturedReq.Prompt)
	}

	if len(got) != 2051 {
		t.Fatalf("token prompt len = %d, want 2051", len(got))
	}
	if len(got) == 4095 {
		t.Fatal("token prompt preserved old one-token headroom behavior")
	}

	effectiveKeep := opts.NumKeep + 1
	for i := range effectiveKeep {
		gotToken, ok := got[i].(float64)
		if !ok || int(gotToken) != i {
			t.Fatalf("token prompt[%d] = %#v, want %d", i, got[i], i)
		}
	}

	const wantSuffixStart = 2954
	gotToken, ok := got[effectiveKeep].(float64)
	if !ok || int(gotToken) != wantSuffixStart {
		t.Fatalf("first shifted token = %#v, want %d", got[effectiveKeep], wantSuffixStart)
	}
}

func TestLlamaServerCompletionWithMediaUsesRunnerMarker(t *testing.T) {
	var capturedReq llamaServerCompletionRequest

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		if r.URL.Path != "/completion" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&capturedReq); err != nil {
			t.Errorf("invalid request body: %v", err)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"content":"","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	const mediaMarker = "<__ollama_media_test__>"
	runner := &llamaServerRunner{
		port:        portInt,
		cmd:         fakeRunningCmd(),
		sem:         semaphore.NewWeighted(1),
		options:     api.Options{Runner: api.Runner{NumCtx: 2048}},
		mediaMarker: mediaMarker,
	}

	opts := api.DefaultOptions()
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "look [img-8] and [img-7] now",
		Options: &opts,
		Media:   []MediaData{NewMediaData(7, []byte("seven")), NewMediaData(8, []byte("eight"))},
	}, func(cr CompletionResponse) {})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	promptObj, ok := capturedReq.Prompt.(map[string]any)
	if !ok {
		t.Fatalf("prompt = %T, want multimodal prompt object", capturedReq.Prompt)
	}
	if got, want := promptObj["prompt_string"], "look "+mediaMarker+" and "+mediaMarker+" now"; got != want {
		t.Fatalf("prompt_string = %q, want %q", got, want)
	}
	data, ok := promptObj["multimodal_data"].([]any)
	if !ok {
		t.Fatalf("multimodal_data = %T, want array", promptObj["multimodal_data"])
	}
	if len(data) != 2 {
		t.Fatalf("multimodal_data len = %d, want 2", len(data))
	}
	for i, media := range []string{"eight", "seven"} {
		if got, want := data[i], base64.StdEncoding.EncodeToString([]byte(media)); got != want {
			t.Fatalf("multimodal_data[%d] = %q, want %q", i, got, want)
		}
	}
}

func TestLlamaServerCompletionLengthStop(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"content":"tok","stop":false}`)
		fmt.Fprintln(w, ``)
		fmt.Fprintln(w, `data: {"content":"","stop":true,"stop_type":"limit","timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	var lastResp CompletionResponse
	opts := api.DefaultOptions()
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "test",
		Options: &opts,
	}, func(cr CompletionResponse) {
		lastResp = cr
	})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}
	if lastResp.DoneReason != DoneReasonLength {
		t.Errorf("DoneReason = %v, want %v", lastResp.DoneReason, DoneReasonLength)
	}
}

func TestLlamaServerStatusErrorMessageIncludesOOMStatus(t *testing.T) {
	status := &StatusWriter{}
	status.SetLastError("error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)")
	runner := &llamaServerRunner{
		status: status,
	}

	got := runner.statusErrorMessage([]byte(`{"error":{"message":"Compute error."}}`))
	if !strings.HasPrefix(got, "Compute error.\n") {
		t.Fatalf("expected llama-server's error message, got %q", got)
	}
	if !IsOutOfMemoryMessage(got) {
		t.Fatalf("expected OOM status detail to be detectable, got %q", got)
	}
}

func TestLlamaServerWaitUntilRunningUsesStatusWhenDoneErrIsNil(t *testing.T) {
	done := make(chan struct{})
	close(done)

	status := &StatusWriter{}
	status.SetLastError("llama_init_from_model: failed to initialize the context: failed to initialize Metal backend")

	runner := &llamaServerRunner{
		done:   done,
		status: status,
	}

	err := runner.WaitUntilRunning(t.Context())
	if err == nil {
		t.Fatal("expected error")
	}
	if strings.Contains(err.Error(), "%!w(<nil>)") {
		t.Fatalf("unexpected wrapped nil error: %q", err)
	}
	if !strings.Contains(err.Error(), status.LastError()) {
		t.Fatalf("error %q does not include status message %q", err, status.LastError())
	}
}

func TestLlamaServerWaitUntilRunningIgnoresStaleStartupOOMWhenReady(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	status := &StatusWriter{}
	status.SetLastError("error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)")

	runner := &llamaServerRunner{
		port:   portInt,
		cmd:    fakeRunningCmd(),
		status: status,
	}

	err := runner.WaitUntilRunning(t.Context())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := status.LastError(); got != "" {
		t.Fatalf("expected stale startup status to be cleared, got %q", got)
	}
}

func TestLlamaServerWaitUntilRunningFailsOnHealthOOM(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
		fmt.Fprint(w, `{"status":"error","message":"out of memory"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
	}

	err := runner.WaitUntilRunning(t.Context())
	if err == nil {
		t.Fatal("expected startup OOM error")
	}
	if !IsOutOfMemory(err) {
		t.Fatalf("expected OOM-classified error, got %q", err)
	}
}

func TestLlamaServerWaitUntilRunningWaitsOnRecoverableStartupOOM(t *testing.T) {
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		calls++
		if calls == 1 {
			w.WriteHeader(http.StatusInternalServerError)
			fmt.Fprint(w, `{"status":"error","message":"compute buffer allocation failed"}`)
			return
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	status := &StatusWriter{}
	status.SetLastError("ggml_backend_sched_reserve: compute buffer allocation failed, retrying without pipeline parallelism")
	runner := &llamaServerRunner{
		port:   portInt,
		cmd:    fakeRunningCmd(),
		status: status,
	}

	err := runner.WaitUntilRunning(t.Context())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if calls < 2 {
		t.Fatalf("expected WaitUntilRunning to keep polling after recoverable OOM, calls=%d", calls)
	}
}

func TestLlamaServerWaitUntilRunningTimesOutWhenLoadStalls(t *testing.T) {
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "10ms")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprint(w, `{"status":"loading model"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
	}

	err := runner.WaitUntilRunning(t.Context())
	if err == nil {
		t.Fatal("expected timeout error")
	}
	if !strings.Contains(err.Error(), "timed out waiting for llama-server to start") {
		t.Fatalf("expected load timeout, got %q", err)
	}
}

func TestLlamaServerWaitUntilRunningExtendsTimeoutOnOutputActivity(t *testing.T) {
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "100ms")

	var activityCount atomic.Int32
	var activityStarted atomic.Bool
	var runner *llamaServerRunner
	done := make(chan struct{})
	defer close(done)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		if !activityStarted.Swap(true) {
			go func() {
				ticker := time.NewTicker(10 * time.Millisecond)
				defer ticker.Stop()
				for {
					select {
					case <-done:
						return
					case <-ticker.C:
						activityCount.Add(1)
						_, _ = runner.output.Write([]byte("."))
					}
				}
			}()
		}
		if activityCount.Load() < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"error":{"message":"Loading model","type":"unavailable_error","code":503}}`)
			return
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner = &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
	}
	runner.output = &memoryParsingWriter{inner: io.Discard, runner: runner}

	if err := runner.WaitUntilRunning(t.Context()); err != nil {
		t.Fatalf("WaitUntilRunning error: %v", err)
	}
}

func TestLlamaServerCompletionRequestFormat(t *testing.T) {
	tests := []struct {
		name           string
		format         string
		wantGrammar    bool
		wantJsonSchema bool
		wantErr        bool
	}{
		{
			name: "no format",
		},
		{
			name:   "null format",
			format: `null`,
		},
		{
			name:   "empty string format",
			format: `""`,
		},
		{
			name:        "json format",
			format:      `"json"`,
			wantGrammar: true,
		},
		{
			name:           "json schema",
			format:         `{"type":"object","properties":{"name":{"type":"string"}}}`,
			wantJsonSchema: true,
		},
		{
			name:    "invalid format",
			format:  `"xml"`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var capturedReq llamaServerCompletionRequest

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					fmt.Fprint(w, `{"status":"ok"}`)
					return
				}
				json.NewDecoder(r.Body).Decode(&capturedReq)
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
			}))
			defer srv.Close()

			parts := strings.Split(srv.URL, ":")
			var portInt int
			fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

			runner := &llamaServerRunner{
				port:    portInt,
				cmd:     fakeRunningCmd(),
				sem:     semaphore.NewWeighted(1),
				options: api.Options{Runner: api.Runner{NumCtx: 2048}},
			}

			opts := api.DefaultOptions()
			req := CompletionRequest{
				Prompt:  "test",
				Options: &opts,
			}
			if tt.format != "" {
				req.Format = json.RawMessage(tt.format)
			}

			err := runner.Completion(t.Context(), req, func(cr CompletionResponse) {})

			if tt.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if tt.wantGrammar && capturedReq.Grammar == "" {
				t.Error("expected grammar to be set")
			}
			if tt.wantJsonSchema && capturedReq.JsonSchema == nil {
				t.Error("expected json_schema to be set")
			}
			if !tt.wantGrammar && !tt.wantJsonSchema && capturedReq.Grammar != "" {
				t.Errorf("unexpected grammar: %s", capturedReq.Grammar)
			}
		})
	}
}

func TestLlamaServerPreservedTokens(t *testing.T) {
	tests := []struct {
		name         string
		parserTokens []string
		toolCallTag  string
		want         []string
	}{
		{
			name:         "parser tokens only",
			parserTokens: []string{"<|channel>"},
			want:         []string{"<|channel>"},
		},
		{
			name:        "tool tag special token plus json punctuation",
			toolCallTag: "[TOOL_CALLS][",
			want:        []string{"[TOOL_CALLS]"},
		},
		{
			name:        "json array tool parser does not preserve array punctuation",
			toolCallTag: "[",
			want:        nil,
		},
		{
			name:        "ordinary tool tag",
			toolCallTag: "tool_call:",
			want:        []string{"tool_call:"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := llamaServerPreservedTokens(tt.parserTokens, tt.toolCallTag)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("llamaServerPreservedTokens = %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestSetupLlamaServerCommandEnv(t *testing.T) {
	exeDir := t.TempDir()
	exe := filepath.Join(exeDir, "llama-server")
	if err := os.WriteFile(exe, nil, 0o755); err != nil {
		t.Fatal(err)
	}

	gpuDir := t.TempDir()
	backendName := "libggml-futuregpu.so"
	ignoredBackendNames := []string{"libggml-base.so", "libggml-cpu.so"}
	if runtime.GOOS == "darwin" {
		backendName = "libggml-futuregpu.dylib"
		ignoredBackendNames = []string{"libggml-base.dylib", "libggml-cpu.dylib"}
	}
	if runtime.GOOS == "windows" {
		backendName = "ggml-futuregpu.dll"
		ignoredBackendNames = []string{"ggml-base.dll", "ggml-cpu.dll"}
	}
	for _, name := range ignoredBackendNames {
		if err := os.WriteFile(filepath.Join(gpuDir, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	backendPath := filepath.Join(gpuDir, backendName)
	if err := os.WriteFile(backendPath, nil, 0o644); err != nil {
		t.Fatal(err)
	}

	pathEnv := llamaServerLibraryPathEnv()
	userLibDir := t.TempDir()
	t.Setenv(pathEnv, userLibDir)

	cmd := exec.Command("echo")
	SetupLlamaServerCommandEnv(cmd, exe, []string{ml.LibOllamaPath, gpuDir}, map[string]string{"OLLAMA_DEBUG": "1"})

	env := make(map[string]string)
	for _, kv := range cmd.Env {
		key, value, ok := strings.Cut(kv, "=")
		if ok {
			env[strings.ToUpper(key)] = value
		}
	}

	if got := env["GGML_BACKEND_PATH"]; got != backendPath {
		t.Fatalf("GGML_BACKEND_PATH = %q, want %q", got, backendPath)
	}
	if got := env["OLLAMA_DEBUG"]; got != "1" {
		t.Fatalf("OLLAMA_DEBUG = %q, want %q", got, "1")
	}

	paths := filepath.SplitList(env[strings.ToUpper(pathEnv)])
	if len(paths) < 3 {
		t.Fatalf("%s entries = %v, want at least 3 entries", pathEnv, paths)
	}
	if paths[0] != exeDir {
		t.Fatalf("%s[0] = %q, want %q", pathEnv, paths[0], exeDir)
	}
	if paths[1] != gpuDir {
		t.Fatalf("%s[1] = %q, want %q", pathEnv, paths[1], gpuDir)
	}
	if paths[2] != userLibDir {
		t.Fatalf("%s[2] = %q, want %q", pathEnv, paths[2], userLibDir)
	}
}

func TestFilteredEnvLogValue(t *testing.T) {
	attrs := filteredEnv([]string{
		"OLLAMA_DEBUG=1",
		"OLLAMA_API_KEY=ollama-secret",
		"OPENAI_API_KEY=openai-secret",
		"HF_TOKEN=hf-secret",
		"GGML_BACKEND_PATH=/tmp/ggml",
		"CUDA_VISIBLE_DEVICES=0",
		"CUDA_API_KEY=cuda-secret",
		"HIP_VISIBLE_DEVICES=1",
		"PATH=/bin",
	}).LogValue().Group()

	got := make(map[string]string, len(attrs))
	for _, attr := range attrs {
		got[attr.Key] = attr.Value.String()
	}

	for _, key := range []string{"OLLAMA_DEBUG", "OLLAMA_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"} {
		if _, ok := got[key]; ok {
			t.Fatalf("%s should not be logged: %#v", key, got)
		}
	}

	for key, want := range map[string]string{
		"GGML_BACKEND_PATH":    "/tmp/ggml",
		"CUDA_VISIBLE_DEVICES": "0",
		"HIP_VISIBLE_DEVICES":  "1",
		"PATH":                 "/bin",
		"CUDA_API_KEY":         "[redacted]",
	} {
		if got[key] != want {
			t.Fatalf("%s = %q, want %q; attrs=%#v", key, got[key], want, got)
		}
	}
}

func TestLlamaServerCompletionBOSOwnership(t *testing.T) {
	tests := []struct {
		name             string
		leadingBOS       string
		tokenizerAddsBOS bool
		ggufKV           gguftest.KV
		prompt           string
		wantPrompt       string
	}{
		{
			name:       "renderer owns bos when tokenizer does not add bos",
			leadingBOS: "<bos>",
			prompt:     "<bos><|turn>user\nhello<turn|>\n<|turn>model\n",
			wantPrompt: "<bos><|turn>user\nhello<turn|>\n<|turn>model\n",
		},
		{
			name:             "tokenizer auto bos path",
			tokenizerAddsBOS: true,
			prompt:           "<bos><start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n",
			wantPrompt:       "<start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n",
		},
		{
			name:             "tokenizer auto bos path uses configured token",
			tokenizerAddsBOS: true,
			leadingBOS:       "<|startoftext|>",
			prompt:           "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
			wantPrompt:       "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
		},
		{
			name:             "tokenizer auto bos keeps unknown token",
			tokenizerAddsBOS: true,
			prompt:           "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
			wantPrompt:       "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
		},
		{
			name:       "other model keeps prompt",
			prompt:     "<bos><|turn>user\nhello<turn|>\n<|turn>model\n",
			wantPrompt: "<bos><|turn>user\nhello<turn|>\n<|turn>model\n",
		},
		{
			name:             "only leading bos is stripped when tokenizer owns bos",
			tokenizerAddsBOS: true,
			prompt:           "<bos>hello<bos>",
			wantPrompt:       "hello<bos>",
		},
		{
			name:       "gemma4 llama.cpp runtime bos override",
			leadingBOS: "<bos>",
			ggufKV: gguftest.KV{
				"general.architecture":            "gemma4",
				"tokenizer.ggml.pre":              "gemma4",
				"tokenizer.ggml.add_bos_token":    false,
				"tokenizer.ggml.bos_token_id":     uint32(2),
				"tokenizer.ggml.eos_token_id":     uint32(1),
				"tokenizer.ggml.unknown_token_id": uint32(0),
			},
			prompt:     "<bos><|turn>user\nhello<turn|>\n<|turn>model\n",
			wantPrompt: "<|turn>user\nhello<turn|>\n<|turn>model\n",
		},
		{
			name:       "gemma4 model runtime bos override",
			leadingBOS: "<bos>",
			ggufKV: gguftest.KV{
				"general.architecture":            "gemma4",
				"tokenizer.ggml.model":            "gemma4",
				"tokenizer.ggml.add_bos_token":    false,
				"tokenizer.ggml.bos_token_id":     uint32(2),
				"tokenizer.ggml.eos_token_id":     uint32(1),
				"tokenizer.ggml.unknown_token_id": uint32(0),
			},
			prompt:     "<bos><|turn>user\nhello<turn|>\n<|turn>model\n",
			wantPrompt: "<|turn>user\nhello<turn|>\n<|turn>model\n",
		},
		{
			// llama.cpp honors an explicit add_bos_token=false for lfm2, so the
			// renderer's BOS is the only one.
			name:       "lfm2 explicit add_bos false keeps renderer bos",
			leadingBOS: "<|startoftext|>",
			ggufKV: gguftest.KV{
				"general.architecture":         "lfm2",
				"tokenizer.ggml.model":         "gpt2",
				"tokenizer.ggml.pre":           "lfm2",
				"tokenizer.ggml.add_bos_token": false,
				"tokenizer.ggml.bos_token_id":  uint32(0),
			},
			prompt:     "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
			wantPrompt: "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
		},
		{
			name:       "lfm2 explicit add_bos true strips renderer bos",
			leadingBOS: "<|startoftext|>",
			ggufKV: gguftest.KV{
				"general.architecture":         "lfm2",
				"tokenizer.ggml.model":         "gpt2",
				"tokenizer.ggml.pre":           "lfm2",
				"tokenizer.ggml.add_bos_token": true,
				"tokenizer.ggml.bos_token_id":  uint32(0),
			},
			prompt:     "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
			wantPrompt: "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
		},
		{
			name:       "lfm2 missing bos metadata uses llama.cpp default",
			leadingBOS: "<|startoftext|>",
			ggufKV: gguftest.KV{
				"general.architecture":        "lfm2",
				"tokenizer.ggml.model":        "gpt2",
				"tokenizer.ggml.pre":          "lfm2",
				"tokenizer.ggml.bos_token_id": uint32(0),
			},
			prompt:     "<|startoftext|><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
			wantPrompt: "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var capturedReq llamaServerCompletionRequest

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					fmt.Fprint(w, `{"status":"ok"}`)
					return
				}
				if r.URL.Path == "/tokenize" {
					t.Errorf("unexpected tokenize request")
					w.WriteHeader(http.StatusInternalServerError)
					return
				}

				json.NewDecoder(r.Body).Decode(&capturedReq)
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
			}))
			defer srv.Close()

			parts := strings.Split(srv.URL, ":")
			var portInt int
			fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

			runner := &llamaServerRunner{
				port:    portInt,
				cmd:     fakeRunningCmd(),
				sem:     semaphore.NewWeighted(1),
				options: api.Options{Runner: api.Runner{NumCtx: 2048}},
			}
			if tt.ggufKV != nil {
				runner.metadata = loadTestGGUF(t, tt.ggufKV)
			} else if tt.tokenizerAddsBOS {
				runner.metadata = loadTestGGUF(t, gguftest.KV{
					"general.architecture":         "gemma3",
					"tokenizer.ggml.add_bos_token": true,
				})
			}

			opts := api.DefaultOptions()
			err := runner.Completion(t.Context(), CompletionRequest{
				Prompt:     tt.prompt,
				Options:    &opts,
				LeadingBOS: tt.leadingBOS,
			}, func(cr CompletionResponse) {})
			if err != nil {
				t.Fatalf("Completion error: %v", err)
			}

			if capturedReq.Prompt != tt.wantPrompt {
				t.Fatalf("prompt = %q, want %q", capturedReq.Prompt, tt.wantPrompt)
			}
		})
	}
}

func TestImageTokenServerArgs(t *testing.T) {
	tests := []struct {
		name string
		arch string
		want []string
	}{
		{
			name: "qwen2vl",
			arch: "qwen2vl",
			want: []string{"--image-min-tokens", "1024"},
		},
		{
			name: "qwen25vl",
			arch: "qwen25vl",
			want: []string{"--image-min-tokens", "1024"},
		},
		{
			name: "qwen3vl",
			arch: "qwen3vl",
			want: []string{"--image-min-tokens", "1024"},
		},
		{
			name: "qwen3vlmoe",
			arch: "qwen3vlmoe",
			want: []string{"--image-min-tokens", "1024"},
		},
		{
			name: "embeddinggemma-2",
			arch: "gemma-embedding2",
			want: []string{"--image-min-tokens", "280", "--image-max-tokens", "280"},
		},
		{
			name: "other model",
			arch: "llama",
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := imageTokenServerArgs(tt.arch); !slices.Equal(got, tt.want) {
				t.Fatalf("imageTokenServerArgs(%q) = %v, want %v", tt.arch, got, tt.want)
			}
		})
	}
}

func TestLlamaServerTokenize(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/tokenize" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		var req map[string]string
		json.NewDecoder(r.Body).Decode(&req)
		if req["content"] != "hello world" {
			t.Errorf("content = %q, want %q", req["content"], "hello world")
		}
		fmt.Fprint(w, `{"tokens":[1,2,3]}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{port: portInt, cmd: fakeRunningCmd()}
	tokens, err := runner.Tokenize(t.Context(), "hello world")
	if err != nil {
		t.Fatalf("Tokenize error: %v", err)
	}
	if len(tokens) != 3 || tokens[0] != 1 || tokens[1] != 2 || tokens[2] != 3 {
		t.Errorf("tokens = %v, want [1,2,3]", tokens)
	}
}

func TestLlamaServerTokenizeDoesNotReuseIdleConnections(t *testing.T) {
	var newConns atomic.Int64

	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/tokenize" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		fmt.Fprint(w, `{"tokens":[1,2,3]}`)
	}))
	srv.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			newConns.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{port: portInt, cmd: fakeRunningCmd()}
	for range 2 {
		if _, err := runner.Tokenize(t.Context(), "hello world"); err != nil {
			t.Fatalf("Tokenize error: %v", err)
		}
	}
	if got := newConns.Load(); got < 2 {
		t.Fatalf("Tokenize reused an idle llama-server connection, new connections = %d", got)
	}
}

func TestLlamaServerDetokenize(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/detokenize" {
			t.Errorf("unexpected path: %s", r.URL.Path)
			return
		}
		fmt.Fprint(w, `{"content":"hello world"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{port: portInt, cmd: fakeRunningCmd()}
	content, err := runner.Detokenize(t.Context(), []int{1, 2, 3})
	if err != nil {
		t.Fatalf("Detokenize error: %v", err)
	}
	if content != "hello world" {
		t.Errorf("content = %q, want %q", content, "hello world")
	}
}

func TestLlamaServerEmbedding(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		if r.URL.Path != "/v1/embeddings" {
			t.Errorf("unexpected path: %s, want /v1/embeddings", r.URL.Path)
			return
		}
		// OAI-compatible format (used when sending "input" field)
		fmt.Fprint(w, `{"data":[{"embedding":[0.1,0.2,0.3],"tokens_evaluated":2}],"usage":{"prompt_tokens":2}}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
		sem:  semaphore.NewWeighted(1),
	}

	embedding, count, err := runner.Embedding(t.Context(), "hello", nil)
	if err != nil {
		t.Fatalf("Embedding error: %v", err)
	}
	if len(embedding) != 3 {
		t.Errorf("embedding length = %d, want 3", len(embedding))
	}
	if count != 2 {
		t.Errorf("prompt_eval_count = %d, want 2", count)
	}
}

func TestLlamaServerSystemOnePromptOverContext(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		fmt.Fprint(w, `{"error":{"code":500,"message":"input (9000 tokens) is too large to process. increase the physical batch size (current batch size: 8192)","type":"server_error"}}`)
	}))
	defer srv.Close()
	runner := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client(), cmd: fakeRunningCmd(), sem: semaphore.NewWeighted(1)}

	_, _, err := runner.SystemOne(t.Context(), json.RawMessage(`"x"`), json.RawMessage(`{"q":{"type":"noul","instructions":"q"}}`), nil)
	var serr api.StatusError
	if !errors.As(err, &serr) || serr.StatusCode != http.StatusBadRequest || serr.ErrorMessage != promptTooLongMessage {
		t.Fatalf("err = %v, want 400 %q", err, promptTooLongMessage)
	}
}

func TestLegacyEmbeddingsWereRaw(t *testing.T) {
	tests := []struct {
		name string
		kv   gguftest.KV
		want bool
	}{
		{
			name: "bert t5 raw like bge-m3",
			kv: gguftest.KV{
				"general.architecture": "bert",
				"bert.pooling_type":    uint32(1),
				"tokenizer.ggml.model": "t5",
			},
			want: true,
		},
		{
			name: "nomic bert default raw",
			kv: gguftest.KV{
				"general.architecture":    "nomic-bert",
				"nomic-bert.pooling_type": uint32(1),
			},
			want: true,
		},
		{
			name: "qwen3 remains normalized",
			kv: gguftest.KV{
				"general.architecture": "qwen3",
				"qwen3.pooling_type":   uint32(1),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := legacyEmbeddingsWereRaw(loadTestGGUF(t, tt.kv).KV()); got != tt.want {
				t.Fatalf("legacyEmbeddingsWereRaw() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestLlamaServerEmbeddingFallbackFormat(t *testing.T) {
	// Fallback: non-OAI array format (from "content" field)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		fmt.Fprint(w, `[{"index":0,"embedding":[[0.4,0.5,0.6]]}]`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
		sem:  semaphore.NewWeighted(1),
	}

	embedding, _, err := runner.Embedding(t.Context(), "hello", nil)
	if err != nil {
		t.Fatalf("Embedding error: %v", err)
	}
	if len(embedding) != 3 {
		t.Errorf("embedding length = %d, want 3", len(embedding))
	}
	if embedding[0] != 0.4 {
		t.Errorf("embedding[0] = %v, want 0.4", embedding[0])
	}
}

func TestLlamaServerEmbeddingFlatArrayFallback(t *testing.T) {
	// Non-OAI format with flat (non-nested) embedding array
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		fmt.Fprint(w, `[{"index":0,"embedding":[0.7,0.8,0.9]}]`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
		sem:  semaphore.NewWeighted(1),
	}

	embedding, _, err := runner.Embedding(t.Context(), "hello", nil)
	if err != nil {
		t.Fatalf("Embedding error: %v", err)
	}
	if len(embedding) != 3 || embedding[0] != 0.7 {
		t.Errorf("embedding = %v, want [0.7, 0.8, 0.9]", embedding)
	}
}

func TestLlamaServerEmbeddingTooLargeError(t *testing.T) {
	// llama-server returns 500 for oversized input; adapter should normalize to 400
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		w.WriteHeader(500)
		fmt.Fprint(w, `{"error":{"code":500,"message":"input is too large to process"}}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port: portInt,
		cmd:  fakeRunningCmd(),
		sem:  semaphore.NewWeighted(1),
	}

	_, _, err := runner.Embedding(t.Context(), "very long input", nil)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	// Should be normalized to 413 for the embed handler's truncation retry
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) {
		t.Fatalf("expected api.StatusError, got %T: %v", err, err)
	}
	if statusErr.StatusCode != 413 {
		t.Errorf("status code = %d, want 413", statusErr.StatusCode)
	}
}

func TestEmbeddingBatchSize(t *testing.T) {
	tests := []struct {
		name        string
		numCtx      int
		numBatch    int
		numParallel int
		want        int
	}{
		{
			name:        "uses num batch",
			numCtx:      40960,
			numBatch:    2048,
			numParallel: 1,
			want:        2048,
		},
		{
			name:        "caps to context",
			numCtx:      1024,
			numBatch:    2048,
			numParallel: 1,
			want:        1024,
		},
		{
			name:        "accounts for parallel context",
			numCtx:      1024,
			numBatch:    4096,
			numParallel: 2,
			want:        2048,
		},
		{
			name:        "omits flags when unset",
			numCtx:      40960,
			numBatch:    0,
			numParallel: 1,
			want:        0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := api.DefaultOptions()
			opts.NumCtx = tt.numCtx
			opts.NumBatch = tt.numBatch
			if got := embeddingBatchSize(opts, tt.numParallel); got != tt.want {
				t.Fatalf("embeddingBatchSize = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestLlamaServerBatch(t *testing.T) {
	tests := []struct {
		name                 string
		headBlocks, trainCtx uint64
		numCtx, numBatch     int
		completion           bool
		wantBatch            int
		wantMemory           uint64
	}{
		{"default generation", 0, 8192, 8192, 512, true, 512, 0},
		{"medium generation", 0, 8192, 8192, 1024, true, 1024, 768 << 20},
		{"large generation", 0, 8192, 8192, 2048, true, 2048, 2 << 30},
		{"other non-completion models", 0, 8192, 8192, 2048, false, 2048, 0},
		{"decision uses requested context", 4, 32768, 8192, 512, false, 8192, 2 << 30},
		{"decision caps at trained context", 4, 1024, 8192, 512, false, 1024, 768 << 20},
		{"decision without trained context", 4, 0, 8192, 512, false, 8192, 2 << 30},
		{"decision with an already matching batch", 4, 8192, 8192, 8192, false, 8192, 2 << 30},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := loadTestGGUF(t, gguftest.KV{
				"general.architecture":      "clef",
				"clef.context_length":       tt.trainCtx,
				"clef.decision.block_count": tt.headBlocks,
			})
			opts := api.Options{Runner: api.Runner{NumCtx: tt.numCtx, NumBatch: tt.numBatch}}
			batch, memory := LlamaServerBatch(f, opts, tt.completion)
			if batch != tt.wantBatch || memory != tt.wantMemory {
				t.Fatalf("batch=%d memory=%d, want batch=%d memory=%d", batch, memory, tt.wantBatch, tt.wantMemory)
			}
		})
	}
}

func TestAppendBatchArgs(t *testing.T) {
	tests := []struct {
		name        string
		opts        api.Options
		embedding   bool
		numParallel int
		want        []string
	}{
		{
			name:        "generation sets logical and physical batch",
			opts:        api.Options{Runner: api.Runner{NumBatch: 1024}},
			numParallel: 1,
			want:        []string{"-b", "1024", "-ub", "1024"},
		},
		{
			name:        "generation omits unset batch",
			opts:        api.Options{},
			numParallel: 1,
			want:        nil,
		},
		{
			name:        "embedding caps batch to parallel context",
			opts:        api.Options{Runner: api.Runner{NumCtx: 512, NumBatch: 2048}},
			embedding:   true,
			numParallel: 2,
			want:        []string{"--embedding", "-b", "1024", "-ub", "1024"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendBatchArgs(nil, tt.opts, tt.embedding, tt.numParallel)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendBatchArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAppendFlashAttentionArgs(t *testing.T) {
	supportedGPU := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, DriverMajor: 13, ComputeMajor: 8, ComputeMinor: 9}}
	oldGPU := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA"}, DriverMajor: 12, ComputeMajor: 8, ComputeMinor: 9},
		{DeviceID: ml.DeviceID{Library: "CUDA"}, DriverMajor: 12, ComputeMajor: 5, ComputeMinor: 0},
	}

	tests := []struct {
		name string
		env  string
		set  bool
		gpus []ml.DeviceInfo
		want []string
	}{
		{
			name: "unset uses llama-server auto mode",
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "auto"},
		},
		{
			name: "empty uses llama-server auto mode",
			set:  true,
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "auto"},
		},
		{
			name: "zero disables flash attention",
			env:  "0",
			set:  true,
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "off"},
		},
		{
			name: "false disables flash attention",
			env:  "false",
			set:  true,
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "off"},
		},
		{
			name: "one enables flash attention",
			env:  "1",
			set:  true,
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "on"},
		},
		{
			name: "true enables flash attention",
			env:  "true",
			set:  true,
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "on"},
		},
		{
			name: "invalid enables flash attention",
			env:  "random",
			set:  true,
			gpus: supportedGPU,
			want: []string{"base", "--flash-attn", "on"},
		},
		{
			name: "old cuda disables flash attention by default",
			gpus: oldGPU,
			want: []string{"base", "--flash-attn", "off"},
		},
		{
			name: "explicit enable overrides old cuda default",
			env:  "1",
			set:  true,
			gpus: oldGPU,
			want: []string{"base", "--flash-attn", "on"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setFlashAttentionEnv(t, tt.env, tt.set)
			got := appendFlashAttentionArgs([]string{"base"}, tt.gpus)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendFlashAttentionArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAppendMainGPUArgs(t *testing.T) {
	tests := []struct {
		name string
		opts api.Options
		want []string
	}{
		{
			name: "unset leaves llama-server default split mode",
			opts: api.DefaultOptions(),
			want: []string{"base"},
		},
		{
			name: "explicit zero selects gpu zero",
			opts: api.Options{Runner: api.Runner{MainGPU: testIntPtr(0)}},
			want: []string{"base", "--split-mode", "none", "--main-gpu", "0"},
		},
		{
			name: "explicit nonzero selects requested gpu",
			opts: api.Options{Runner: api.Runner{MainGPU: testIntPtr(1)}},
			want: []string{"base", "--split-mode", "none", "--main-gpu", "1"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendMainGPUArgs([]string{"base"}, tt.opts)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendMainGPUArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAppendLoadModeArgs(t *testing.T) {
	mmapOff := api.DefaultOptions()
	mmapOff.UseMMap = testBoolPtr(false)
	mmapOn := api.DefaultOptions()
	mmapOn.UseMMap = testBoolPtr(true)

	integratedCUDA := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, Integrated: true}}
	integratedROCm := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "rocm"}, Integrated: true}}
	integratedVulkan := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Vulkan"}, Integrated: true}}
	discreteCUDA := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}}
	discreteVulkan := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Vulkan"}}}
	integratedMetal := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Metal"}, Integrated: true}}

	// Direct I/O is only selected on Linux, so the expectation depends on the host.
	dio := []string{"base"}
	dioWithMMapOff := []string{"base", "--load-mode", "none"}
	switch runtime.GOOS {
	case "linux":
		dio = []string{"base", "--load-mode", "dio"}
		dioWithMMapOff = []string{"base", "--load-mode", "dio"}
	case "windows":
		// Windows iGPUs keep CPU-side weights out of pinned host memory,
		// which shares the GPU's WDDM shared-memory budget.
		dio = []string{"base", "--no-host"}
		dioWithMMapOff = []string{"base", "--no-host", "--load-mode", "none"}
	}

	tests := []struct {
		name string
		opts api.Options
		gpus []ml.DeviceInfo
		want []string
	}{
		{
			name: "defaults leave llama-server load mode alone",
			opts: api.DefaultOptions(),
			gpus: discreteCUDA,
			want: []string{"base"},
		},
		{
			name: "explicit mmap enabled leaves default",
			opts: mmapOn,
			gpus: discreteCUDA,
			want: []string{"base"},
		},
		{
			name: "mmap disabled selects none",
			opts: mmapOff,
			gpus: discreteCUDA,
			want: []string{"base", "--load-mode", "none"},
		},
		{
			name: "integrated cuda selects dio",
			opts: api.DefaultOptions(),
			gpus: integratedCUDA,
			want: dio,
		},
		{
			name: "integrated rocm selects dio case insensitively",
			opts: api.DefaultOptions(),
			gpus: integratedROCm,
			want: dio,
		},
		{
			name: "integrated metal does not select dio",
			opts: api.DefaultOptions(),
			gpus: integratedMetal,
			want: []string{"base"},
		},
		{
			name: "integrated vulkan selects mmap",
			opts: api.DefaultOptions(),
			gpus: integratedVulkan,
			want: []string{"base", "--load-mode", "mmap"},
		},
		{
			name: "discrete vulkan does not select mmap",
			opts: api.DefaultOptions(),
			gpus: discreteVulkan,
			want: []string{"base"},
		},
		{
			name: "vulkan mmap wins over disabled mmap",
			opts: mmapOff,
			gpus: integratedVulkan,
			want: []string{"base", "--load-mode", "mmap"},
		},
		{
			name: "discrete cuda does not select dio",
			opts: api.DefaultOptions(),
			gpus: discreteCUDA,
			want: []string{"base"},
		},
		{
			name: "dio wins over disabled mmap",
			opts: mmapOff,
			gpus: integratedCUDA,
			want: dioWithMMapOff,
		},
		{
			name: "no gpus leaves default",
			opts: api.DefaultOptions(),
			gpus: nil,
			want: []string{"base"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendLoadModeArgs([]string{"base"}, tt.opts, tt.gpus)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendLoadModeArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAppendMMProjArgs(t *testing.T) {
	defaultOpts := api.DefaultOptions()
	partialOpts := api.DefaultOptions()
	partialOpts.NumGPU = 10
	fullOpts := api.DefaultOptions()
	fullOpts.NumGPU = 81
	cpuOpts := api.DefaultOptions()
	cpuOpts.NumGPU = 0

	tests := []struct {
		name         string
		modelArch    string
		projectors   []string
		opts         api.Options
		gpus         []ml.DeviceInfo
		mmprojMemory uint64
		modelLayers  uint64
		retry        bool
		want         []string
	}{
		{
			name: "no projector leaves args unchanged",
			opts: defaultOpts,
			want: []string{"base"},
		},
		{
			name:         "large discrete gpu keeps projector offload",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
		{
			name:         "small discrete gpu keeps projector offload when projector fits",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "ROCm"}, FreeMemory: 7900 << 20, TotalMemory: 8 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
		{
			name:         "tight discrete gpu disables projector offload",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 1500 << 20, TotalMemory: 8 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf", "--no-mmproj-offload"},
		},
		{
			name:         "integrated rocm gpu keeps projector offload when projector fits",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "ROCm"}, Integrated: true, FreeMemory: 32 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
		{
			name:         "integrated cuda gpu keeps projector offload",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, Integrated: true, FreeMemory: 32 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
		{
			name:         "integrated metal gpu keeps projector offload",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Metal"}, Integrated: true, FreeMemory: 32 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
		{
			name:         "cpu only request disables projector offload",
			projectors:   []string{"model.gguf"},
			opts:         cpuOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf", "--no-mmproj-offload"},
		},
		{
			name:         "partial text offload disables projector offload",
			projectors:   []string{"model.gguf"},
			opts:         partialOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf", "--no-mmproj-offload"},
		},
		{
			name:         "explicit full text offload keeps projector offload",
			projectors:   []string{"model.gguf"},
			opts:         fullOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
		{
			name:         "startup oom retry disables projector offload",
			projectors:   []string{"model.gguf"},
			opts:         defaultOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			retry:        true,
			want:         []string{"base", "--mmproj", "model.gguf", "--no-mmproj-offload"},
		},
		{
			name:         "gemma3n keeps projector offload under partial text offload",
			modelArch:    "gemma3n",
			projectors:   []string{"model.gguf"},
			opts:         partialOpts,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
			want:         []string{"base", "--mmproj", "model.gguf"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendMMProjArgs([]string{"base"}, llamaServerLaunchConfig{
				modelPath:            "model.gguf",
				modelArch:            tt.modelArch,
				projectors:           tt.projectors,
				mmprojMemory:         tt.mmprojMemory,
				opts:                 tt.opts,
				gpus:                 tt.gpus,
				modelLayers:          tt.modelLayers,
				forceNoMMProjOffload: tt.retry,
			})
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendMMProjArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestShouldRetryMMProjCPUOffload(t *testing.T) {
	launch := func(modelArch string) llamaServerLaunchConfig {
		return llamaServerLaunchConfig{
			modelArch:    modelArch,
			projectors:   []string{"mmproj.gguf"},
			opts:         api.DefaultOptions(),
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 24 << 30}},
			mmprojMemory: 933 << 20,
			modelLayers:  81,
		}
	}

	tests := []struct {
		name   string
		launch llamaServerLaunchConfig
		want   bool
	}{
		{
			name:   "oom retries with projector on cpu",
			launch: launch("qwen3vl"),
			want:   true,
		},
		{
			name:   "gemma3n oom does not retry with projector on cpu",
			launch: launch("gemma3n"),
			want:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := &llamaServerRunner{launch: tt.launch}
			if got := s.shouldRetryMMProjCPUOffload(errors.New("out of memory")); got != tt.want {
				t.Fatalf("shouldRetryMMProjCPUOffload = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestMMProjFitTargetExtraEnvs(t *testing.T) {
	t.Setenv(llamaArgFitTargetEnv, "")
	_ = os.Unsetenv(llamaArgFitTargetEnv)

	const (
		projectorMemoryMiB = uint64(933)
		projectorPadMiB    = projectorMemoryMiB + mmprojOffloadHeadroom/bytesPerMiB
	)

	fitTargetValue := func(mib uint64) string {
		return fmt.Sprint(mib)
	}

	assertFitTarget := func(t *testing.T, got map[string]string, wantMiB uint64) {
		t.Helper()
		if got[llamaArgFitTargetEnv] != fitTargetValue(wantMiB) {
			t.Fatalf("fit target = %q, want %d", got[llamaArgFitTargetEnv], wantMiB)
		}
	}

	newLaunch := func(extraEnvs map[string]string) llamaServerLaunchConfig {
		return llamaServerLaunchConfig{
			projectors:   []string{"model.gguf"},
			mmprojMemory: projectorMemoryMiB * bytesPerMiB,
			opts:         api.DefaultOptions(),
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, Integrated: true, FreeMemory: 32 << 30}},
			modelLayers:  81,
			extraEnvs:    extraEnvs,
		}
	}

	t.Run("sets projector pad when no fit target exists", func(t *testing.T) {
		launch := newLaunch(map[string]string{"KEEP": "1"})

		got := launch.extraEnvsForStart()
		assertFitTarget(t, got, projectorPadMiB)
		if _, ok := launch.extraEnvs[llamaArgFitTargetEnv]; ok {
			t.Fatal("extraEnvsForStart mutated launch.extraEnvs")
		}
	})

	for _, tt := range []struct {
		name               string
		launchFitTargetMiB uint64
	}{
		{name: "adds projector pad to existing launch fit target", launchFitTargetMiB: 2048},
		{name: "adds projector pad to smaller launch fit target", launchFitTargetMiB: 512},
	} {
		t.Run(tt.name, func(t *testing.T) {
			launch := newLaunch(map[string]string{
				llamaArgFitTargetEnv: fitTargetValue(tt.launchFitTargetMiB),
			})

			got := launch.extraEnvsForStart()
			assertFitTarget(t, got, tt.launchFitTargetMiB+projectorPadMiB)
		})
	}

	t.Run("preserves inherited user fit target", func(t *testing.T) {
		t.Setenv(llamaArgFitTargetEnv, fitTargetValue(256))
		launch := newLaunch(map[string]string{})

		got := launch.extraEnvsForStart()
		if _, ok := got[llamaArgFitTargetEnv]; ok {
			t.Fatalf("user env should not be overridden, got extra env %q", got[llamaArgFitTargetEnv])
		}
	})
}

func TestMMProjMemoryRequirement(t *testing.T) {
	if got, err := mmprojMemoryRequirement("model.gguf", nil, nil); err != nil || got != 0 {
		t.Fatalf("no projector memory = %d, %v; want 0, nil", got, err)
	}

	modelPath, model := writeTestGGUF(t, gguftest.KV{"general.architecture": "gemma3"}, []*gguftest.Tensor{
		testGGUFTensor("blk.0.attn_q.weight", gguf.TensorTypeF32, []uint64{4}),
		testGGUFTensor("v.patch_embd.weight", gguf.TensorTypeF16, []uint64{16}),
		testGGUFTensor("mm.0.weight", gguf.TensorTypeF32, []uint64{8}),
		testGGUFTensor("a.encoder.weight", gguf.TensorTypeF32, []uint64{2}),
	})

	wantInline := uint64(16*2 + 8*4 + 2*4)
	if got, err := mmprojMemoryRequirement(modelPath, model, []string{modelPath}); err != nil || got != wantInline {
		t.Fatalf("inline mmproj memory = %d, %v; want %d, nil", got, err, wantInline)
	}
	shardPath, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "unknown"}, []*gguftest.Tensor{
		testGGUFTensor("v.split.weight", gguf.TensorTypeF16, []uint64{8}),
	})
	splitModel, err := LoadModel(modelPath, 0, shardPath)
	if err != nil {
		t.Fatal(err)
	}
	wantSplitInline := wantInline + 8*2
	if got, err := mmprojMemoryRequirement(modelPath, splitModel, []string{modelPath}); err != nil || got != wantSplitInline {
		t.Fatalf("split inline mmproj memory = %d, %v; want %d, nil", got, err, wantSplitInline)
	}

	projectorPath, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "clip"}, []*gguftest.Tensor{
		testGGUFTensor("vision.weight", gguf.TensorTypeF16, []uint64{32}),
		testGGUFTensor("audio.weight", gguf.TensorTypeF32, []uint64{4}),
	})
	wantProjector := uint64(32*2 + 4*4)
	if got, err := mmprojMemoryRequirement(modelPath, model, []string{projectorPath}); err != nil || got != wantProjector {
		t.Fatalf("projector file memory = %d, %v; want %d, nil", got, err, wantProjector)
	}

	if _, err := mmprojMemoryRequirement(modelPath, nil, []string{modelPath}); err == nil {
		t.Fatal("inline mmproj with nil model error = nil, want error")
	}
	if _, err := mmprojMemoryRequirement(modelPath, model, []string{filepath.Join(t.TempDir(), "missing.gguf")}); err == nil {
		t.Fatal("missing projector error = nil, want error")
	}

	emptyProjectorPath, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "clip"}, nil)
	if _, err := mmprojMemoryRequirement(modelPath, model, []string{emptyProjectorPath}); err == nil {
		t.Fatal("empty projector error = nil, want error")
	}
}

func TestAppendJinjaArgs(t *testing.T) {
	tests := []struct {
		name   string
		config LlamaServerConfig
		want   []string
	}{
		{
			name: "llama-server chat_template path leaves jinja enabled",
			want: []string{"base"},
		},
		{
			name:   "ollama rendered path disables unused jinja template",
			config: LlamaServerConfig{DisableJinja: true},
			want:   []string{"base", "--no-jinja", "--chat-template", "chatml"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendJinjaArgs([]string{"base"}, tt.config)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendJinjaArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAppendContextShiftArgs(t *testing.T) {
	opts := api.DefaultOptions()
	opts.NumKeep = 4

	tests := []struct {
		name    string
		opts    api.Options
		enabled bool
		want    []string
	}{
		{
			name: "disabled leaves context shift off",
			opts: opts,
			want: []string{"base"},
		},
		{
			name:    "enabled adds context shift and keep",
			opts:    opts,
			enabled: true,
			want:    []string{"base", "--context-shift", "--keep", "4"},
		},
		{
			name:    "enabled without keep omits keep flag",
			opts:    api.Options{},
			enabled: true,
			want:    []string{"base", "--context-shift"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendContextShiftArgs([]string{"base"}, tt.opts, tt.enabled)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendContextShiftArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestAppendDraftArgs(t *testing.T) {
	tests := []struct {
		name      string
		draftType string
		draftPath string
		opts      api.Options
		want      []string
	}{
		{
			name: "no draft model leaves speculative decoding disabled",
			opts: api.Options{Runner: api.Runner{DraftNumPredict: 4}},
			want: []string{"base"},
		},
		{
			name:      "embedded MTP draft uses configured draft depth",
			draftType: draftTypeMTP,
			opts:      api.Options{Runner: api.Runner{DraftNumPredict: 4}},
			want:      []string{"base", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-backend-sampling"},
		},
		{
			name:      "separate MTP draft uses configured draft depth",
			draftType: draftTypeMTP,
			draftPath: "draft.gguf",
			opts:      api.Options{Runner: api.Runner{DraftNumPredict: 8}},
			want:      []string{"base", "--spec-type", "draft-mtp", "--spec-draft-n-max", "8", "--spec-draft-backend-sampling", "--spec-draft-model", "draft.gguf"},
		},
		{
			name:      "Eagle3 draft passes its type without MTP backend sampling",
			draftType: draftTypeEagle3,
			draftPath: "draft.gguf",
			opts:      api.Options{Runner: api.Runner{DraftNumPredict: 4}},
			want:      []string{"base", "--spec-type", "draft-eagle3", "--spec-draft-n-max", "4", "--spec-draft-model", "draft.gguf"},
		},
		{
			name:      "untyped draft leaves the type to llama-server",
			draftPath: "draft.gguf",
			opts:      api.Options{Runner: api.Runner{DraftNumPredict: 4}},
			want:      []string{"base", "--spec-draft-n-max", "4", "--spec-draft-model", "draft.gguf"},
		},
		{
			name:      "zero draft depth disables speculative decoding",
			draftPath: "draft.gguf",
			opts:      api.Options{Runner: api.Runner{DraftNumPredict: 0}},
			want:      []string{"base"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := appendDraftArgs([]string{"base"}, tt.draftType, tt.draftPath, tt.opts)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("appendDraftArgs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestExternalDraftType(t *testing.T) {
	tests := []struct {
		name    string
		kv      gguftest.KV
		tensors []*gguftest.Tensor
		want    string
	}{
		{
			name: "dflash family is inferred by llama-server",
			kv:   gguftest.KV{"general.architecture": "dflash"},
		},
		{
			name: "eagle3",
			kv:   gguftest.KV{"general.architecture": "eagle3"},
			want: draftTypeEagle3,
		},
		{
			name: "MTP sidecar by nextn key",
			kv:   gguftest.KV{"general.architecture": "gemma4-assistant", "gemma4-assistant.nextn_predict_layers": uint32(4)},
			want: draftTypeMTP,
		},
		{
			name: "legacy qwen35 MTP sidecar",
			kv:   gguftest.KV{"general.architecture": "qwen35"},
			tensors: []*gguftest.Tensor{
				testGGUFTensor("mtp.fc.weight", gguf.TensorTypeF32, []uint64{1}),
			},
			want: draftTypeMTP,
		},
		{
			name: "qwen35 without MTP markers is inferred by llama-server",
			kv:   gguftest.KV{"general.architecture": "qwen35"},
		},
		{
			name: "unknown",
			kv:   gguftest.KV{"general.architecture": "unknown"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path, _ := writeTestGGUF(t, tt.kv, tt.tensors)
			got, err := externalDraftType(path)
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Fatalf("externalDraftType = %q, want %q", got, tt.want)
			}
		})
	}

	t.Run("MTP marker in a later shard", func(t *testing.T) {
		path, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "qwen35"}, nil)
		shard, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "unknown"}, []*gguftest.Tensor{
			testGGUFTensor("mtp.fc.weight", gguf.TensorTypeF32, []uint64{1}),
		})
		got, err := externalDraftType(path, shard)
		if err != nil {
			t.Fatal(err)
		}
		if got != draftTypeMTP {
			t.Fatalf("externalDraftType = %q, want %q", got, draftTypeMTP)
		}
	})
}

func TestHasLegacyQwenMTPDraft(t *testing.T) {
	tests := []struct {
		name    string
		arch    string
		tensors []gguf.TensorInfo
		want    bool
	}{
		{
			name:    "qwen35 legacy mtp marker",
			arch:    "qwen35",
			tensors: []gguf.TensorInfo{{Name: "mtp.fc.weight"}},
			want:    true,
		},
		{
			name:    "qwen35moe legacy mtp marker",
			arch:    "qwen35moe",
			tensors: []gguf.TensorInfo{{Name: "mtp.layers.0.attn_q.weight"}},
			want:    true,
		},
		{
			name:    "qwen35 without legacy mtp marker",
			arch:    "qwen35",
			tensors: nil,
			want:    false,
		},
		{
			name:    "other arch with mtp prefix",
			arch:    "qwen3next",
			tensors: []gguf.TensorInfo{{Name: "mtp.fc.weight"}},
			want:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := hasLegacyQwenMTPDraft(tt.arch, tt.tensors); got != tt.want {
				t.Fatalf("hasLegacyQwenMTPDraft() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHasMTPDraftAcrossShards(t *testing.T) {
	modelPath, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "qwen35"}, []*gguftest.Tensor{
		testGGUFTensor("blk.0.attn_q.weight", gguf.TensorTypeF32, []uint64{1}),
	})
	shardPath, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "unknown"}, []*gguftest.Tensor{
		testGGUFTensor("mtp.0.weight", gguf.TensorTypeF32, []uint64{1}),
	})
	model, err := LoadModel(modelPath, 0, shardPath)
	if err != nil {
		t.Fatal(err)
	}
	if !hasMTPDraft(model) {
		t.Fatal("hasMTPDraft() = false, want true for MTP tensors in a later shard")
	}
}

func testIntPtr(v int) *int {
	return &v
}

func testBoolPtr(v bool) *bool {
	return &v
}

func setFlashAttentionEnv(t *testing.T, value string, set bool) {
	t.Helper()

	if set {
		t.Setenv("OLLAMA_FLASH_ATTENTION", value)
		return
	}

	old, ok := os.LookupEnv("OLLAMA_FLASH_ATTENTION")
	if ok {
		t.Setenv("OLLAMA_FLASH_ATTENTION", old)
	}
	os.Unsetenv("OLLAMA_FLASH_ATTENTION")
}

func TestNormalizeEmbeddingError(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
		body       string
		wantStatus int
		wantMsg    string
	}{
		{
			name:       "physical batch size",
			statusCode: http.StatusInternalServerError,
			body:       `{"error":{"code":500,"message":"input (103 tokens) is too large to process. increase the physical batch size (current batch size: 30)"}}`,
			wantStatus: http.StatusRequestEntityTooLarge,
			wantMsg:    "the input length exceeds the context length",
		},
		{
			name:       "context length string error",
			statusCode: http.StatusInternalServerError,
			body:       `{"error":"input length exceeds the context length"}`,
			wantStatus: http.StatusRequestEntityTooLarge,
			wantMsg:    "the input length exceeds the context length",
		},
		{
			name:       "available context",
			statusCode: http.StatusBadRequest,
			body:       `{"error":{"message":"request (302 tokens) exceeds the available context size (256 tokens), try increasing it"}}`,
			wantStatus: http.StatusRequestEntityTooLarge,
			wantMsg:    "the input length exceeds the context length",
		},
		{
			name:       "unrelated error",
			statusCode: http.StatusInternalServerError,
			body:       `{"error":{"message":"backend failed"}}`,
			wantStatus: http.StatusInternalServerError,
			wantMsg:    "backend failed",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			status, msg := normalizeEmbeddingError(tt.statusCode, []byte(tt.body))
			if status != tt.wantStatus {
				t.Fatalf("status = %d, want %d", status, tt.wantStatus)
			}
			if msg != tt.wantMsg {
				t.Fatalf("message = %q, want %q", msg, tt.wantMsg)
			}
		})
	}
}

func TestLlamaServerCompletionWithLogprobs(t *testing.T) {
	// Verify logprobs are parsed from SSE streaming responses
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"content":"Hi","stop":false,"completion_probabilities":[{"token":"Hi","logprob":-0.5,"top_logprobs":[{"token":"Hi","logprob":-0.5},{"token":"Hello","logprob":-1.2}]}]}`)
		fmt.Fprintln(w, ``)
		fmt.Fprintln(w, `data: {"content":"","stop":true,"stop_type":"eos","timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	var responses []CompletionResponse
	opts := api.DefaultOptions()
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:      "test",
		Options:     &opts,
		Logprobs:    true,
		TopLogprobs: 2,
	}, func(cr CompletionResponse) {
		responses = append(responses, cr)
	})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	// First response should have logprobs
	if len(responses) < 1 {
		t.Fatal("expected at least 1 response")
	}
	if len(responses[0].Logprobs) == 0 {
		t.Fatal("expected logprobs in first response")
	}
	if responses[0].Logprobs[0].Token != "Hi" {
		t.Errorf("token = %q, want %q", responses[0].Logprobs[0].Token, "Hi")
	}
	if responses[0].Logprobs[0].Logprob != -0.5 {
		t.Errorf("logprob = %v, want -0.5", responses[0].Logprobs[0].Logprob)
	}
	if len(responses[0].Logprobs[0].TopLogprobs) != 2 {
		t.Errorf("top_logprobs len = %d, want 2", len(responses[0].Logprobs[0].TopLogprobs))
	}
}

func TestLlamaServerCompletionDoneCallbackAfterStreamClosed(t *testing.T) {
	var completionClosed atomic.Bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/completion":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"","stop":true,"stop_type":"eos","timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			time.Sleep(25 * time.Millisecond)
			completionClosed.Store(true)
		case "/tokenize":
			if !completionClosed.Load() {
				http.Error(w, "completion stream still active", http.StatusInternalServerError)
				return
			}
			fmt.Fprint(w, `{"tokens":[1,2,3]}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	opts := api.DefaultOptions()
	var callbackErr error
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "test",
		Options: &opts,
	}, func(cr CompletionResponse) {
		if !cr.Done {
			return
		}
		_, callbackErr = runner.Tokenize(t.Context(), "test")
	})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}
	if callbackErr != nil {
		t.Fatalf("Tokenize from Done callback failed: %v", callbackErr)
	}
}

func TestLlamaServerCompletionSamplingParams(t *testing.T) {
	var capturedReq llamaServerCompletionRequest

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		json.NewDecoder(r.Body).Decode(&capturedReq)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	opts := api.Options{
		Runner:           api.Runner{NumCtx: 2048},
		Temperature:      0.7,
		TopK:             40,
		TopP:             0.9,
		MinP:             0.05,
		NumPredict:       100,
		Stop:             []string{"</s>"},
		RepeatPenalty:    1.1,
		FrequencyPenalty: 0.5,
		PresencePenalty:  0.3,
		Seed:             42,
	}

	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "test",
		Options: &opts,
	}, func(cr CompletionResponse) {})
	if err != nil {
		t.Fatalf("Completion error: %v", err)
	}

	if capturedReq.Temperature != 0.7 {
		t.Errorf("temperature = %v, want 0.7", capturedReq.Temperature)
	}
	if capturedReq.TopK != 40 {
		t.Errorf("top_k = %v, want 40", capturedReq.TopK)
	}
	if capturedReq.TopP != 0.9 {
		t.Errorf("top_p = %v, want 0.9", capturedReq.TopP)
	}
	if capturedReq.NPredict != 100 {
		t.Errorf("n_predict = %v, want 100", capturedReq.NPredict)
	}
	if capturedReq.Seed != 42 {
		t.Errorf("seed = %v, want 42", capturedReq.Seed)
	}
	if capturedReq.RepeatPenalty != 1.1 {
		t.Errorf("repeat_penalty = %v, want 1.1", capturedReq.RepeatPenalty)
	}
	if len(capturedReq.Stop) != 1 || capturedReq.Stop[0] != "</s>" {
		t.Errorf("stop = %v, want [</s>]", capturedReq.Stop)
	}
}

func TestLlamaServerWaitUntilRunning(t *testing.T) {
	callCount := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callCount++
		if callCount < 3 {
			w.WriteHeader(503)
			fmt.Fprint(w, `{"status":"loading model"}`)
			return
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:      portInt,
		cmd:       fakeRunningCmd(),
		done:      make(chan struct{}),
		loadStart: time.Now(),
	}

	err := runner.WaitUntilRunning(t.Context())
	if err != nil {
		t.Fatalf("WaitUntilRunning error: %v", err)
	}
	if callCount < 3 {
		t.Errorf("expected at least 3 health checks, got %d", callCount)
	}
}

func TestMemoryParsingWriter(t *testing.T) {
	tests := []struct {
		name      string
		lines     []string
		wantGPU   float64 // MiB
		wantTotal float64 // MiB
	}{
		{
			name: "Metal + CPU",
			lines: []string{
				"llama_model_load_from_file_impl:        Metal model buffer size =  1234.56 MiB\n",
				"llama_model_load_from_file_impl:          CPU model buffer size =    56.78 MiB\n",
			},
			wantGPU:   1234.56,
			wantTotal: 1234.56 + 56.78,
		},
		{
			name: "CUDA multi-GPU + host",
			lines: []string{
				"llama_model_load_from_file_impl:        CUDA0 model buffer size =   800.00 MiB\n",
				"llama_model_load_from_file_impl:        CUDA1 model buffer size =   400.00 MiB\n",
				"llama_model_load_from_file_impl:    CUDA_Host model buffer size =   100.00 MiB\n",
			},
			wantGPU:   1200.00,
			wantTotal: 1300.00,
		},
		{
			name: "ROCm + host",
			lines: []string{
				"llama_model_load_from_file_impl:        ROCm0 model buffer size =  2000.00 MiB\n",
				"llama_model_load_from_file_impl:    ROCm_Host model buffer size =   150.00 MiB\n",
			},
			wantGPU:   2000.00,
			wantTotal: 2150.00,
		},
		{
			name: "Vulkan + host",
			lines: []string{
				"llama_model_load_from_file_impl:      Vulkan0 model buffer size =   500.00 MiB\n",
				"llama_model_load_from_file_impl:  Vulkan_Host model buffer size =    50.00 MiB\n",
			},
			wantGPU:   500.00,
			wantTotal: 550.00,
		},
		{
			name: "Metal Private + Mapped (both GPU memory)",
			lines: []string{
				"llama_model_load_from_file_impl: Metal_Private model buffer size =   300.00 MiB\n",
				"llama_model_load_from_file_impl:  Metal_Mapped model buffer size =    20.00 MiB\n",
			},
			wantGPU:   320.00, // both Private and Mapped are device memory
			wantTotal: 320.00,
		},
		{
			name:      "no buffer lines",
			lines:     []string{"some random log line\n"},
			wantGPU:   0,
			wantTotal: 0,
		},
		{
			name: "new b12111 kinds: layer input + rotation",
			lines: []string{
				"llama_context:         CUDA0 layer input buffer size =     4.00 MiB (16 layers)\n",
				"init_rotation:         CUDA0 rotation buffer size =    23.04 MiB\n",
				"init_rotation:     CUDA_Host rotation buffer size =     2.00 MiB\n",
			},
			wantGPU:   4.00 + 23.04,
			wantTotal: 4.00 + 23.04 + 2.00,
		},
		{
			name: "new b12257 kind: h_nextn",
			lines: []string{
				"h_nextn_dev_alloc:       MTL0 h_nextn buffer size =    16.01 MiB\n",
			},
			wantGPU:   16.01,
			wantTotal: 16.01,
		},
		{
			name: "fit probe buffers are replaced by final load",
			lines: []string{
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:        CUDA0 model buffer size =  1000.00 MiB\n",
				"llama_kv_cache:      CUDA0 KV buffer size =  2000.00 MiB\n",
				"sched_reserve:      CUDA0 compute buffer size =   300.00 MiB\n",
				"sched_reserve:  CUDA_Host compute buffer size =   400.00 MiB\n",
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:        CUDA0 model buffer size =  1100.00 MiB\n",
				"llama_kv_cache:      CUDA0 KV buffer size =  2200.00 MiB\n",
				"sched_reserve:      CUDA0 compute buffer size =   330.00 MiB\n",
				"sched_reserve:  CUDA_Host compute buffer size =   440.00 MiB\n",
				"alloc_compute_meta:  CUDA0 compute buffer size =    10.00 MiB\n",
				"llama_memory_recurrent:      CUDA0 RS buffer size =    20.00 MiB\n",
			},
			wantGPU:   1100 + 2200 + 330 + 10 + 20,
			wantTotal: 1100 + 2200 + 330 + 440 + 10 + 20,
		},
		{
			name: "rc21 fit probe accounting",
			lines: []string{
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:          CPU model buffer size =     0.00 MiB\n",
				"load_tensors:        CUDA0 model buffer size =     0.00 MiB\n",
				"load_tensors:        CUDA1 model buffer size =     0.00 MiB\n",
				"llama_context:  CUDA_Host  output buffer size =     0.95 MiB\n",
				"llama_kv_cache:      CUDA0 KV buffer size =     0.00 MiB\n",
				"llama_kv_cache:      CUDA1 KV buffer size =     0.00 MiB\n",
				"llama_memory_recurrent:      CUDA0 RS buffer size =    90.40 MiB\n",
				"llama_memory_recurrent:      CUDA1 RS buffer size =    59.23 MiB\n",
				"sched_reserve:      CUDA0 compute buffer size =  9952.25 MiB\n",
				"sched_reserve:      CUDA1 compute buffer size =  6436.28 MiB\n",
				"sched_reserve:  CUDA_Host compute buffer size =  8272.31 MiB\n",
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:          CPU model buffer size =   682.03 MiB\n",
				"load_tensors:        CUDA0 model buffer size =  8171.01 MiB\n",
				"load_tensors:        CUDA1 model buffer size =  6618.25 MiB\n",
				"llama_context:  CUDA_Host  output buffer size =     0.95 MiB\n",
				"llama_kv_cache:      CUDA0 KV buffer size =  9216.00 MiB\n",
				"llama_kv_cache:      CUDA1 KV buffer size =  7168.00 MiB\n",
				"llama_memory_recurrent:      CUDA0 RS buffer size =    90.40 MiB\n",
				"llama_memory_recurrent:      CUDA1 RS buffer size =    59.23 MiB\n",
				"sched_reserve:      CUDA0 compute buffer size =  9952.25 MiB\n",
				"sched_reserve:      CUDA1 compute buffer size =  6276.28 MiB\n",
				"sched_reserve:  CUDA_Host compute buffer size =  8272.31 MiB\n",
				"alloc_compute_meta:      CUDA0 compute buffer size =   248.10 MiB\n",
				"alloc_compute_meta:        CPU compute buffer size =    24.93 MiB\n",
			},
			wantGPU:   47799.52,
			wantTotal: 56779.74,
		},
		{
			// Hybrid attention prints one same-key KV line per cache
			// pool; both are live allocations and must sum.
			name: "hybrid attention KV pools accumulate",
			lines: []string{
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:  MTL0_Mapped model buffer size = 15967.91 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =  1664.00 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =   156.00 MiB\n",
			},
			wantGPU:   15967.91 + 1664 + 156,
			wantTotal: 15967.91 + 1664 + 156,
		},
		{
			name: "DSV4 compressor state buffers accumulate",
			lines: []string{
				"llama_dsv4_comp_state: CUDA0 DSV4 pre state buffer size = 64.00 MiB\n",
				"llama_dsv4_comp_state: CUDA0 DSV4 pre state buffer size = 32.00 MiB\n",
				"llama_dsv4_comp_state: CPU DSV4 post state buffer size = 16.00 MiB\n",
			},
			wantGPU:   64 + 32,
			wantTotal: 64 + 32 + 16,
		},
		{
			name: "LoRA buffers add to model memory",
			lines: []string{
				"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
				"llama_adapter_lora_init_impl: CUDA0 LoRA buffer size = 24.00 MiB\n",
				"llama_adapter_lora_init_impl: CPU LoRA buffer size = 8.00 MiB\n",
			},
			wantGPU:   1000 + 24,
			wantTotal: 1000 + 24 + 8,
		},
		{
			name: "later scheduler reservation replaces the old one",
			lines: []string{
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
				"common_speculative_init_result: loading draft model '/blobs/draft'\n",
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 300.00 MiB\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 500.00 MiB\n",
			},
			wantGPU:   1000 + 100 + 500,
			wantTotal: 1000 + 100 + 500,
		},
		{
			// Distilled from a muse-glimmer q8_0+DFlash load: draft
			// buffers add to the target's, not replace them.
			name: "speculative draft buffers add to the target's",
			lines: []string{
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:   CPU_Mapped model buffer size =  1362.69 MiB\n",
				"load_tensors:  MTL0_Mapped model buffer size = 28228.61 MiB\n",
				"llama_context:        CPU  output buffer size =     0.77 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =  1664.00 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =   156.00 MiB\n",
				"sched_reserve:       MTL0 compute buffer size =  1100.07 MiB\n",
				"sched_reserve:        CPU compute buffer size =   632.08 MiB\n",
				"common_speculative_init_result: loading draft model '/blobs/sha256-draft'\n",
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:  MTL0_Mapped model buffer size =  1543.17 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =    52.00 MiB\n",
				"sched_reserve:       MTL0 compute buffer size =   200.00 MiB\n",
			},
			wantGPU:   28228.61 + 1664 + 156 + 1100.07 + 1543.17 + 52 + 200,
			wantTotal: 28228.61 + 1664 + 156 + 1100.07 + 1543.17 + 52 + 200 + 1362.69 + 0.77 + 632.08,
		},
		{
			name: "projector estimate follows its observed backend",
			lines: []string{
				"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
				"load_tensors:        CUDA0 model buffer size = 15246.49 MiB\n",
				"srv    load_model: [mtmd] estimated worst-case memory usage of mmproj is 1700.98 MiB (took 36.34 ms)\n",
				"clip_ctx: CLIP using CUDA0 backend\n",
			},
			wantGPU:   15246.49 + 1700.98,
			wantTotal: 15246.49 + 1700.98,
		},
	}

	withinKiB := func(got, want uint64) bool {
		if got > want {
			return got-want <= 1024
		}
		return want-got <= 1024
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runner := &llamaServerRunner{vramByDevice: make(map[string]uint64)}
			w := &memoryParsingWriter{
				inner:  io.Discard,
				runner: runner,
			}

			for _, line := range tt.lines {
				w.Write([]byte(line))
			}

			expectedGPU := uint64(tt.wantGPU * 1024 * 1024)
			expectedTotal := uint64(tt.wantTotal * 1024 * 1024)

			if !withinKiB(runner.memGPU, expectedGPU) {
				t.Errorf("memGPU = %d, want %d", runner.memGPU, expectedGPU)
			}
			if !withinKiB(runner.memTotal, expectedTotal) {
				t.Errorf("memTotal = %d, want %d", runner.memTotal, expectedTotal)
			}

			total, vram := runner.MemorySize()
			if !withinKiB(total, expectedTotal) {
				t.Errorf("MemorySize total = %d, want %d", total, expectedTotal)
			}
			if !withinKiB(vram, expectedGPU) {
				t.Errorf("MemorySize vram = %d, want %d", vram, expectedGPU)
			}
		})
	}
}

func TestMemoryParsingWriterSplitDraftMarker(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, chunk := range []string{
		"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
		"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
		"common_speculative_init_result: loading dra",
		"ft model '/blobs/draft'\n",
		"load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n",
		"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
	} {
		if _, err := w.Write([]byte(chunk)); err != nil {
			t.Fatal(err)
		}
	}
	if want := uint64(1100 * 1024 * 1024); runner.memGPU != want {
		t.Fatalf("GPU after split draft marker = %d MiB, want 1100 MiB", runner.memGPU/(1024*1024))
	}
}

func TestMemoryParsingWriterIgnoresNonLoaderMarkers(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, line := range []string{
		"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
		"sched_reserve: CUDA0 compute buffer size = 20.00 MiB\n",
		"slot log: loading draft model\n",
		"slot log: loading model tensors\n",
		"slot log: sched_reserve: reserving\n",
		"slot prompt load_tensors: CUDA0 model buffer size = 9000.00 MiB\n",
		"slot prompt load_tensors: offloaded 0/43 layers to GPU\n",
		"slot prompt common_params_fit_impl: - CUDA0 (test): 3 layers (2 overflowing)\n",
		"slot prompt srv load_model: [mtmd] estimated worst-case memory usage of mmproj is 3000.00 MiB\n",
		"slot prompt clip_ctx: CLIP using CUDA9 backend\n",
		"slot prompt mtmd_subcontext: using CUDA9 backend\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if got := runner.memGPU / (1024 * 1024); got != 1020 {
		t.Errorf("GPU after unrelated log lines = %d MiB, want 1020 MiB", got)
	}
	if got := w.model(); got != memoryModelTarget {
		t.Errorf("model after unrelated log lines = %q, want target", got)
	}
	if runner.totalLayers != 0 || runner.gpuLayerOverflow != 0 || runner.memCPUProjector != 0 || w.projectorDevice != "" {
		t.Errorf("unrelated log lines changed layer or projector state: layers=%d overflow=%d projector=%d device=%q",
			runner.totalLayers, runner.gpuLayerOverflow, runner.memCPUProjector, w.projectorDevice)
	}

	for _, line := range []string{
		"common_speculative_init_result: loading draft model '/blobs/draft'\n",
		"load_tensors: CPU_Mapped model buffer size = 50.00 MiB\n",
		"slot log: speculative decoding context initialized\n",
		"slot log: failed to initialize speculative decoding context\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if got := w.model(); got != memoryModelDraft {
		t.Errorf("model after unrelated log lines = %q, want draft", got)
	}
	if got := runner.memCPUDraft / (1024 * 1024); got != 50 {
		t.Errorf("CPU draft after unrelated log lines = %d MiB, want 50 MiB", got)
	}
}

func TestMemoryParsingWriterChunkBoundaries(t *testing.T) {
	streams := []struct {
		name  string
		lines []string
	}{
		{
			name: "target draft and projector",
			lines: []string{
				"llama_prepare_model_devices: using device CUDA0 (test) (id) - 1000 MiB free\n",
				"load_tensors: loading model tensors\n",
				"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
				"common_speculative_init_result: loading draft model '/blobs/draft'\n",
				"load_tensors: loading model tensors\n",
				"load_tensors: CUDA0 model buffer size = 20.00 MiB\n",
				"srv load_model: [mtmd] estimated worst-case memory usage of mmproj is 30.00 MiB\n",
				"clip_ctx: CLIP using CUDA0 backend\n",
				"srv load_model: speculative decoding context initialized\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 40.00 MiB\n",
			},
		},
		{
			name: "discarded draft",
			lines: []string{
				"load_tensors: loading model tensors\n",
				"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
				"common_speculative_init_result: loading draft model '/blobs/draft'\n",
				"load_tensors: loading model tensors\n",
				"load_tensors: CUDA0 model buffer size = 20.00 MiB\n",
				"srv load_model: failed to initialize speculative decoding context\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 40.00 MiB\n",
			},
		},
	}
	for _, tt := range streams {
		t.Run(tt.name, func(t *testing.T) {
			whole := &llamaServerRunner{systemFreeAtLoad: make(map[string]uint64)}
			chunked := &llamaServerRunner{systemFreeAtLoad: make(map[string]uint64)}
			wholeWriter := &memoryParsingWriter{inner: io.Discard, runner: whole}
			chunkWriter := &memoryParsingWriter{inner: io.Discard, runner: chunked}
			for _, line := range tt.lines {
				if _, err := wholeWriter.Write([]byte(line)); err != nil {
					t.Fatal(err)
				}
				for _, b := range []byte(line) {
					if _, err := chunkWriter.Write([]byte{b}); err != nil {
						t.Fatal(err)
					}
				}
				if whole.memGPU != chunked.memGPU || whole.memTotal != chunked.memTotal ||
					!reflect.DeepEqual(whole.vramByDevice, chunked.vramByDevice) ||
					!reflect.DeepEqual(whole.systemFreeAtLoad, chunked.systemFreeAtLoad) {
					t.Fatalf("after %q, whole = %d/%d MiB, chunked = %d/%d MiB", line,
						whole.memGPU/(1024*1024), whole.memTotal/(1024*1024),
						chunked.memGPU/(1024*1024), chunked.memTotal/(1024*1024))
				}
			}
		})
	}
}

func TestMemoryParsingWriterOversizedLine(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	if _, err := w.Write(bytes.Repeat([]byte("x"), maxMemoryLogLine+1)); err != nil {
		t.Fatal(err)
	}
	if len(w.line) != 0 || !w.discardLine {
		t.Fatalf("oversized line retained %d bytes; discard = %t", len(w.line), w.discardLine)
	}
	if _, err := w.Write([]byte("\nload_tensors: CUDA0 model buffer size = 10.00 MiB\n")); err != nil {
		t.Fatal(err)
	}
	if got, want := runner.memGPU, uint64(10*1024*1024); got != want {
		t.Errorf("GPU after oversized line = %d MiB, want %d MiB", got/(1024*1024), want/(1024*1024))
	}
}

func FuzzMemoryParsingWriter(f *testing.F) {
	for _, seed := range []string{
		"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
		"common_speculative_init_result: loading draft model '/blobs/draft'\n",
		"srv load_model: [mtmd] estimated worst-case memory usage of mmproj is 30.00 MiB\nclip_ctx: CLIP using CUDA0 backend\n",
		"srv load_model: failed to initialize speculative decoding context\n",
	} {
		f.Add([]byte(seed), uint8(1))
	}
	f.Fuzz(func(t *testing.T, data []byte, chunkSize uint8) {
		if len(data) > 8192 {
			t.Skip()
		}
		whole := &llamaServerRunner{systemFreeAtLoad: make(map[string]uint64)}
		chunked := &llamaServerRunner{systemFreeAtLoad: make(map[string]uint64)}
		wholeWriter := &memoryParsingWriter{inner: io.Discard, runner: whole}
		chunkWriter := &memoryParsingWriter{inner: io.Discard, runner: chunked}
		if _, err := wholeWriter.Write(data); err != nil {
			t.Fatal(err)
		}
		step := int(chunkSize) + 1
		for len(data) > 0 {
			n := min(step, len(data))
			if _, err := chunkWriter.Write(data[:n]); err != nil {
				t.Fatal(err)
			}
			data = data[n:]
		}
		if whole.memTotal != chunked.memTotal || whole.memGPU != chunked.memGPU ||
			whole.memModelFileBacked != chunked.memModelFileBacked ||
			whole.memCPUMappedModel != chunked.memCPUMappedModel ||
			whole.memCPUProjector != chunked.memCPUProjector ||
			!reflect.DeepEqual(whole.vramByDevice, chunked.vramByDevice) ||
			!reflect.DeepEqual(whole.systemFreeAtLoad, chunked.systemFreeAtLoad) ||
			!bytes.Equal(wholeWriter.line, chunkWriter.line) ||
			wholeWriter.discardLine != chunkWriter.discardLine {
			t.Fatal("accounting differs by write chunk size")
		}
		if len(wholeWriter.line) > maxMemoryLogLine || len(chunkWriter.line) > maxMemoryLogLine {
			t.Fatal("retained line exceeds limit")
		}
	})
}

func TestMemoryParsingWriterMultiGPUReservations(t *testing.T) {
	runner := &llamaServerRunner{vramByDevice: make(map[string]uint64)}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, line := range []string{
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
		"load_tensors: CUDA1 model buffer size = 200.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 50.00 MiB\n",
		"sched_reserve: CUDA1 compute buffer size = 80.00 MiB\n",
		"common_speculative_init_result: loading draft model '/blobs/draft'\n",
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 10.00 MiB\n",
		"load_tensors: CUDA1 model buffer size = 20.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 30.00 MiB\n",
		"sched_reserve: CUDA1 compute buffer size = 40.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 35.00 MiB\n",
		"sched_reserve: CUDA1 compute buffer size = 45.00 MiB\n",
		"srv load_model: [mtmd] estimated worst-case memory usage of mmproj is 100.00 MiB\n",
		"clip_ctx: CLIP using CUDA1 backend\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	for device, wantMiB := range map[string]uint64{
		"CUDA0": 100 + 50 + 10 + 35,
		"CUDA1": 200 + 80 + 20 + 45 + 100,
	} {
		if got := runner.vramByDevice[device] / (1024 * 1024); got != wantMiB {
			t.Errorf("%s = %d MiB, want %d MiB", device, got, wantMiB)
		}
	}
}

func TestMemoryParsingWriterMTPDraftContext(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, line := range []string{
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
		"llama_kv_cache: CUDA0 KV buffer size = 100.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 50.00 MiB\n",
		"common_speculative_init_result: creating MTP draft context against the target model '/blobs/target'\n",
		"llama_kv_cache: CUDA0 KV buffer size = 20.00 MiB\n",
		"h_nextn_dev_alloc: CUDA0 h_nextn buffer size = 10.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 30.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 40.00 MiB\n",
		"srv load_model: speculative decoding context initialized\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 60.00 MiB\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if got, want := runner.memGPU/(1024*1024), uint64(1000+100+60+20+10+40); got != want {
		t.Errorf("MTP GPU usage = %d MiB, want %d MiB", got, want)
	}
}

func TestMemoryParsingWriterDiscardedDraft(t *testing.T) {
	for _, failure := range []string{
		"srv load_model: failed to initialize speculative decoding context: unsupported draft",
		"srv load_model: speculative decoding not supported by this context",
	} {
		t.Run(failure, func(t *testing.T) {
			runner := &llamaServerRunner{}
			w := &memoryParsingWriter{inner: io.Discard, runner: runner}
			for _, line := range []string{
				"load_tensors: loading model tensors, this can take a while...\n",
				"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 100.00 MiB\n",
				"common_speculative_init_result: loading draft model '/blobs/draft'\n",
				"load_tensors: loading model tensors, this can take a while...\n",
				"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
				"load_tensors: CPU_Mapped model buffer size = 50.00 MiB\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 200.00 MiB\n",
				failure + "\n",
				"sched_reserve: reserving ...\n",
				"sched_reserve: CUDA0 compute buffer size = 150.00 MiB\n",
			} {
				if _, err := w.Write([]byte(line)); err != nil {
					t.Fatal(err)
				}
			}
			if got, want := runner.memGPU/(1024*1024), uint64(1000+150); got != want {
				t.Errorf("GPU usage after draft failure = %d MiB, want %d MiB", got, want)
			}
			if runner.memCPUDraft != 0 {
				t.Errorf("CPU draft usage after draft failure = %d, want 0", runner.memCPUDraft)
			}
		})
	}
}

func TestMemoryParsingWriterBoltReservationSequence(t *testing.T) {
	runner := &llamaServerRunner{
		systemFreeAtLoad: make(map[string]uint64),
		vramByDevice:     make(map[string]uint64),
	}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	// Distilled from a Bolt CUDA load: two live target KV pools, a separate
	// draft, projector memory, and successive scheduler reservations.
	load := []string{
		"srv load_model: [mtmd] estimated worst-case memory usage of mmproj is 1158.57 MiB\n",
		"llama_prepare_model_devices: using device CUDA0 (test) (id) - 96691 MiB free\n",
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 3023.05 MiB\n",
		"llama_kv_cache: CUDA0 KV buffer size = 2048.00 MiB\n",
		"llama_kv_cache: CUDA0 KV buffer size = 100.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 1030.09 MiB\n",
		"common_speculative_init_result: loading draft model '/blobs/draft'\n",
		"llama_prepare_model_devices: using device CUDA0 (test) (id) - 90413 MiB free\n",
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 687.62 MiB\n",
		"llama_kv_cache: CUDA0 KV buffer size = 60.00 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 2152.04 MiB\n",
		"clip_ctx: CLIP using CUDA0 backend\n",
		"reserve_compute_meta: CUDA0 compute buffer size = 101.27 MiB\n",
		"reserve_compute_meta: CUDA0 compute buffer size = 101.19 MiB\n",
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 4201.04 MiB\n",
		"srv load_model: speculative decoding context initialized\n",
	}
	for _, line := range load {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	mib := func(size float64) uint64 { return uint64(size * 1024 * 1024) }
	want := mib(1158.57) + mib(3023.05) + mib(2048) + mib(100) + mib(1030.09) + mib(687.62) + mib(60) + mib(4201.04)
	if got := runner.memGPU; got != want {
		t.Fatalf("GPU after load = %.2f MiB, want %.2f MiB", float64(got)/(1024*1024), float64(want)/(1024*1024))
	}
	if got := runner.systemFreeAtLoad["CUDA0"]; got != 96691*1024*1024 {
		t.Errorf("pre-load free = %d MiB, want 96691 MiB", got/(1024*1024))
	}
	for _, line := range []string{
		"sched_reserve: reserving ...\n",
		"sched_reserve: CUDA0 compute buffer size = 1030.09 MiB\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if got := runner.memGPU; got != want {
		t.Errorf("GPU after request = %.2f MiB, want unchanged %.2f MiB", float64(got)/(1024*1024), float64(want)/(1024*1024))
	}
}

func TestMemoryParsingWriterProjectorAccounting(t *testing.T) {
	for _, tt := range []struct {
		name, backend, source string
		wantGPU               uint64
	}{
		{name: "legacy GPU", backend: "CUDA0", source: "clip_ctx: CLIP using ", wantGPU: 100},
		{name: "legacy CPU", backend: "CPU", source: "clip_ctx: CLIP using ", wantGPU: 0},
		{name: "current GPU", backend: "CUDA0", source: "mtmd_subcontext: using ", wantGPU: 100},
		{name: "current CPU", backend: "CPU", source: "mtmd_subcontext: using ", wantGPU: 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			runner := &llamaServerRunner{}
			w := &memoryParsingWriter{inner: io.Discard, runner: runner}
			for _, line := range []string{
				"srv load_model: [mtmd] estimated worst-case memory usage of mmproj is 100.00 MiB\n",
				tt.source + tt.backend + " backend\n",
				"reserve_compute_meta: " + tt.backend + " compute buffer size = 20.00 MiB\n",
				"llm_load_tensors: offloaded 1/1 layers to GPU\n",
			} {
				if _, err := w.Write([]byte(line)); err != nil {
					t.Fatal(err)
				}
			}
			if got := runner.memGPU / (1024 * 1024); got != tt.wantGPU {
				t.Errorf("GPU estimate = %d MiB, want %d MiB", got, tt.wantGPU)
			}
			total, vram := runner.MemorySize()
			if total != 100*1024*1024 || vram != tt.wantGPU*1024*1024 {
				t.Errorf("MemorySize = %d/%d MiB, want 100/%d MiB", total/(1024*1024), vram/(1024*1024), tt.wantGPU)
			}
		})
	}
}

func TestMemoryParsingWriterResetAfterFailedLoad(t *testing.T) {
	runner := &llamaServerRunner{systemFreeAtLoad: make(map[string]uint64)}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	runner.output = w
	for _, line := range []string{
		"llama_prepare_model_devices: using device CUDA0 (test) (id) - 1000 MiB free\n",
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
		"common_speculative_init_result: loading draft model '/blobs/draft'\n",
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 10.00 MiB\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if got := runner.systemFreeAtLoad["CUDA0"]; got != 1000*1024*1024 {
		t.Fatalf("initial free = %d MiB, want 1000 MiB", got/(1024*1024))
	}
	runner.resetLoadAccounting()
	for _, line := range []string{
		"llama_prepare_model_devices: using device CUDA0 (test) (id) - 900 MiB free\n",
		"load_tensors: loading model tensors, this can take a while...\n",
		"load_tensors: CUDA0 model buffer size = 80.00 MiB\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if got := runner.memGPU; got != 80*1024*1024 {
		t.Errorf("GPU after retry = %d MiB, want 80 MiB", got/(1024*1024))
	}
	if got := runner.systemFreeAtLoad["CUDA0"]; got != 900*1024*1024 {
		t.Errorf("free after retry = %d MiB, want 900 MiB", got/(1024*1024))
	}
}

func TestMemoryParsingWriterRecordsOutputActivityWithoutNewline(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}

	runner.startLoadTracking(time.Now())
	before := time.Now()
	if _, err := w.Write([]byte("...")); err != nil {
		t.Fatal(err)
	}
	if got := runner.lastLoadActivity(); got.Before(before) {
		t.Fatalf("lastLoadActivity = %v, want after %v", got, before)
	}
}

func TestMemoryParsingWriterIgnoresOutputActivityAfterLoadTrackingStops(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}

	runner.startLoadTracking(time.Now())
	if _, err := w.Write([]byte(".")); err != nil {
		t.Fatal(err)
	}
	lastActivity := runner.lastLoadActivity()

	runner.stopLoadTracking()
	if _, err := w.Write([]byte(".")); err != nil {
		t.Fatal(err)
	}
	if got := runner.lastLoadActivity(); !got.Equal(lastActivity) {
		t.Fatalf("lastLoadActivity changed after tracking stopped: got %v, want %v", got, lastActivity)
	}
}

func TestMemoryParsingPerDevice(t *testing.T) {
	tests := []struct {
		name       string
		lines      []string
		wantDevice map[string]uint64 // device name → expected MiB
	}{
		{
			name: "CUDA multi-GPU all buffer types",
			lines: []string{
				"load_tensors:        CUDA0 model buffer size =   852.89 MiB\n",
				"load_tensors:        CUDA1 model buffer size =  1065.46 MiB\n",
				"load_tensors:   CPU_Mapped model buffer size =   308.23 MiB\n",
				"llama_kv_cache:      CUDA0 KV buffer size =  1920.00 MiB\n",
				"llama_kv_cache:      CUDA1 KV buffer size =  1664.00 MiB\n",
				"sched_reserve:      CUDA0 compute buffer size =   378.04 MiB\n",
				"sched_reserve:      CUDA1 compute buffer size =   408.55 MiB\n",
				"sched_reserve:  CUDA_Host compute buffer size =   268.05 MiB\n",
			},
			wantDevice: map[string]uint64{
				"CUDA0": 852 + 1920 + 378, // model + KV + compute (approx MiB)
				"CUDA1": 1065 + 1664 + 408,
			},
		},
		{
			name: "Metal with mapped buffers",
			lines: []string{
				"load_tensors:  MTL0_Mapped model buffer size =  1918.35 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =   448.00 MiB\n",
				"sched_reserve:       MTL0 compute buffer size =   256.50 MiB\n",
				"sched_reserve:        CPU compute buffer size =    20.01 MiB\n",
			},
			wantDevice: map[string]uint64{
				"MTL0": 1918 + 448 + 256, // Mapped model weights + KV + compute (all GPU)
			},
		},
		{
			name: "ROCm single GPU",
			lines: []string{
				"load_tensors:        ROCm0 model buffer size =  1918.35 MiB\n",
				"llama_kv_cache:      ROCm0 KV buffer size =   448.00 MiB\n",
				"sched_reserve:      ROCm0 compute buffer size =   256.50 MiB\n",
				"sched_reserve:  ROCm_Host compute buffer size =    20.01 MiB\n",
			},
			wantDevice: map[string]uint64{
				"ROCm0": 1918 + 448 + 256,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runner := &llamaServerRunner{vramByDevice: make(map[string]uint64)}
			w := &memoryParsingWriter{inner: io.Discard, runner: runner}

			for _, line := range tt.lines {
				w.Write([]byte(line))
			}

			for dev, wantMiB := range tt.wantDevice {
				got := runner.vramByDevice[dev] / (1024 * 1024) // convert to MiB
				// Allow ~1 MiB tolerance for floating point
				if got < wantMiB-2 || got > wantMiB+2 {
					t.Errorf("vramByDevice[%q] = %d MiB, want ~%d MiB", dev, got, wantMiB)
				}
			}

			// Verify host/mapped buffers are NOT in per-device tracking
			for dev := range runner.vramByDevice {
				if !isGPUBuffer(dev) {
					t.Errorf("non-GPU buffer %q found in vramByDevice", dev)
				}
			}
		})
	}
}

func TestMemoryParsingWriterConcurrentReads(t *testing.T) {
	runner := &llamaServerRunner{
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
		devicePCIAtLoad:  make(map[string]string),
		gpus: []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{ID: "0", Library: "CUDA"},
				Name:        "CUDA0",
				TotalMemory: 16000 * 1024 * 1024,
			},
		},
	}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	lines := [][]byte{
		[]byte("common_params_fit_impl: getting device memory data for initial parameters:\n"),
		[]byte("using device CUDA0 (NVIDIA GPU) (0000:01:00.0) - 12000 MiB free\n"),
		[]byte("load_tensors:        CUDA0 model buffer size =  1000.00 MiB\n"),
		[]byte("llama_kv_cache:      CUDA0 KV buffer size =  2000.00 MiB\n"),
		[]byte("sched_reserve:      CUDA0 compute buffer size =   300.00 MiB\n"),
		[]byte("llm_load_tensors: offloaded 33/33 layers to GPU\n"),
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 1000 {
			for _, line := range lines {
				_, _ = w.Write(line)
			}
		}
	}()

	for {
		select {
		case <-done:
			return
		default:
			runner.MemorySize()
			runner.VRAMByGPU(ml.DeviceID{ID: "0", Library: "CUDA"})
			runner.GetDeviceInfos(context.Background())
		}
	}
}

func TestMemoryParsingWriterMemorySizeFullOffload(t *testing.T) {
	tests := []struct {
		name             string
		lines            []string
		wantProcessTotal uint64
		wantProcessVRAM  uint64
	}{
		{
			name: "fully offloaded",
			lines: []string{
				"llm_load_tensors: offloading 32 repeating layers to GPU\n",
				"llm_load_tensors: offloaded 33/33 layers to GPU\n",
			},
			wantProcessTotal: 80,
			wantProcessVRAM:  80,
		},
		{
			name: "partially offloaded",
			lines: []string{
				"llm_load_tensors: offloaded 22/33 layers to GPU\n",
			},
			wantProcessTotal: 100,
			wantProcessVRAM:  80,
		},
		{
			name: "missing offload line",
			lines: []string{
				"llm_load_tensors: offloading 32 repeating layers to GPU\n",
			},
			wantProcessTotal: 100,
			wantProcessVRAM:  80,
		},
		{
			name: "latest offload line wins",
			lines: []string{
				"llm_load_tensors: offloaded 0/33 layers to GPU\n",
				"llm_load_tensors: offloaded 33/33 layers to GPU\n",
			},
			wantProcessTotal: 80,
			wantProcessVRAM:  80,
		},
		{
			// The draft's own layer counts must not overwrite the
			// target's partial-offload status.
			name: "draft offload counts do not overwrite the target's",
			lines: []string{
				"llm_load_tensors: offloaded 40/53 layers to GPU\n",
				"common_speculative_init_result: loading draft model '/blobs/x'\n",
				"load_tensors: offloaded 6/6 layers to GPU\n",
			},
			wantProcessTotal: 100,
			wantProcessVRAM:  80,
		},
		{
			name: "draft fit overflow does not change full target offload",
			lines: []string{
				"llm_load_tensors: offloaded 43/43 layers to GPU\n",
				"common_speculative_init_result: loading draft model '/blobs/draft'\n",
				"common_params_fit_impl:   - CUDA0 (test): 3 layers ( 2 overflowing), 100 MiB used, 50 MiB free\n",
				"load_tensors: offloaded 3/6 layers to GPU\n",
			},
			wantProcessTotal: 80,
			wantProcessVRAM:  80,
		},
		{
			name: "fit overflow suppresses full offload mask",
			lines: []string{
				"common_params_fit_impl:   - ROCm0 (AMD Radeon RX 6700 XT): 25 layers ( 5 overflowing),  11065 MiB used,   1036 MiB free\n",
				"llm_load_tensors: offloaded 25/25 layers to GPU\n",
			},
			wantProcessTotal: 100,
			wantProcessVRAM:  80,
		},
		{
			name: "fit without overflow still masks full offload",
			lines: []string{
				"common_params_fit_impl:   - ROCm0 (AMD Radeon Pro W7900): 34 layers ( 0 overflowing),  32765 MiB used,   1144 MiB free\n",
				"llm_load_tensors: offloaded 34/34 layers to GPU\n",
			},
			wantProcessTotal: 80,
			wantProcessVRAM:  80,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runner := &llamaServerRunner{memTotal: 100, memGPU: 80}
			w := &memoryParsingWriter{inner: io.Discard, runner: runner}
			for _, line := range tt.lines {
				if _, err := w.Write([]byte(line)); err != nil {
					t.Fatal(err)
				}
			}

			total, vram := runner.MemorySize()
			if total != tt.wantProcessTotal || vram != tt.wantProcessVRAM {
				t.Fatalf("MemorySize() = %d/%d, want %d/%d", total, vram, tt.wantProcessTotal, tt.wantProcessVRAM)
			}
		})
	}
}

func TestMemoryParsingWriterFullTargetWithDraft(t *testing.T) {
	tests := []struct {
		name       string
		draftLines []string
		wantTotal  uint64 // MiB
		wantVRAM   uint64 // MiB
	}{
		{
			name: "GPU draft",
			draftLines: []string{
				"load_tensors: offloaded 6/6 layers to GPU\n",
				"load_tensors: CUDA0 model buffer size = 100.00 MiB\n",
				"llama_kv_cache: CUDA0 KV buffer size = 8.00 MiB\n",
			},
			wantTotal: 1000 + 100 + 8,
			wantVRAM:  1000 + 100 + 8,
		},
		{
			name: "CPU draft",
			draftLines: []string{
				"load_tensors: offloaded 0/6 layers to GPU\n",
				"load_tensors: CPU_Mapped model buffer size = 100.00 MiB\n",
				"llama_kv_cache: CPU KV buffer size = 8.00 MiB\n",
			},
			wantTotal: 1000 + 100 + 8,
			wantVRAM:  1000,
		},
		{
			name: "partial draft",
			draftLines: []string{
				"load_tensors: offloaded 3/6 layers to GPU\n",
				"load_tensors: CPU_Mapped model buffer size = 60.00 MiB\n",
				"load_tensors: CUDA0 model buffer size = 40.00 MiB\n",
				"llama_kv_cache: CPU KV buffer size = 4.00 MiB\n",
				"llama_kv_cache: CUDA0 KV buffer size = 4.00 MiB\n",
			},
			wantTotal: 1000 + 60 + 40 + 4 + 4,
			wantVRAM:  1000 + 40 + 4,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The 500 MiB CPU_Mapped target buffer is the host-resident token
			// embeddings a full offload keeps on the CPU.
			runner := &llamaServerRunner{expectedHostModel: 500 << 20}
			w := &memoryParsingWriter{inner: io.Discard, runner: runner}
			lines := []string{
				"load_tensors: offloaded 43/43 layers to GPU\n",
				"load_tensors: CPU_Mapped model buffer size = 500.00 MiB\n",
				"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
				"sched_reserve: CUDA_Host compute buffer size = 100.00 MiB\n",
				"common_speculative_init_result: loading draft model '/blobs/draft'\n",
			}
			lines = append(lines, tt.draftLines...)
			lines = append(lines,
				"llama_context: CUDA_Host output buffer size = 2.00 MiB\n",
				"srv load_model: speculative decoding context initialized\n")
			for _, line := range lines {
				if _, err := w.Write([]byte(line)); err != nil {
					t.Fatal(err)
				}
			}

			total, vram := runner.MemorySize()
			if total != tt.wantTotal*1024*1024 || vram != tt.wantVRAM*1024*1024 {
				t.Errorf("MemorySize() = %d/%d MiB, want %d/%d MiB", total/(1024*1024), vram/(1024*1024), tt.wantTotal, tt.wantVRAM)
			}
		})
	}
}

func TestMemoryParsingWriterFullTargetWithCPUExtras(t *testing.T) {
	runner := &llamaServerRunner{expectedHostModel: 500 << 20}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, line := range []string{
		"load_tensors: offloaded 33/33 layers to GPU\n",
		"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n",
		"load_tensors: CPU_Mapped model buffer size = 500.00 MiB\n",
		"llama_adapter_lora_init_impl: CPU LoRA buffer size = 8.00 MiB\n",
		"llama_dsv4_comp_state: CPU DSV4 pre state buffer size = 16.00 MiB\n",
		"llama_context: CPU layer input buffer size = 2.00 MiB\n",
		"init_rotation: CPU rotation buffer size = 4.00 MiB\n",
		"h_nextn_dev_alloc: CPU h_nextn buffer size = 1.00 MiB\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	total, vram := runner.MemorySize()
	if total != 1031*1024*1024 || vram != 1000*1024*1024 {
		t.Errorf("MemorySize = %d/%d MiB, want 1031/1000 MiB", total/(1024*1024), vram/(1024*1024))
	}
}

func TestMemoryParsingWriterMemorySizeMmapPartialOffload(t *testing.T) {
	tests := []struct {
		name          string
		fileSizeBytes int64 // sparse model file size; 0 means no model file on disk
		lines         []string
		wantTotalMiB  float64
		wantVRAMMiB   float64
	}{
		{
			// Numbers from https://github.com/ollama/ollama/issues/16637: a
			// 13.26 GiB MoE GGUF offloaded 48/49 layers with mmap on. The
			// CPU_Mapped buffer spans nearly the whole file because the first
			// and last tensors stay on CPU, re-counting the weights already
			// accounted to the CUDA0 buffer.
			name:          "CUDA partial offload with mmap",
			fileSizeBytes: 13578 * 1024 * 1024, // 13.26 GiB
			lines: []string{
				"load_tensors: offloaded 48/49 layers to GPU\n",
				"load_tensors:        CUDA0 model buffer size = 12900.00 MiB\n",
				"load_tensors:   CPU_Mapped model buffer size = 13260.00 MiB\n",
				"llama_kv_cache:      CUDA0 KV buffer size =   460.00 MiB\n",
				"sched_reserve:      CUDA0 compute buffer size =   350.00 MiB\n",
				"sched_reserve:  CUDA_Host compute buffer size =   270.00 MiB\n",
			},
			// Weights counted once (13578) + KV + compute, not ~26.6 GiB.
			wantTotalMiB: 13578 + 460 + 350 + 270,
			wantVRAMMiB:  12900 + 460 + 350,
		},
		{
			// Captured from llama-server on Apple Silicon (SmolLM2 360M Q8_0,
			// 368.50 MiB GGUF, -ngl 20 of 33, mmap on): CPU_Mapped and
			// MTL0_Mapped each span nearly the whole file.
			name:          "Metal partial offload with mmap",
			fileSizeBytes: 386400256, // 368.50 MiB
			lines: []string{
				"load_tensors: offloaded 20/33 layers to GPU\n",
				"load_tensors:   CPU_Mapped model buffer size =   364.31 MiB\n",
				"load_tensors:   CPU_REPACK model buffer size =   129.49 MiB\n",
				"load_tensors:  MTL0_Mapped model buffer size =   366.80 MiB\n",
				"llama_context:        CPU  output buffer size =     0.75 MiB\n",
				"llama_kv_cache:        CPU KV buffer size =    32.50 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =    47.50 MiB\n",
				"sched_reserve:       MTL0 compute buffer size =    20.76 MiB\n",
				"sched_reserve:        CPU compute buffer size =    24.51 MiB\n",
			},
			// CPU_Mapped (364.31) and MTL0_Mapped (366.80) both span the file, so
			// the file-backed overlap is 364.31+366.80-368.50 = 362.61; only that
			// is trimmed from the reclaimable CPU_Mapped page cache. CPU_REPACK is
			// a real copy and is kept. Result: file once + REPACK + output + KV +
			// compute.
			wantTotalMiB: 368.50 + 129.49 + 0.75 + 32.50 + 47.50 + 20.76 + 24.51,
			wantVRAMMiB:  366.80 + 47.50 + 20.76,
		},
		{
			// dhiltgen's llama3.2 CPU-only case (PR #16709 review): mmap on,
			// nothing offloaded. CPU_Mapped equals the file and CPU_REPACK is a
			// real repacked copy. With no device buffer to overlap, the repack
			// must not be trimmed: report file + repack, not just the file.
			name:          "CPU-only mmap with repack is not trimmed",
			fileSizeBytes: 1919 * 1024 * 1024, // ~1918.35 MiB file, CPU_Mapped span fits within
			lines: []string{
				"load_tensors: offloaded 0/29 layers to GPU\n",
				"load_tensors:   CPU_Mapped model buffer size =  1918.35 MiB\n",
				"load_tensors:   CPU_REPACK model buffer size =  1299.38 MiB\n",
				"llama_kv_cache:        CPU KV buffer size =   112.00 MiB\n",
				"sched_reserve:        CPU compute buffer size =    72.00 MiB\n",
			},
			wantTotalMiB: 1918.35 + 1299.38 + 112.00 + 72.00,
			wantVRAMMiB:  0,
		},
		{
			// use_mmap=false: weights are copied into plain CPU buffers and
			// the REPACK copy legitimately exceeds the file size. No trim.
			name:          "no mmap is unchanged",
			fileSizeBytes: 386404992,
			lines: []string{
				"load_tensors: offloaded 20/33 layers to GPU\n",
				"load_tensors:          CPU model buffer size =   234.82 MiB\n",
				"load_tensors:   CPU_REPACK model buffer size =   129.49 MiB\n",
				"load_tensors:         MTL0 model buffer size =   132.00 MiB\n",
				"llama_kv_cache:       MTL0 KV buffer size =    47.50 MiB\n",
			},
			wantTotalMiB: 234.82 + 129.49 + 132.00 + 47.50,
			wantVRAMMiB:  132.00 + 47.50,
		},
		{
			// Model file size unknown (stat failure): keep parsed sizes as-is.
			name:          "missing model file is unchanged",
			fileSizeBytes: 0,
			lines: []string{
				"load_tensors: offloaded 48/49 layers to GPU\n",
				"load_tensors:        CUDA0 model buffer size = 12900.00 MiB\n",
				"load_tensors:   CPU_Mapped model buffer size = 13260.00 MiB\n",
			},
			wantTotalMiB: 12900 + 13260,
			wantVRAMMiB:  12900,
		},
		{
			// Mapped buffers that fit within the file budget cover disjoint
			// file ranges: nothing is double-counted, nothing to trim.
			name:          "mapped buffers within file size are unchanged",
			fileSizeBytes: 13578 * 1024 * 1024,
			lines: []string{
				"load_tensors: offloaded 24/49 layers to GPU\n",
				"load_tensors:        CUDA0 model buffer size =  6500.00 MiB\n",
				"load_tensors:   CPU_Mapped model buffer size =  7000.00 MiB\n",
			},
			wantTotalMiB: 6500 + 7000,
			wantVRAMMiB:  6500,
		},
	}

	withinKiB := func(got, want uint64) bool {
		if got > want {
			return got-want <= 1024
		}
		return want-got <= 1024
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runner := &llamaServerRunner{vramByDevice: make(map[string]uint64)}
			if tt.fileSizeBytes > 0 {
				modelPath := filepath.Join(t.TempDir(), "model.gguf")
				f, err := os.Create(modelPath)
				if err != nil {
					t.Fatal(err)
				}
				if err := f.Truncate(tt.fileSizeBytes); err != nil {
					f.Close()
					t.Fatal(err)
				}
				if err := f.Close(); err != nil {
					t.Fatal(err)
				}
				runner.modelPath = modelPath
			}

			w := &memoryParsingWriter{inner: io.Discard, runner: runner}
			for _, line := range tt.lines {
				if _, err := w.Write([]byte(line)); err != nil {
					t.Fatal(err)
				}
			}

			total, vram := runner.MemorySize()
			wantTotal := uint64(tt.wantTotalMiB * 1024 * 1024)
			wantVRAM := uint64(tt.wantVRAMMiB * 1024 * 1024)
			if !withinKiB(total, wantTotal) {
				t.Errorf("MemorySize total = %d (%.2f MiB), want %d (%.2f MiB)",
					total, float64(total)/1024/1024, wantTotal, tt.wantTotalMiB)
			}
			if !withinKiB(vram, wantVRAM) {
				t.Errorf("MemorySize vram = %d (%.2f MiB), want %d (%.2f MiB)",
					vram, float64(vram)/1024/1024, wantVRAM, tt.wantVRAMMiB)
			}
		})
	}
}

func TestVRAMByGPU(t *testing.T) {
	runner := &llamaServerRunner{
		vramByDevice: map[string]uint64{
			"CUDA0": 1000 * 1024 * 1024,
			"CUDA1": 2000 * 1024 * 1024,
		},
		gpus: []ml.DeviceInfo{
			{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0"},
			{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, Name: "CUDA1"},
		},
	}

	got0 := runner.VRAMByGPU(ml.DeviceID{ID: "0", Library: "CUDA"})
	if got0 != 1000*1024*1024 {
		t.Errorf("VRAMByGPU(CUDA:0) = %d, want %d", got0, 1000*1024*1024)
	}

	got1 := runner.VRAMByGPU(ml.DeviceID{ID: "1", Library: "CUDA"})
	if got1 != 2000*1024*1024 {
		t.Errorf("VRAMByGPU(CUDA:1) = %d, want %d", got1, 2000*1024*1024)
	}

	// Unknown device returns 0
	gotUnknown := runner.VRAMByGPU(ml.DeviceID{ID: "9", Library: "CUDA"})
	if gotUnknown != 0 {
		t.Errorf("VRAMByGPU(unknown) = %d, want 0", gotUnknown)
	}
}

func TestGetDeviceInfos(t *testing.T) {
	runner := &llamaServerRunner{
		vramByDevice: map[string]uint64{
			"CUDA0": 3000 * 1024 * 1024,
		},
		gpus: []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{ID: "0", Library: "CUDA"},
				Name:        "CUDA0",
				TotalMemory: 16000 * 1024 * 1024,
				FreeMemory:  15000 * 1024 * 1024, // stale value from discovery
			},
		},
	}

	infos := runner.GetDeviceInfos(context.Background())
	if len(infos) != 1 {
		t.Fatalf("expected 1 device, got %d", len(infos))
	}
	// Free should be Total - Used, not the stale discovery value
	expectedFree := uint64((16000 - 3000) * 1024 * 1024)
	if infos[0].FreeMemory != expectedFree {
		t.Errorf("FreeMemory = %d, want %d", infos[0].FreeMemory, expectedFree)
	}
}

func TestGetDeviceInfosMinOfTwo(t *testing.T) {
	// External consumer scenario: system reports less free than our accounting expects
	runner := &llamaServerRunner{
		vramByDevice: map[string]uint64{
			"CUDA0": 3000 * 1024 * 1024, // we used 3GB
		},
		systemFreeAtLoad: map[string]uint64{
			"CUDA0": 12000 * 1024 * 1024, // system said 12GB free at load time (external app using 4GB)
		},
		gpus: []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{ID: "0", Library: "CUDA"},
				Name:        "CUDA0",
				TotalMemory: 16000 * 1024 * 1024, // 16GB total
			},
		},
	}

	infos := runner.GetDeviceInfos(context.Background())
	// Our accounting: 16000 - 3000 = 13000 MB free
	// System-based: 12000 - 3000 = 9000 MB free (external consumer detected)
	// Min = 9000 MB
	expectedFree := uint64(9000 * 1024 * 1024)
	if infos[0].FreeMemory != expectedFree {
		t.Errorf("FreeMemory = %d MiB, want %d MiB (min-of-two should detect external consumer)",
			infos[0].FreeMemory/(1024*1024), expectedFree/(1024*1024))
	}
}

func TestGetDeviceInfosSystemOptimistic(t *testing.T) {
	// Platform where system over-reports free (e.g., Metal shared memory)
	runner := &llamaServerRunner{
		vramByDevice: map[string]uint64{
			"MTL0": 5000 * 1024 * 1024, // we used 5GB
		},
		systemFreeAtLoad: map[string]uint64{
			"MTL0": 100000 * 1024 * 1024, // system says 100GB free (unified memory, unreliable)
		},
		gpus: []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{ID: "0", Library: "Metal"},
				Name:        "MTL0",
				TotalMemory: 100000 * 1024 * 1024,
			},
		},
	}

	infos := runner.GetDeviceInfos(context.Background())
	// Our accounting: 100000 - 5000 = 95000 MB
	// System-based: 100000 - 5000 = 95000 MB
	// Min = 95000 MB (both agree, system isn't lying here)
	expectedFree := uint64(95000 * 1024 * 1024)
	if infos[0].FreeMemory != expectedFree {
		t.Errorf("FreeMemory = %d MiB, want %d MiB",
			infos[0].FreeMemory/(1024*1024), expectedFree/(1024*1024))
	}
}

func TestIsGPUBuffer(t *testing.T) {
	gpu := []string{
		"Metal", "Metal_Private", "CUDA0", "CUDA1", "ROCm0", "Vulkan0", "MUSA0",
		"MTL0_Mapped", "MTL0_REPACK", "CUDA0_Mapped",
	}
	for _, name := range gpu {
		if !isGPUBuffer(name) {
			t.Errorf("isGPUBuffer(%q) = false, want true", name)
		}
	}
	notGPU := []string{
		"CPU", "BLAS", "CUDA_Host", "ROCm_Host", "Vulkan_Host",
		"CPU_Mapped", "CPU_REPACK",
	}
	for _, name := range notGPU {
		if isGPUBuffer(name) {
			t.Errorf("isGPUBuffer(%q) = true, want false", name)
		}
	}
}

func TestAccumulatedToolCallsRejectsInvalidArguments(t *testing.T) {
	_, err := accumulatedToolCalls(map[int]*llamaServerToolCallAccumulator{
		0: {
			name:      "weather",
			arguments: `{"city":`,
		},
	})
	if err == nil {
		t.Fatal("expected invalid tool call arguments to return an error")
	}
	if !strings.Contains(err.Error(), "weather") {
		t.Fatalf("expected function name in error, got %v", err)
	}
}

func TestLlamaServerChatTemplateKwargs(t *testing.T) {
	tests := []struct {
		name  string
		think *api.ThinkValue
		want  map[string]any
	}{
		{
			name: "unset",
		},
		{
			name:  "disabled",
			think: &api.ThinkValue{Value: false},
			want:  map[string]any{"enable_thinking": false},
		},
		{
			name:  "enabled uses template default effort",
			think: &api.ThinkValue{Value: true},
			want:  map[string]any{"enable_thinking": true},
		},
		{
			name:  "explicit effort",
			think: &api.ThinkValue{Value: "high"},
			want: map[string]any{
				"enable_thinking":  true,
				"reasoning_effort": "high",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := llamaServerChatTemplateKwargs(tt.think)
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("kwargs = %#v, want %#v", got, tt.want)
			}
		})
	}
}

func TestLlamaServerChatMessageConvertsToolCalls(t *testing.T) {
	args := api.NewToolCallFunctionArguments()
	args.Set("command", "ls")

	msg, err := llamaServerChatMessage(Message{
		Role: "assistant",
		ToolCalls: []api.ToolCall{{
			ID: "call_1",
			Function: api.ToolCallFunction{
				Index:     2,
				Name:      "bash",
				Arguments: args,
			},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}

	toolCalls, ok := msg["tool_calls"].([]llamaServerChatToolCall)
	if !ok || len(toolCalls) != 1 {
		t.Fatalf("expected one llama-server tool call, got %#v", msg["tool_calls"])
	}
	if toolCalls[0].Index != 2 || toolCalls[0].Type != "function" || toolCalls[0].Function.Name != "bash" {
		t.Fatalf("unexpected tool call metadata: %#v", toolCalls[0])
	}
	if toolCalls[0].Function.Arguments != `{"command":"ls"}` {
		t.Fatalf("expected string-encoded arguments, got %#v", toolCalls[0])
	}
}

func TestLlamaServerChatMessageConvertsMediaParts(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n")
	webp, err := base64.StdEncoding.DecodeString("UklGRhwAAABXRUJQVlA4TA8AAAAvAAAAAAcQ/Y/+ByKi/wEA")
	if err != nil {
		t.Fatal(err)
	}
	wav := []byte("RIFF\x00\x00\x00\x00WAVE")
	mp3 := []byte("ID3\x04\x00\x00")

	msg, err := llamaServerChatMessage(Message{
		Role:    "user",
		Content: "describe these",
		Media:   []MediaData{NewMediaData(0, png), NewMediaData(1, webp), NewMediaData(2, wav), NewMediaData(3, mp3)},
	})
	if err != nil {
		t.Fatal(err)
	}

	parts, ok := msg["content"].([]map[string]any)
	if !ok || len(parts) != 5 {
		t.Fatalf("expected five content parts, got %#v", msg["content"])
	}
	if parts[1]["type"] != "image_url" {
		t.Fatalf("expected image_url for PNG, got %#v", parts[1])
	}
	if imageURL := parts[1]["image_url"].(map[string]any)["url"]; imageURL != "data:image/png;base64,"+base64.StdEncoding.EncodeToString(png) {
		t.Fatalf("expected PNG to pass through unchanged, got %#v", imageURL)
	}
	if imageURL := parts[2]["image_url"].(map[string]any)["url"].(string); !strings.HasPrefix(imageURL, "data:image/png;base64,") {
		t.Fatalf("expected WebP to be converted to PNG, got %q", imageURL)
	}
	for i, want := range []string{"wav", "mp3"} {
		part := parts[i+3]
		if part["type"] != "input_audio" {
			t.Fatalf("expected input_audio for %s, got %#v", want, part)
		}
		audio, ok := part["input_audio"].(map[string]any)
		if !ok {
			t.Fatalf("expected input_audio payload for %s, got %#v", want, part["input_audio"])
		}
		if audio["format"] != want {
			t.Fatalf("expected %s format, got %#v", want, audio["format"])
		}
		if audio["data"] == "" {
			t.Fatalf("expected base64 audio data for %s", want)
		}
	}
}

func TestFindLlamaServer(t *testing.T) {
	// This just tests that the function doesn't panic and returns a reasonable error
	// when the binary doesn't exist in the expected locations
	_, err := FindLlamaServer()
	// In the test environment, it may or may not exist depending on whether
	// cmake was run. Just verify it doesn't panic.
	_ = err
}

func loadTestGGUF(t *testing.T, kv gguftest.KV) *gguf.Model {
	t.Helper()

	_, model := writeTestGGUF(t, kv, nil)
	return model
}

func writeTestGGUF(t *testing.T, kv gguftest.KV, tensors []*gguftest.Tensor) (string, *gguf.Model) {
	t.Helper()

	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := gguftest.Write(f, kv, tensors); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	model, err := LoadModel(f.Name(), 0)
	if err != nil {
		t.Fatal(err)
	}
	return f.Name(), model
}

func testGGUFTensor(name string, kind gguf.TensorType, shape []uint64) *gguftest.Tensor {
	tensor := &gguftest.Tensor{
		Name:  name,
		Type:  kind,
		Shape: shape,
	}
	tensor.WriterTo = bytes.NewReader(make([]byte, tensor.Size()))
	return tensor
}

// fakeRunningCmd returns an exec.Cmd that looks like it's still running
// (ProcessState is nil, which is the case before Wait() completes).
// Registers cleanup via t.Cleanup to prevent zombie processes.
func fakeRunningCmd() *exec.Cmd {
	cmd := exec.Command("sleep", "3600")
	cmd.Start()
	// Note: cleanup happens when the test binary exits since we can't
	// pass *testing.T here without changing all call sites. The OS will
	// SIGKILL children when the test process exits.
	return cmd
}

// TestLlamaServerCompletionThinkingFormat checks that a format on a thinking
// response is one request carrying a grammar: a schema is converted by an
// empty completion once per schema, "json" needs no conversion, the grammar
// wraps the format rules behind the closing string, and content and metrics
// pass through unchanged.
func TestLlamaServerCompletionThinkingFormat(t *testing.T) {
	schema := json.RawMessage(`{"type":"object"}`)
	converted := "root ::= \"{\" space \"}\"\nspace ::= | \" \"\n"
	sseLines := []string{
		`data: {"content":"Let me think.</think>","stop":false,"timings":{"cache_n":2,"prompt_n":3,"prompt_ms":10,"predicted_n":3,"predicted_ms":15}}`,
		`data: {"content":"{}","stop":false,"timings":{"cache_n":2,"prompt_n":3,"prompt_ms":10,"predicted_n":4,"predicted_ms":20}}`,
		`data: {"content":"","stop":true,"stop_type":"eos","timings":{"cache_n":2,"prompt_n":3,"prompt_ms":10,"predicted_n":4,"predicted_ms":20}}`,
	}

	var conversions atomic.Int32
	grammars := make(chan string, 8)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		var reqBody struct {
			Prompt         any             `json:"prompt"`
			NPredict       *int            `json:"n_predict"`
			JsonSchema     json.RawMessage `json:"json_schema"`
			Grammar        string          `json:"grammar"`
			ResponseFields []string        `json:"response_fields"`
		}
		if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
			t.Errorf("invalid request body: %v", err)
			return
		}
		if len(reqBody.ResponseFields) > 0 {
			conversions.Add(1)
			if !reflect.DeepEqual(reqBody.Prompt, []any{[]any{}}) || reqBody.NPredict == nil || *reqBody.NPredict != 0 {
				t.Errorf("conversion request prompt %v n_predict %v, want an empty token prompt and no generation", reqBody.Prompt, reqBody.NPredict)
			}
			if !bytes.Equal(reqBody.JsonSchema, schema) || !reflect.DeepEqual(reqBody.ResponseFields, []string{"generation_settings/grammar"}) {
				t.Errorf("conversion request schema %s fields %v", reqBody.JsonSchema, reqBody.ResponseFields)
			}
			json.NewEncoder(w).Encode(map[string]string{"generation_settings/grammar": converted})
			return
		}
		if reqBody.JsonSchema != nil {
			t.Errorf("completion carried schema %s", reqBody.JsonSchema)
		}
		grammars <- reqBody.Grammar
		w.Header().Set("Content-Type", "text/event-stream")
		for _, line := range sseLines {
			fmt.Fprintln(w, line)
			fmt.Fprintln(w)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:    portInt,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	complete := func(format json.RawMessage) string {
		var responses []CompletionResponse
		opts := api.DefaultOptions()
		err := runner.Completion(t.Context(), CompletionRequest{
			Prompt:        "test prompt",
			Format:        format,
			ThinkingClose: []string{"</think>"},
			Options:       &opts,
		}, func(cr CompletionResponse) {
			responses = append(responses, cr)
		})
		if err != nil {
			t.Fatalf("Completion error: %v", err)
		}
		var content strings.Builder
		for _, resp := range responses[:len(responses)-1] {
			content.WriteString(resp.Content)
		}
		if got := content.String(); got != "Let me think.</think>{}" {
			t.Errorf("streamed content = %q", got)
		}
		final := responses[len(responses)-1]
		if !final.Done || final.DoneReason != DoneReasonStop || final.EvalCount != 4 || final.PromptEvalCount != 5 {
			t.Errorf("final response = %+v, want done with 4 generated and 5 prompt tokens", final)
		}
		return <-grammars
	}

	for range 2 {
		grammar := complete(schema)
		if !strings.HasPrefix(grammar, "root ::= ollama-thinking-0\n") || !strings.Contains(grammar, "ollama-format ::= \"{\" space \"}\"\n") {
			t.Errorf("grammar does not wrap the converted schema:\n%s", grammar)
		}
	}
	if got := conversions.Load(); got != 1 {
		t.Errorf("schema converted %d times, want once", got)
	}

	grammar := complete(json.RawMessage(`"json"`))
	if !strings.HasPrefix(grammar, "root ::= ollama-thinking-0\n") || !strings.Contains(grammar, "ollama-format   ::= object\n") {
		t.Errorf("grammar does not wrap the json grammar:\n%s", grammar)
	}
	if got := conversions.Load(); got != 1 {
		t.Errorf("json format converted a schema, %d conversions", got)
	}
}

func TestVRAMByGPUFilteredSingleDevice(t *testing.T) {
	// CUDA1 alone under CUDA_VISIBLE_DEVICES logs as CUDA0.
	gpus := []ml.DeviceInfo{{
		DeviceID:    ml.DeviceID{ID: "1", Library: "CUDA"},
		FilterID:    "GPU-c0d3444b",
		Name:        "CUDA1",
		TotalMemory: 24000 * 1024 * 1024,
	}}
	runner := &llamaServerRunner{
		vramByDevice:     map[string]uint64{"CUDA0": 17000 * 1024 * 1024},
		systemFreeAtLoad: map[string]uint64{"CUDA0": 23500 * 1024 * 1024},
		gpus:             gpus,
		deviceLogNames:   runnerDeviceLogNames(gpus, ml.GetDevicesEnv(gpus)),
	}

	if got := runner.VRAMByGPU(gpus[0].DeviceID); got != 17000*1024*1024 {
		t.Errorf("VRAMByGPU(CUDA1) = %d, want %d", got, 17000*1024*1024)
	}
	infos := runner.GetDeviceInfos(context.Background())
	if want := uint64((23500 - 17000) * 1024 * 1024); infos[0].FreeMemory != want {
		t.Errorf("FreeMemory = %d, want %d", infos[0].FreeMemory, want)
	}
}

func TestRunnerDeviceLogNames(t *testing.T) {
	cuda0 := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0"}
	cuda1 := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, Name: "CUDA1"}
	metal := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "Metal"}, Name: "MTL0"}

	tests := []struct {
		name string
		gpus []ml.DeviceInfo
		env  map[string]string
		want map[ml.DeviceID]string
	}{
		{"filtered second device", []ml.DeviceInfo{cuda1}, map[string]string{"CUDA_VISIBLE_DEVICES": "1"}, map[ml.DeviceID]string{cuda1.DeviceID: "CUDA0"}},
		{"filtered both devices", []ml.DeviceInfo{cuda0, cuda1}, map[string]string{"CUDA_VISIBLE_DEVICES": "0,1"}, map[ml.DeviceID]string{cuda0.DeviceID: "CUDA0", cuda1.DeviceID: "CUDA1"}},
		{"unfiltered keeps discovery name", []ml.DeviceInfo{cuda1}, nil, map[ml.DeviceID]string{cuda1.DeviceID: "CUDA1"}},
		{"unfiltered library", []ml.DeviceInfo{metal}, map[string]string{"CUDA_VISIBLE_DEVICES": "0"}, map[ml.DeviceID]string{metal.DeviceID: "MTL0"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := runnerDeviceLogNames(tt.gpus, tt.env)
			if len(got) != len(tt.want) {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
			for id, name := range tt.want {
				if got[id] != name {
					t.Errorf("name for %v = %q, want %q", id, got[id], name)
				}
			}
		})
	}
}

// TestRunnerDeviceLogNamesFromDevicesEnv uses the env GetDevicesEnv builds,
// so the mapping follows the child's real numbering per backend.
func TestRunnerDeviceLogNamesFromDevicesEnv(t *testing.T) {
	dev := func(lib, id, name string) ml.DeviceInfo {
		return ml.DeviceInfo{DeviceID: ml.DeviceID{ID: id, Library: lib}, FilterID: "f-" + id, Name: name}
	}
	cuda0, cuda1 := dev("CUDA", "0", "CUDA0"), dev("CUDA", "1", "CUDA1")
	rocm1 := dev("ROCm", "1", "ROCm1")
	vk1 := dev("Vulkan", "1", "Vulkan1")

	tests := []struct {
		name string
		gpus []ml.DeviceInfo
		want []string
	}{
		{"cuda second card alone", []ml.DeviceInfo{cuda1}, []string{"CUDA0"}},
		{"cuda group in reverse order", []ml.DeviceInfo{cuda1, cuda0}, []string{"CUDA0", "CUDA1"}},
		{"rocm second card alone", []ml.DeviceInfo{rocm1}, []string{"ROCm0"}},
		{"vulkan second card alone", []ml.DeviceInfo{vk1}, []string{"Vulkan0"}},
		// Mixed vendors: CUDA is left unfiltered, ROCm is always filtered.
		{"mixed cuda and rocm", []ml.DeviceInfo{cuda1, rocm1}, []string{"CUDA1", "ROCm0"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if runtime.GOOS != "linux" && slices.ContainsFunc(tt.gpus, func(g ml.DeviceInfo) bool { return g.Library == "ROCm" }) {
				t.Skip("ROCm filter variable is platform dependent")
			}
			env := ml.GetDevicesEnv(tt.gpus)
			got := runnerDeviceLogNames(tt.gpus, env)
			for i, gpu := range tt.gpus {
				if got[gpu.DeviceID] != tt.want[i] {
					t.Errorf("%s (env %v) = %q, want %q", gpu.Name, env, got[gpu.DeviceID], tt.want[i])
				}
			}
		})
	}
}

func TestIncompleteGPUOffload(t *testing.T) {
	base := func() *llamaServerRunner {
		opts := api.DefaultOptions()
		return &llamaServerRunner{
			options:           opts,
			gpus:              []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0"}},
			vramByDevice:      map[string]uint64{"CUDA0": 15 << 30},
			totalLayers:       31,
			gpuLayers:         31,
			expectedHostModel: 577 << 20,
			memHostModel:      577 << 20,
		}
	}

	if r := base(); r.incompleteGPUOffload() != "" {
		t.Fatalf("full offload reported incomplete: %q", r.incompleteGPUOffload())
	}

	cases := map[string]func(*llamaServerRunner){
		"layers on CPU":         func(r *llamaServerRunner) { r.gpuLayers = 20 },
		"fit overflow":          func(r *llamaServerRunner) { r.gpuLayerOverflow = 2 },
		"experts moved to host": func(r *llamaServerRunner) { r.memHostModel = 11203 << 20 }, // 2026-11-03 22:35 gemma4 load
		"fit shortfall":         func(r *llamaServerRunner) { r.fitShortfall = true },
	}
	for name, mutate := range cases {
		r := base()
		mutate(r)
		if r.incompleteGPUOffload() == "" {
			t.Errorf("%s: not reported", name)
		}
	}

	r := base()
	r.gpuLayers = 20
	r.options.NumGPU = 20
	if got := r.incompleteGPUOffload(); got != "" {
		t.Errorf("explicit partial num_gpu reported: %q", got)
	}

	r = base()
	r.vramByDevice = map[string]uint64{}
	r.gpuLayers = 0
	if got := r.incompleteGPUOffload(); got != "" {
		t.Errorf("unparsed logs reported: %q", got)
	}
}

// TestMemorySizeWeightsMovedToHost: "offloaded 31/31 layers" with 11 GiB of
// weights in CUDA_Host must not be reported as 100% GPU.
func TestMemorySizeWeightsMovedToHost(t *testing.T) {
	r := &llamaServerRunner{
		memTotal:          (3130 + 11203 + 552) << 20,
		memGPU:            (3130 + 552) << 20,
		totalLayers:       31,
		gpuLayers:         31,
		memHostModel:      11203 << 20,
		expectedHostModel: 577 << 20,
	}
	total, vram := r.MemorySize()
	if total == vram {
		t.Fatalf("MemorySize total == vram (%d) with weights in host memory", total)
	}

	r.memHostModel = 577 << 20
	r.memTotal = r.memGPU + r.memHostModel
	if total, vram := r.MemorySize(); total != vram {
		t.Errorf("full offload: total %d != vram %d", total, vram)
	}
}

// TestParseC3OffloadLog feeds the 2026-11-03 22:35 gemma4 load (scheduler
// placed it on an occupied GPU; --fit moved the experts to host) through the
// log parser.
func TestParseC3OffloadLog(t *testing.T) {
	r := &llamaServerRunner{
		vramByDevice:      map[string]uint64{},
		systemFreeAtLoad:  map[string]uint64{},
		totalLayers:       31,
		expectedHostModel: 577 << 20,
		options:           api.DefaultOptions(),
		gpus:              []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, Name: "CUDA1"}},
	}
	w := &memoryParsingWriter{inner: io.Discard, runner: r}
	for _, line := range []string{
		"common_params_fit_impl: projected to use 14663 MiB of device memory vs. 6428 MiB of free device memory\n",
		"common_params_fit_impl: cannot meet free memory target of 2170 MiB, need to reduce device memory by 10405 MiB\n",
		"load_tensors: offloaded 31/31 layers to GPU\n",
		"load_tensors:        CUDA0 model buffer size =  3129.88 MiB\n",
		"load_tensors:    CUDA_Host model buffer size = 11203.03 MiB\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	if !r.fitShortfall {
		t.Error("fit shortfall not parsed")
	}
	if r.memHostModel < 11000<<20 {
		t.Errorf("host model bytes = %d", r.memHostModel)
	}
	if r.incompleteGPUOffload() == "" {
		t.Error("C3 load not reported as incomplete")
	}
}

// Real llama-server load logs (2x RTX 3090, CUDA): a gemma4 26B-A4B target
// with an external gemma4-assistant draft and iSWA caches, and a qwen35
// target with a built-in MTP draft context. Before the parser attributed
// buffers per model, the draft's lines replaced the target's and ollama ps
// showed gemma at 1.2 GB. nvidia-smi reported 20140 and 21026 MiB for these
// processes; the parsed figures fall short only by the CUDA context, which
// llama.cpp does not log.
func TestMemoryParsingWriterRealDraftLoads(t *testing.T) {
	tests := []struct {
		file          string
		embeddings    uint64 // host-resident token embeddings, MiB
		wantVRAMMiB   uint64
		wantHostModel uint64 // target-only host weights, MiB
		nvidiaSMIMiB  uint64
	}{
		{"testdata/memory_gemma4_draft.log", 748, 19809, 748, 20140},
		{"testdata/memory_qwen35_mtp.log", 682, 20716, 682, 21026},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			b, err := os.ReadFile(tt.file)
			if err != nil {
				t.Fatal(err)
			}
			runner := &llamaServerRunner{expectedHostModel: tt.embeddings << 20}
			w := &memoryParsingWriter{inner: io.Discard, runner: runner}
			if _, err := w.Write(b); err != nil {
				t.Fatal(err)
			}

			total, vram := runner.MemorySize()
			if total != vram {
				// Both models are fully offloaded: host-mapped token
				// embeddings (target and draft) are not CPU use, or ollama ps
				// shows a CPU/GPU split for a model entirely on the GPU.
				t.Errorf("total = %d MiB, want VRAM %d MiB", total>>20, vram>>20)
			}
			if got := vram >> 20; got != tt.wantVRAMMiB {
				t.Errorf("VRAM = %d MiB, want %d MiB", got, tt.wantVRAMMiB)
			}
			if gap := tt.nvidiaSMIMiB - vram>>20; vram>>20 > tt.nvidiaSMIMiB || gap > 512 {
				t.Errorf("VRAM %d MiB is not within the CUDA context (512 MiB) below nvidia-smi's %d MiB", vram>>20, tt.nvidiaSMIMiB)
			}
			if got := runner.memHostModel >> 20; got != tt.wantHostModel {
				t.Errorf("host model = %d MiB, want %d MiB (target only, not the draft)", got, tt.wantHostModel)
			}
			if reason := runner.incompleteGPUOffload(); reason != "" {
				t.Errorf("full offload reported incomplete: %s", reason)
			}
		})
	}
}

func TestLlamaServerPreservesNestedToolHistory(t *testing.T) {
	for _, arguments := range []string{`{"query":"example"}`, `{"box":{"z":1,"a":2},"rows":[{"y":3,"b":4}]}`} {
		t.Run(arguments, func(t *testing.T) {
			var args api.ToolCallFunctionArguments
			if err := json.Unmarshal([]byte(arguments), &args); err != nil {
				t.Fatal(err)
			}
			m, err := llamaServerChatMessage(Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "one", Function: api.ToolCallFunction{Name: "edit", Arguments: args}}}})
			if err != nil {
				t.Fatal(err)
			}
			got := m["tool_calls"].([]llamaServerChatToolCall)
			if len(got) != 1 || got[0].Function.Arguments != arguments {
				t.Fatalf("prepared tool history = %#v, want %s", got, arguments)
			}
		})
	}
}

func TestLlamaServerRejectsMediaWithTokenizedPrompt(t *testing.T) {
	runner, _, generated := noShiftTestServer(t, 3)
	opts := api.DefaultOptions()
	err := runner.Completion(t.Context(), CompletionRequest{
		Prompt: "[img-0] describe", Options: &opts, Shift: false,
		Media: []MediaData{NewMediaData(0, []byte("image"))},
	}, func(CompletionResponse) {})
	var status api.StatusError
	if !errors.As(err, &status) || status.StatusCode != http.StatusBadRequest || *generated {
		t.Fatalf("generated %v, error %v", *generated, err)
	}
}
