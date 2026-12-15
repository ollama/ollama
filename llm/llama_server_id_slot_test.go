package llm

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
	"golang.org/x/sync/semaphore"
)

func TestLlamaServerForwardsIDSlot(t *testing.T) {
	var body map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/completion":
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("invalid completion request body: %v", err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
		case "/v1/chat/completions":
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("invalid chat request body: %v", err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"ok"}}]}`)
			fmt.Fprintln(w, `data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
			fmt.Fprintln(w, `data: [DONE]`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	runner := &llamaServerRunner{
		port:    srv.Listener.Addr().(*net.TCPAddr).Port,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	roundTripOptions := func(t *testing.T, options map[string]any) map[string]any {
		t.Helper()
		data, err := json.Marshal(options)
		if err != nil {
			t.Fatalf("marshalling options: %v", err)
		}
		var decoded map[string]any
		if err := json.Unmarshal(data, &decoded); err != nil {
			t.Fatalf("unmarshalling options: %v", err)
		}
		return decoded
	}

	openAIChatOptions := func(t *testing.T) map[string]any {
		t.Helper()
		var req openai.ChatCompletionRequest
		if err := json.Unmarshal([]byte(`{"model":"test","messages":[{"role":"user","content":"hi"}],"id_slot":0}`), &req); err != nil {
			t.Fatalf("unmarshalling chat completion request: %v", err)
		}
		converted, err := openai.FromChatRequest(req)
		if err != nil {
			t.Fatalf("converting chat completion request: %v", err)
		}
		return roundTripOptions(t, converted.Options)
	}

	openAICompletionOptions := func(t *testing.T) map[string]any {
		t.Helper()
		var req openai.CompletionRequest
		if err := json.Unmarshal([]byte(`{"model":"test","prompt":"hi","id_slot":0}`), &req); err != nil {
			t.Fatalf("unmarshalling completion request: %v", err)
		}
		converted, err := openai.FromCompleteRequest(req)
		if err != nil {
			t.Fatalf("converting completion request: %v", err)
		}
		return roundTripOptions(t, converted.Options)
	}

	openAIResponsesOptions := func(t *testing.T) map[string]any {
		t.Helper()
		var req openai.ResponsesRequest
		if err := json.Unmarshal([]byte(`{"model":"test","input":"hi","id_slot":0}`), &req); err != nil {
			t.Fatalf("unmarshalling responses request: %v", err)
		}
		converted, err := openai.FromResponsesRequest(req)
		if err != nil {
			t.Fatalf("converting responses request: %v", err)
		}
		return roundTripOptions(t, converted.Options)
	}

	tests := []struct {
		name    string
		options func(*testing.T) map[string]any
		run     func(*llamaServerRunner, *api.Options) error
	}{
		{
			name: "api chat options",
			options: func(*testing.T) map[string]any {
				return map[string]any{"id_slot": float64(0)}
			},
			run: func(r *llamaServerRunner, opts *api.Options) error {
				return r.Chat(t.Context(), ChatRequest{
					Messages: []api.Message{{Role: "user", Content: "hi"}},
					Options:  opts,
				}, func(ChatResponse) {})
			},
		},
		{
			name: "api generate options",
			options: func(*testing.T) map[string]any {
				return map[string]any{"id_slot": float64(0)}
			},
			run: func(r *llamaServerRunner, opts *api.Options) error {
				return r.Completion(t.Context(), CompletionRequest{
					Prompt:  "hi",
					Options: opts,
				}, func(CompletionResponse) {})
			},
		},
		{
			name:    "openai chat completions",
			options: openAIChatOptions,
			run: func(r *llamaServerRunner, opts *api.Options) error {
				return r.Chat(t.Context(), ChatRequest{
					Messages: []api.Message{{Role: "user", Content: "hi"}},
					Options:  opts,
				}, func(ChatResponse) {})
			},
		},
		{
			name:    "openai completions",
			options: openAICompletionOptions,
			run: func(r *llamaServerRunner, opts *api.Options) error {
				return r.Completion(t.Context(), CompletionRequest{
					Prompt:  "hi",
					Options: opts,
				}, func(CompletionResponse) {})
			},
		},
		{
			name:    "openai responses",
			options: openAIResponsesOptions,
			run: func(r *llamaServerRunner, opts *api.Options) error {
				return r.Chat(t.Context(), ChatRequest{
					Messages: []api.Message{{Role: "user", Content: "hi"}},
					Options:  opts,
				}, func(ChatResponse) {})
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body = nil
			opts := api.DefaultOptions()
			if err := opts.FromMap(tt.options(t)); err != nil {
				t.Fatalf("parsing options: %v", err)
			}
			if err := tt.run(runner, &opts); err != nil {
				t.Fatalf("request failed: %v", err)
			}
			got, ok := body["id_slot"].(float64)
			if !ok {
				t.Fatalf("id_slot not forwarded to llama-server, body = %#v", body)
			}
			if got != 0 {
				t.Fatalf("id_slot = %v, want 0", got)
			}
		})
	}
}
