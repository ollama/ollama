package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

func createQwen4UnclosedThinkingModel(t *testing.T, s *Server, name, tmpl string) {
	t.Helper()

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:    name,
		Files:    map[string]string{"file.gguf": digest},
		Parser:   "qwen4",
		Template: tmpl,
		Info: map[string]any{
			"model_family": "qwen4",
			"capabilities": []any{"completion", "thinking"},
		},
		Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("create model: status = %d, body = %s", w.Code, w.Body.String())
	}
}

func TestChatHandlerRecoversUnclosedThinkingOnNormalStop(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	const answer = "Reasoning that turned into the final answer without a closing tag."

	weatherTool := api.Tool{
		Type: "function",
		Function: api.ToolFunction{
			Name: "get_weather",
			Parameters: api.ToolFunctionParameters{
				Type:       "object",
				Properties: testPropsMap(map[string]api.ToolProperty{"city": {Type: api.PropertyType{"string"}}}),
				Required:   []string{"city"},
			},
		},
	}

	tests := []struct {
		name         string
		responses    []llm.CompletionResponse
		tools        []api.Tool
		wantContent  string
		wantThinking string
		wantCalls    int
	}{
		{
			name: "normal_stop",
			responses: []llm.CompletionResponse{
				{Content: "Reasoning that turned into "},
				{Content: "the final answer without a closing tag.", Done: true, DoneReason: llm.DoneReasonStop},
			},
			wantContent:  answer,
			wantThinking: answer,
		},
		{
			name: "length_cap",
			responses: []llm.CompletionResponse{
				{Content: "Reasoning that turned into "},
				{Content: "the final answer without a closing tag.", Done: true, DoneReason: llm.DoneReasonLength},
			},
			wantContent:  "",
			wantThinking: answer,
		},
		{
			name: "closed_thinking",
			responses: []llm.CompletionResponse{
				{Content: "Reasoning</think>"},
				{Content: "Final answer.", Done: true, DoneReason: llm.DoneReasonStop},
			},
			wantContent:  "Final answer.",
			wantThinking: "Reasoning",
		},
		{
			name: "tool_call_closes_thinking",
			responses: []llm.CompletionResponse{
				{
					// The model omits </think> and goes straight into a tool call.
					// The parser closes thinking on its behalf, so this must not be
					// treated as an unclosed-thinking answer.
					Content:    "Deciding...<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
					Done:       true,
					DoneReason: llm.DoneReasonStop,
				},
			},
			tools:        []api.Tool{weatherTool},
			wantContent:  "",
			wantThinking: "Deciding...",
			wantCalls:    1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockRunner{}
			mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
				for _, resp := range tt.responses {
					select {
					case <-ctx.Done():
						return ctx.Err()
					default:
						fn(resp)
					}
				}
				return nil
			}

			s := newServerWithMockRunner(t, mock)
			modelName := "unclosed-thinking-" + tt.name
			createQwen4UnclosedThinkingModel(t, s, modelName, "{{ range .Messages }}{{ .Role }}: {{ .Content }}\n{{ end }}")

			noStream := false
			w := createRequest(t, s.ChatHandler, api.ChatRequest{
				Model:    modelName,
				Messages: []api.Message{{Role: "user", Content: "Answer the question."}},
				Think:    &api.ThinkValue{Value: true},
				Tools:    tt.tools,
				Stream:   &noStream,
			})
			if w.Code != http.StatusOK {
				t.Fatalf("chat: status = %d, body = %s", w.Code, w.Body.String())
			}

			var resp api.ChatResponse
			if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
				t.Fatalf("decode response: %v", err)
			}

			if got := resp.Message.Content; got != tt.wantContent {
				t.Fatalf("content = %q, want %q (thinking = %q, tool calls = %d)", got, tt.wantContent, resp.Message.Thinking, len(resp.Message.ToolCalls))
			}
			if got := resp.Message.Thinking; got != tt.wantThinking {
				t.Fatalf("thinking = %q, want %q", got, tt.wantThinking)
			}
			if got := len(resp.Message.ToolCalls); got != tt.wantCalls {
				t.Fatalf("tool calls = %d, want %d", got, tt.wantCalls)
			}
		})
	}
}

func TestGenerateHandlerRecoversUnclosedThinkingOnNormalStop(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	const answer = "Reasoning that turned into the final answer without a closing tag."

	tests := []struct {
		name         string
		responses    []llm.CompletionResponse
		wantContent  string
		wantThinking string
	}{
		{
			name: "normal_stop",
			responses: []llm.CompletionResponse{
				{Content: "Reasoning that turned into "},
				{Content: "the final answer without a closing tag.", Done: true, DoneReason: llm.DoneReasonStop},
			},
			wantContent:  answer,
			wantThinking: answer,
		},
		{
			name: "length_cap",
			responses: []llm.CompletionResponse{
				{Content: "Reasoning that turned into "},
				{Content: "the final answer without a closing tag.", Done: true, DoneReason: llm.DoneReasonLength},
			},
			wantContent:  "",
			wantThinking: answer,
		},
		{
			name: "closed_thinking",
			responses: []llm.CompletionResponse{
				{Content: "Reasoning</think>"},
				{Content: "Final answer.", Done: true, DoneReason: llm.DoneReasonStop},
			},
			wantContent:  "Final answer.",
			wantThinking: "Reasoning",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockRunner{}
			mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
				for _, resp := range tt.responses {
					select {
					case <-ctx.Done():
						return ctx.Err()
					default:
						fn(resp)
					}
				}
				return nil
			}

			s := newServerWithMockRunner(t, mock)
			modelName := "unclosed-generate-" + tt.name
			createQwen4UnclosedThinkingModel(t, s, modelName, "{{ .Prompt }}")

			noStream := false
			w := createRequest(t, s.GenerateHandler, api.GenerateRequest{
				Model:  modelName,
				Prompt: "Answer the question.",
				Think:  &api.ThinkValue{Value: true},
				Stream: &noStream,
			})
			if w.Code != http.StatusOK {
				t.Fatalf("generate: status = %d, body = %s", w.Code, w.Body.String())
			}

			var resp api.GenerateResponse
			if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
				t.Fatalf("decode response: %v", err)
			}

			if got := resp.Response; got != tt.wantContent {
				t.Fatalf("response = %q, want %q (thinking = %q)", got, tt.wantContent, resp.Thinking)
			}
			if got := resp.Thinking; got != tt.wantThinking {
				t.Fatalf("thinking = %q, want %q", got, tt.wantThinking)
			}
		})
	}
}
