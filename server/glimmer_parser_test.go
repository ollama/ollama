package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

func TestChatGlimmerResponseMode(t *testing.T) {
	const modelName = "sample-glimmer"
	s, mock := newGlimmerChatServer(t, modelName, "glimmer-1.5")
	const partial = "answer <|sta"
	const broken = ` to=self<|message|>thinking ahead<|eom|><|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name="lookup">`
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup", Parameters: api.ToolFunctionParameters{Type: "object", Properties: api.NewToolPropertiesMap()}}}}
	for _, tt := range []struct {
		name, raw             string
		stream                bool
		tools                 []api.Tool
		reason                llm.DoneReason
		content, thought, err string
	}{
		{"stream", partial, true, nil, llm.DoneReasonStop, "answer", "", ""},
		{"buffered", partial, false, nil, llm.DoneReasonStop, partial, "", ""},
		{"length", broken, false, tools, llm.DoneReasonLength, "", "thinking ahead", ""},
		{"invalid", broken, true, tools, llm.DoneReasonStop, "", "thinking ahead", "Incomplete ATEM tool call"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mock.CompletionResponse = llm.CompletionResponse{Content: tt.raw, Done: true, DoneReason: tt.reason}
			w := createRequest(t, s.ChatHandler, api.ChatRequest{Model: modelName, Messages: []api.Message{{Role: "user", Content: "Hello"}}, Stream: &tt.stream, Tools: tt.tools})
			if w.Code != http.StatusOK {
				t.Fatal(w.Code, w.Body.String())
			}
			var content, thought strings.Builder
			var failure string
			var done bool
			d := json.NewDecoder(w.Body)
			for d.More() {
				var evt struct {
					Message api.Message `json:"message"`
					Error   string      `json:"error"`
					Done    bool        `json:"done"`
				}
				if err := d.Decode(&evt); err != nil {
					t.Fatal(err)
				}
				if len(evt.Message.ToolCalls) > 0 || done || failure != "" {
					t.Fatalf("unexpected event %+v", evt)
				}
				done = evt.Done
				failure = evt.Error
				content.WriteString(evt.Message.Content)
				thought.WriteString(evt.Message.Thinking)
			}
			if content.String() != tt.content || thought.String() != tt.thought || tt.err != failure || done != (tt.err == "") {
				t.Fatalf("content=%q thinking=%q error=%q done=%t", content.String(), thought.String(), failure, done)
			}
		})
	}
}

func TestChatGlimmerThinkingVisibility(t *testing.T) {
	const modelName = "sample-visibility"
	const raw = " to=self<\x7cmessage\x7c>draft<\x7ceom\x7c><\x7cstart\x7c>assistant to=user<\x7cmessage\x7c>answer"
	for _, tt := range []struct {
		renderer string
		think    any
		thought  string
		strength string
	}{
		{"glimmer", nil, "draft", "high"},
		{"glimmer", false, "", "high"},
		{"glimmer", "none", "", "high"},
		{"glimmer", "low", "draft", "low"},
		{"glimmer-1.5", nil, "draft", "512"},
		{"glimmer-1.5", false, "", "512"},
		// 1.5 doesn't advertise "none" as off. Unknown names use its default.
		{"glimmer-1.5", "none", "draft", "512"},
		{"glimmer-1.5", "low", "draft", "8"},
		{"glimmer-1.5", "xhigh", "draft", "512"},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/think=%v/stream=%t", tt.renderer, tt.think, stream), func(t *testing.T) {
				s, mock := newGlimmerChatServer(t, modelName, tt.renderer)
				mock.CompletionResponse = llm.CompletionResponse{Content: raw, Done: true, DoneReason: llm.DoneReasonStop}
				req := api.ChatRequest{Model: modelName, Messages: []api.Message{{Role: "user", Content: "Hello"}}, Stream: &stream}
				if tt.think != nil {
					req.Think = &api.ThinkValue{Value: tt.think}
				}
				w := createRequest(t, s.ChatHandler, req)
				if w.Code != http.StatusOK {
					t.Fatal(w.Code, w.Body.String())
				}
				if prompt := mock.CompletionRequest.Prompt; !strings.Contains(prompt, "Reasoning strength: "+tt.strength+".") {
					t.Fatalf("want strength %s in prompt %q", tt.strength, prompt)
				}
				var content, thought string
				var done bool
				dec := json.NewDecoder(w.Body)
				for dec.More() {
					var event api.ChatResponse
					if err := dec.Decode(&event); err != nil {
						t.Fatal(err)
					}
					if done {
						t.Fatal("unexpected event after done")
					}
					content += event.Message.Content
					thought += event.Message.Thinking
					done = event.Done
				}
				if !done || content != "answer" || thought != tt.thought {
					t.Fatalf("done=%t content=%q thinking=%q, want thinking=%q", done, content, thought, tt.thought)
				}
			})
		}
	}
}

func newGlimmerChatServer(t *testing.T, modelName, renderer string) (*Server, *mockRunner) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	mock := mockRunner{contextLength: 8192}
	s := newServerWithMockRunner(t, &mock)
	s.defaultNumCtx = mock.contextLength
	base := gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(1),
		"llama.context_length":          uint32(8192),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"tokenizer.ggml.tokens":         []string{""},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}
	_, digest := createBinFile(t, base, []*gguftest.Tensor{
		{Name: "token_embd.weight", Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: modelName, Files: map[string]string{"file.gguf": digest}, Renderer: renderer, Parser: "glimmer", Stream: new(false)})
	if w.Code != http.StatusOK {
		t.Fatal(w.Code, w.Body.String())
	}
	return s, &mock
}
