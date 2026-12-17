//go:build harmonyos && harmony_ark

package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestArkQwen4ThinkingContract(t *testing.T) {
	got := qwen4X90Thinking()
	want := &model.Thinking{
		Values:  []any{"off", "low", "high", "xhigh"},
		Default: "off",
	}
	if !got.Valid() || !reflect.DeepEqual(got, want) {
		t.Fatalf("qwen4X90Thinking() = %#v, want %#v", got, want)
	}
	for _, level := range []string{"off", "low", "high", "xhigh"} {
		if !got.Supports(level) {
			t.Fatalf("missing support for %q", level)
		}
	}
}

type x90CotTestRunner struct {
	mockLlm
	lastThink    any
	lastMessages []api.Message
}

func (r *x90CotTestRunner) Close() error { return nil }

func (r *x90CotTestRunner) ApplyChatTemplate(_ context.Context, req llm.ChatRequest) (string, error) {
	r.lastThink = nil
	if req.Think != nil {
		r.lastThink = req.Think.Value
	}
	r.lastMessages = req.Messages
	if r.lastThink == nil || r.lastThink == false || r.lastThink == "off" {
		return "<|im_start|>assistant\n<think></think>", nil
	}
	return "<|im_start|>assistant\n<think>", nil
}

func (r *x90CotTestRunner) Tokenize(context.Context, string) ([]int, error) {
	return []int{1, 2, 3, 4}, nil
}

func (r *x90CotTestRunner) Chat(_ context.Context, req llm.ChatRequest, emit func(llm.ChatResponse)) error {
	r.lastThink = nil
	if req.Think != nil {
		r.lastThink = req.Think.Value
	}
	r.lastMessages = req.Messages
	if r.lastThink == "off" || r.lastThink == false {
		emit(llm.ChatResponse{Message: api.Message{Role: "assistant", Content: "42"}})
	} else {
		emit(llm.ChatResponse{Message: api.Message{Role: "assistant", Thinking: "17+25=42"}})
		emit(llm.ChatResponse{Message: api.Message{Role: "assistant", Content: "42"}})
	}
	emit(llm.ChatResponse{Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 24, EvalCount: 6})
	return nil
}

func (r *x90CotTestRunner) Completion(_ context.Context, req llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
	if strings.HasSuffix(req.Prompt, "<think>") {
		emit(llm.CompletionResponse{Content: "\n17+25=42</think>\n\n42"})
	} else {
		emit(llm.CompletionResponse{Content: "42"})
	}
	emit(llm.CompletionResponse{Done: true, DoneReason: llm.DoneReasonStop, PromptEvalCount: 24, EvalCount: 6})
	return nil
}

func TestArkQwen4ThinkingChatAndGenerate(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "0")
	const name = "test-cot-x90:35b"
	extra, err := manifest.NewLayer(strings.NewReader("second shard"), "application/vnd.ollama.image.model")
	require.NoError(t, err)
	writeShowManifestVariant(t, name, manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat: "gguf", ModelFamily: "qwen4exp", Capabilities: []string{"completion", "thinking"},
	}, map[string]any{
		"general.architecture": "qwen4exp", "tokenizer.chat_template": "{{messages}}",
		"qwen4exp.context_length": uint32(262144),
	}, extra)
	m, err := GetModel(name)
	require.NoError(t, err)

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	sched := InitScheduler(ctx)
	sched.matchX90Fn = func(path string, shards []string) bool {
		return path == m.ModelPath && len(shards) == 1 && shards[0] == m.ModelShardPaths[0]
	}
	runner := &x90CotTestRunner{mockLlm: mockLlm{modelPath: m.ModelPath, contextLength: 32768}}
	sched.newX90ServerFn = func(string, []string, int) (llm.LlamaServer, error) {
		return runner, nil
	}
	sched.getGpuFn = getGpuFn
	sched.getSystemInfoFn = getSystemInfoFn
	sched.Run(ctx)
	t.Cleanup(func() { cancel(); sched.unloadAllRunners() })
	s := &Server{sched: sched, defaultNumCtx: 4096}

	post := func(handle func(*gin.Context), payload any) *responseRecorder {
		t.Helper()
		b, err := json.Marshal(payload)
		require.NoError(t, err)
		cctx, ccancel := context.WithTimeout(t.Context(), 4*time.Second)
		defer ccancel()
		rec := NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequestWithContext(cctx, http.MethodPost, "/", strings.NewReader(string(b)))
		handle(c)
		return rec
	}

	for _, tc := range []struct {
		label     string
		think     any
		wantThink any
		expectCoT bool
	}{
		{"omitted", nil, "off", false},
		{"off", "off", "off", false},
		{"false", false, false, false},
		{"low", "low", "low", true},
		{"high", "high", "high", true},
		{"xhigh", "xhigh", "xhigh", true},
		{"medium_alias", "medium", "high", true},
		{"true_bool", true, true, true},
	} {
		t.Run("chat/"+tc.label, func(t *testing.T) {
			body := map[string]any{
				"model":  name,
				"stream": false,
				"messages": []map[string]any{
					{"role": "user", "content": "q1"},
					{"role": "assistant", "thinking": "prior step", "content": "a1"},
					{"role": "user", "content": "17+25?"},
				},
			}
			if tc.think != nil {
				body["think"] = tc.think
			}
			rec := post(s.ChatHandler, body)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			var resp api.ChatResponse
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
			require.Equal(t, tc.wantThink, runner.lastThink)
			require.Len(t, runner.lastMessages, 3)
			require.Equal(t, "prior step", runner.lastMessages[1].Thinking)
			require.Equal(t, "42", resp.Message.Content)
			if tc.expectCoT {
				require.Equal(t, "17+25=42", resp.Message.Thinking)
			} else {
				require.Empty(t, resp.Message.Thinking)
			}
		})

		t.Run("generate/"+tc.label, func(t *testing.T) {
			body := map[string]any{
				"model":  name,
				"stream": false,
				"prompt": "17+25?",
			}
			if tc.think != nil {
				body["think"] = tc.think
			}
			rec := post(s.GenerateHandler, body)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			var resp api.GenerateResponse
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
			require.Equal(t, "42", resp.Response)
			if tc.expectCoT {
				require.Equal(t, "17+25=42", resp.Thinking)
			} else {
				require.Empty(t, resp.Thinking)
			}
		})
	}
}
