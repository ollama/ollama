//go:build harmonyos

package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

// Use a tiny local split manifest and the real scheduling and HTTP paths.
// The process adapter is tested independently with real OS pipes in llm.
type x90TestRunner struct {
	mockLlm
	closed atomic.Bool
}

func (r *x90TestRunner) Close() error {
	r.closed.Store(true)
	return nil
}

func (r *x90TestRunner) Chat(_ context.Context, req llm.ChatRequest, emit func(llm.ChatResponse)) error {
	if req.Think != nil || req.Options.NumCtx < 8192 || len(req.Messages) != 2 {
		return errors.New("unexpected thinking, context or truncated history")
	}
	emit(llm.ChatResponse{Message: api.Message{Role: "assistant", Content: "text"}})
	emit(llm.ChatResponse{Done: true, DoneReason: llm.DoneReasonLength, PromptEvalCount: 8001, EvalCount: 2, PromptEvalDuration: 700, EvalDuration: 900})
	return nil
}

func (r *x90TestRunner) ApplyChatTemplate(_ context.Context, req llm.ChatRequest) (string, error) {
	return "<render>" + req.Messages[len(req.Messages)-1].Content, nil
}

func (r *x90TestRunner) Tokenize(context.Context, string) ([]int, error) {
	return make([]int, 8001), nil
}

func (r *x90TestRunner) Completion(_ context.Context, req llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
	emit(llm.CompletionResponse{Content: req.Prompt})
	emit(llm.CompletionResponse{Done: true, PromptEvalCount: 10, EvalCount: 2})
	return nil
}

func x90TestServer(t *testing.T) (*Server, *Model, *atomic.Int32) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "0")
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "3")
	t.Setenv("OLLAMA_NUM_PARALLEL", "3")
	const name = "test-native:35b"
	extra, err := manifest.NewLayer(strings.NewReader("second model shard"), "application/vnd.ollama.image.model")
	require.NoError(t, err)
	writeShowManifestVariant(t, name, manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat: "gguf", ModelFamily: "qwen4exp", Capabilities: []string{"completion"},
	}, map[string]any{
		"general.architecture": "qwen4exp", "tokenizer.chat_template": "{{messages}}",
		"qwen4exp.context_length": uint32(262144),
	}, extra)
	m, err := GetModel(name)
	require.NoError(t, err)
	require.Len(t, m.ModelShardPaths, 1)
	require.True(t, m.HasChatTemplate)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	s := InitScheduler(ctx)
	s.matchX90Fn = func(path string, shards []string) bool {
		return path == m.ModelPath && len(shards) == 1 && shards[0] == m.ModelShardPaths[0]
	}
	started := new(atomic.Int32)
	s.newX90ServerFn = func(path string, shards []string, n int) (llm.LlamaServer, error) {
		started.Add(1)
		capacity := 32768
		if n > 32768 {
			capacity = 262144
		}
		return &x90TestRunner{mockLlm: mockLlm{modelPath: path, contextLength: capacity}}, nil
	}
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	s.Run(ctx)
	t.Cleanup(func() { cancel(); s.unloadAllRunners() })
	return &Server{sched: s, defaultNumCtx: 4096}, m, started
}

func TestX90ScheduleContextSwitchAndUnload(t *testing.T) {
	s, m, starts := x90TestServer(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	load := func(numCtx int) (*x90TestRunner, context.CancelFunc) {
		t.Helper()
		c, release := context.WithCancel(ctx)
		options := map[string]any{}
		if numCtx > 0 {
			options["num_ctx"] = float64(numCtx)
		}
		r, _, o, err := s.scheduleRunnerForModel(c, m, nil, options, nil, nil)
		require.NoError(t, err)
		if numCtx == 0 {
			numCtx = 32768
		}
		require.Equal(t, numCtx, o.NumCtx)
		return r.(*x90TestRunner), release
	}
	short, release := load(0)
	require.Equal(t, 32768, short.ContextLength())
	release()
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "1024")
	s.defaultNumCtx = 1024
	hap, finish := load(0)
	require.Same(t, short, hap)
	finish()
	explicit, finish := load(1024)
	require.Same(t, short, explicit)
	finish()
	s.defaultNumCtx = 4096
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	for _, n := range []int{0, 4096, 8192, 32768} {
		r, done := load(n)
		require.Same(t, short, r)
		done()
	}
	long, release := load(32769)
	require.True(t, short.closed.Load())
	require.Equal(t, 262144, long.ContextLength())
	release()
	long2, release := load(262144)
	require.Same(t, long, long2)
	release()
	short2, release := load(8192)
	require.True(t, long.closed.Load())
	require.Equal(t, 32768, short2.ContextLength())
	require.Equal(t, int32(3), starts.Load())
	s.sched.expireRunner(m)
	require.False(t, short2.closed.Load(), "unload interrupted an active client")
	release()
	require.Eventually(t, func() bool { return short2.closed.Load() && len(s.sched.loadedModels()) == 0 }, time.Second, time.Millisecond)
}

func TestX90WaitsForActiveRequestBeforeEviction(t *testing.T) {
	s, m, _ := x90TestServer(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	other := newScenarioRequest(t, ctx, "another-model", 1, &api.Duration{Duration: time.Minute}, nil)
	s.sched.newServerFn = other.newServer
	c, release := context.WithCancel(ctx)
	defer release()
	r, _, _, err := s.scheduleRunnerForModel(c, m, nil, nil, nil, nil)
	require.NoError(t, err)
	short := r.(*x90TestRunner)
	oldKey := schedulerModelKey(m)
	next, failed := s.sched.getRunner(other.ctx, other.req.model, other.req.opts, other.req.sessionDuration, false, false, nil)
	require.Eventually(t, func() bool {
		s.sched.loadedMu.Lock()
		ref := s.sched.loaded[oldKey]
		s.sched.loadedMu.Unlock()
		if ref == nil {
			return false
		}
		ref.refMu.Lock()
		defer ref.refMu.Unlock()
		return ref.draining && ref.refCount == 1 && ref.numParallel == 1
	}, time.Second, time.Millisecond)
	require.False(t, short.closed.Load())
	require.Empty(t, next)
	release()
	select {
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	case err := <-failed:
		t.Fatal(err)
	case ref := <-next:
		require.Same(t, other.srv, ref.llama)
	}
	require.True(t, short.closed.Load())
	other.ctxDone()
	r, _, _, err = s.scheduleRunnerForModel(ctx, m, nil, nil, nil, nil)
	require.NoError(t, err)
	require.True(t, other.srv.closeCalled, "ordinary runner remained resident")
	require.NotSame(t, short, r)
}

func TestX90ChatGenerateAndUsage(t *testing.T) {
	s, _, starts := x90TestServer(t)
	post := func(handle func(*gin.Context), body string) *responseRecorder {
		t.Helper()
		ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
		defer cancel()
		rec := NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequestWithContext(ctx, http.MethodPost, "/", strings.NewReader(body))
		handle(c)
		return rec
	}
	for _, body := range []string{
		`{"model":"test-native:35b","messages":[{"role":"user","content":"look","images":["QQ=="]}]}`,
		`{"model":"test-native:35b","messages":[{"role":"user","content":"run"}],"tools":[{"type":"function","function":{"name":"test"}}]}`,
	} {
		rec := post(s.ChatHandler, body)
		require.Equal(t, http.StatusBadRequest, rec.Code)
		require.Contains(t, rec.Body.String(), "text only")
	}
	rec := post(s.GenerateHandler, `{"model":"test-native:35b","prompt":"look","images":["QQ=="]}`)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Equal(t, int32(0), starts.Load())
	rec = post(s.ChatHandler, `{"model":"test-native:35b","think":true,"stream":false,"messages":[{"role":"user","content":"hello"},{"role":"user","content":"more"}]}`)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	var chat api.ChatResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &chat))
	require.Equal(t, "text", chat.Message.Content)
	require.Equal(t, "length", chat.DoneReason)
	require.Equal(t, 8001, chat.PromptEvalCount)
	require.Equal(t, 2, chat.EvalCount)
	require.Equal(t, 700*time.Nanosecond, chat.PromptEvalDuration)
	require.Equal(t, 900*time.Nanosecond, chat.EvalDuration)
	for _, raw := range []bool{false, true} {
		data, err := json.Marshal(map[string]any{"model": "test-native:35b", "prompt": "hello", "raw": raw, "stream": false, "think": true})
		require.NoError(t, err)
		rec = post(s.GenerateHandler, string(data))
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		var generated api.GenerateResponse
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &generated))
		if raw {
			require.Equal(t, "hello", generated.Response)
			require.Empty(t, generated.Context)
		} else {
			require.Equal(t, "<render>hello", generated.Response)
			require.Len(t, generated.Context, 8001)
		}
	}
	require.Equal(t, int32(1), starts.Load())
	rec = post(s.GenerateHandler, `{"model":"test-native:35b","keep_alive":0,"prompt":""}`)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Contains(t, rec.Body.String(), "unload")
	require.Eventually(t, func() bool { return len(s.sched.loadedModels()) == 0 }, time.Second, time.Millisecond)
}

type x90DisconnectedWriter struct{ *responseRecorder }

type x90LoadingRunner struct {
	mockLlm
	started chan struct{}
	closed  chan struct{}
}

func (r *x90LoadingRunner) Load(ctx context.Context, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	close(r.started)
	select {
	case <-r.closed:
		return nil, errors.New("interrupted during load")
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (r *x90LoadingRunner) Close() error {
	close(r.closed)
	return nil
}

func TestX90QuitInterruptsLoadOnce(t *testing.T) {
	s, m, _ := x90TestServer(t)
	blocked := &x90LoadingRunner{started: make(chan struct{}), closed: make(chan struct{})}
	s.sched.newX90ServerFn = func(string, []string, int) (llm.LlamaServer, error) { return blocked, nil }
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	_, failed := s.sched.getRunner(ctx, m, api.DefaultOptions(), nil, true, true, nil)
	select {
	case <-blocked.started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	s.sched.unloadAllRunners()
	select {
	case err := <-failed:
		require.ErrorContains(t, err, "interrupted during load")
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	require.Empty(t, s.sched.loadedModels())
}

func (*x90DisconnectedWriter) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }

func TestX90PullDisconnect(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "127.0.0.1:1/library/test-disconnect:latest"
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	rec := &x90DisconnectedWriter{NewRecorder()}
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/pull", strings.NewReader(`{"model":"`+name+`","insecure":true}`))
	(&Server{}).PullHandler(c)
	require.NoError(t, ctx.Err(), "handler must cancel its child only")
	key, _ := harmonyCoreModelKey(name)
	require.Eventually(t, func() bool {
		harmonyCorePulls.mu.Lock()
		defer harmonyCorePulls.mu.Unlock()
		return harmonyCorePulls.tasks[key] != nil && harmonyCorePulls.active[key] == 0
	}, time.Second, time.Millisecond, "progress or error callback blocked after a failed client write")
	harmonyCorePulls.mu.Lock()
	delete(harmonyCorePulls.tasks, key)
	harmonyCorePulls.mu.Unlock()
}
