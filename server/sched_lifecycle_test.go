package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func TestSchedLogging(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "1")
	t.Setenv("OLLAMA_MAX_QUEUE", "0")
	var logs bytes.Buffer
	defer slog.SetDefault(slog.Default())
	slog.SetDefault(slog.New(slog.NewJSONHandler(&logs, &slog.HandlerOptions{Level: slog.LevelDebug})))

	synctest.Test(t, func(t *testing.T) {
		a := newScenarioRequest(t, t.Context(), "private-model", 10, nil, nil)
		a.req.model.System = "private-prompt"
		a.req.model.Messages = []api.Message{{Role: "assistant", Content: "private-response"}}
		a.req.model.Config.Renderer = "private-renderer"
		a.req.model.Config.Capabilities = []string{"completion", "private-capability"}
		a.srv.closeResp = errors.New("private-close-error")
		s := testScheduler(t, nil)
		s.do(func() { s.newServerFn = a.newServer })
		first, err := s.request(a.req)
		require.NoError(t, err)
		second, err := s.request(&LlmRequest{ctx: a.ctx, model: a.req.model, opts: a.req.opts})
		require.NoError(t, err)
		require.Same(t, first, second)

		// A backend error can echo arbitrary user text. It must still reach
		// the caller, but never the scheduler log.
		b := newScenarioRequest(t, t.Context(), "private-second-model", 10, nil, nil)
		b.req.model.ShortName = "private-short-name"
		b.srv.loadErr = errors.New("private-response")
		s.do(func() { s.newServerFn = b.newServer })
		next := requestAsync(s, b.req)
		synctest.Wait()
		_, err = s.request(&LlmRequest{ctx: t.Context(), model: &Model{ModelPath: "private-path"}})
		require.ErrorIs(t, err, ErrMaxQueue)
		time.Sleep(25 * time.Millisecond)
		a.ctxDone()
		require.ErrorIs(t, (<-next).err, b.srv.loadErr)
		s.expireRunnersForRuntimeOOM(a.req.model, errors.New("out of memory: private-prompt"))
	})

	require.NotContains(t, logs.String(), "private-")
	events := make(map[string]map[string]any)
	for _, line := range bytes.Split(bytes.TrimSpace(logs.Bytes()), []byte("\n")) {
		var row map[string]any
		require.NoError(t, json.Unmarshal(line, &row))
		if row["msg"] == "scheduler" {
			events[row["event"].(string)] = row
		}
	}
	require.Equal(t, float64(1), events["loaded"]["runner_id"])
	require.Equal(t, float64(1), events["reuse"]["runner_id"])
	require.Equal(t, float64(2), events["reuse"]["request_id"])
	require.Equal(t, float64(25), events["load_start"]["wait_ms"])
	require.Equal(t, float64(4), events["queue_full"]["request_id"])
	require.Equal(t, "max_loaded_models", events["evict"]["reason"])
	require.Equal(t, "max_loaded_models", events["unloaded"]["reason"])
	require.Contains(t, events, "close_failed")
	require.Equal(t, "backend", events["load_failed"]["reason"])
	require.Equal(t, "runtime_oom", events["expire_all"]["reason"])
}

func testResident(key string) *runnerRef {
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	return &runnerRef{
		model: &Model{Name: key, ModelPath: key}, modelKey: key,
		llama: &mockLlm{modelPath: key}, Options: &opts,
		contextShift: true, sessionDuration: time.Hour,
	}
}

func TestSchedQueuedCancellation(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "1")
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "1")
	synctest.Test(t, func(t *testing.T) {
		a := testResident("a")
		s := testScheduler(t, map[string]*runnerRef{"a": a})
		s.do(func() {
			s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ []*runnerRef) (*runnerRef, error) {
				return testResident(req.model.ModelPath), nil
			}
		})
		ctx, release := context.WithCancel(t.Context())
		_, err := s.getRunner(ctx, a.model, *a.Options, nil, false, false, nil)
		require.NoError(t, err)
		bctx, finishB := context.WithCancel(t.Context())
		b := requestAsync(s, &LlmRequest{ctx: bctx, model: &Model{ModelPath: "b"}})
		synctest.Wait()

		// Fill the last slot through the same synchronous entry point as HTTP.
		cctx, cancel := context.WithCancel(t.Context())
		c := &Model{ModelPath: "c"}
		canceled := make(chan error, 1)
		go func() {
			_, _, _, err := (&Server{sched: s}).scheduleRunnerForModel(cctx, c, nil, nil, nil, nil)
			canceled <- err
		}()
		synctest.Wait()
		require.Empty(t, canceled)
		_, err = s.request(&LlmRequest{ctx: t.Context(), model: &Model{ModelPath: "excess"}})
		require.ErrorIs(t, err, ErrMaxQueue)
		status, _ := scheduleError("excess", err)
		require.Equal(t, http.StatusServiceUnavailable, status)

		// A warm request bypasses a full queue. Canceling a waiter must
		// immediately free its slot while both references to A are held.
		warmCtx, releaseWarm := context.WithCancel(t.Context())
		got, err := s.getRunner(warmCtx, a.model, *a.Options, nil, false, false, nil)
		require.NoError(t, err)
		require.Same(t, a.llama, got)
		cancel()
		require.ErrorIs(t, <-canceled, context.Canceled)
		_, err = s.request(&LlmRequest{ctx: cctx, model: c})
		require.ErrorIs(t, err, context.Canceled)
		next := requestAsync(s, &LlmRequest{ctx: t.Context(), model: c})
		release()
		synctest.Wait()
		require.Empty(t, b)
		require.Empty(t, next)
		releaseWarm()
		first := <-b
		require.NoError(t, first.err)
		require.Equal(t, "b", first.runner.modelKey)
		require.Empty(t, next)
		finishB()
		second := <-next
		require.NoError(t, second.err)
		require.Equal(t, "c", second.runner.modelKey)
	})
}

func TestSchedCancelWaitingForSpace(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	synctest.Test(t, func(t *testing.T) {
		a := testResident("a")
		b := newScenarioRequest(t, t.Context(), "b", 10, nil, nil)
		b.srv.loadErr = llm.ErrLoadRequiredFull
		c := newScenarioRequest(t, t.Context(), "c", 10, nil, nil)
		s := testScheduler(t, map[string]*runnerRef{"a": a})
		var attempts int
		s.do(func() {
			s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, name string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
				if name == b.req.model.ModelPath {
					attempts++
					return b.srv, nil
				}
				return c.srv, nil
			}
		})
		ctx, release := context.WithCancel(t.Context())
		_, err := s.getRunner(ctx, a.model, *a.Options, nil, false, false, nil)
		require.NoError(t, err)
		waiting := requestAsync(s, b.req)
		synctest.Wait()
		require.True(t, b.srv.closeCalled.Load(), "a deferred attempt must release its own client")
		require.Empty(t, waiting)
		next := requestAsync(s, c.req)
		synctest.Wait()
		require.Empty(t, next)
		b.ctxDone()
		require.ErrorIs(t, (<-waiting).err, context.Canceled)
		got := <-next
		require.NoError(t, got.err)
		require.Same(t, c.srv, got.runner.llama)
		release()
		synctest.Wait()
		require.Equal(t, 1, attempts)
		require.False(t, a.llama.(*mockLlm).closeCalled.Load())
		require.Equal(t, time.Hour, a.sessionDuration)
	})
}

func TestSchedExpiry(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "0")
	synctest.Test(t, func(t *testing.T) {
		a := newScenarioRequest(t, t.Context(), "a", 10, &api.Duration{Duration: time.Second}, nil)
		s := testScheduler(t, nil)
		s.do(func() { s.newServerFn = a.newServer })
		_, err := s.request(a.req)
		require.NoError(t, err)
		a.ctxDone()
		synctest.Wait()
		time.Sleep(500 * time.Millisecond)
		ctx, cancel := context.WithCancel(t.Context())
		warm, err := s.request(&LlmRequest{ctx: ctx, model: a.req.model, opts: a.req.opts, sessionDuration: &api.Duration{}})
		require.NoError(t, err)
		require.Same(t, a.srv, warm.llama)
		time.Sleep(time.Second)
		require.False(t, a.srv.closeCalled.Load())
		cancel()
		synctest.Wait()
		require.True(t, a.srv.closeCalled.Load())
		require.Empty(t, s.loadedModels())
	})
}

func TestSchedRuntimeOOMExpiresLoadedRunners(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b := testResident("a"), testResident("b")
		s := testScheduler(t, map[string]*runnerRef{"a": a, "b": b})
		ctx, cancel := context.WithCancel(t.Context())
		_, err := s.getRunner(ctx, a.model, *a.Options, nil, false, false, nil)
		require.NoError(t, err)
		s.expireRunnersForRuntimeOOM(a.model, errors.New("model error"))
		synctest.Wait()
		require.Len(t, s.loadedModels(), 2)
		s.expireRunnersForRuntimeOOM(a.model, errors.New("cudaMalloc failed: out of memory"))
		synctest.Wait()
		require.True(t, b.llama.(*mockLlm).closeCalled.Load())
		require.False(t, a.llama.(*mockLlm).closeCalled.Load())
		cancel()
		synctest.Wait()
		require.True(t, a.llama.(*mockLlm).closeCalled.Load())
		require.Empty(t, s.loadedModels())
	})
}

func TestSchedOOMRetryWithSmallQueue(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "1")
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "5")
	synctest.Test(t, func(t *testing.T) {
		residents := map[string]*runnerRef{}
		var previous []*mockLlm
		for _, key := range []string{"a", "b", "c", "d"} {
			r := testResident(key)
			residents[key] = r
			previous = append(previous, r.llama.(*mockLlm))
		}
		e := newScenarioRequest(t, t.Context(), "e", 10, nil, nil)
		failed := &mockLlm{loadErr: errors.New("cudaMalloc failed: out of memory")}
		s := testScheduler(t, residents)
		var attempts int
		s.do(func() {
			s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
				attempts++
				if attempts == 1 {
					return failed, nil
				}
				for _, old := range previous {
					if !old.closeCalled.Load() {
						return nil, errors.New("retried before unloading all residents")
					}
				}
				return e.srv, nil
			}
		})
		got, err := s.request(e.req)
		require.NoError(t, err)
		require.Equal(t, 2, attempts)
		require.True(t, failed.closeCalled.Load())
		require.Same(t, e.srv, got.llama)
	})
}

func TestSchedOOMWaitsForLastRunnerAndVRAM(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "3")
	synctest.Test(t, func(t *testing.T) {
		a, b := testResident("a"), testResident("b")
		b.discreteGPUs = true
		b.gpus = []ml.DeviceID{{Library: "CUDA"}}
		b.vramSize = 20
		s := testScheduler(t, map[string]*runnerRef{"a": a, "b": b})
		started, fail := make(chan struct{}), make(chan struct{})
		var samples []int
		s.do(func() {
			s.getGpuFn = func(_ context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
				samples = append(samples, len(runners))
				// A drop in free VRAM cannot count as a positive recovery.
				free := []uint64{50, 49, 70}[len(samples)-1]
				return []ml.DeviceInfo{{FreeMemory: free}}
			}
			s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ []*runnerRef) (*runnerRef, error) {
				if !req.oomRetryAttempted {
					close(started)
					<-fail
					return nil, errRetryLoad
				}
				return testResident("c"), nil
			}
		})
		ctx, release := context.WithCancel(t.Context())
		_, err := s.getRunner(ctx, b.model, *b.Options, nil, false, false, nil)
		require.NoError(t, err)
		c := requestAsync(s, &LlmRequest{ctx: t.Context(), model: &Model{ModelPath: "c"}})
		<-started
		// An unrelated unload during the first attempt cannot satisfy the
		// retry's wait for B, which is still in use.
		s.expireRunner(a.model)
		synctest.Wait()
		require.True(t, a.llama.(*mockLlm).closeCalled.Load())
		close(fail)
		synctest.Wait()
		require.Empty(t, c)
		require.False(t, b.llama.(*mockLlm).closeCalled.Load())
		release()
		synctest.Wait()
		require.True(t, b.llama.(*mockLlm).closeCalled.Load())
		require.Empty(t, s.loadedModels())
		time.Sleep(250 * time.Millisecond)
		synctest.Wait()
		require.Empty(t, c)
		time.Sleep(250 * time.Millisecond)
		synctest.Wait()
		require.Len(t, c, 1)
		require.NoError(t, (<-c).err)
		require.Equal(t, []int{1, 0, 0}, samples, "only the baseline should query B")
	})
}

func TestSchedUnloadDoesNotBlockWarmRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b := testResident("a"), testResident("b")
		started, finish := make(chan struct{}, 2), make(chan struct{})
		a.llama = &mockLlm{closeStarted: started, closeRelease: finish}
		s := testScheduler(t, map[string]*runnerRef{"a": a, "b": b})
		s.expireRunner(&Model{Name: "a"})
		<-started
		s.expireRunner(a.model)
		require.Len(t, s.loadedModels(), 2, "count the closing runner until Close returns")
		got, err := s.getRunner(t.Context(), b.model, *b.Options, nil, false, false, nil)
		require.NoError(t, err)
		require.Same(t, b.llama, got)
		close(finish)
		synctest.Wait()
		require.Empty(t, started, "duplicate expiry must not close twice")
		require.Len(t, s.loadedModels(), 1)
	})
}

func TestSchedReloadUnhealthy(t *testing.T) {
	a := testResident("a")
	a.llama.(*mockLlm).pingResp = errors.New("unhealthy")
	replacement := testResident("a")
	s := testScheduler(t, map[string]*runnerRef{"a": a})
	s.do(func() {
		s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, []*runnerRef) (*runnerRef, error) {
			return replacement, nil
		}
	})
	got, err := s.getRunner(t.Context(), a.model, *a.Options, nil, false, false, nil)
	require.NoError(t, err)
	require.Same(t, replacement.llama, got)
	require.True(t, a.llama.(*mockLlm).closeCalled.Load())
}

type blockedPing struct{ *mockLlm }

func (*blockedPing) Ping(ctx context.Context) error {
	<-ctx.Done()
	return ctx.Err()
}

func TestSchedShutdown(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "3")
	synctest.Test(t, func(t *testing.T) {
		ctx, shutdown := context.WithCancel(t.Context())
		s := InitScheduler(ctx)
		s.getSystemInfoFn = getSystemInfoFn
		started, finish := make(chan struct{}, 3), make(chan struct{})
		a, b, candidate := testResident("a"), testResident("b"), testResident("c")
		a.llama = &blockedPing{&mockLlm{closeStarted: started, closeRelease: finish}}
		b.llama = &mockLlm{closeStarted: started, closeRelease: finish}
		s.loaded = map[string]*runnerRef{"a": a, "b": b}
		s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ []*runnerRef) (*runnerRef, error) {
			<-req.ctx.Done()
			return candidate, nil // a process becoming ready during shutdown
		}
		s.Run(ctx)
		probe := requestAsync(s, &LlmRequest{ctx: t.Context(), model: a.model, opts: *a.Options})
		load := requestAsync(s, &LlmRequest{ctx: t.Context(), model: candidate.model})
		synctest.Wait()
		queued := requestAsync(s, &LlmRequest{ctx: t.Context(), model: &Model{ModelPath: "d"}})
		synctest.Wait()
		require.Empty(t, probe)
		require.Empty(t, load)
		require.Empty(t, queued)
		shutdown()
		synctest.Wait()
		require.Len(t, started, 2, "resident processes should close concurrently")
		require.True(t, candidate.llama.(*mockLlm).closeCalled.Load())
		for _, result := range []<-chan runnerResult{probe, load, queued} {
			require.ErrorIs(t, (<-result).err, context.Canceled)
		}
		close(finish)
		synctest.Wait()
		select {
		case <-s.done:
		default:
			t.Fatal("shutdown should cancel probes without waiting for the health timeout")
		}
	})
}

func TestSchedConcurrentSelection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, b := testResident("a"), testResident("b")
		s := testScheduler(t, map[string]*runnerRef{"a": a, "b": b})
		// Keep A busy while concurrent requests update its keep-alive.
		_, err := s.getRunner(t.Context(), a.model, *a.Options, nil, false, false, nil)
		require.NoError(t, err)
		var results []<-chan runnerResult
		for i := range 32 {
			results = append(results, requestAsync(s, &LlmRequest{
				ctx: t.Context(), model: a.model, opts: *a.Options,
				sessionDuration: &api.Duration{Duration: time.Duration(i) * time.Second},
			}))
			var victim *runnerRef
			s.do(func() { victim = s.findRunnerToUnload() })
			require.Same(t, b, victim)
		}
		for _, result := range results {
			require.NoError(t, (<-result).err)
		}
	})
}
