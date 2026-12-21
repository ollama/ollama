package server

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"os"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/compatmigrate"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

func TestMain(m *testing.M) {
	// Mock runners still trigger real cache cleanup through the scheduler.
	cacheDir, err := os.MkdirTemp("", "ollama-server-kv-")
	if err != nil {
		panic(err)
	}
	if err := os.Setenv("OLLAMA_KV_CACHE_DIR", cacheDir); err != nil {
		_ = os.RemoveAll(cacheDir)
		panic(err)
	}
	os.Setenv("OLLAMA_DEBUG", "1")
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelDebug}))
	slog.SetDefault(logger)
	restoreMigrators := compatmigrate.SetMigratorsForTesting(nil)
	code := m.Run()
	restoreMigrators()
	_ = os.RemoveAll(cacheDir)
	os.Exit(code)
}

func TestSchedInit(t *testing.T) {
	ctx, done := context.WithCancel(t.Context())
	defer done()
	s := InitScheduler(ctx)
	require.NotNil(t, s.loaded)
}

func TestModelFileSize(t *testing.T) {
	writeFile := func(data string) string {
		t.Helper()
		f, err := os.CreateTemp(t.TempDir(), "model-")
		require.NoError(t, err)
		_, err = f.WriteString(data)
		require.NoError(t, err)
		require.NoError(t, f.Close())
		return f.Name()
	}

	first := writeFile("one")
	second := writeFile("three")
	require.Equal(t, uint64(8), modelFileSize(first, second))
	require.Zero(t, modelFileSize(first, second+"-missing"))
}

func TestLoadedMmapModelSize(t *testing.T) {
	loaded := func(m *Model, total, vram uint64, useMmap *bool) *runnerRef {
		return &runnerRef{model: m, totalSize: total, vramSize: vram, Options: &api.Options{Runner: api.Runner{UseMMap: useMmap}}}
	}
	noMmap := false
	residents := []*runnerRef{
		loaded(&Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}, 300, 200, nil),
		loaded(&Model{}, 150, 125, nil),
		loaded(&Model{}, 900, 0, &noMmap),
		loaded(nil, 500, 400, nil),
	}
	require.Equal(t, uint64(150), loadedMmapModelSize(residents))
}

func TestSchedLoad(t *testing.T) {
	s := InitScheduler(t.Context())
	a := newScenarioRequest(t, t.Context(), "model", 10, nil, nil)
	defer a.ctxDone()
	s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return nil, errors.New("failed to load model")
	}
	_, err := s.load(a.req, ml.SystemInfo{}, nil, nil)
	require.ErrorContains(t, err, "this model may be incompatible")

	s.newServerFn = a.newServer
	r, err := s.load(a.req, ml.SystemInfo{}, nil, nil)
	require.NoError(t, err)
	require.Equal(t, uint64(10), r.vramSize)

	b := newScenarioRequest(t, t.Context(), "second", 10, nil, nil)
	defer b.ctxDone()
	b.srv.waitResp = errors.New("wait failure")
	s.newServerFn = b.newServer
	r, err = s.load(b.req, ml.SystemInfo{}, nil, nil)
	require.ErrorIs(t, err, b.srv.waitResp)
	require.Nil(t, r)
	require.True(t, b.srv.closeCalled.Load())
}

func TestSchedLoadStoresEffectiveContextLength(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	scenario := newScenarioRequest(t, ctx, "test", 10, nil, map[ml.DeviceID]uint64{})
	scenario.req.opts.NumCtx = 262144
	scenario.req.numCtxAuto = true
	scenario.srv.contextLength = 131072
	s.newServerFn = scenario.newServer

	runner, err := s.load(scenario.req, ml.SystemInfo{}, nil, nil)
	require.NoError(t, err)
	require.Equal(t, 131072, runner.Options.NumCtx)
}

func TestSchedLoadStoresEffectiveExplicitContextLength(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	scenario := newScenarioRequest(t, ctx, "test", 10, nil, map[ml.DeviceID]uint64{})
	scenario.req.opts.NumCtx = 262144
	scenario.srv.contextLength = 131072
	s.newServerFn = scenario.newServer

	runner, err := s.load(scenario.req, ml.SystemInfo{}, nil, nil)
	require.NoError(t, err)
	require.Equal(t, 131072, runner.Options.NumCtx)
}

func TestSchedVisionContextFloor(t *testing.T) {
	visionModel := &Model{Name: "vision-test", Config: model.ConfigV2{Capabilities: []string{"vision"}}}
	for _, auto := range []bool{true, false} {
		var seen *LlmRequest
		server := newServerWithTestLoad(t, func(req *LlmRequest) llm.LlamaServer {
			seen = req
			return &mockLlm{}
		})
		opts := api.DefaultOptions()
		opts.NumCtx = 128
		_, err := server.sched.getRunner(t.Context(), visionModel, opts, nil, auto, false, nil)
		require.NoError(t, err)
		require.Equal(t, 2048, seen.opts.NumCtx)
		require.Equal(t, auto, seen.numCtxAuto)
	}
}

type reqBundle struct {
	ctx     context.Context //nolint:containedctx
	ctxDone func()
	srv     *mockLlm
	req     *LlmRequest
}

func (scenario *reqBundle) newServer(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
	scenario.srv.modelPath = model
	return scenario.srv, nil
}

func newScenarioRequest(t *testing.T, ctx context.Context, modelName string, vramSize uint64, duration *api.Duration, vramByGPU map[ml.DeviceID]uint64) *reqBundle {
	return newScenarioRequestWithContext(t, ctx, modelName, vramSize, duration, vramByGPU, 32)
}

func newScenarioRequestWithContext(t *testing.T, ctx context.Context, modelName string, vramSize uint64, duration *api.Duration, vramByGPU map[ml.DeviceID]uint64, trainCtx uint32) *reqBundle {
	b := &reqBundle{}
	b.ctx, b.ctxDone = context.WithCancel(ctx)
	t.Helper()

	p, _ := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.context_length":          trainCtx,
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "blk.0.attn.weight", Type: gguf.TensorTypeF32, Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Type: gguf.TensorTypeF32, Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	model := &Model{Name: modelName, ModelPath: p}
	if duration == nil {
		duration = &api.Duration{Duration: 5 * time.Millisecond}
	}
	b.req = &LlmRequest{
		ctx:             b.ctx,
		model:           model,
		opts:            api.DefaultOptions(),
		sessionDuration: duration,
	}
	b.srv = &mockLlm{vramSize: vramSize, vramByGPU: vramByGPU}
	return b
}

func getGpuFn(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
	slog.Info("test getGpuFn called", "runners", runners)
	g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
	g.TotalMemory = 24 * format.GigaByte
	g.FreeMemory = 12 * format.GigaByte
	return []ml.DeviceInfo{g}
}

func getSystemInfoFn() ml.SystemInfo {
	slog.Info("test getSystemInfoFn called")
	return ml.SystemInfo{
		TotalMemory: 32 * format.GigaByte,
		FreeMemory:  26 * format.GigaByte,
	}
}

func testScheduler(t testing.TB, loaded map[string]*runnerRef) *Scheduler {
	t.Helper()
	s := InitScheduler(t.Context())
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	if loaded != nil {
		s.loaded = loaded
	}
	s.Run(t.Context())
	t.Cleanup(func() { <-s.done })
	return s
}

func requestAsync(s *Scheduler, req *LlmRequest) <-chan runnerResult {
	out := make(chan runnerResult, 1)
	go func() {
		r, err := s.request(req)
		out <- runnerResult{runner: r, err: err}
	}()
	return out
}

func TestSchedRequestsSameModelSameRequest(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := newScenarioRequest(t, t.Context(), "A", 10, nil, nil)
		b := newScenarioRequest(t, t.Context(), "A", 11, &api.Duration{}, nil)
		b.req.model = a.req.model
		s := InitScheduler(t.Context())
		s.getGpuFn, s.getSystemInfoFn = getGpuFn, getSystemInfoFn
		s.newServerFn = a.newServer
		// Leave cleanup events queued so we can distinguish loads from reuse.
		go s.run(t.Context())
		t.Cleanup(func() { <-s.done })
		first, err := s.request(a.req)
		require.NoError(t, err)
		require.Same(t, a.srv, first.llama)
		require.Len(t, s.cachePruneCh, 1)
		<-s.cachePruneCh
		second, err := s.request(b.req)
		require.NoError(t, err)
		require.Same(t, first, second)
		require.Empty(t, s.cachePruneCh, "reusing a loaded runner must not trigger disk cleanup")
		a.ctxDone()
		b.ctxDone()
		synctest.Wait()
		require.True(t, a.srv.closeCalled.Load())
		require.Len(t, s.cachePruneCh, 1, "unloading must trigger disk cleanup")
	})
}

func TestSchedRequestsSimpleReloadSameModel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		a := newScenarioRequest(t, ctx, "A", 10, nil, nil)
		b := newScenarioRequest(t, ctx, "A", 20, nil, nil)
		copy := *a.req.model
		copy.AdapterPaths = []string{"new"}
		b.req.model = &copy
		s := InitScheduler(ctx)
		s.getGpuFn, s.getSystemInfoFn = getGpuFn, getSystemInfoFn
		s.newServerFn = func(sys ml.SystemInfo, gpus []ml.DeviceInfo, name string, f *gguf.Model, adapters, projectors []string, opts api.Options, n int, c llm.LlamaServerConfig) (llm.LlamaServer, error) {
			if len(adapters) == 0 {
				return a.srv, nil
			}
			return b.srv, nil
		}
		s.Run(ctx)
		first, err := s.request(a.req)
		require.NoError(t, err)
		require.Same(t, a.srv, first.llama)
		result := requestAsync(s, b.req)
		synctest.Wait()
		require.Empty(t, result)
		require.False(t, a.srv.closeCalled.Load())
		a.ctxDone()
		second := <-result
		require.NoError(t, second.err)
		require.Same(t, b.srv, second.runner.llama)
		require.True(t, a.srv.closeCalled.Load())
	})
}

func TestSchedRequestsMultipleLoadedModels(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "3")
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		s := InitScheduler(ctx)
		s.getSystemInfoFn = getSystemInfoFn
		var free atomic.Uint64
		free.Store(12 * format.GigaByte)
		id := ml.DeviceID{Library: "Metal"}
		s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
			return []ml.DeviceInfo{{DeviceID: id, TotalMemory: 24 * format.GigaByte, FreeMemory: free.Load()}}
		}
		a := newScenarioRequest(t, ctx, "A", format.GigaByte, nil, map[ml.DeviceID]uint64{id: format.GigaByte})
		b := newScenarioRequest(t, ctx, "B", 10*format.GigaByte, nil, map[ml.DeviceID]uint64{id: 10 * format.GigaByte})
		c := newScenarioRequest(t, ctx, "CPU", 10*format.GigaByte, &api.Duration{Duration: time.Hour}, nil)
		c.req.opts.NumGPU = 0
		d := newScenarioRequest(t, ctx, "D", 13*format.GigaByte, nil, map[ml.DeviceID]uint64{id: 13 * format.GigaByte})
		models := map[string]*reqBundle{}
		for _, m := range []*reqBundle{a, b, c, d} {
			models[m.req.model.ModelPath] = m
		}
		s.newServerFn = func(sys ml.SystemInfo, gpus []ml.DeviceInfo, name string, f *gguf.Model, adapters, projectors []string, opts api.Options, n int, c llm.LlamaServerConfig) (llm.LlamaServer, error) {
			m := models[name]
			if m == d && free.Load() < m.srv.vramSize {
				return &mockLlm{loadErr: llm.ErrLoadRequiredFull}, nil
			}
			return m.srv, nil
		}
		s.Run(ctx)
		for _, m := range []*reqBundle{a, b, c} {
			r, err := s.request(m.req)
			require.NoError(t, err)
			require.Same(t, m.srv, r.llama)
		}
		require.Len(t, s.loadedModels(), 3)
		a.ctxDone()
		result := requestAsync(s, d.req)
		synctest.Wait()
		require.True(t, a.srv.closeCalled.Load())
		require.Len(t, s.loadedModels(), 2)
		require.Empty(t, result)
		free.Store(24 * format.GigaByte)
		b.ctxDone()
		res := <-result
		require.NoError(t, res.err)
		require.Same(t, d.srv, res.runner.llama)
		require.True(t, b.srv.closeCalled.Load())
		require.False(t, c.srv.closeCalled.Load())
		require.Len(t, s.loadedModels(), 2)
	})
}

func TestSchedGetRunner(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "1")
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		a := newScenarioRequest(t, ctx, "A", 10, nil, nil)
		s := InitScheduler(ctx)
		s.getGpuFn, s.getSystemInfoFn = getGpuFn, getSystemInfoFn
		release := make(chan struct{})
		s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
			<-release
			return a.srv, nil
		}
		s.Run(ctx)
		first := requestAsync(s, a.req)
		synctest.Wait()
		second := requestAsync(s, &LlmRequest{ctx: ctx, model: &Model{ModelPath: "bad path"}})
		synctest.Wait()
		_, err := s.request(&LlmRequest{ctx: ctx, model: &Model{ModelPath: "excess"}})
		require.ErrorIs(t, err, ErrMaxQueue)
		close(release)
		got := <-first
		require.NoError(t, got.err)
		require.Same(t, a.srv, got.runner.llama)
		a.ctxDone()
		require.ErrorContains(t, (<-second).err, "bad path")
		time.Sleep(a.req.sessionDuration.Duration)
		synctest.Wait()
		require.Empty(t, s.loadedModels())
	})
}

func TestSchedulerModelKeyIncludesGGUFShards(t *testing.T) {
	first := &Model{ModelPath: "first", ModelShardPaths: []string{"second"}}
	other := &Model{ModelPath: "first", ModelShardPaths: []string{"third"}}
	require.NotEqual(t, schedulerModelKey(first), schedulerModelKey(other))
}

func TestSchedGetRunnerDigestKeys(t *testing.T) {
	for _, tc := range []struct {
		name          string
		first, second *Model
		reuse         bool
	}{
		{"different digests", &Model{Digest: "a"}, &Model{Digest: "b"}, false},
		{"different manifests", &Model{Digest: "same", ManifestDigest: "a"}, &Model{Digest: "same", ManifestDigest: "b"}, false},
		{"same digest", &Model{Name: "a", Digest: "same"}, &Model{Name: "b", Digest: "same"}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := api.DefaultOptions()
			opts.NumCtx = 4
			r := &runnerRef{model: tc.first, modelKey: schedulerModelKey(tc.first), llama: &mockLlm{}, Options: &opts}
			s := testScheduler(t, map[string]*runnerRef{r.modelKey: r})
			s.do(func() {
				s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, []*runnerRef) (*runnerRef, error) {
					return &runnerRef{llama: &mockLlm{}}, nil
				}
			})
			got, err := s.getRunner(t.Context(), tc.second, opts, nil, false, false, nil)
			require.NoError(t, err)
			require.Equal(t, tc.reuse, got == r.llama)
		})
	}
}

func TestSchedUpdateFreeSpace(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()
	gpus := []ml.DeviceInfo{
		{
			DeviceID: ml.DeviceID{
				ID: "1",
			},
		},
		{
			DeviceID: ml.DeviceID{
				ID: "2",
			},
		},
	}
	gpus[0].TotalMemory = 1000
	gpus[0].FreeMemory = 900
	gpus[1].TotalMemory = 2000
	gpus[1].FreeMemory = 1900
	gpuIDs := []ml.DeviceID{
		{
			ID: "1",
		},
		{
			ID: "2",
		},
	}
	llm1 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{{ID: "1"}: 50, {ID: "2"}: 50}}
	llm2 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{{ID: "1"}: 125, {ID: "2"}: 75}}
	r1 := &runnerRef{llama: llm1, gpus: gpuIDs, numParallel: 1}
	r2 := &runnerRef{llama: llm2, gpus: gpuIDs, numParallel: 1}

	s := InitScheduler(ctx)
	s.loaded["a"] = r1
	s.loaded["b"] = r2

	updateFreeSpace(gpus, s.runners())
	require.Equal(t, uint64(1000-50-125), gpus[0].FreeMemory)
	require.Equal(t, uint64(2000-50-75), gpus[1].FreeMemory)
}

func TestSchedFindRunnerToUnload(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	r1 := &runnerRef{refCount: 1, sessionDuration: 1, numParallel: 1}
	r2 := &runnerRef{sessionDuration: 2, numParallel: 1}

	s := InitScheduler(ctx)
	s.loaded["a"] = r1
	s.loaded["b"] = r2

	resp := s.findRunnerToUnload()
	require.Equal(t, r2, resp)
	r2.refCount = 1
	resp = s.findRunnerToUnload()
	require.Equal(t, r1, resp)
}

func TestSchedNeedsReload(t *testing.T) {
	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	do := api.DefaultOptions()
	runner := &runnerRef{
		Options:     &do,
		llama:       llm,
		numParallel: 1,
	}
	runner.model = &Model{
		AdapterPaths:   []string{"adapter1"},
		ProjectorPaths: []string{"projector1"},
	}
	req := &LlmRequest{
		model: &Model{
			AdapterPaths:   []string{"adapter2"},
			ProjectorPaths: []string{"projector2"},
		},
		opts: api.DefaultOptions(),
	}
	require.NotEmpty(t, runner.reloadReason(req))
	req.model.AdapterPaths = runner.model.AdapterPaths
	require.NotEmpty(t, runner.reloadReason(req))
	req.model.ProjectorPaths = runner.model.ProjectorPaths
	req.opts.NumBatch = 1234
	require.NotEmpty(t, runner.reloadReason(req))
	req.opts.NumBatch = runner.Options.NumBatch
	require.Empty(t, runner.reloadReason(req))
	req.opts.NumGPU = 99
	require.NotEmpty(t, runner.reloadReason(req))
	req.opts.NumGPU = -1
	require.Empty(t, runner.reloadReason(req))
	runner.model.ProjectorPaths = nil
	req.model.ProjectorPaths = nil
	req.model.ModelPath = "model.gguf"
	require.NotEmpty(t, runner.reloadReason(req))
}

func TestResolveContextShift(t *testing.T) {
	trueValue := true
	falseValue := false

	tests := []struct {
		name  string
		shift *bool
		model *Model
		want  bool
	}{
		{name: "unset defaults to shift", want: true},
		{name: "unset deepseek2 disables shift", model: &Model{Config: model.ConfigV2{ModelFamily: "deepseek2"}}, want: false},
		{name: "unset deepseek2 family disables shift", model: &Model{Config: model.ConfigV2{ModelFamilies: []string{"llama", "deepseek2"}}}, want: false},
		{name: "explicit false disables shift", shift: &falseValue, want: false},
		{name: "explicit false disables shift for deepseek2", shift: &falseValue, model: &Model{Config: model.ConfigV2{ModelFamily: "deepseek2"}}, want: false},
		{name: "explicit true enables shift", shift: &trueValue, want: true},
		{name: "explicit true enables shift for deepseek2", shift: &trueValue, model: &Model{Config: model.ConfigV2{ModelFamily: "deepseek2"}}, want: true},
		{name: "unset projector model disables shift", model: &Model{ProjectorPaths: []string{"mmproj"}}, want: false},
		{name: "explicit true projector model disables shift", shift: &trueValue, model: &Model{ProjectorPaths: []string{"mmproj"}}, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, resolveContextShift(tt.shift, tt.model))
		})
	}
}

func TestLaunchContextShift(t *testing.T) {
	trueValue := true
	falseValue := false
	deepseek2 := &Model{Config: model.ConfigV2{ModelFamily: "deepseek2"}}
	vision := &Model{ProjectorPaths: []string{"mmproj"}}

	tests := []struct {
		name  string
		shift *bool
		model *Model
		want  bool
	}{
		{name: "unset projector model launches without shift", model: vision, want: false},
		{name: "explicit true projector model launches without shift", shift: &trueValue, model: vision, want: false},
		{name: "unset launches with shift", want: true},
		{name: "explicit false still launches with shift", shift: &falseValue, want: true},
		{name: "explicit true launches with shift", shift: &trueValue, want: true},
		{name: "unset deepseek2 launches without shift", model: deepseek2, want: false},
		{name: "explicit false deepseek2 launches without shift", shift: &falseValue, model: deepseek2, want: false},
		{name: "explicit true deepseek2 launches with shift", shift: &trueValue, model: deepseek2, want: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, launchContextShift(tt.shift, tt.model))
		})
	}
}

func TestSchedNeedsReloadShiftSettings(t *testing.T) {

	trueValue := true
	falseValue := false
	deepseek2 := model.ConfigV2{ModelFamily: "deepseek2"}

	tests := []struct {
		name        string
		runnerShift bool
		config      model.ConfigV2
		projectors  []string
		shift       *bool
		want        bool
	}{
		{name: "shift runner serves shift false", runnerShift: true, shift: &falseValue, want: false},
		{name: "shift runner serves unset shift", runnerShift: true, want: false},
		{name: "shift runner serves shift true", runnerShift: true, shift: &trueValue, want: false},
		{name: "no-shift runner serves shift false", runnerShift: false, shift: &falseValue, want: false},
		{name: "no-shift runner reloads for shift true", runnerShift: false, shift: &trueValue, want: true},
		{name: "no-shift runner reloads for unset shift", runnerShift: false, want: true},
		{name: "no-shift deepseek2 runner serves unset shift", runnerShift: false, config: deepseek2, want: false},
		{name: "no-shift projector runner serves unset shift", runnerShift: false, projectors: []string{"mmproj"}, want: false},
		{name: "no-shift projector runner serves shift true", runnerShift: false, projectors: []string{"mmproj"}, shift: &trueValue, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &Model{ModelPath: "model.gguf", Config: tt.config, ProjectorPaths: tt.projectors}
			opts := api.DefaultOptions()
			runner := &runnerRef{
				Options:      &opts,
				llama:        &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}},
				numParallel:  1,
				contextShift: tt.runnerShift,
			}
			runner.model = m
			req := &LlmRequest{
				model: m,
				opts:  api.DefaultOptions(),
				shift: tt.shift,
			}

			require.Equal(t, tt.want, runner.reloadReason(req) != "")
		})
	}
}

func TestSchedNeedsReloadIgnoresAutomaticNumCtxClamp(t *testing.T) {

	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	opts := api.DefaultOptions()
	opts.NumCtx = 131072
	model := &Model{}
	runner := &runnerRef{
		Options:     &opts,
		llama:       llm,
		numParallel: 1,
		numCtxAuto:  true,
	}
	runner.model = model
	req := &LlmRequest{
		model:      model,
		opts:       api.DefaultOptions(),
		numCtxAuto: true,
	}
	req.opts.NumCtx = 262144

	require.Empty(t, runner.reloadReason(req))

	req.numCtxAuto = false
	require.NotEmpty(t, runner.reloadReason(req))
}

func TestSchedNeedsReloadUsesEffectiveAutomaticContextShift(t *testing.T) {

	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	opts := api.DefaultOptions()
	opts.NumCtx = 128
	model := &Model{ModelPath: "model.gguf"}
	runner := &runnerRef{
		Options:      &opts,
		llama:        llm,
		numParallel:  1,
		numCtxAuto:   true,
		contextShift: true,
	}
	runner.model = model
	req := &LlmRequest{
		model:      model,
		opts:       api.DefaultOptions(),
		numCtxAuto: true,
	}
	req.opts.NumCtx = 262144

	require.Empty(t, runner.reloadReason(req))

	req.numCtxAuto = false
	require.NotEmpty(t, runner.reloadReason(req))
}

func TestSchedNeedsReloadUsesEffectiveExplicitContext(t *testing.T) {

	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	opts := api.DefaultOptions()
	opts.NumCtx = 2048
	model := &Model{ModelPath: "model.gguf"}
	runner := &runnerRef{
		Options:      &opts,
		llama:        llm,
		numParallel:  1,
		contextShift: true,
		trainContext: 2048,
	}
	runner.model = model
	req := &LlmRequest{
		model: model,
		opts:  api.DefaultOptions(),
	}
	req.opts.NumCtx = 262144

	require.Empty(t, runner.reloadReason(req))

	req.opts.NumCtx = 1024
	require.NotEmpty(t, runner.reloadReason(req))
}

func TestSchedNeedsReloadIgnoresAutomaticNumBatchDerivation(t *testing.T) {

	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	opts := api.DefaultOptions()
	opts.NumBatch = 1024
	model := &Model{}
	runner := &runnerRef{
		Options:      &opts,
		llama:        llm,
		numParallel:  1,
		numBatchAuto: true,
	}
	runner.model = model
	req := &LlmRequest{
		model:        model,
		opts:         api.DefaultOptions(),
		numBatchAuto: true,
	}
	req.opts.NumBatch = 512

	require.Empty(t, runner.reloadReason(req))

	req.numBatchAuto = false
	require.NotEmpty(t, runner.reloadReason(req))
}

func TestSchedNeedsReloadIgnoresAutomaticUseMMapDefault(t *testing.T) {

	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	useMmap := false
	opts := api.DefaultOptions()
	opts.UseMMap = &useMmap
	model := &Model{}
	runner := &runnerRef{
		Options:     &opts,
		llama:       llm,
		numParallel: 1,
		useMMapAuto: true,
	}
	runner.model = model
	req := &LlmRequest{
		model: model,
		opts:  api.DefaultOptions(),
	}

	require.Empty(t, runner.reloadReason(req))

	explicitUseMmap := true
	req.opts.UseMMap = &explicitUseMmap
	require.NotEmpty(t, runner.reloadReason(req))

	req.opts.UseMMap = &useMmap
	require.Empty(t, runner.reloadReason(req))

	runner.useMMapAuto = false
	req.opts.UseMMap = nil
	require.NotEmpty(t, runner.reloadReason(req))
}

func TestAutomaticGenerationBatch(t *testing.T) {
	tests := []struct {
		name         string
		effectiveCtx int
		predicted    uint64
		available    uint64
		flash        ml.FlashAttentionType
		gpus         []ml.DeviceInfo
		want         int
	}{
		{
			name:         "small context keeps default",
			effectiveCtx: 4096,
			flash:        ml.FlashAttentionAuto,
			want:         512,
		},
		{
			name:         "medium context uses 1024 with unknown memory",
			effectiveCtx: 32768,
			flash:        ml.FlashAttentionAuto,
			want:         1024,
		},
		{
			name:         "large context uses 2048 with headroom",
			effectiveCtx: 131072,
			predicted:    8 * format.GibiByte,
			available:    14 * format.GibiByte,
			flash:        ml.FlashAttentionAuto,
			want:         2048,
		},
		{
			name:         "large context steps down to 1024 without 2048 headroom",
			effectiveCtx: 131072,
			predicted:    9 * format.GibiByte,
			available:    14 * format.GibiByte,
			flash:        ml.FlashAttentionAuto,
			want:         1024,
		},
		{
			name:         "large context steps down to 1024 for headroom",
			effectiveCtx: 131072,
			predicted:    8 * format.GibiByte,
			available:    11 * format.GibiByte,
			flash:        ml.FlashAttentionAuto,
			want:         1024,
		},
		{
			name:         "medium context steps down to 512 for headroom",
			effectiveCtx: 32768,
			predicted:    8500 * format.MebiByte,
			available:    11 * format.GibiByte,
			flash:        ml.FlashAttentionAuto,
			want:         512,
		},
		{
			name:         "flash attention disabled suppresses promotion",
			effectiveCtx: 131072,
			predicted:    8 * format.GibiByte,
			available:    14 * format.GibiByte,
			flash:        ml.FlashAttentionDisabled,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 14 * format.GibiByte}},
			want:         512,
		},
		{
			name:         "constrained CUDA without flash attention uses smaller batch",
			effectiveCtx: 131072,
			predicted:    3 * format.GibiByte,
			available:    6 * format.GibiByte,
			flash:        ml.FlashAttentionDisabled,
			gpus:         []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 6 * format.GibiByte}},
			want:         256,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, automaticGenerationBatch(tt.effectiveCtx, tt.predicted, tt.available, tt.flash, tt.gpus))
		})
	}
}

func TestSchedLlamaServerEvictsWhenVRAMInsufficient(t *testing.T) {
	// When a llama-server model is predicted to exceed available VRAM,
	// the scheduler should signal eviction before spawning
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	// GPU with very little free memory — the model won't fit
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 0 // no free VRAM — forces eviction
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	// Pre-load a regular model
	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "existing"},
		modelKey: "existing-model",
	}

	// Create a request — the model file + KV cache will exceed 100 MiB
	scenario := newScenarioRequest(t, ctx, "llama-server-model", 1*format.GigaByte, nil, nil)

	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: model}, nil
	}

	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, llm.ErrLoadRequiredFull)
}

func TestSchedLlamaServerExplicitPartialNumGPUSkipsFullFitEviction(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 0
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "existing"},
		modelKey: "existing-model",
	}

	scenario := newScenarioRequest(t, ctx, "partial-llama-server-model", 1*format.GigaByte, nil, nil)
	scenario.req.opts.NumGPU = 1
	scenario.srv.vramSize = 0

	called := false
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		called = true
		require.Equal(t, 1, opts.NumGPU)
		return scenario.srv, nil
	}

	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.NoError(t, err)
	require.True(t, called, "scheduler should try the explicitly partial load")
}

func TestSchedLlamaServerFitsAlongside(t *testing.T) {
	// When a llama-server model is predicted to fit in remaining VRAM,
	// it should load without evicting existing models
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	// GPU with plenty of free memory
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	// Pre-load a regular model
	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "existing"},
		modelKey: "existing-model",
	}

	// The test model GGUF is tiny (~64 bytes) — should easily fit in 20 GiB
	scenario := newScenarioRequest(t, ctx, "small-llama-server", 1*format.GigaByte, nil, nil)

	s.newServerFn = scenario.newServer

	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	// Should NOT evict — model fits alongside existing
	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.NoError(t, err)
}

func TestSchedLlamaServerPredictionUsesTotalParallelContext(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	t.Setenv("OLLAMA_NUM_PARALLEL", "2")

	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 900 * format.MebiByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "existing"},
		modelKey: "existing-model",
	}

	scenario := newScenarioRequestWithContext(t, ctx, "parallel-context-model", 1*format.GigaByte, nil, nil, 65536)
	scenario.req.opts.NumCtx = 32768

	called := false
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		called = true
		return scenario.srv, nil
	}

	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, llm.ErrLoadRequiredFull)
	require.False(t, called, "preflight prediction should reject before spawning llama-server")
}

func TestAvailableMemoryForLoadUsesWorstSharedMemoryMeasurement(t *testing.T) {
	tests := []struct {
		name              string
		systemFree        uint64
		gpus              []ml.DeviceInfo
		wantAvailable     uint64
		wantGPUFree       uint64
		wantSystemLimited bool
	}{
		{
			name:       "integrated metal uses lower system free",
			systemFree: 80 * format.GigaByte,
			gpus: []ml.DeviceInfo{{
				DeviceID:   ml.DeviceID{Library: "Metal"},
				Integrated: true,
				FreeMemory: 300 * format.GigaByte,
			}},
			wantAvailable:     80 * format.GigaByte,
			wantGPUFree:       300 * format.GigaByte,
			wantSystemLimited: true,
		},
		{
			name:       "integrated gpu uses lower system free",
			systemFree: 6 * format.GigaByte,
			gpus: []ml.DeviceInfo{{
				DeviceID:   ml.DeviceID{Library: "Vulkan"},
				Integrated: true,
				FreeMemory: 12 * format.GigaByte,
			}},
			wantAvailable:     6 * format.GigaByte,
			wantGPUFree:       12 * format.GigaByte,
			wantSystemLimited: true,
		},
		{
			name:       "discrete metal ignores lower system free",
			systemFree: 6 * format.GigaByte,
			gpus: []ml.DeviceInfo{{
				DeviceID:   ml.DeviceID{Library: "Metal"},
				FreeMemory: 12 * format.GigaByte,
			}},
			wantAvailable: 12 * format.GigaByte,
			wantGPUFree:   12 * format.GigaByte,
		},
		{
			name:       "discrete gpu ignores lower system free",
			systemFree: 6 * format.GigaByte,
			gpus: []ml.DeviceInfo{{
				DeviceID:   ml.DeviceID{Library: "CUDA"},
				FreeMemory: 12 * format.GigaByte,
			}},
			wantAvailable: 12 * format.GigaByte,
			wantGPUFree:   12 * format.GigaByte,
		},
		{
			name:       "mixed gpus only clamp integrated contribution",
			systemFree: 6 * format.GigaByte,
			gpus: []ml.DeviceInfo{
				{
					DeviceID:   ml.DeviceID{Library: "CUDA"},
					FreeMemory: 12 * format.GigaByte,
				},
				{
					DeviceID:   ml.DeviceID{Library: "Vulkan"},
					Integrated: true,
					FreeMemory: 10 * format.GigaByte,
				},
			},
			wantAvailable:     18 * format.GigaByte,
			wantGPUFree:       22 * format.GigaByte,
			wantSystemLimited: true,
		},
		{
			name:       "shared gpu keeps lower adjusted gpu baseline",
			systemFree: 20 * format.GigaByte,
			gpus: []ml.DeviceInfo{{
				DeviceID:   ml.DeviceID{Library: "Metal"},
				Integrated: true,
				FreeMemory: 12 * format.GigaByte,
			}},
			wantAvailable: 12 * format.GigaByte,
			wantGPUFree:   12 * format.GigaByte,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			available, gpuFree, systemLimited := availableMemoryForLoad(ml.SystemInfo{FreeMemory: tt.systemFree}, tt.gpus)
			require.Equal(t, tt.wantAvailable, available)
			require.Equal(t, tt.wantGPUFree, gpuFree)
			require.Equal(t, tt.wantSystemLimited, systemLimited)
		})
	}
}

func TestSelectLlamaServerPlacement(t *testing.T) {
	systemInfo := ml.SystemInfo{FreeMemory: 14 * format.GigaByte}

	tests := []struct {
		name             string
		gpus             []ml.DeviceInfo
		predictedVRAM    uint64
		opts             api.Options
		schedSpread      string
		wantLibrary      string
		wantMainGPU      *int
		wantSelectedGPUs int
		wantGPUID        string
	}{
		{
			name:          "compacts onto largest same-backend GPU",
			predictedVRAM: 8 * format.GigaByte,
			gpus: []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "small", FreeMemory: 10 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, Name: "large", FreeMemory: 20 * format.GigaByte},
			},
			opts:             api.DefaultOptions(),
			wantLibrary:      "CUDA",
			wantMainGPU:      testIntPtr(0),
			wantSelectedGPUs: 1,
			wantGPUID:        "1",
		},
		{
			name:          "explicit main gpu selects matching backend group",
			predictedVRAM: 8 * format.GigaByte,
			gpus: []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, FreeMemory: 10 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, FreeMemory: 20 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "1", Library: "ROCm"}, FreeMemory: 24 * format.GigaByte},
			},
			opts: api.Options{
				Runner: api.Runner{MainGPU: testIntPtr(1), NumGPU: -1},
			},
			wantLibrary:      "ROCm",
			wantMainGPU:      testIntPtr(0),
			wantSelectedGPUs: 1,
			wantGPUID:        "1",
		},
		{
			name:          "integrated GPU is capped by system free memory",
			predictedVRAM: 12 * format.GigaByte,
			gpus: []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: "Metal"}, Integrated: true, FreeMemory: 32 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "1", Library: "Metal"}, FreeMemory: 16 * format.GigaByte},
			},
			opts:             api.DefaultOptions(),
			wantLibrary:      "Metal",
			wantMainGPU:      testIntPtr(0),
			wantSelectedGPUs: 1,
			wantGPUID:        "1",
		},
		{
			name:          "prefers discrete GPU over integrated GPU with more available memory",
			predictedVRAM: 8 * format.GigaByte,
			gpus: []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: "Vulkan"}, Name: "integrated", Integrated: true, FreeMemory: 32 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "1", Library: "Vulkan"}, Name: "discrete", FreeMemory: 10 * format.GigaByte},
			},
			opts:             api.DefaultOptions(),
			wantLibrary:      "Vulkan",
			wantMainGPU:      testIntPtr(0),
			wantSelectedGPUs: 1,
			wantGPUID:        "1",
		},
		{
			name:          "spread disables automatic compaction",
			predictedVRAM: 8 * format.GigaByte,
			schedSpread:   "1",
			gpus: []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, FreeMemory: 10 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, FreeMemory: 20 * format.GigaByte},
			},
			opts:             api.DefaultOptions(),
			wantLibrary:      "CUDA",
			wantSelectedGPUs: 2,
		},
		{
			name:          "no single fit chooses best backend group for llama-server split",
			predictedVRAM: 30 * format.GigaByte,
			gpus: []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, FreeMemory: 10 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, FreeMemory: 18 * format.GigaByte},
				{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, FreeMemory: 12 * format.GigaByte},
			},
			opts:             api.DefaultOptions(),
			wantLibrary:      "CUDA",
			wantSelectedGPUs: 2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_SCHED_SPREAD", tt.schedSpread)

			selected, launchOpts := selectLlamaServerPlacement(systemInfo, tt.gpus, tt.predictedVRAM, tt.opts)
			require.Len(t, selected, tt.wantSelectedGPUs)
			require.Equal(t, tt.wantLibrary, selected[0].Library)
			if tt.wantGPUID != "" {
				require.Equal(t, tt.wantGPUID, selected[0].ID)
			}
			if tt.wantMainGPU == nil {
				require.Nil(t, launchOpts.MainGPU)
			} else {
				require.NotNil(t, launchOpts.MainGPU)
				require.Equal(t, *tt.wantMainGPU, *launchOpts.MainGPU)
			}
		})
	}
}

func testIntPtr(v int) *int {
	return &v
}

func TestDisableMmapDefaultReason(t *testing.T) {
	useMmap := true
	tests := []struct {
		name          string
		goos          string
		opts          api.Options
		gpus          []ml.DeviceInfo
		blockCount    uint64
		predictedVRAM uint64
		availableVRAM uint64
		want          string
	}{
		{
			name: "explicit use_mmap true wins",
			goos: "windows",
			opts: api.Options{Runner: api.Runner{NumGPU: -1, UseMMap: &useMmap}},
			gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}},
		},
		{
			name: "cpu-only request disables mmap",
			goos: "linux",
			opts: api.Options{Runner: api.Runner{NumGPU: 0}},
			gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}},
			want: "cpu",
		},
		{
			name: "no GPU devices disables mmap",
			goos: "linux",
			opts: api.Options{Runner: api.Runner{NumGPU: -1}},
			want: "cpu",
		},
		{
			name: "windows cuda disables mmap",
			goos: "windows",
			opts: api.Options{Runner: api.Runner{NumGPU: -1}},
			gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}},
			want: "windows_cuda",
		},
		{
			name:       "metal partial offload disables mmap",
			goos:       "darwin",
			opts:       api.Options{Runner: api.Runner{NumGPU: 10}},
			gpus:       []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Metal"}}},
			blockCount: 20,
			want:       "metal_partial_offload",
		},
		{
			name:       "metal full offload keeps default",
			goos:       "darwin",
			opts:       api.Options{Runner: api.Runner{NumGPU: 21}},
			gpus:       []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Metal"}}},
			blockCount: 20,
		},
		{
			name:          "metal auto partial offload disables mmap",
			goos:          "darwin",
			opts:          api.Options{Runner: api.Runner{NumGPU: -1}},
			gpus:          []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Metal"}}},
			predictedVRAM: 30 * format.GigaByte,
			availableVRAM: 20 * format.GigaByte,
			want:          "metal_partial_offload",
		},
		{
			name:          "metal auto full offload keeps default",
			goos:          "darwin",
			opts:          api.Options{Runner: api.Runner{NumGPU: -1}},
			gpus:          []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Metal"}}},
			predictedVRAM: 10 * format.GigaByte,
			availableVRAM: 20 * format.GigaByte,
		},
		{
			name: "linux cuda keeps default",
			goos: "linux",
			opts: api.Options{Runner: api.Runner{NumGPU: -1}},
			gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, disableMmapDefaultReason(tt.goos, tt.opts, tt.gpus, tt.blockCount, tt.predictedVRAM, tt.availableVRAM))
		})
	}
}

func TestDisableMmapForHostPressure(t *testing.T) {
	gpus := []ml.DeviceInfo{{
		DeviceID:    ml.DeviceID{Library: "CUDA"},
		TotalMemory: 100 * format.GigaByte,
		FreeMemory:  80 * format.GigaByte,
	}}
	systemInfo := ml.SystemInfo{
		TotalMemory: 100 * format.GigaByte,
		FreeMemory:  50 * format.GigaByte,
	}

	require.True(t, disableMmapForHostPressure(
		"linux",
		api.Options{},
		systemInfo,
		gpus,
		20*format.GigaByte,
		25*format.GigaByte,
		30*format.GigaByte,
		80*format.GigaByte,
	))

	useMmap := true
	require.False(t, disableMmapForHostPressure(
		"linux",
		api.Options{Runner: api.Runner{UseMMap: &useMmap}},
		systemInfo,
		gpus,
		20*format.GigaByte,
		25*format.GigaByte,
		30*format.GigaByte,
		80*format.GigaByte,
	), "explicit use_mmap=true should win")

	require.False(t, disableMmapForHostPressure(
		"darwin",
		api.Options{},
		systemInfo,
		gpus,
		20*format.GigaByte,
		25*format.GigaByte,
		30*format.GigaByte,
		80*format.GigaByte,
	), "only the Linux pressure heuristic is restored")

	igpu := append([]ml.DeviceInfo(nil), gpus...)
	igpu[0].Integrated = true
	require.False(t, disableMmapForHostPressure(
		"linux",
		api.Options{},
		systemInfo,
		igpu,
		20*format.GigaByte,
		25*format.GigaByte,
		30*format.GigaByte,
		80*format.GigaByte,
	), "shared-memory GPU loads should keep the normal mmap path")

	require.False(t, disableMmapForHostPressure(
		"linux",
		api.Options{},
		systemInfo,
		gpus,
		20*format.GigaByte,
		25*format.GigaByte,
		70*format.GigaByte,
		80*format.GigaByte,
	), "when VRAM is tight, no-mmap could make partial CPU offload worse")
}

// TestSchedLoadCrashTriggersEvictAllAndRetry verifies that a post-spawn
// Load() OOM while other models are resident signals evict-all-and-retry
// on the first attempt, but fails fast on the second attempt.
func TestSchedLoadCrashTriggersEvictAllAndRetry(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	// Pre-load a different model so evict-all has something to evict.
	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "/fake/existing"},
		modelKey: "existing-model",
	}

	// newServerFn returns a mockLlm that crashes in Load()
	loadCrash := errors.New("cudaMalloc failed: out of memory")
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: model, loadErr: loadCrash}, nil
	}

	scenario := newScenarioRequest(t, ctx, "crashing-model", 1*format.GigaByte, nil, nil)
	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, errRetryLoad)
	scenario.req.oomRetryAttempted = true
	_, err = s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, loadCrash)
}

func TestSchedLoadOOMReducesAutomaticContextBeforeRetry(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "/fake/existing"},
		modelKey: "existing-model",
	}

	loadCrash := errors.New("cudaMalloc failed: out of memory")
	var seenNumCtx []int
	var seenNumBatch []int
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		seenNumCtx = append(seenNumCtx, opts.NumCtx)
		seenNumBatch = append(seenNumBatch, opts.NumBatch)
		return &mockLlm{modelPath: model, loadErr: loadCrash}, nil
	}

	scenario := newScenarioRequestWithContext(t, ctx, "crashing-model", 1*format.GigaByte, nil, nil, 131072)
	scenario.req.opts.NumCtx = 262144
	scenario.req.numCtxAuto = true
	scenario.req.numBatchAuto = true
	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, errRetryLoad)
	require.Equal(t, 32768, scenario.req.opts.NumCtx)
	require.Equal(t, 1024, scenario.req.opts.NumBatch)
	scenario.req.oomRetryAttempted = true
	_, err = s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, loadCrash)
	require.Equal(t, []int{262144, 32768}, seenNumCtx)
	require.Equal(t, []int{2048, 1024}, seenNumBatch)
}

func TestSchedLoadOOMKeepsExplicitContextBeforeRetry(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "/fake/existing"},
		modelKey: "existing-model",
	}

	loadCrash := errors.New("cudaMalloc failed: out of memory")
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: model, loadErr: loadCrash}, nil
	}

	scenario := newScenarioRequestWithContext(t, ctx, "crashing-model", 1*format.GigaByte, nil, nil, 131072)
	scenario.req.opts.NumCtx = 262144
	scenario.req.numCtxAuto = false
	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, errRetryLoad)
	require.Equal(t, 262144, scenario.req.opts.NumCtx)
}

func TestSchedFirstLoadOOMReducesAutomaticContextAndRetries(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), time.Second)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	loadCrash := errors.New("cudaMalloc failed: out of memory")
	var seenNumCtx []int
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		seenNumCtx = append(seenNumCtx, opts.NumCtx)
		if len(seenNumCtx) == 1 {
			return &mockLlm{modelPath: model, loadErr: loadCrash}, nil
		}
		return &mockLlm{modelPath: model, vramSize: 1 * format.GigaByte, contextLength: opts.NumCtx}, nil
	}

	scenario := newScenarioRequestWithContext(t, ctx, "first-load-crashing-model", 1*format.GigaByte, nil, nil, 131072)
	scenario.req.opts.NumCtx = 262144
	scenario.req.numCtxAuto = true

	s.Run(ctx)
	runner, err := s.request(scenario.req)
	require.NoError(t, err)
	require.Equal(t, 32768, runner.Options.NumCtx)
	require.Equal(t, []int{262144, 32768}, seenNumCtx)
}

// TestSchedLoadCrashNoOtherModelsFailsFast verifies that a Load() crash with
// no other resident models reports the error immediately (no retry).
func TestSchedLoadCrashNoOtherModelsFailsFast(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	loadCrash := errors.New("simulated llama-server OOM crash")
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: model, loadErr: loadCrash}, nil
	}

	scenario := newScenarioRequest(t, ctx, "crashing-model", 1*format.GigaByte, nil, nil)
	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, loadCrash)
}

func TestSchedLoadNonOOMWithOtherModelsFailsFast(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 20 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	s.getSystemInfoFn = getSystemInfoFn

	s.loaded["existing-model"] = &runnerRef{
		llama:    &mockLlm{modelPath: "/fake/existing"},
		modelKey: "existing-model",
	}

	loadCrash := errors.New("server parse failed")
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: model, loadErr: loadCrash}, nil
	}

	scenario := newScenarioRequest(t, ctx, "crashing-model", 1*format.GigaByte, nil, nil)
	systemInfo := getSystemInfoFn()
	gpus := s.getGpuFn(ctx, nil)

	_, err := s.load(scenario.req, systemInfo, gpus, s.runners())
	require.ErrorIs(t, err, loadCrash)
}

type mockLlm struct {
	modelPath         string
	pingResp          error
	waitResp          error
	completionResp    error
	embeddingResp     []float32
	embeddingRespErr  error
	tokenizeResp      []int
	tokenizeRespErr   error
	detokenizeResp    string
	detonekizeRespErr error
	closeResp         error
	closeStarted      chan<- struct{}
	closeRelease      <-chan struct{}
	closeCalled       atomic.Bool
	vramSize          uint64
	totalSize         uint64
	contextLength     int
	vramByGPU         map[ml.DeviceID]uint64

	// loadErr, if non-nil, is returned from Load() to simulate a post-spawn
	// load failure (e.g. llama-server crashing due to under-predicted VRAM).
	loadErr error
}

func (s *mockLlm) ModelPath() string {
	return s.modelPath
}

func (s *mockLlm) Load(ctx context.Context, sytemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if s.loadErr != nil {
		return nil, s.loadErr
	}
	if requireFull {
		if len(gpus) == 0 {
			slog.Info("mockLlm.Load CPU based load")
			return nil, nil
		}
		for _, g := range gpus {
			if g.FreeMemory >= s.vramSize {
				return []ml.DeviceID{g.DeviceID}, nil
			}
		}

		return nil, llm.ErrLoadRequiredFull
	}
	gpuIDs := make([]ml.DeviceID, len(gpus))
	for i := range gpus {
		gpuIDs[i] = gpus[i].DeviceID
	}
	return gpuIDs, nil
}
func (s *mockLlm) Ping(ctx context.Context) error             { return s.pingResp }
func (s *mockLlm) WaitUntilRunning(ctx context.Context) error { return s.waitResp }
func (s *mockLlm) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	return s.completionResp
}

func (s *mockLlm) Chat(ctx context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
	return errors.New("not implemented")
}

func (s *mockLlm) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", errors.New("not implemented")
}

func (s *mockLlm) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	return s.embeddingResp, 0, s.embeddingRespErr
}

func (s *mockLlm) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenizeResp, s.tokenizeRespErr
}

func (s *mockLlm) Detokenize(ctx context.Context, tokens []int) (string, error) {
	return s.detokenizeResp, s.detonekizeRespErr
}

func (s *mockLlm) Close() error {
	if s.closeStarted != nil {
		s.closeStarted <- struct{}{}
	}
	if s.closeRelease != nil {
		<-s.closeRelease
	}
	s.closeCalled.Store(true)
	return s.closeResp
}

func (s *mockLlm) MemorySize() (uint64, uint64)                       { return s.totalSize, s.vramSize }
func (s *mockLlm) VRAMByGPU(id ml.DeviceID) uint64                    { return s.vramByGPU[id] }
func (s *mockLlm) Pid() int                                           { return -1 }
func (s *mockLlm) GetPort() int                                       { return -1 }
func (s *mockLlm) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo { return nil }
func (s *mockLlm) HasExited() bool                                    { return false }
func (s *mockLlm) GetActiveDeviceIDs() []ml.DeviceID                  { return nil }
func (s *mockLlm) ContextLength() int                                 { return s.contextLength }

func TestRunnerCanBeEvicted(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn

	loadedRunner := &runnerRef{
		modelKey:        "/fake/model",
		llama:           &mockLlm{vramSize: 21 * format.GigaByte, vramByGPU: map[ml.DeviceID]uint64{}},
		sessionDuration: 5 * time.Millisecond,
		refCount:        0, // idle
	}
	loadedRunner.model = &Model{Name: "test", ModelPath: "/fake/model"}

	s.loaded["/fake/model"] = loadedRunner

	require.Len(t, s.loaded, 1)

	runner := s.findRunnerToUnload()
	require.NotNil(t, runner)
	require.Equal(t, "/fake/model", runner.modelKey)
}

func TestSchedulerTracksMultipleLoadedRunners(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn

	firstRunner := &runnerRef{
		modelKey:        "/fake/first/model",
		llama:           &mockLlm{vramSize: 8 * format.GigaByte, vramByGPU: map[ml.DeviceID]uint64{{Library: "Metal"}: 8 * format.GigaByte}},
		sessionDuration: 10 * time.Millisecond,
		numParallel:     1,
		refCount:        0,
	}
	firstRunner.model = &Model{Name: "first", ModelPath: "/fake/first/model"}

	secondRunner := &runnerRef{
		modelKey:        "/fake/second/model",
		llama:           &mockLlm{vramSize: 4 * format.GigaByte, vramByGPU: map[ml.DeviceID]uint64{{Library: "Metal"}: 4 * format.GigaByte}},
		sessionDuration: 10 * time.Millisecond,
		numParallel:     1,
		refCount:        0,
	}
	secondRunner.model = &Model{Name: "second", ModelPath: "/fake/second/model"}

	s.loaded["/fake/first/model"] = firstRunner
	s.loaded["/fake/second/model"] = secondRunner

	require.Len(t, s.loaded, 2)
	require.NotNil(t, s.loaded["/fake/first/model"])
	require.NotNil(t, s.loaded["/fake/second/model"])

	gpus := []ml.DeviceInfo{
		{
			DeviceID:    ml.DeviceID{Library: "Metal"},
			TotalMemory: 24 * format.GigaByte,
			FreeMemory:  24 * format.GigaByte,
		},
	}
	updateFreeSpace(gpus, s.runners())

	expectedFree := uint64(24*format.GigaByte) - uint64(8*format.GigaByte) - uint64(4*format.GigaByte)
	require.Equal(t, expectedFree, gpus[0].FreeMemory)
}
