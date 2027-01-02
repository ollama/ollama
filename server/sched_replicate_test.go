package server

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func replicaTestGPUs(freeMemory uint64) []ml.DeviceInfo {
	gpus := make([]ml.DeviceInfo, 3)
	for i := range gpus {
		gpus[i] = ml.DeviceInfo{
			DeviceID:    ml.DeviceID{Library: "CUDA", ID: fmt.Sprintf("gpu-%d", i)},
			TotalMemory: 24 * format.GigaByte,
			FreeMemory:  freeMemory,
		}
	}
	return gpus
}

func TestSchedReplicatePerGPU(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "2")
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	scenario := newScenarioRequest(t, ctx, "small-replica", 100, nil, nil)
	scenario.req.opts.ReplicatePerGPU = true
	gpus := replicaTestGPUs(24 * format.GigaByte)
	systemInfo := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}

	type serverCall struct {
		gpus        []ml.DeviceInfo
		opts        api.Options
		numParallel int
		server      *mockLlm
	}
	var mu sync.Mutex
	var calls []serverCall
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		srv := &mockLlm{modelPath: model, vramSize: 100, totalSize: 200}
		mu.Lock()
		calls = append(calls, serverCall{gpus: append([]ml.DeviceInfo(nil), gpus...), opts: opts, numParallel: numParallel, server: srv})
		mu.Unlock()
		return srv, nil
	}

	require.False(t, s.load(scenario.req, systemInfo, gpus, false))

	var primary *runnerRef
	select {
	case primary = <-scenario.req.successCh:
	case err := <-scenario.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	require.Equal(t, uint(1), primary.refCount)

	mu.Lock()
	gotCalls := append([]serverCall(nil), calls...)
	mu.Unlock()
	require.Len(t, gotCalls, 3)
	seenGPUs := map[ml.DeviceID]bool{}
	for _, call := range gotCalls {
		require.Len(t, call.gpus, 1)
		require.NotNil(t, call.opts.MainGPU)
		require.Equal(t, 0, *call.opts.MainGPU)
		require.Equal(t, 2, call.numParallel)
		seenGPUs[call.gpus[0].DeviceID] = true
	}
	require.Len(t, seenGPUs, 3)

	s.loadedMu.Lock()
	loaded := make([]*runnerRef, 0, len(s.loaded))
	for _, runner := range s.loaded {
		loaded = append(loaded, runner)
	}
	s.loadedMu.Unlock()
	require.Len(t, loaded, 3)
	baseKey := schedulerModelKey(scenario.req.model)
	for _, runner := range loaded {
		require.Equal(t, baseKey, runner.baseKey)
		require.Equal(t, 2, runner.numParallel)
		require.Len(t, runner.gpus, 1)
	}
}

func TestSchedReplicatePerGPUInsufficientVRAMFallback(t *testing.T) {
	var logs bytes.Buffer
	oldLogger := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: slog.LevelInfo})))
	defer slog.SetDefault(oldLogger)

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	scenario := newScenarioRequest(t, ctx, "large-replica", 100, nil, nil)
	scenario.req.opts.ReplicatePerGPU = true
	gpus := replicaTestGPUs(0)
	systemInfo := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}

	var calls int
	var calledGPUs [][]ml.DeviceInfo
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		calls++
		calledGPUs = append(calledGPUs, append([]ml.DeviceInfo(nil), gpus...))
		scenario.srv.modelPath = model
		return scenario.srv, nil
	}

	require.False(t, s.load(scenario.req, systemInfo, gpus, false))
	select {
	case runner := <-scenario.req.successCh:
		require.Equal(t, uint(1), runner.refCount)
	case err := <-scenario.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	require.Equal(t, 1, calls)
	require.Len(t, calledGPUs, 1)
	require.Len(t, calledGPUs[0], 3)
	require.Contains(t, logs.String(), "replicate_per_gpu skipped")
	require.Contains(t, logs.String(), "falling back to single runner")
}

func TestSchedReplicatePerGPURoutingAndPoolLifecycle(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "3")
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	go s.processCompleted(ctx)

	scenario := newScenarioRequest(t, ctx, "route-replica", 100, &api.Duration{Duration: time.Hour}, nil)
	scenario.req.opts.NumCtx = 4
	scenario.req.opts.ReplicatePerGPU = true
	gpus := replicaTestGPUs(24 * format.GigaByte)
	systemInfo := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}

	var mu sync.Mutex
	var servers []*mockLlm
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		srv := &mockLlm{modelPath: model, vramSize: 10, totalSize: 20}
		mu.Lock()
		servers = append(servers, srv)
		mu.Unlock()
		return srv, nil
	}

	require.False(t, s.load(scenario.req, systemInfo, gpus, false))
	select {
	case <-scenario.req.successCh:
	case err := <-scenario.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}

	s.loadedMu.Lock()
	logicalCount := s.logicalLoadedCountLocked()
	s.loadedMu.Unlock()
	require.Equal(t, 1, logicalCount)

	models := s.loadedModels()
	require.Len(t, models, 1)
	require.Equal(t, int64(60), models[0].size)
	require.Equal(t, int64(30), models[0].sizeVRAM)

	opts := scenario.req.opts
	reqCancels := make([]context.CancelFunc, 3)
	start := make(chan struct{})
	results := make(chan *runnerRef, 3)
	errs := make(chan error, 3)
	var wg sync.WaitGroup
	for i := range 3 {
		reqCtx, reqCancel := context.WithCancel(ctx)
		reqCancels[i] = reqCancel
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			successCh, errCh := s.getRunner(reqCtx, scenario.req.model, opts, &api.Duration{Duration: time.Hour}, scenario.req.numCtxAuto, scenario.req.numBatchAuto, scenario.req.shift)
			select {
			case runner := <-successCh:
				results <- runner
			case err := <-errCh:
				errs <- err
			case <-reqCtx.Done():
				errs <- reqCtx.Err()
			}
		}()
	}
	close(start)
	wg.Wait()
	close(results)
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	distinct := map[llm.LlamaServer]struct{}{}
	for runner := range results {
		distinct[runner.llama] = struct{}{}
	}
	require.Len(t, distinct, 3)

	scenario.ctxDone()
	for _, reqCancel := range reqCancels {
		reqCancel()
	}
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		runners := make([]*runnerRef, 0, len(s.loaded))
		for _, runner := range s.loaded {
			runners = append(runners, runner)
		}
		s.loadedMu.Unlock()
		for _, runner := range runners {
			runner.refMu.Lock()
			active := runner.refCount
			runner.refMu.Unlock()
			if active != 0 {
				return false
			}
		}
		return len(runners) == 3
	}, time.Second, 10*time.Millisecond)

	s.expireRunner(scenario.req.model)
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		defer s.loadedMu.Unlock()
		return len(s.loaded) == 0
	}, time.Second, 10*time.Millisecond)

	mu.Lock()
	gotServers := append([]*mockLlm(nil), servers...)
	mu.Unlock()
	require.Len(t, gotServers, 3)
	for _, srv := range gotServers {
		require.True(t, srv.closeCalled.Load())
	}
}
