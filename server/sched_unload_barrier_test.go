package server

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

type blockingCloseLlm struct {
	*mockLlm
	delay  time.Duration
	closed atomic.Bool
}

func (b *blockingCloseLlm) Close() error {
	time.Sleep(b.delay)
	b.closed.Store(true)
	return b.mockLlm.Close()
}

func TestUnloadBarrierPreventsStaleUnloadedChRace(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }

	b1 := newScenarioRequestWithContext(t, ctx, "reload-race-model", 10, &api.Duration{Duration: time.Hour}, nil, 64)
	b1.req.opts.NumGPU = 0
	b1.req.opts.NumCtx = 16
	srv1 := &blockingCloseLlm{mockLlm: b1.srv, delay: 150 * time.Millisecond}

	b2 := newScenarioRequestWithContext(t, ctx, "reload-race-model", 10, &api.Duration{Duration: time.Hour}, nil, 64)
	b2.req.model = b1.req.model
	b2.req.opts.NumGPU = 0
	b2.req.opts.NumCtx = 32

	var spawnCount atomic.Int32
	var closedBeforeSysInfo atomic.Bool
	var closedBeforeSecondSpawn atomic.Bool

	s.getSystemInfoFn = func() ml.SystemInfo {
		if spawnCount.Load() >= 1 {
			closedBeforeSysInfo.Store(srv1.closed.Load())
		}
		return getSystemInfoFn()
	}
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		n := spawnCount.Add(1)
		if n == 1 {
			srv1.modelPath = model
			return srv1, nil
		}
		closedBeforeSecondSpawn.Store(srv1.closed.Load())
		b2.srv.modelPath = model
		return b2.srv, nil
	}

	s.Run(ctx)

	s.pendingReqCh <- b1.req
	select {
	case <-b1.req.successCh:
	case err := <-b1.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout waiting for initial load")
	}

	// Release the first request so refCount returns to 0 before reload triggers.
	b1.ctxDone()
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		r := s.loaded[schedulerModelKey(b1.req.model)]
		s.loadedMu.Unlock()
		if r == nil {
			return false
		}
		r.refMu.Lock()
		rc := r.refCount
		r.refMu.Unlock()
		return rc == 0
	}, time.Second, 5*time.Millisecond)

	// Inject a stale unloadedCh token that would wake the old global-channel select early.
	s.unloadedCh <- struct{}{}

	s.pendingReqCh <- b2.req
	select {
	case <-b2.req.successCh:
	case err := <-b2.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout waiting for reload")
	}

	require.True(t, srv1.closed.Load(), "old runner Close() did not complete")
	require.True(t, closedBeforeSysInfo.Load(), "scheduler inspected systemInfo before old runner Close() finished")
	require.True(t, closedBeforeSecondSpawn.Load(), "scheduler spawned replacement runner before old runner Close() finished")
}

func TestEvictAllAndWaitIgnoresStaleUnloadedCh(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }

	srvA := &blockingCloseLlm{mockLlm: &mockLlm{modelPath: "/fake/a"}, delay: 150 * time.Millisecond}
	rA := &runnerRef{
		modelPath:       "/fake/a",
		modelKey:        "/fake/a",
		llama:           srvA,
		sessionDuration: time.Hour,
		refCount:        0,
		pid:             101,
	}
	rA.model.Store(&Model{Name: "a", ModelPath: "/fake/a"})

	s.loadedMu.Lock()
	s.loaded["/fake/a"] = rA
	s.loadedMu.Unlock()

	go s.processCompleted(ctx)

	// Inject stale unloadedCh token before calling evictAllAndWait.
	s.unloadedCh <- struct{}{}

	ok := s.evictAllAndWait(ctx, "/fake/other")
	require.True(t, ok)
	require.True(t, srvA.closed.Load(), "evictAllAndWait returned before runner Close() completed")
}

type channelGatedCloseLlm struct {
	*mockLlm
	entered chan struct{}
	release chan struct{}
	closed  atomic.Bool
}

func (c *channelGatedCloseLlm) Close() error {
	close(c.entered)
	<-c.release
	c.closed.Store(true)
	return c.mockLlm.Close()
}

func TestEvictAllAndWaitMultiRunnerStaleEvents(t *testing.T) {
	for _, staleCount := range []int{0, 1, 3} {
		t.Run(
			map[int]string{0: "no_stale", 1: "one_stale", 3: "three_stale"}[staleCount],
			func(t *testing.T) {
				ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
				defer done()

				s := InitScheduler(ctx)
				s.waitForRecovery = 10 * time.Millisecond
				s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }

				srvA := &channelGatedCloseLlm{
					mockLlm: &mockLlm{modelPath: "/fake/a"},
					entered: make(chan struct{}),
					release: make(chan struct{}),
				}
				srvB := &channelGatedCloseLlm{
					mockLlm: &mockLlm{modelPath: "/fake/b"},
					entered: make(chan struct{}),
					release: make(chan struct{}),
				}
				rA := &runnerRef{modelPath: "/fake/a", modelKey: "/fake/a", llama: srvA, sessionDuration: time.Hour, pid: 201}
				rA.model.Store(&Model{Name: "a", ModelPath: "/fake/a"})
				rB := &runnerRef{modelPath: "/fake/b", modelKey: "/fake/b", llama: srvB, sessionDuration: time.Hour, pid: 202}
				rB.model.Store(&Model{Name: "b", ModelPath: "/fake/b"})

				s.loadedMu.Lock()
				s.loaded["/fake/a"] = rA
				s.loaded["/fake/b"] = rB
				s.loadedMu.Unlock()

				go s.processCompleted(ctx)

				for i := 0; i < staleCount; i++ {
					select {
					case s.unloadedCh <- struct{}{}:
					default:
					}
				}

				evictDone := make(chan bool, 1)
				go func() {
					evictDone <- s.evictAllAndWait(ctx, "/fake/other")
				}()

				// Wait until at least one runner has entered Close() and verify evictAllAndWait is still blocked.
				select {
				case <-srvA.entered:
					select {
					case <-evictDone:
						t.Fatal("evictAllAndWait returned while runner A Close() was still blocked")
					default:
					}
					close(srvA.release)
					<-srvB.entered
					select {
					case <-evictDone:
						t.Fatal("evictAllAndWait returned while runner B Close() was still blocked")
					default:
					}
					close(srvB.release)
				case <-srvB.entered:
					select {
					case <-evictDone:
						t.Fatal("evictAllAndWait returned while runner B Close() was still blocked")
					default:
					}
					close(srvB.release)
					<-srvA.entered
					select {
					case <-evictDone:
						t.Fatal("evictAllAndWait returned while runner A Close() was still blocked")
					default:
					}
					close(srvA.release)
				case <-ctx.Done():
					t.Fatal("timeout waiting for runners to enter Close()")
				}

				select {
				case ok := <-evictDone:
					require.True(t, ok)
				case <-ctx.Done():
					t.Fatal("timeout waiting for evictAllAndWait to finish")
				}

				require.True(t, srvA.closed.Load(), "runner A Close() did not complete")
				require.True(t, srvB.closed.Load(), "runner B Close() did not complete")
			},
		)
	}
}

func TestEvictAllAndWaitCancellationWhileCloseBlocked(t *testing.T) {
	schedCtx, schedDone := context.WithTimeout(t.Context(), 5*time.Second)
	defer schedDone()

	s := InitScheduler(schedCtx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }

	srvA := &channelGatedCloseLlm{
		mockLlm: &mockLlm{modelPath: "/fake/cancel"},
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
	defer close(srvA.release)

	rA := &runnerRef{modelPath: "/fake/cancel", modelKey: "/fake/cancel", llama: srvA, sessionDuration: time.Hour, pid: 301}
	rA.model.Store(&Model{Name: "cancel", ModelPath: "/fake/cancel"})

	s.loadedMu.Lock()
	s.loaded["/fake/cancel"] = rA
	s.loadedMu.Unlock()

	go s.processCompleted(schedCtx)

	evictCtx, evictCancel := context.WithCancel(schedCtx)
	evictDone := make(chan bool, 1)
	go func() {
		evictDone <- s.evictAllAndWait(evictCtx, "/fake/other")
	}()

	select {
	case <-srvA.entered:
	case <-schedCtx.Done():
		t.Fatal("timeout waiting for runner Close() to begin")
	}

	evictCancel()

	select {
	case ok := <-evictDone:
		require.False(t, ok, "evictAllAndWait should return false on context cancellation")
	case <-schedCtx.Done():
		t.Fatal("evictAllAndWait did not return after context cancellation while Close() was blocked")
	}
}
