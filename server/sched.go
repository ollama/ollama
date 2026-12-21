package server

import (
	"context"
	"errors"
	"log/slog"
	"slices"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
)

const defaultModelsPerGPU = 3

var ErrMaxQueue = errors.New("server busy, please try again.  maximum pending requests exceeded")

type LlmRequest struct {
	id              uint64          // Arrival order in the event loop.
	waitingSince    time.Time       // Arrival or the end of the last load attempt.
	ctx             context.Context //nolint:containedctx
	model           *Model
	modelKey        string
	opts            api.Options
	sessionDuration *api.Duration
	shift           *bool
	result          chan runnerResult
	onLoad          func() // Worker callback between a successful Load and WaitUntilRunning.

	// Preserve the distinction between automatic and explicit launch options
	// when checking compatibility or reducing context after a load OOM.
	numCtxAuto, numBatchAuto, useMMapAuto bool
	oomRetryAttempted                     bool
	fullAt                                int // Resident count at last failed full-fit attempt. Retry once it drops.
}

type runnerResult struct {
	runner *runnerRef
	err    error
}

// A process that has loaded but hasn't reported ready yet. Requests for
// this model can join the startup without taking another cold queue slot.
type startup struct {
	request        *LlmRequest
	waiters        []*LlmRequest
	keepAliveAfter uint64
}

type Scheduler struct {
	requests     chan *LlmRequest
	events       chan func()
	stopped      chan struct{}
	done         chan struct{}
	workers      sync.WaitGroup
	cachePruneCh chan struct{}

	// Only the event loop changes admission and runner state. At most one
	// load and one unload can be in flight. Workers return results via post.
	loaded               map[string]*runnerRef
	pending              []*LlmRequest
	active               *LlmRequest // FIFO head while loading or checking health
	starting             *startup
	unloading            *runnerRef
	lastRequest          uint64
	maxQueue, maxRunners uint

	loadFn          func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, []*runnerRef) (*runnerRef, error)
	newServerFn     func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error)
	getGpuFn        func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo
	getSystemInfoFn func() ml.SystemInfo
}

func InitScheduler(_ context.Context) *Scheduler {
	s := &Scheduler{
		requests:        make(chan *LlmRequest),
		events:          make(chan func()),
		stopped:         make(chan struct{}),
		done:            make(chan struct{}),
		cachePruneCh:    make(chan struct{}, 1),
		loaded:          make(map[string]*runnerRef),
		maxQueue:        envconfig.MaxQueue(),
		maxRunners:      envconfig.MaxRunners(),
		newServerFn:     llm.NewLlamaServer,
		getGpuFn:        discover.GPUDevices,
		getSystemInfoFn: discover.GetSystemInfo,
	}
	s.loadFn = s.load
	return s
}

// post hands a short state transition directly to the event loop. A failed
// handoff leaves ownership (in particular, of a new process) with the sender.
func (s *Scheduler) post(fn func()) bool {
	select {
	case s.events <- fn:
		return true
	case <-s.stopped:
		return false
	}
}

// do waits for the loop to apply a change or copy a snapshot.
func (s *Scheduler) do(fn func()) {
	done := make(chan struct{})
	if s.post(func() {
		fn()
		close(done)
	}) {
		<-done
	}
}

func (s *Scheduler) Run(ctx context.Context) {
	go mlxrunner.RunCacheCleanup(ctx, s.cachePruneCh)
	go s.run(ctx)
}

// Cleanup never delays a request or queues more than one follow-up scan.
func (s *Scheduler) pruneCache() {
	select {
	case s.cachePruneCh <- struct{}{}:
	default:
	}
}

func (s *Scheduler) run(ctx context.Context) {
	defer close(s.done)
	timer := time.NewTimer(0)
	defer timer.Stop()
	for {
		select {
		case <-ctx.Done():
			close(s.stopped)
			for _, r := range s.loaded {
				if r != s.unloading && r.llama != nil {
					s.workers.Go(func() { r.llama.Close() })
				}
			}
			s.workers.Wait()
			return
		case req := <-s.requests:
			s.lastRequest++
			req.id = s.lastRequest
			req.waitingSince = time.Now()
			s.admit(ctx, req)
		case event := <-s.events:
			event()
		case <-timer.C:
		}

		// Check deadlines after every transition. A release with zero
		// keep-alive is handled here, without sending back into the loop.
		timer.Stop()
		if r := s.nextExpiry(); r != nil {
			if delay := time.Until(r.expiresAt); delay > 0 {
				timer.Reset(delay)
			} else {
				s.startUnload(ctx, r, "expired")
			}
		}
		s.schedule(ctx)
	}
}

func (s *Scheduler) getRunner(ctx context.Context, m *Model, opts api.Options, keepAlive *api.Duration, numCtxAuto, numBatchAuto bool, shift *bool) (llm.LlamaServer, error) {
	opts.NumCtx = max(opts.NumCtx, minimumRunnerContextLength(m))
	r, err := s.request(&LlmRequest{
		ctx: ctx, model: m, opts: opts, sessionDuration: keepAlive, shift: shift,
		numCtxAuto: numCtxAuto, numBatchAuto: numBatchAuto,
	})
	if err != nil {
		return nil, err
	}
	return r.llama, nil
}

func (s *Scheduler) request(req *LlmRequest) (*runnerRef, error) {
	req.modelKey = schedulerModelKey(req.model)
	req.result = make(chan runnerResult, 1)
	select {
	case s.requests <- req:
	case <-req.ctx.Done():
		return nil, req.ctx.Err()
	case <-s.stopped:
		return nil, context.Canceled
	}

	select {
	case result := <-req.result:
		if err := req.ctx.Err(); err != nil {
			return nil, err
		}
		return result.runner, result.err
	case <-req.ctx.Done():
		s.post(func() { s.cancelWaiter(req) })
		return nil, req.ctx.Err()
	case <-s.stopped:
		return nil, context.Canceled
	}
}

func (s *Scheduler) cancelWaiter(req *LlmRequest) {
	slog.Debug("scheduler", "event", "canceled", "request_id", req.id)
	// The active worker owns the head until it returns.
	if req == s.active {
		return
	}
	if i := slices.Index(s.pending, req); i >= 0 {
		s.pending = slices.Delete(s.pending, i, i+1)
	} else if p := s.starting; p != nil {
		p.waiters = slices.DeleteFunc(p.waiters, func(w *LlmRequest) bool { return w == req })
	}
}

func (s *Scheduler) admit(ctx context.Context, req *LlmRequest) {
	if req.ctx.Err() != nil {
		return
	}
	if p := s.starting; p != nil && p.request.modelKey == req.modelKey {
		p.waiters = append(p.waiters, req)
		slog.Debug("scheduler", "event", "join_startup", "request_id", req.id, "loading_request_id", p.request.id)
		return
	}
	// Compatible warm requests bypass both the FIFO and its limit.
	if !s.tryReuse(ctx, req) {
		s.enqueue(req)
	}
}

func (s *Scheduler) enqueue(req *LlmRequest) {
	// The first request is being scheduled. Only those waiting behind it
	// count against OLLAMA_MAX_QUEUE, including when the limit is zero.
	if uint(len(s.pending)) > s.maxQueue {
		slog.Debug("scheduler", "event", "queue_full", "request_id", req.id, "limit", s.maxQueue)
		req.result <- runnerResult{err: ErrMaxQueue}
		return
	}
	slog.Debug("scheduler", "event", "queued", "request_id", req.id, "ahead", len(s.pending))
	s.pending = append(s.pending, req)
}

func (s *Scheduler) pop() {
	s.pending[0] = nil
	s.pending = s.pending[1:]
}

// Probes and loads stop when either the requester or the server goes away.
func (s *Scheduler) work(ctx context.Context, req *LlmRequest, fn func(context.Context)) {
	s.workers.Go(func() {
		opCtx, cancel := context.WithCancel(req.ctx)
		defer cancel()
		stop := context.AfterFunc(ctx, cancel)
		defer stop()
		fn(opCtx)
	})
}

// Reserve the runner while checking health so expiry cannot race acquisition.
// A slow ping must not hold up other models, cancellation, or status queries.
func (s *Scheduler) tryReuse(ctx context.Context, req *LlmRequest) bool {
	r := s.loaded[req.modelKey]
	if r == nil || r == s.unloading || r.reloadReason(req) != "" {
		return false
	}
	r.refCount++
	s.work(ctx, req, func(ctx context.Context) {
		ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		err := r.llama.Ping(ctx)
		s.post(func() { s.finishProbe(req, r, err) })
	})
	return true
}

func (s *Scheduler) finishProbe(req *LlmRequest, r *runnerRef, err error) {
	queued := req == s.active
	if queued {
		s.active = nil
	}
	canceled := req.ctx.Err() != nil
	if !canceled && err == nil {
		if queued {
			s.pop()
		}
		slog.Debug("scheduler", "event", "reuse", "request_id", req.id, "runner_id", r.id,
			"queued", queued, "wait_ms", time.Since(req.waitingSince).Milliseconds())
		s.grant(req, r)
		return
	}

	r.release()
	if canceled {
		return
	}
	slog.Debug("scheduler", "event", "probe_failed", "request_id", req.id, "runner_id", r.id, "queued", queued)
	if queued {
		// Replace the failed runner without giving up the head's slot.
		r.unhealthy = true
	} else {
		// A fast-path miss gets the normal health check at the head.
		s.enqueue(req)
	}
}

// Both new loads and successful probes transfer one reference to the caller.
// Release that exact runner, even if its model key is subsequently reused.
func (s *Scheduler) grant(req *LlmRequest, r *runnerRef) {
	// Requests already waiting at unload can finish, but only a later
	// request may renew the runner, regardless of the order probes finish.
	if req.id > r.keepAliveAfter {
		r.expiresAt = time.Time{}
		if req.sessionDuration != nil {
			r.sessionDuration = req.sessionDuration.Duration
		}
	}
	context.AfterFunc(req.ctx, func() { s.post(r.release) })
	req.result <- runnerResult{runner: r}
}

func (r *runnerRef) release() {
	r.refCount--
	if r.refCount == 0 && r.expiresAt.IsZero() {
		r.expiresAt = time.Now().Add(r.sessionDuration)
		slog.Debug("scheduler", "event", "idle", "runner_id", r.id, "keep_alive_ms", r.sessionDuration.Milliseconds())
	}
}

// Reconsider the head after every event. Waiting for a busy runner never
// changes its keep-alive. Cancellation can simply remove the request.
func (s *Scheduler) schedule(ctx context.Context) {
	for s.active == nil && len(s.pending) > 0 {
		req := s.pending[0]
		if req.ctx.Err() != nil {
			s.pop()
			continue
		}
		if s.tryReuse(ctx, req) {
			s.active = req
			return
		}

		if closing := s.unloading; closing != nil {
			// Only an unrelated CPU load can skip GPU recovery.
			cpuOnly := req.opts.NumGPU == 0 && !req.model.IsMLX()
			if !cpuOnly || req.oomRetryAttempted || closing.modelKey == req.modelKey {
				return
			}
		}

		if victim, reason := s.evictionTarget(req); victim == nil {
			s.startLoad(ctx, req)
		} else if victim.refCount == 0 && s.unloading == nil {
			slog.Debug("scheduler", "event", "evict", "request_id", req.id, "runner_id", victim.id, "reason", reason)
			s.startUnload(ctx, victim, reason)
		}
		return
	}
}

func (s *Scheduler) evictionTarget(req *LlmRequest) (*runnerRef, string) {
	// An incompatible runner must be replaced even when another slot is free.
	if r := s.loaded[req.modelKey]; r != nil {
		if r.unhealthy {
			return r, "unhealthy"
		}
		return r, "reload"
	}
	// A failed fit needs one eviction. An OOM retry needs every resident gone.
	n := len(s.loaded)
	switch {
	case n == 0:
		return nil, ""
	case req.oomRetryAttempted:
		return s.findRunnerToUnload(), "load_oom"
	case n == req.fullAt:
		return s.findRunnerToUnload(), "memory"
	case s.maxRunners > 0 && uint(n) >= s.maxRunners:
		return s.findRunnerToUnload(), "max_loaded_models"
	}
	return nil, ""
}

func (s *Scheduler) nextExpiry() *runnerRef {
	if s.unloading != nil {
		return nil
	}
	var first *runnerRef
	for _, r := range s.loaded {
		if r.refCount == 0 && !r.expiresAt.IsZero() && (first == nil || r.expiresAt.Before(first.expiresAt)) {
			first = r
		}
	}
	return first
}

func (s *Scheduler) findRunnerToUnload() *runnerRef {
	var best *runnerRef
	for _, r := range s.loaded {
		if best == nil || r.evictBefore(best) {
			best = r
		}
	}
	return best
}

func (r *runnerRef) evictBefore(other *runnerRef) bool {
	if (r.refCount == 0) != (other.refCount == 0) {
		return r.refCount == 0
	}
	if r.sessionDuration != other.sessionDuration {
		return uint64(r.sessionDuration) < uint64(other.sessionDuration)
	}
	return r.modelKey < other.modelKey
}

func (s *Scheduler) startLoad(ctx context.Context, req *LlmRequest) {
	s.active = req
	residents := s.runners()
	autoLimit := s.maxRunners == 0
	// The worker can derive launch options without changing the queue.
	attempt := *req
	attempt.onLoad = func() {
		s.post(func() { s.starting = &startup{request: req} })
	}
	s.work(ctx, req, func(opCtx context.Context) {
		started := time.Now()
		slog.Info("scheduler", "event", "load_start", "request_id", attempt.id,
			"wait_ms", started.Sub(attempt.waitingSince).Milliseconds(), "resident", len(residents))
		attempt.ctx = opCtx
		var gpus []ml.DeviceInfo
		if attempt.opts.NumGPU != 0 || autoLimit {
			gpus = s.getGpuFn(opCtx, discoveryRunners(residents))
		}
		limit := uint(defaultModelsPerGPU * max(1, len(gpus)))
		if attempt.opts.NumGPU == 0 {
			gpus = nil
		}
		sys := s.getSystemInfoFn()
		updateFreeSpace(gpus, residents)
		var r *runnerRef
		err := opCtx.Err()
		if err == nil {
			r, err = s.loadFn(&attempt, sys, gpus, residents)
		}
		elapsed := time.Since(started)
		accepted := s.post(func() {
			if autoLimit {
				s.maxRunners = limit
			}
			s.finishLoad(ctx, &attempt, len(residents), r, err, elapsed)
		})
		if !accepted && r != nil {
			r.llama.Close()
		}
	})
}

func (s *Scheduler) finishLoad(ctx context.Context, attempt *LlmRequest, residents int, r *runnerRef, err error, elapsed time.Duration) {
	req, p := s.active, s.starting
	s.active, s.starting = nil, nil
	// A retry keeps the original request at the head of the queue.
	switch {
	case errors.Is(err, llm.ErrLoadRequiredFull) && residents > 0:
		req.fullAt = residents
		req.waitingSince = time.Now()
		slog.Info("scheduler", "event", "load_retry", "request_id", req.id, "reason", "memory", "load_ms", elapsed.Milliseconds())
	case errors.Is(err, errRetryLoad):
		req.opts = attempt.opts
		req.useMMapAuto = attempt.useMMapAuto
		req.oomRetryAttempted = true
		req.waitingSince = time.Now()
		slog.Warn("scheduler", "event", "load_retry", "request_id", req.id, "reason", "load_oom",
			"load_ms", elapsed.Milliseconds(), "num_ctx", req.opts.NumCtx, "num_batch", req.opts.NumBatch)
	case err != nil:
		s.pop()
		if req.ctx.Err() == nil {
			slog.Warn("scheduler", "event", "load_failed", "request_id", req.id,
				"reason", loadFailureReason(err), "load_ms", elapsed.Milliseconds())
		}
		req.result <- runnerResult{err: err}
	default:
		s.pop()
		s.publish(req, r, p)
		slog.Info("scheduler", "event", "loaded", "request_id", req.id, "runner_id", r.id,
			"load_ms", elapsed.Milliseconds(), "resident", len(s.loaded), "vram_bytes", r.vramSize)
	}
	// Recheck startup waiters against the final launch options.
	if p != nil {
		for _, waiter := range p.waiters {
			s.admit(ctx, waiter)
		}
	}
}

func (s *Scheduler) publish(req *LlmRequest, r *runnerRef, p *startup) {
	r.id = req.id
	r.model = req.model
	r.modelKey = req.modelKey
	r.sessionDuration = envconfig.KeepAlive()
	s.loaded[r.modelKey] = r
	canceled := req.ctx.Err() != nil
	if p != nil && p.keepAliveAfter != 0 {
		r.expire(p.keepAliveAfter)
	} else if canceled {
		r.expire(0)
	}
	if !canceled {
		r.refCount++
		s.grant(req, r)
	}
}

func (s *Scheduler) startUnload(ctx context.Context, r *runnerRef, reason string) {
	s.unloading = r
	residents := s.runners()
	s.workers.Go(func() {
		started := time.Now()
		before, check := s.closeRunner(ctx, r, residents)
		// Keep accounting for the process through Close. After that, it
		// should disappear from status while we wait for the driver.
		s.do(func() {
			if s.loaded[r.modelKey] == r {
				delete(s.loaded, r.modelKey)
			}
			if check {
				residents = s.runners()
			}
		})
		if check {
			s.waitForVRAMRecovery(ctx, r, before, residents)
		}
		s.pruneCache()
		slog.Info("scheduler", "event", "unloaded", "runner_id", r.id, "reason", reason,
			"unload_ms", time.Since(started).Milliseconds(), "waited_for_vram", check)
		s.post(func() { s.unloading = nil })
	})
}

func (r *runnerRef) expire(through uint64) {
	r.keepAliveAfter = through
	r.sessionDuration = 0
	r.expiresAt = time.Now()
}

func (s *Scheduler) expireRunner(m *Model) {
	s.do(func() {
		key := schedulerModelKey(m)
		if r := s.loaded[key]; r != nil {
			r.expire(s.lastRequest)
		} else if p := s.starting; p != nil && p.request.modelKey == key {
			p.keepAliveAfter = s.lastRequest
		} else if m != nil && m.Name != "" {
			if p := s.starting; p != nil && p.request.model.Name == m.Name {
				p.keepAliveAfter = s.lastRequest
			}
			for _, r := range s.loaded {
				if r.model != nil && r.model.Name == m.Name {
					r.expire(s.lastRequest)
				}
			}
		}
	})
}

func (s *Scheduler) expireRunnersForRuntimeOOM(m *Model, err error) {
	if !llm.IsOutOfMemory(err) {
		return
	}
	s.do(func() {
		slog.Warn("scheduler", "event", "expire_all", "reason", "runtime_oom",
			"runner_id", s.loaded[schedulerModelKey(m)], "resident", len(s.loaded))
		if s.starting != nil {
			s.starting.keepAliveAfter = s.lastRequest
		}
		for _, r := range s.loaded {
			r.expire(s.lastRequest)
		}
	})
}

func (s *Scheduler) runners() []*runnerRef {
	rs := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		rs = append(rs, r)
	}
	return rs
}
