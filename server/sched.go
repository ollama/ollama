package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/internal/metrics"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
)

type LlmRequest struct {
	ctx             context.Context //nolint:containedctx
	model           *Model
	opts            api.Options
	sessionDuration *api.Duration
	successCh       chan *runnerRef
	errCh           chan error
	runnerKey       string
	schedAttempts   uint

	// oomRetryAttempted is set after a llama-server load crash triggers an
	// evict-all-and-retry. Prevents infinite retry on persistent load failures.
	oomRetryAttempted bool

	// numCtxAuto is true when NumCtx came from Ollama's automatic VRAM-tier
	// default rather than explicit request, model, or environment config.
	numCtxAuto bool

	// numBatchAuto is true when NumBatch came from Ollama's default options
	// rather than an explicit request or model option.
	numBatchAuto bool

	// useMMapAuto is true when UseMMap was derived by the scheduler rather than
	// explicitly requested.
	useMMapAuto bool

	shift *bool
}

type Scheduler struct {
	pendingReqCh  chan *LlmRequest
	finishedReqCh chan *LlmRequest
	expiredCh     chan *runnerRef
	unloadedCh    chan any
	cachePruneCh  chan struct{}

	// loadedMu protects loaded, activeLoading, and activeLoadingExtras
	loadedMu sync.Mutex

	// routeMu serializes replica selection and refCount reservation so
	// concurrent requests distribute across replicas.
	routeMu sync.Mutex

	// activeLoading is the model that we are currently working on loading,
	// including by evicting one or more other models. We can only load
	// one model at a time but new requests to models that already loaded can
	// happen in parallel
	activeLoading       llm.LlamaServer
	activeLoadingExtras []llm.LlamaServer
	loaded              map[string]*runnerRef

	loadFn          func(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool
	newServerFn     func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error)
	getGpuFn        func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo
	getSystemInfoFn func() ml.SystemInfo
	waitForRecovery time.Duration
}

// loadedModelsForName returns models still owned by loaded runners. The models
// are read-only after resolution, so callers may use them after releasing
// loadedMu even if a runner unloads in the meantime.
func (s *Scheduler) loadedModelsForName(name model.Name, requestedRunner string) []*Model {
	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, runner := range s.loaded {
		runners = append(runners, runner)
	}
	s.loadedMu.Unlock()

	var models []*Model
	seen := make(map[*Model]struct{}, len(runners))
	for _, runner := range runners {
		m := runner.model.Load()
		if m == nil || !model.ParseName(m.Name).EqualFold(name) {
			continue
		}
		if _, ok := seen[m]; ok {
			continue
		}
		if requestedRunner == "" {
			// A single manifest has no alternate runner to select. For a list,
			// an explicit lower-preference runner may differ from the default.
			singleManifest := m.Digest != "" && m.ManifestDigest == m.Digest
			if m.runnerSelection != "" && !singleManifest && !manifest.IsTopRunnerPreference(m.Runner) {
				continue
			}
		} else if m.Runner != requestedRunner && m.runnerSelection != requestedRunner {
			continue
		}
		seen[m] = struct{}{}
		models = append(models, m)
	}
	return models
}

// Default automatic value for number of models we allow per GPU
// Model will still need to fit in VRAM, but loading many small models
// on a large GPU can cause stalling
var defaultModelsPerGPU = 3

var ErrMaxQueue = errors.New("server busy, please try again.  maximum pending requests exceeded")

func InitScheduler(ctx context.Context) *Scheduler {
	maxQueue := envconfig.MaxQueue()
	sched := &Scheduler{
		pendingReqCh:    make(chan *LlmRequest, maxQueue),
		finishedReqCh:   make(chan *LlmRequest, maxQueue),
		expiredCh:       make(chan *runnerRef, maxQueue),
		unloadedCh:      make(chan any, maxQueue),
		cachePruneCh:    make(chan struct{}, 1),
		loaded:          make(map[string]*runnerRef),
		newServerFn:     llm.NewLlamaServer,
		getGpuFn:        discover.GPUDevices,
		getSystemInfoFn: discover.GetSystemInfo,
		waitForRecovery: 5 * time.Second,
	}
	sched.loadFn = sched.load
	return sched
}

// schedulerModelKey returns the scheduler map key for a model.
// GGUF-backed models use ModelPath; safetensors/image models without a
// ModelPath use the selected manifest digest so distinct child manifests don't
// collide.
func replicaMapKey(baseKey string, index int) string {
	if index == 0 {
		return baseKey
	}
	return fmt.Sprintf("%s\x00replica:%d", baseKey, index)
}

func runnerBaseKey(r *runnerRef) string {
	if r == nil {
		return ""
	}
	if r.baseKey != "" {
		return r.baseKey
	}
	return r.modelKey
}

// loadedRunnersForKeyLocked returns all runners for a logical model pool.
// Caller must hold loadedMu.
func (s *Scheduler) loadedRunnersForKeyLocked(key string) []*runnerRef {
	if key == "" {
		return nil
	}
	var runners []*runnerRef
	for mapKey, runner := range s.loaded {
		baseKey := runnerBaseKey(runner)
		if baseKey == "" {
			baseKey = mapKey
		}
		if baseKey == key {
			runners = append(runners, runner)
		}
	}
	sort.Slice(runners, func(i, j int) bool {
		return runners[i].modelKey < runners[j].modelKey
	})
	return runners
}

func (s *Scheduler) loadedPoolForKey(key string) []*runnerRef {
	s.loadedMu.Lock()
	runners := s.loadedRunnersForKeyLocked(key)
	s.loadedMu.Unlock()
	return runners
}

// logicalLoadedCountLocked counts model pools rather than individual replicas.
// Caller must hold loadedMu.
func (s *Scheduler) logicalLoadedCountLocked() int {
	seen := make(map[string]struct{}, len(s.loaded))
	for mapKey, runner := range s.loaded {
		baseKey := runnerBaseKey(runner)
		if baseKey == "" {
			baseKey = mapKey
		}
		seen[baseKey] = struct{}{}
	}
	return len(seen)
}

func (s *Scheduler) poolRunnersFor(runner *runnerRef) []*runnerRef {
	if runner == nil {
		return nil
	}
	key := runnerBaseKey(runner)
	if key == "" {
		return []*runnerRef{runner}
	}
	pool := s.loadedPoolForKey(key)
	if len(pool) == 0 {
		return []*runnerRef{runner}
	}
	return pool
}

func schedulerModelKey(m *Model) string {
	if m == nil {
		return ""
	}
	if m.ModelPath != "" {
		if len(m.ModelShardPaths) > 0 {
			// NUL cannot appear in a file path, so it unambiguously separates shard paths.
			return strings.Join(m.modelPaths(), "\x00")
		}
		return m.ModelPath
	}
	if m.ManifestDigest != "" {
		return "manifest:" + m.ManifestDigest
	}
	if m.Digest != "" {
		return "digest:" + m.Digest
	}
	if m.Name != "" {
		return "name:" + m.Name
	}
	if m.ShortName != "" {
		return "short:" + m.ShortName
	}
	return ""
}

func resolveContextShift(shift *bool, m *Model) bool {
	if !canContextShift(m) {
		return false
	}
	if shift != nil {
		return *shift
	}

	return supportsContextShift(m)
}

// launchContextShift ignores shift:false so that clients with different
// shift settings share a runner; llm enforces shift:false per request.
func launchContextShift(shift *bool, m *Model) bool {
	return resolveContextShift(shift, m) || resolveContextShift(nil, m)
}

// canContextShift is false for models with a projector: llama-server disables
// context shift whenever one is loaded, even when explicitly requested.
func canContextShift(m *Model) bool {
	return m == nil || len(m.ProjectorPaths) == 0
}

func supportsContextShift(m *Model) bool {
	if m == nil {
		return true
	}

	if m.Config.ModelFamily == "deepseek2" || slices.Contains(m.Config.ModelFamilies, "deepseek2") {
		return false
	}

	return true
}

func effectiveModelContext(numCtx int, f *gguf.Model) int {
	return effectiveContext(numCtx, modelTrainContext(f))
}

func modelTrainContext(f *gguf.Model) int {
	if f == nil {
		return 0
	}

	return int(f.KV().ContextLength())
}

func effectiveContext(numCtx, trainCtx int) int {
	if trainCtx > 0 && numCtx > trainCtx {
		return trainCtx
	}

	return numCtx
}

func minimumRunnerContextLength(m *Model) int {
	if m.CheckCapabilities(model.CapabilityVision) == nil || len(m.ProjectorPaths) > 0 {
		// multimodal models require at least 2048 context
		return 2048
	}
	return 4
}

func (s *Scheduler) getRunner(c context.Context, m *Model, opts api.Options, sessionDuration *api.Duration, numCtxAuto bool, numBatchAuto bool, shift *bool) (chan *runnerRef, chan error) {
	opts.NumCtx = max(opts.NumCtx, minimumRunnerContextLength(m))

	req := &LlmRequest{
		ctx:             c,
		model:           m,
		opts:            opts,
		sessionDuration: sessionDuration,
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		numCtxAuto:      numCtxAuto,
		numBatchAuto:    numBatchAuto,
		shift:           shift,
	}

	key := schedulerModelKey(req.model)
	s.routeMu.Lock()
	runners := s.loadedPoolForKey(key)
	if runner := s.selectReplica(c, runners, req); runner != nil {
		req.useLoadedRunner(runner, s.finishedReqCh)
		s.routeMu.Unlock()
		return req.successCh, req.errCh
	}
	s.routeMu.Unlock()
	select {
	case s.pendingReqCh <- req:
	default:
		req.errCh <- ErrMaxQueue
	}
	return req.successCh, req.errCh
}

// selectReplica chooses the usable replica with the lowest active request
// count, which maximizes available slots across the pool.
func (s *Scheduler) selectReplica(ctx context.Context, runners []*runnerRef, req *LlmRequest) *runnerRef {
	var best *runnerRef
	bestActive := math.MaxInt
	for _, runner := range runners {
		if runner.needsReload(ctx, req) {
			continue
		}
		runner.refMu.Lock()
		active := int(runner.refCount)
		runner.refMu.Unlock()
		if best == nil || active < bestActive {
			best = runner
			bestActive = active
		}
	}
	return best
}

// Returns immediately, spawns go routines for the scheduler which will shutdown when ctx is done
func (s *Scheduler) Run(ctx context.Context) {
	slog.Debug("starting llm scheduler")
	go mlxrunner.RunCacheCleanup(ctx, s.cachePruneCh)
	go func() {
		s.processPending(ctx)
	}()

	go func() {
		s.processCompleted(ctx)
	}()
}

// Cleanup never delays a request or queues more than one follow-up scan.
func (s *Scheduler) pruneCache() {
	select {
	case s.cachePruneCh <- struct{}{}:
	default:
	}
}

func (s *Scheduler) processPending(ctx context.Context) {
	maxRunners := envconfig.MaxRunners()

	for {
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler pending loop")
			return
		case pending := <-s.pendingReqCh:
			// Block other requests until we get this pending request running
			pending.schedAttempts++

			if pending.ctx.Err() != nil {
				slog.Debug("pending request cancelled or timed out, skipping scheduling")
				continue
			}
			logutil.Trace("processing incoming request", "model", pending.model.ModelPath)

			for {
				var runnersToExpire []*runnerRef
				pendingKey := schedulerModelKey(pending.model)
				s.loadedMu.Lock()
				pool := s.loadedRunnersForKeyLocked(pendingKey)
				loadedCount := s.logicalLoadedCountLocked()
				runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(s.loaded))
				for _, r := range s.loaded {
					runnersSnapshot = append(runnersSnapshot, r)
				}
				s.loadedMu.Unlock()

				if len(pool) > 0 {
					s.routeMu.Lock()
					runner := s.selectReplica(ctx, pool, pending)
					if runner != nil {
						logutil.Trace("using existing loaded runner", "model", pendingKey)
						pending.useLoadedRunner(runner, s.finishedReqCh)
						s.routeMu.Unlock()
						break
					}
					s.routeMu.Unlock()
					reason := pool[0].reloadReason(ctx, pending)
					slog.Info("reloading model", "reason", reason, "runner", pool[0])
					runnersToExpire = pool
				} else if maxRunners > 0 && loadedCount >= int(maxRunners) {
					slog.Debug("max runners achieved, unloading one to make room", "runner_count", loadedCount)
					runnersToExpire = s.poolRunnersFor(s.findRunnerToUnload())
				} else {
					// Either no models are loaded or below envconfig.MaxRunners
					// Get a refreshed GPU list
					var gpus []ml.DeviceInfo
					if pending.opts.NumGPU == 0 {
						gpus = []ml.DeviceInfo{}
					} else {
						logutil.Trace("refreshing GPU list", "model", pending.model.ModelPath)
						gpus = s.getGpuFn(ctx, runnersSnapshot)
					}
					logutil.Trace("refreshing system information", "model", pending.model.ModelPath)
					systemInfo := s.getSystemInfoFn()
					if maxRunners <= 0 {
						// No user specified MaxRunners, so figure out what automatic setting to use for the next load attempt
						if pending.opts.NumGPU == 0 {
							// Need to get actual GPU list to set the correct default max models
							logutil.Trace("refreshing GPU list", "model", pending.model.ModelPath)
							g := s.getGpuFn(ctx, runnersSnapshot)
							maxRunners = uint(defaultModelsPerGPU * max(len(g), 1))
						} else {
							maxRunners = uint(defaultModelsPerGPU * max(len(gpus), 1))
						}
						slog.Debug("updating default concurrency", "OLLAMA_MAX_LOADED_MODELS", maxRunners, "gpu_count", len(gpus))
					}

					// Update free memory from currently loaded models
					logutil.Trace("updating free space", "gpu_count", len(gpus), "model", pending.model.ModelPath)
					s.updateFreeSpace(gpus)

					if loadedCount == 0 {
						// No models loaded. Load the model but prefer the best fit.
						slog.Debug("loading first model", "model", pending.model.ModelPath)
						if s.loadFn(pending, systemInfo, gpus, false) {
							slog.Debug("first model load requested retry", "model", pending.model.ModelPath)
							continue
						}
						break
					}

					// More than one loaded model, so we have to see if the
					// new one fits
					logutil.Trace("loading additional model", "model", pending.model.ModelPath)
					needEvict := s.loadFn(pending, systemInfo, gpus, true)
					if !needEvict {
						slog.Debug("new model fits with existing models, loading")
						break
					}

					// OOM retry path: load() crashed post-spawn and we still
					// have other models resident. Evict all of them, wait for
					// every unload, then loop back to retry the load once.
					// load() has already set oomRetryAttempted so a second
					// crash falls through to the fail-fast path.
					if pending.oomRetryAttempted {
						if !s.evictAllAndWait(ctx, pendingKey) {
							return
						}
						continue
					}

					runnersToExpire = s.poolRunnersFor(s.findRunnerToUnload())
				}

				if len(runnersToExpire) == 0 {
					// While we were performing load calculations, the loaded runner(s) unloaded in parallel
					// so findRunnerToUnload returned no runners.  We'll try again and the loadedCount should be zero
					slog.Debug("runner to expire was nil, retrying")
					continue
				}
				// Trigger an expiration to unload once it's done
				for _, runnerToExpire := range runnersToExpire {
					runnerToExpire.refMu.Lock()
					slog.Debug("resetting model to expire immediately to make room", "runner", runnerToExpire, "refCount", runnerToExpire.refCount)
					if runnerToExpire.expireTimer != nil {
						runnerToExpire.expireTimer.Stop()
						runnerToExpire.expireTimer = nil
					}
					runnerToExpire.sessionDuration = 0
					if runnerToExpire.refCount <= 0 {
						s.expiredCh <- runnerToExpire
					}
					runnerToExpire.refMu.Unlock()
				}
				// Wait for the unload to happen
				slog.Debug("waiting for pending requests to complete and unload to occur", "runner_count", len(runnersToExpire))
				for range runnersToExpire {
					select {
					case <-ctx.Done():
						slog.Debug("shutting down scheduler pending loop")
						return
					case <-s.unloadedCh:
						slog.Debug("unload completed")
					}
				}
				continue
			}
		case <-s.unloadedCh:
			// An unload request when there are no pending request can be ignored
			slog.Debug("ignoring unload event with no pending requests")
		}
	}
}

func (s *Scheduler) processCompleted(ctx context.Context) {
	// Process completed requests, expired timers, and unloading models
	for {
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler completed loop")
			return
		case finished := <-s.finishedReqCh:
			finishedKey := finished.runnerKey
			if finishedKey == "" {
				finishedKey = schedulerModelKey(finished.model)
			}
			s.loadedMu.Lock()
			runner := s.loaded[finishedKey]
			s.loadedMu.Unlock()
			if runner == nil {
				slog.Error("finished request signal received after model unloaded", "modelPath", finishedKey)
				continue
			}
			runner.refMu.Lock()
			runner.refCount--
			if runner.refCount <= 0 {
				pool := s.poolRunnersFor(runner)
				otherActive := false
				for _, r := range pool {
					if r == runner {
						continue
					}
					r.refMu.Lock()
					if r.refCount > 0 {
						otherActive = true
					}
					r.refMu.Unlock()
				}
				if otherActive {
					slog.Debug("replica pool still has active requests, deferring expiry", "runner", runner)
					if runner.expireTimer != nil {
						runner.expireTimer.Stop()
						runner.expireTimer = nil
					}
				} else {
					s.schedulePoolExpiry(runner, pool)
				}
			}
			slog.Debug("after processing request finished event", "runner", runner, "refCount", runner.refCount)
			runner.refMu.Unlock()
		case runner := <-s.expiredCh:
			slog.Debug("runner expired event received", "runner", runner)
			runner.refMu.Lock()
			if runner.refCount > 0 {
				slog.Debug("expired event with positive ref count, retrying", "runner", runner, "refCount", runner.refCount)
				go func(runner *runnerRef) {
					// We can't unload yet, but want to as soon as the current request completes
					// So queue up another expired event
					time.Sleep(10 * time.Millisecond)
					s.expiredCh <- runner
				}(runner)
				runner.refMu.Unlock()
				continue
			}
			if s.poolHasOtherActiveRunner(runner) {
				slog.Debug("replica pool still has active requests, deferring unload", "runner", runner)
				if runner.expireTimer != nil {
					runner.expireTimer.Stop()
					runner.expireTimer = nil
				}
				runner.refMu.Unlock()
				continue
			}

			s.loadedMu.Lock()
			slog.Debug("got lock to unload expired event", "runner", runner)
			runnerToUnload := s.loaded[runner.modelKey]
			if runnerToUnload == nil {
				// If runnerToUnload is nil, we already processed an event and
				// unloaded it. This double unload can happen if the initial
				// request is canceled and we're trying to load another model
				// that requires this one to be evicted, or the settings change
				// and require a reload
				s.loadedMu.Unlock()
				runner.refMu.Unlock()
				slog.Debug("duplicate expired event, ignoring", "runner", runner)
			} else if runner.pid != runnerToUnload.pid {
				// If the pids do not match, we likely had multiple load
				// failures for the same model in quick succession due to
				// request context canceled and are draining the queue of
				// events. Ensure the orphaned runner is properly shut down, but
				// do not delete the mismatched loaded runner, or wait for VRAM
				// convergence.
				slog.Debug("orphaned runner shutting down", "orphan", runner, "loaded", runnerToUnload)
				s.loadedMu.Unlock()
				runner.unload()
				runner.refMu.Unlock()
			} else {
				slog.Debug("starting background wait for VRAM recovery", "runner", runner)
				runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(s.loaded))
				for _, r := range s.loaded {
					runnersSnapshot = append(runnersSnapshot, r)
				}
				s.loadedMu.Unlock()
				finished := s.waitForVRAMRecovery(runner, runnersSnapshot)
				// Keep the runner accounted for until Close finishes, without
				// blocking requests for other loaded models during shutdown.
				runner.unload()
				s.loadedMu.Lock()
				if s.loaded[runner.modelKey] == runner {
					delete(s.loaded, runner.modelKey)
				}
				s.loadedMu.Unlock()
				slog.Debug("runner terminated and removed from list, blocking for VRAM recovery", "runner", runner)
				<-finished
				runner.refMu.Unlock()
				slog.Debug("sending an unloaded event", "runner", runner)
				s.pruneCache()
				s.unloadedCh <- struct{}{}
			}
		}
	}
}

// Complete the pending request and send the runner back to the requester
// Wires up a finished event after the request context is completed
// Updates session duration, and resets expiration timer
func (pending *LlmRequest) useLoadedRunner(runner *runnerRef, finished chan *LlmRequest) {
	runner.refMu.Lock()
	defer runner.refMu.Unlock()
	pending.runnerKey = runner.modelKey
	runner.refCount++
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	if pending.sessionDuration != nil {
		runner.sessionDuration = pending.sessionDuration.Duration
	}
	pending.successCh <- runner
	go func() {
		<-pending.ctx.Done()
		slog.Debug("context for request finished", "runner", runner)
		finished <- pending
	}()
}

// poolHasOtherActiveRunner reports whether another replica in the same logical
// model pool still has an active request.
func (s *Scheduler) poolHasOtherActiveRunner(runner *runnerRef) bool {
	for _, r := range s.poolRunnersFor(runner) {
		if r == nil || r == runner {
			continue
		}
		r.refMu.Lock()
		active := r.refCount > 0
		r.refMu.Unlock()
		if active {
			return true
		}
	}
	return false
}

// schedulePoolExpiry arms or fires expiration for every replica in a pool.
// Caller must hold runner.refMu and must have verified no pool runner is active.
func (s *Scheduler) schedulePoolExpiry(runner *runnerRef, pool []*runnerRef) {
	duration := runner.sessionDuration
	for _, r := range pool {
		if r == nil {
			continue
		}
		if r == runner {
			s.scheduleRunnerExpiryLocked(r, duration)
			continue
		}
		r.refMu.Lock()
		if r.refCount == 0 {
			s.scheduleRunnerExpiryLocked(r, duration)
		}
		r.refMu.Unlock()
	}
}

// scheduleRunnerExpiryLocked updates the expiration timer for one runner.
// Caller must hold runner.refMu.
func (s *Scheduler) scheduleRunnerExpiryLocked(runner *runnerRef, duration time.Duration) {
	runner.sessionDuration = duration
	if duration <= 0 {
		slog.Debug("runner with zero duration has gone idle, expiring to unload", "runner", runner)
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		s.expiredCh <- runner
		return
	}
	if runner.expireTimer == nil {
		slog.Debug("runner with non-zero duration has gone idle, adding timer", "runner", runner, "duration", duration)
		runner.expireTimer = time.AfterFunc(duration, func() {
			slog.Debug("timer expired, expiring to unload", "runner", runner)
			runner.refMu.Lock()
			defer runner.refMu.Unlock()
			if runner.expireTimer != nil {
				runner.expireTimer.Stop()
				runner.expireTimer = nil
			}
			s.expiredCh <- runner
		})
	} else {
		slog.Debug("runner with non-zero duration has gone idle, resetting timer", "runner", runner, "duration", duration)
		runner.expireTimer.Reset(duration)
	}
	runner.expiresAt = time.Now().Add(duration)
}

// closeActiveLoading closes all in-flight servers and clears the active load state.
func (s *Scheduler) closeActiveLoading() {
	s.loadedMu.Lock()
	servers := make([]llm.LlamaServer, 0, len(s.activeLoadingExtras)+1)
	if s.activeLoading != nil {
		servers = append(servers, s.activeLoading)
	}
	for _, extra := range s.activeLoadingExtras {
		if extra != nil {
			servers = append(servers, extra)
		}
	}
	s.activeLoading = nil
	s.activeLoadingExtras = nil
	s.loadedMu.Unlock()
	for _, srv := range servers {
		srv.Close()
	}
}

func replicaRequiredMemory(predictedForLoad uint64, gpu ml.DeviceInfo) uint64 {
	overhead := envconfig.GpuOverhead() + gpu.MinimumMemory()
	if math.MaxUint64-predictedForLoad < overhead {
		return math.MaxUint64
	}
	return predictedForLoad + overhead
}

// eligibleReplicaGPUs returns GPUs that can each independently hold the full
// model, KV cache for num_parallel, batch memory, and fixed server overhead.
func eligibleReplicaGPUs(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, f *gguf.Model, opts api.Options, predictedVRAM uint64) ([]ml.DeviceInfo, string) {
	if opts.NumGPU == 0 {
		return nil, "num_gpu=0 disables GPU offload"
	}
	if opts.MainGPU != nil {
		return nil, "main_gpu pins the model to one GPU"
	}
	if explicitPartialGPUOffload(opts, f) {
		return nil, "num_gpu allows only partial GPU offload"
	}
	if len(gpus) < 2 {
		return nil, "fewer than 2 GPUs available"
	}
	var eligible []ml.DeviceInfo
	for _, gpu := range gpus {
		if availableMemoryForGPU(systemInfo, gpu) >= replicaRequiredMemory(predictedVRAM, gpu) {
			eligible = append(eligible, gpu)
		}
	}
	if len(eligible) < 2 {
		return nil, "model and overhead do not fit entirely on at least 2 GPUs"
	}
	return eligible, ""
}

func minReplicaAvailableMemory(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo) uint64 {
	var minAvailable uint64
	for i, gpu := range gpus {
		available := availableMemoryForGPU(systemInfo, gpu)
		overhead := envconfig.GpuOverhead() + gpu.MinimumMemory()
		if available <= overhead {
			available = 0
		} else {
			available -= overhead
		}
		if i == 0 || available < minAvailable {
			minAvailable = available
		}
	}
	return minAvailable
}

// load creates a new model based on req and loads it. If requireFull is true then the model must be loaded fully onto GPUs
// (if any). Returns whether the scheduler needs to evict a model to make this one fit.
func (s *Scheduler) load(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool {
	numParallel := max(int(envconfig.NumParallel()), 1)
	completion := req.model.CheckCapabilities(model.CapabilityCompletion) == nil

	// MLX owns batching for generation, scoring, embeddings and speech.
	// Keep the existing serial load for llama.cpp non-completion models.
	if !completion && !req.model.IsMLX() {
		numParallel = 1
	}

	sessionDuration := envconfig.KeepAlive()
	if req.sessionDuration != nil {
		sessionDuration = req.sessionDuration.Duration
	}

	s.loadedMu.Lock()
	llama := s.activeLoading
	var f *gguf.Model
	loadGpus := gpus
	var launchOpts api.Options
	var servers []llm.LlamaServer
	var serverGpus [][]ml.DeviceInfo
	replicate := false
	var replicaGpus []ml.DeviceInfo

	if llama == nil {
		var err error
		if !req.model.IsMLX() {
			var loadErr error
			f, loadErr = llm.LoadModel(req.model.ModelPath, 1024, req.model.ModelShardPaths...)
			if loadErr != nil {
				slog.Warn("failed to load model metadata", "model", req.model.ModelPath, "error", loadErr)
				req.errCh <- loadErr
				s.loadedMu.Unlock()
				return false
			}

			predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
			predicted := llm.PredictServerVRAM(req.model.ModelPath, f, predictedCtx)
			loadGpus, launchOpts = selectLlamaServerPlacement(systemInfo, gpus, predicted, req.opts)
			availableForBatch, _, _ := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
			flashAttention := llm.LlamaServerFlashAttention(loadGpus)
			req.applyAutomaticGenerationBatch(completion, predictedCtx, predicted, availableForBatch, flashAttention, loadGpus)
			launchOpts.NumBatch = req.opts.NumBatch
			var batchMemory uint64
			launchOpts.NumBatch, batchMemory = llm.LlamaServerBatch(f, launchOpts, completion)
			predictedForLoad := predicted + batchMemory

			if req.opts.ReplicatePerGPU {
				eligible, reason := eligibleReplicaGPUs(systemInfo, gpus, f, req.opts, predicted)
				if len(eligible) >= 2 {
					replicate = true
					replicaGpus = eligible
					loadGpus = eligible
					launchOpts.MainGPU = req.opts.MainGPU
					minAvailable := minReplicaAvailableMemory(systemInfo, eligible)
					req.applyAutomaticGenerationBatch(completion, predictedCtx, predicted, minAvailable, llm.LlamaServerFlashAttention(eligible), eligible)
					launchOpts.NumBatch = req.opts.NumBatch
					launchOpts.NumBatch, batchMemory = llm.LlamaServerBatch(f, launchOpts, completion)
					predictedForLoad = predicted + batchMemory
					slog.Info("replicate_per_gpu enabled",
						"model", req.model.ModelPath,
						"replicas", len(eligible),
						"predicted", format.HumanBytes2(predictedForLoad),
						"predicted_num_ctx", predictedCtx,
						"num_parallel", numParallel)
				} else {
					slog.Info("replicate_per_gpu skipped; falling back to single runner",
						"model", req.model.ModelPath,
						"reason", reason,
						"predicted", format.HumanBytes2(predictedForLoad),
						"predicted_num_ctx", predictedCtx,
						"gpu_count", len(gpus))
				}
			}

			// Pre-flight check: estimate whether the model fits in remaining memory.
			// llama-server auto-detects layers based on available VRAM, so if
			// we predict it won't fit, evict before spawning.
			if requireFull && !explicitPartialGPUOffload(launchOpts, f) && len(s.loaded) > 0 && len(loadGpus) > 0 {
				exceeds := false
				if replicate {
					for _, gpu := range replicaGpus {
						if availableMemoryForGPU(systemInfo, gpu) < replicaRequiredMemory(predictedForLoad, gpu) {
							exceeds = true
							break
						}
					}
				} else {
					freeMemory, _, _ := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
					// Use 80% of free memory as threshold to leave headroom.
					exceeds = predictedForLoad > freeMemory*80/100
				}
				if exceeds {
					freeMemory, gpuFreeMemory, systemLimited := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
					slog.Info("llama-server model predicted to exceed available memory, evicting",
						"predicted", format.HumanBytes2(predictedForLoad),
						"predicted_num_ctx", predictedCtx,
						"num_batch", launchOpts.NumBatch,
						"available", format.HumanBytes2(freeMemory),
						"gpu_free", format.HumanBytes2(gpuFreeMemory),
						"system_free", format.HumanBytes2(systemInfo.FreeMemory),
						"system_limited", systemLimited)
					s.loadedMu.Unlock()
					return true
				}
				freeMemory, gpuFreeMemory, systemLimited := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
				slog.Info("llama-server model fits alongside existing models",
					"predicted", format.HumanBytes2(predictedForLoad),
					"predicted_num_ctx", predictedCtx,
					"num_batch", launchOpts.NumBatch,
					"available", format.HumanBytes2(freeMemory),
					"gpu_free", format.HumanBytes2(gpuFreeMemory),
					"system_free", format.HumanBytes2(systemInfo.FreeMemory),
					"system_limited", systemLimited)
			}

			launchOpts = s.applyLlamaServerMmapDefaults(req, launchOpts, systemInfo, loadGpus, f, numParallel)

			config := llamaServerConfigForModel(req.model)
			config.ContextShift = launchContextShift(req.shift, req.model)
			if replicate {
				for _, gpu := range replicaGpus {
					replicaGpu := []ml.DeviceInfo{gpu}
					replicaOpts := launchOpts
					mainGPU := 0
					replicaOpts.MainGPU = &mainGPU
					srv, sErr := s.newServerFn(systemInfo, replicaGpu, req.model.ModelPath, f, req.model.AdapterPaths, req.model.ProjectorPaths, replicaOpts, numParallel, config)
					if sErr != nil {
						err = sErr
						break
					}
					servers = append(servers, srv)
					serverGpus = append(serverGpus, replicaGpu)
				}
				if len(servers) > 0 {
					llama = servers[0]
				}
				if err != nil {
					for _, srv := range servers {
						if srv != nil {
							srv.Close()
						}
					}
					servers = nil
					serverGpus = nil
				}
			} else {
				srv, sErr := s.newServerFn(systemInfo, loadGpus, req.model.ModelPath, f, req.model.AdapterPaths, req.model.ProjectorPaths, launchOpts, numParallel, config)
				if sErr != nil {
					err = sErr
				} else {
					llama = srv
					servers = append(servers, srv)
					serverGpus = append(serverGpus, loadGpus)
				}
			}
			if err != nil {
				// some older models are not compatible with newer versions of llama.cpp
				// show a generalized compatibility error until there is a better way to
				// check for model compatibility
				if errors.Is(err, gguf.ErrUnsupported) || strings.Contains(err.Error(), "failed to load model") {
					err = fmt.Errorf("%v: this model may be incompatible with your version of Ollama. If you previously pulled this model, try updating it by running `ollama pull %s`", err, req.model.ShortName)
				}
			}
		} else {
			if req.opts.ReplicatePerGPU {
				slog.Info("replicate_per_gpu skipped; falling back to single runner",
					"model", req.model.ModelPath,
					"reason", "MLX runner does not support per-GPU replication")
			}
			llama, err = mlxrunner.NewClient(req.model.ShortName, req.opts.NumCtx, req.numCtxAuto)
			if err == nil {
				servers = append(servers, llama)
				serverGpus = append(serverGpus, loadGpus)
			}
		}
		if err != nil {
			slog.Warn("failed to create server", "model", req.model.ShortName, "error", err)
			req.errCh <- err
			s.loadedMu.Unlock()
			return false
		}

		s.activeLoading = llama
		if len(servers) > 1 {
			s.activeLoadingExtras = append([]llm.LlamaServer(nil), servers[1:]...)
		}
		s.pruneCache()
	} else {
		wantPath := req.model.ModelPath
		if wantPath == "" {
			wantPath = req.model.ShortName
		}
		if s.activeLoading.ModelPath() != wantPath {
			panic(fmt.Errorf("attempting to load different model after eviction (original %v new %v)", s.activeLoading.ModelPath(), wantPath))
		}
		servers = append(servers, s.activeLoading)
		serverGpus = append(serverGpus, loadGpus)
		for _, extra := range s.activeLoadingExtras {
			if extra != nil {
				servers = append(servers, extra)
				serverGpus = append(serverGpus, nil)
			}
		}
	}

	s.loadedMu.Unlock()

	systemTotalMemory := systemInfo.TotalMemory
	systemFreeMemory := systemInfo.FreeMemory
	systemSwapFreeMemory := systemInfo.FreeSwap
	slog.Info("system memory", "total", format.HumanBytes2(systemTotalMemory), "free", format.HumanBytes2(systemFreeMemory), "free_swap", format.HumanBytes2(systemSwapFreeMemory))

	for _, gpu := range loadGpus {
		available := gpu.FreeMemory - envconfig.GpuOverhead() - gpu.MinimumMemory()
		if gpu.FreeMemory < envconfig.GpuOverhead()+gpu.MinimumMemory() {
			available = 0
		}
		slog.Info("gpu memory", "id", gpu.ID, "library", gpu.Library,
			"available", format.HumanBytes2(available),
			"free", format.HumanBytes2(gpu.FreeMemory),
			"minimum", format.HumanBytes2(gpu.MinimumMemory()),
			"overhead", format.HumanBytes2(envconfig.GpuOverhead()))
	}

	type loadedServerInfo struct {
		gpus         []ml.DeviceInfo
		gpuIDs       []ml.DeviceID
		discreteGPUs bool
		totalSize    uint64
		vramSize     uint64
	}
	infos := make([]loadedServerInfo, len(servers))
	for i, srv := range servers {
		srvGpus := loadGpus
		if i < len(serverGpus) && len(serverGpus[i]) > 0 {
			srvGpus = serverGpus[i]
		}
		gpuIDs, loadErr := srv.Load(req.ctx, systemInfo, srvGpus, requireFull)
		if loadErr != nil {
			if errors.Is(loadErr, llm.ErrLoadRequiredFull) {
				if !requireFull {
					// No other models loaded, yet we still don't fit, so report an error
					slog.Info("model is too large for system memory", "requireFull", requireFull)
					s.closeActiveLoading()
					req.errCh <- loadErr
					return false
				}
				if replicate && len(servers) > 1 {
					s.closeActiveLoading()
					return true
				}
				return true
			}

			slog.Warn("Load failed", "model", req.model.ModelPath, "error", loadErr)
			s.closeActiveLoading()

			s.loadedMu.Lock()
			loadedCount := len(s.loaded)
			s.loadedMu.Unlock()
			otherLoaded := loadedCount > 0
			if !req.oomRetryAttempted && llm.IsOutOfMemory(loadErr) {
				if oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch, ok := req.reduceAutoNumCtxForLoadOOM(f, numParallel, completion, systemInfo, loadGpus, launchOpts); ok {
					req.oomRetryAttempted = true
					slog.Warn("llama-server load failed; reducing automatic context and retrying once",
						"model", req.model.ModelPath,
						"old_num_ctx", oldNumCtx,
						"effective_num_ctx", effectiveNumCtx,
						"new_num_ctx", newNumCtx,
						"old_num_batch", oldNumBatch,
						"new_num_batch", newNumBatch,
						"loaded_count", loadedCount,
						"evict_all", otherLoaded,
						"error", loadErr)
					return true
				}
			}
			if otherLoaded && !req.oomRetryAttempted && llm.IsOutOfMemory(loadErr) {
				req.oomRetryAttempted = true
				slog.Warn("llama-server load failed; evicting all other models and retrying once", "model", req.model.ModelPath, "error", loadErr)
				return true
			}

			req.errCh <- loadErr
			return false
		}
		logTemplateSelection(req.model)

		// Determine if we have discrete GPUs which we should monitor VRAM usage on during shutdown
		discreteGPUs := false
	iGPUScan:
		for _, devid := range gpuIDs {
			for _, dev := range srvGpus {
				if dev.DeviceID == devid {
					if !dev.Integrated {
						discreteGPUs = true
						break iGPUScan
					}
				}
			}
		}
		totalSize, vramSize := srv.MemorySize()
		infos[i] = loadedServerInfo{
			gpus:         srvGpus,
			gpuIDs:       gpuIDs,
			discreteGPUs: discreteGPUs,
			totalSize:    totalSize,
			vramSize:     vramSize,
		}
	}
	llama = servers[0]

	trainContext := modelTrainContext(f)
	if effectiveNumCtx := servers[0].ContextLength(); req.model.ModelPath != "" && effectiveNumCtx > 0 {
		req.opts.NumCtx = effectiveNumCtx
	}
	baseKey := schedulerModelKey(req.model)
	newRunners := make([]*runnerRef, 0, len(servers))
	for i, srv := range servers {
		runnerName := req.model.Runner
		if req.model.IsMLX() && runnerName == "" {
			runnerName = manifest.RunnerMLX
		} else if llm.IsLlamaCPP(srv) {
			// The loaded process is authoritative: a llama.cpp server may serve
			// the model even when the manifest metadata says ggml.
			runnerName = manifest.RunnerLlamaCPP
		}
		info := infos[i]
		runner := &runnerRef{
			modelPath:       req.model.ModelPath,
			modelKey:        replicaMapKey(baseKey, i),
			baseKey:         baseKey,
			llama:           srv,
			Options:         &req.opts,
			sessionDuration: sessionDuration,
			gpus:            info.gpuIDs,
			discreteGPUs:    info.discreteGPUs,
			runner:          runnerName,
			totalSize:       info.totalSize,
			vramSize:        info.vramSize,
			loading:         true,
			pid:             srv.Pid(),
			numCtxAuto:      req.numCtxAuto,
			numBatchAuto:    req.numBatchAuto,
			useMMapAuto:     req.useMMapAuto,
			contextShift:    req.model.ModelPath != "" && launchContextShift(req.shift, req.model),
			trainContext:    trainContext,
		}
		runner.model.Store(req.model)
		runner.numParallel = numParallel
		runner.refMu.Lock() // hold lock until running or aborted
		newRunners = append(newRunners, runner)
	}

	s.loadedMu.Lock()
	var oldRunners []*runnerRef
	for _, runner := range newRunners {
		if old := s.loaded[runner.modelKey]; old != nil {
			oldRunners = append(oldRunners, old)
		}
	}
	s.loadedMu.Unlock()
	for _, oldRunner := range oldRunners {
		// Shouldn't happen, but safeguard against leaking a runner.
		// Never wait for refMu or Close while holding loadedMu.
		slog.Warn("model was still loaded", "old_runner", oldRunner, "new_runner", oldRunner)
		oldRunner.refMu.Lock()
		oldRunner.unload()
		oldRunner.refMu.Unlock()
	}
	s.loadedMu.Lock()
	s.activeLoading = nil
	s.activeLoadingExtras = nil
	for _, runner := range newRunners {
		s.loaded[runner.modelKey] = runner
	}
	slog.Info("loaded runners", "count", len(s.loaded), "replicas", len(newRunners))
	s.loadedMu.Unlock()

	type waitResult struct {
		index int
		err   error
	}
	waitResults := make(chan waitResult, len(servers))
	for i, srv := range servers {
		go func(i int, srv llm.LlamaServer) {
			waitResults <- waitResult{index: i, err: srv.WaitUntilRunning(req.ctx)}
		}(i, srv)
	}
	go func() {
		var firstErr error
		for range servers {
			res := <-waitResults
			if res.err != nil && firstErr == nil {
				firstErr = res.err
			}
		}
		if firstErr != nil {
			slog.Error("error loading llama server", "error", firstErr)
			req.errCh <- firstErr
			for _, runner := range newRunners {
				runner.loading = false
				slog.Debug("triggering expiration for failed load", "runner", runner)
				s.expiredCh <- runner
				runner.refMu.Unlock()
			}
			return
		}
		for i, runner := range newRunners {
			srv := servers[i]
			slog.Debug("finished setting up", "runner", runner)
			runner.unloaded = metrics.FromContext(req.ctx).ModelLoaded(lastMemorySize(srv))
			if runner.pid < 0 {
				runner.pid = srv.Pid()
			}
			runner.loading = false
		}
		primary := newRunners[0]
		primary.refCount++
		req.runnerKey = primary.modelKey
		go func() {
			<-req.ctx.Done()
			slog.Debug("context for request finished")
			s.finishedReqCh <- req
		}()
		req.successCh <- primary
		for _, runner := range newRunners {
			runner.refMu.Unlock()
		}
	}()

	return false
}

func (req *LlmRequest) reduceAutoNumCtxForLoadOOM(f *gguf.Model, numParallel int, completion bool, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, launchOpts api.Options) (oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch int, ok bool) {
	if !req.numCtxAuto {
		return 0, 0, 0, 0, 0, false
	}

	oldNumCtx = req.opts.NumCtx
	oldNumBatch = req.opts.NumBatch
	effectiveNumCtx = oldNumCtx
	if f != nil {
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 && effectiveNumCtx > trainCtx {
			effectiveNumCtx = trainCtx
		}
	}

	newNumCtx, ok = nextLowerAutoNumCtx(effectiveNumCtx)
	if !ok || newNumCtx >= oldNumCtx {
		return 0, 0, 0, 0, 0, false
	}

	req.opts.NumCtx = newNumCtx
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	predictedVRAM := llm.PredictServerVRAM(req.model.ModelPath, f, predictedCtx)
	available, _, _ := availableMemoryForPlacement(systemInfo, gpus, launchOpts)
	req.applyAutomaticGenerationBatch(completion, predictedCtx, predictedVRAM, available, llm.LlamaServerFlashAttention(gpus), gpus)
	newNumBatch = req.opts.NumBatch
	return oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch, true
}

func explicitPartialGPUOffload(opts api.Options, f *gguf.Model) bool {
	if opts.NumGPU <= 0 || f == nil {
		return false
	}

	return uint64(opts.NumGPU) < f.KV().BlockCount()+1
}

func effectiveLlamaServerContext(numCtx int, f *gguf.Model, numParallel int) int {
	return effectiveModelContext(numCtx, f) * max(numParallel, 1)
}

const (
	llamaServerGenerationBatchDefault     = 512
	llamaServerGenerationBatchConstrained = 256
	llamaServerGenerationBatchMedium      = 1024
	llamaServerGenerationBatchLarge       = 2048

	llamaServerGenerationBatchMediumHeadroomPercent = 75
	llamaServerGenerationBatchLargeHeadroomPercent  = 60
)

func (req *LlmRequest) applyAutomaticGenerationBatch(completion bool, effectiveCtx int, predictedVRAM, availableMemory uint64, flashAttention ml.FlashAttentionType, gpus []ml.DeviceInfo) {
	if !completion || !req.numBatchAuto {
		return
	}

	req.opts.NumBatch = automaticGenerationBatch(effectiveCtx, predictedVRAM, availableMemory, flashAttention, gpus)
}

func automaticGenerationBatch(effectiveCtx int, predictedVRAM, availableMemory uint64, flashAttention ml.FlashAttentionType, gpus []ml.DeviceInfo) int {
	if flashAttention == ml.FlashAttentionDisabled && hasCUDADevice(gpus) {
		if constrainedCUDAWithoutFlashAttention(effectiveCtx, gpus) {
			return llamaServerGenerationBatchConstrained
		}
		return llamaServerGenerationBatchDefault
	}

	batch := generationBatchForContext(effectiveCtx)
	for batch > llamaServerGenerationBatchDefault && !generationBatchFits(batch, predictedVRAM, availableMemory) {
		batch = nextLowerGenerationBatch(batch)
	}
	return batch
}

func hasCUDADevice(gpus []ml.DeviceInfo) bool {
	return slices.ContainsFunc(gpus, func(gpu ml.DeviceInfo) bool {
		return gpu.Library == "CUDA"
	})
}

func constrainedCUDAWithoutFlashAttention(effectiveCtx int, gpus []ml.DeviceInfo) bool {
	if effectiveCtx <= 4096 {
		return false
	}
	return slices.ContainsFunc(gpus, func(gpu ml.DeviceInfo) bool {
		if gpu.Library != "CUDA" {
			return false
		}
		memory := gpu.FreeMemory
		if memory == 0 || (gpu.TotalMemory > 0 && gpu.TotalMemory < memory) {
			memory = gpu.TotalMemory
		}
		return memory > 0 && memory <= 8*format.GibiByte
	})
}

func generationBatchForContext(effectiveCtx int) int {
	switch {
	case effectiveCtx > 32768:
		return llamaServerGenerationBatchLarge
	case effectiveCtx > 4096:
		return llamaServerGenerationBatchMedium
	default:
		return llamaServerGenerationBatchDefault
	}
}

func generationBatchFits(batch int, predictedVRAM, availableMemory uint64) bool {
	if predictedVRAM == 0 || availableMemory == 0 {
		return true
	}

	threshold := availableMemory * 80 / 100
	if predictedVRAM > threshold {
		return false
	}
	if !generationBatchHasHeadroom(batch, predictedVRAM, availableMemory) {
		return false
	}

	return llm.LlamaServerBatchMemory(batch) <= threshold-predictedVRAM
}

func generationBatchHasHeadroom(batch int, predictedVRAM, availableMemory uint64) bool {
	switch {
	case batch >= llamaServerGenerationBatchLarge:
		return predictedVRAM <= availableMemory*llamaServerGenerationBatchLargeHeadroomPercent/100
	case batch >= llamaServerGenerationBatchMedium:
		return predictedVRAM <= availableMemory*llamaServerGenerationBatchMediumHeadroomPercent/100
	default:
		return true
	}
}

func nextLowerGenerationBatch(batch int) int {
	switch {
	case batch > llamaServerGenerationBatchMedium:
		return llamaServerGenerationBatchMedium
	default:
		return llamaServerGenerationBatchDefault
	}
}

func nextLowerAutoNumCtx(numCtx int) (int, bool) {
	switch {
	case numCtx > 32768:
		return 32768, true
	case numCtx > 4096:
		return 4096, true
	default:
		return 0, false
	}
}

func availableMemoryForLoad(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo) (available, gpuFree uint64, systemLimited bool) {
	var sharedGPUFree uint64
	var discreteGPUFree uint64
	for _, gpu := range gpus {
		gpuFree += gpu.FreeMemory
		if gpu.Integrated {
			sharedGPUFree += gpu.FreeMemory
		} else {
			discreteGPUFree += gpu.FreeMemory
		}
	}

	// On iGPUs, GPU free memory can be a static or slowly refreshed device
	// baseline. updateFreeSpace has already subtracted known Ollama runner
	// allocations from that baseline. Current system free memory is a separate
	// live measurement that already includes those loaded runners, so use the
	// smaller value for shared-memory GPUs without discounting discrete VRAM.
	if systemInfo.FreeMemory > 0 && sharedGPUFree > 0 && systemInfo.FreeMemory < sharedGPUFree {
		return discreteGPUFree + systemInfo.FreeMemory, gpuFree, true
	}

	return gpuFree, gpuFree, false
}

func availableMemoryForPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, opts api.Options) (available, gpuFree uint64, systemLimited bool) {
	placementGpus := gpusForPlacement(gpus, opts)
	if len(placementGpus) == 1 && opts.MainGPU != nil {
		gpuFree = placementGpus[0].FreeMemory
		available = availableMemoryForGPU(systemInfo, placementGpus[0])
		systemLimited = available < gpuFree
		return available, gpuFree, systemLimited
	}

	return availableMemoryForLoad(systemInfo, placementGpus)
}

func gpusForPlacement(gpus []ml.DeviceInfo, opts api.Options) []ml.DeviceInfo {
	if opts.MainGPU != nil && *opts.MainGPU >= 0 && *opts.MainGPU < len(gpus) {
		return []ml.DeviceInfo{gpus[*opts.MainGPU]}
	}

	return gpus
}

func selectLlamaServerPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, predictedVRAM uint64, opts api.Options) ([]ml.DeviceInfo, api.Options) {
	launchOpts := opts
	if len(gpus) <= 1 || opts.NumGPU == 0 {
		return gpus, launchOpts
	}

	groups := ml.ByLibrary(gpus)
	if len(groups) == 0 {
		return gpus, launchOpts
	}

	if opts.MainGPU != nil {
		gpu, available, ok := bestExplicitMainGPU(systemInfo, groups, *opts.MainGPU)
		if !ok {
			selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
			slog.Warn("requested main_gpu is outside the selected GPU group; passing value through to llama-server",
				"main_gpu", *opts.MainGPU,
				"gpu_count", len(selected))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts
		}

		selected, launchOpts := singleLlamaServerGPUPlacement(gpu, launchOpts)
		slog.Info("selecting requested single GPU for llama-server model",
			"requested_main_gpu", *opts.MainGPU,
			"main_gpu", *launchOpts.MainGPU,
			"id", gpu.ID,
			"filter_id", gpu.FilterID,
			"library", gpu.Library,
			"name", gpu.Name,
			"description", gpu.Description,
			"integrated", gpu.Integrated,
			"available", format.HumanBytes2(available))
		logSelectedGPUGroup(gpus, selected)
		return selected, launchOpts
	}

	if !envconfig.SchedSpread() && predictedVRAM > 0 {
		gpu, available, ok := bestSingleGPUFit(systemInfo, groups, predictedVRAM)
		if ok {
			selected, launchOpts := singleLlamaServerGPUPlacement(gpu, launchOpts)
			slog.Info("selecting single GPU for llama-server model",
				"main_gpu", *launchOpts.MainGPU,
				"id", gpu.ID,
				"filter_id", gpu.FilterID,
				"library", gpu.Library,
				"name", gpu.Name,
				"description", gpu.Description,
				"integrated", gpu.Integrated,
				"predicted", format.HumanBytes2(predictedVRAM),
				"available", format.HumanBytes2(available))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts
		}
	}

	selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
	logSelectedGPUGroup(gpus, selected)
	return selected, launchOpts
}

func singleLlamaServerGPUPlacement(gpu ml.DeviceInfo, opts api.Options) ([]ml.DeviceInfo, api.Options) {
	mainGPU := 0
	opts.MainGPU = &mainGPU
	return []ml.DeviceInfo{gpu}, opts
}

func bestExplicitMainGPU(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, mainGPU int) (gpu ml.DeviceInfo, available uint64, ok bool) {
	if mainGPU < 0 {
		return ml.DeviceInfo{}, 0, false
	}

	for _, group := range groups {
		if mainGPU >= len(group) {
			continue
		}
		candidate := group[mainGPU]
		candidateAvailable := availableMemoryForGPU(systemInfo, candidate)
		if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
			gpu = candidate
			available = candidateAvailable
			ok = true
		}
	}

	return gpu, available, ok
}

func bestSingleGPUFit(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, predictedVRAM uint64) (gpu ml.DeviceInfo, available uint64, ok bool) {
	for _, group := range groups {
		for _, candidate := range group {
			candidateAvailable := availableMemoryForGPU(systemInfo, candidate)
			if predictedVRAM > candidateAvailable*80/100 {
				continue
			}
			if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
				gpu = candidate
				available = candidateAvailable
				ok = true
			}
		}
	}

	return gpu, available, ok
}

func betterPlacementGPU(candidate ml.DeviceInfo, candidateAvailable uint64, current ml.DeviceInfo, currentAvailable uint64) bool {
	if candidate.Integrated != current.Integrated {
		return !candidate.Integrated
	}

	return candidateAvailable > currentAvailable
}

func bestGPUGroupByAvailableMemory(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo) []ml.DeviceInfo {
	var best []ml.DeviceInfo
	var bestAvailable uint64
	for _, group := range groups {
		available, _, _ := availableMemoryForLoad(systemInfo, group)
		if best == nil || betterPlacementGroup(group, available, best, bestAvailable) {
			best = group
			bestAvailable = available
		}
	}

	return best
}

func betterPlacementGroup(candidate []ml.DeviceInfo, candidateAvailable uint64, current []ml.DeviceInfo, currentAvailable uint64) bool {
	candidateDiscrete := hasDiscreteGPU(candidate)
	currentDiscrete := hasDiscreteGPU(current)
	if candidateDiscrete != currentDiscrete {
		return candidateDiscrete
	}

	return candidateAvailable > currentAvailable
}

func hasDiscreteGPU(gpus []ml.DeviceInfo) bool {
	for _, gpu := range gpus {
		if !gpu.Integrated {
			return true
		}
	}
	return false
}

func availableMemoryForGPU(systemInfo ml.SystemInfo, gpu ml.DeviceInfo) uint64 {
	if gpu.Integrated && systemInfo.FreeMemory > 0 && systemInfo.FreeMemory < gpu.FreeMemory {
		return systemInfo.FreeMemory
	}

	return gpu.FreeMemory
}

func logSelectedGPUGroup(all, selected []ml.DeviceInfo) {
	if len(selected) == 0 || len(selected) == len(all) {
		return
	}

	slog.Info("selecting GPU backend for llama-server model",
		"library", selected[0].Library,
		"gpu_count", len(selected),
		"available_gpu_count", len(all))
}

func (s *Scheduler) applyLlamaServerMmapDefaults(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, f *gguf.Model, numParallel int) api.Options {
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	predictedVRAM := llm.PredictServerVRAM(req.model.ModelPath, f, predictedCtx)
	availableVRAM, _, _ := availableMemoryForPlacement(systemInfo, gpus, launchOpts)

	if reason := disableMmapDefaultReason(runtime.GOOS, req.opts, gpus, f.KV().BlockCount(), predictedVRAM, availableVRAM); reason != "" {
		useMmap := false
		req.opts.UseMMap = &useMmap
		req.useMMapAuto = true
		slog.Info("disabling mmap for llama-server load by default",
			"model", req.model.ModelPath,
			"reason", reason)
	} else {
		s.maybeDisableMmapForHostPressure(req, launchOpts, systemInfo, gpus, f, numParallel)
	}

	launchOpts.UseMMap = req.opts.UseMMap
	return launchOpts
}

func disableMmapDefaultReason(goos string, opts api.Options, gpus []ml.DeviceInfo, blockCount, predictedVRAM, availableVRAM uint64) string {
	if opts.UseMMap != nil {
		return ""
	}
	if opts.NumGPU == 0 || len(gpus) == 0 || allDevicesLibrary(gpus, "cpu") {
		return "cpu"
	}
	if goos == "windows" && hasDeviceLibrary(gpus, "cuda") {
		return "windows_cuda"
	}
	if hasDeviceLibrary(gpus, "metal") {
		if opts.NumGPU > 0 && blockCount > 0 && uint64(opts.NumGPU) < blockCount+1 {
			return "metal_partial_offload"
		}
		if opts.NumGPU < 0 && predictedVRAM > 0 && availableVRAM > 0 && predictedVRAM > availableVRAM {
			return "metal_partial_offload"
		}
	}
	return ""
}

func hasDeviceLibrary(gpus []ml.DeviceInfo, library string) bool {
	for _, gpu := range gpus {
		if strings.EqualFold(gpu.Library, library) {
			return true
		}
	}
	return false
}

func allDevicesLibrary(gpus []ml.DeviceInfo, library string) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, gpu := range gpus {
		if !strings.EqualFold(gpu.Library, library) {
			return false
		}
	}
	return true
}

func (s *Scheduler) maybeDisableMmapForHostPressure(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, f *gguf.Model, numParallel int) {
	modelSize := modelFileSize(req.model.modelPaths()...)
	loadedMmapSize := s.loadedMmapModelSizeLocked()
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	predictedVRAM := llm.PredictServerVRAM(req.model.ModelPath, f, predictedCtx)
	availableVRAM, _, _ := availableMemoryForPlacement(systemInfo, gpus, launchOpts)
	placementGpus := gpusForPlacement(gpus, launchOpts)

	if !disableMmapForHostPressure(runtime.GOOS, req.opts, systemInfo, placementGpus, modelSize, loadedMmapSize, predictedVRAM, availableVRAM) {
		return
	}

	useMmap := false
	req.opts.UseMMap = &useMmap
	req.useMMapAuto = true
	slog.Info("disabling mmap for llama-server load due to host memory pressure",
		"model", req.model.ModelPath,
		"model_size", format.HumanBytes2(modelSize),
		"loaded_mmap_size", format.HumanBytes2(loadedMmapSize),
		"headroom", format.HumanBytes2(mmapHostPressureHeadroom(systemInfo.TotalMemory)),
		"system_free", format.HumanBytes2(systemInfo.FreeMemory),
		"system_total", format.HumanBytes2(systemInfo.TotalMemory),
		"predicted_vram", format.HumanBytes2(predictedVRAM),
		"available_vram", format.HumanBytes2(availableVRAM),
	)
}

func disableMmapForHostPressure(goos string, opts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelSize, loadedMmapSize, predictedVRAM, availableVRAM uint64) bool {
	if opts.UseMMap != nil || goos != "linux" || modelSize == 0 || systemInfo.FreeMemory == 0 || !allDiscreteGPUs(gpus) {
		return false
	}

	// Only back off mmap when we still expect the model to fit on discrete GPU.
	// If VRAM is already tight, disabling mmap can make partial CPU offload
	// worse by turning file-backed mappings into anonymous memory.
	if predictedVRAM == 0 || availableVRAM == 0 || predictedVRAM > availableVRAM*80/100 {
		return false
	}

	pressure := modelSize + loadedMmapSize + mmapHostPressureHeadroom(systemInfo.TotalMemory)
	return systemInfo.FreeMemory < pressure
}

func allDiscreteGPUs(gpus []ml.DeviceInfo) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, gpu := range gpus {
		if gpu.Integrated {
			return false
		}
	}
	return true
}

func mmapHostPressureHeadroom(totalMemory uint64) uint64 {
	if totalMemory == 0 {
		return 8 * format.GigaByte
	}
	return max(8*format.GigaByte, totalMemory/10)
}

func modelFileSize(paths ...string) uint64 {
	var size uint64
	for _, path := range paths {
		if path == "" {
			continue
		}
		info, err := os.Stat(path)
		if err != nil || info.Size() < 0 || uint64(info.Size()) > math.MaxUint64-size {
			return 0
		}
		size += uint64(info.Size())
	}
	return size
}

func (s *Scheduler) loadedMmapModelSizeLocked() uint64 {
	var total uint64
	for _, r := range s.loaded {
		if !runnerUsesMmap(r) {
			continue
		}
		m := r.model.Load()
		if m == nil {
			continue
		}
		if m.IsMLX() {
			// MLX host-backed tables are sparsely accessed. Neither their
			// mapped size nor GPU allocation estimates llama.cpp mmap pressure.
			continue
		}
		if size := modelFileSize(m.modelPaths()...); size > 0 {
			total += size
		} else {
			total += r.totalSize
		}
	}
	return total
}

func runnerUsesMmap(r *runnerRef) bool {
	if r == nil || r.Options == nil || r.Options.UseMMap == nil {
		return true
	}
	return *r.Options.UseMMap
}

func (s *Scheduler) updateFreeSpace(allGpus []ml.DeviceInfo) {
	if len(allGpus) == 0 {
		return
	}
	predMap := map[ml.DeviceID]uint64{} // Sum up the total predicted usage per GPU for all runners
	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		runners = append(runners, r)
	}
	s.loadedMu.Unlock()
	for _, r := range runners {
		r.refMu.Lock()
		if r.llama != nil {
			for _, gpu := range allGpus {
				predMap[gpu.DeviceID] += r.llama.VRAMByGPU(gpu.DeviceID)
			}
		} else {
			slog.Warn("unexpected nil runner reference, memory prediction may be incorrect")
		}
		r.refMu.Unlock()
	}

	// Now that we've summed up all the GPU usage predictions across all the loaded runners, update the gpu list
	for i := range allGpus {
		if p, ok := predMap[allGpus[i].DeviceID]; ok {
			slog.Debug("gpu reported", "gpu", allGpus[i].ID, "library", allGpus[i].Library, "available", format.HumanBytes2(allGpus[i].FreeMemory))
			if p > allGpus[i].TotalMemory {
				// Shouldn't happen
				slog.Warn("predicted usage exceeds VRAM", "gpu", allGpus[i].ID, "totalMemory", allGpus[i].TotalMemory, "predicted", p)
				allGpus[i].FreeMemory = 0
			} else if (allGpus[i].TotalMemory - p) < allGpus[i].FreeMemory { // predicted free is smaller than reported free, use it
				// TODO maybe we should just always trust our numbers, since cuda's free memory reporting is laggy
				// and we might unload models we didn't actually need to.  The risk is if some other GPU intensive app is loaded
				// after we start our first runner, then we'll never account for that, so picking the smallest free value seems prudent.
				allGpus[i].FreeMemory = allGpus[i].TotalMemory - p
			}
			slog.Info("updated VRAM based on existing loaded models", "gpu", allGpus[i].ID, "library", allGpus[i].Library, "total", format.HumanBytes2(allGpus[i].TotalMemory), "available", format.HumanBytes2(allGpus[i].FreeMemory))
		}
	}
}

// TODO consolidate sched_types.go
type runnerRef struct {
	refMu    sync.Mutex
	refCount uint // prevent unloading if > 0

	llama        llm.LlamaServer
	unloaded     func()
	pid          int
	loading      bool          // True only during initial load, then false forever
	gpus         []ml.DeviceID // Recorded at time of provisioning
	discreteGPUs bool          // True if all devices are discrete GPUs - used to skip VRAM recovery check for iGPUs
	runner       string
	vramSize     uint64
	totalSize    uint64

	sessionDuration time.Duration
	expireTimer     *time.Timer
	expiresAt       time.Time

	// model is atomic so lookups can read it without contending on refMu.
	model        atomic.Pointer[Model]
	modelPath    string
	modelKey     string
	baseKey      string
	numParallel  int
	numCtxAuto   bool
	numBatchAuto bool
	useMMapAuto  bool
	contextShift bool
	trainContext int
	*api.Options
}

// The refMu must already be held when calling unload
func (runner *runnerRef) unload() {
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	if runner.llama != nil {
		runner.llama.Close()
	}
	if runner.unloaded != nil {
		runner.unloaded()
	}
	runner.model.Store(nil)
	runner.Options = nil
	runner.gpus = nil
	runner.contextShift = false
}

func (runner *runnerRef) needsReload(ctx context.Context, req *LlmRequest) bool {
	return runner.reloadReason(ctx, req) != ""
}

// reloadReason returns why the loaded runner cannot serve req, or "" if it can.
func (runner *runnerRef) reloadReason(ctx context.Context, req *LlmRequest) string {
	slog.Debug("evaluating already loaded", "model", schedulerModelKey(req.model))
	runner.refMu.Lock()
	defer runner.refMu.Unlock()

	timeout := 10 * time.Second
	if runner.loading {
		timeout = 2 * time.Minute // Initial load can take a long time for big models on slow systems...
	}

	if runner.Options == nil {
		return "runner has no options"
	}

	// Don't reload runner if num_gpu=-1 was provided
	optsExisting := runner.Options.Runner
	optsNew := req.opts.Runner
	optsNew.NumCtx = effectiveContext(optsNew.NumCtx, runner.trainContext)
	if runner.numCtxAuto && req.numCtxAuto {
		optsNew.NumCtx = optsExisting.NumCtx
	}
	if runner.numBatchAuto && req.numBatchAuto {
		optsNew.NumBatch = optsExisting.NumBatch
	}
	if runner.useMMapAuto && optsNew.UseMMap == nil {
		optsNew.UseMMap = optsExisting.UseMMap
	}
	if optsNew.NumGPU < 0 {
		optsExisting.NumGPU = -1
		optsNew.NumGPU = -1
	}

	if req.model.ModelPath != "" && resolveContextShift(req.shift, req.model) && !runner.contextShift {
		return "request needs context shift, which the loaded runner was launched without"
	}

	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	loaded := runner.model.Load()
	switch {
	case loaded == nil:
		return "no model loaded"
	case !reflect.DeepEqual(loaded.AdapterPaths, req.model.AdapterPaths):
		return "adapters changed"
	case !reflect.DeepEqual(loaded.ProjectorPaths, req.model.ProjectorPaths):
		return "projectors changed"
	case !loaded.IsMLX() && !reflect.DeepEqual(optsExisting, optsNew):
		return "runner options changed"
	}
	if err := runner.llama.Ping(ctx); err != nil {
		return "runner did not respond: " + err.Error()
	}

	return ""
}

// Free memory reporting on GPUs can lag for a while even after the runner
// exits, so we have to keep checking until we see the available memory recover,
// otherwise subsequent model loads will get far less layers loaded or worse
// case, may completely fall back to CPU mode.
// This routine must be called before the runner unloads so it can establish
// a before and after GPU memory allocation.  The returned channel
// will be notified when we're done waiting, or have timed out and should
// proceed anyway
func (s *Scheduler) waitForVRAMRecovery(runner *runnerRef, runners []ml.FilteredRunnerDiscovery) chan any {
	finished := make(chan any, 1)

	// CPU, Metal and iGPUs don't need checking, so no waiting required
	if len(runner.gpus) == 0 || !runner.discreteGPUs ||
		(len(runner.gpus) == 1 && runner.gpus[0].Library == "Metal") {
		finished <- struct{}{}
		slog.Debug("no need to wait for VRAM recovery", "runner", runner)
		return finished
	}
	start := time.Now()

	// Establish a baseline before we unload
	gpusBefore := s.getGpuFn(context.Background(), runners)
	var totalMemoryBefore, freeMemoryBefore uint64
	for _, gpu := range gpusBefore {
		totalMemoryBefore += gpu.TotalMemory
		freeMemoryBefore += gpu.FreeMemory
	}
	totalMemoryNow := totalMemoryBefore
	freeMemoryNow := freeMemoryBefore

	go func() {
		// typical convergence is 0.5-1.5s - If it takes too long to discover and converge, let the scheduler estimate VRAM usage
		ctx, cancel := context.WithTimeout(context.Background(), s.waitForRecovery)
		defer cancel()
		ticker := time.NewTicker(250 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				// Query GPUs, look for free to go back up
				gpusNow := s.getGpuFn(ctx, runners)
				totalMemoryNow = 0
				freeMemoryNow = 0
				for _, gpu := range gpusNow {
					totalMemoryNow += gpu.TotalMemory
					freeMemoryNow += gpu.FreeMemory
				}
				if freeMemoryNow > freeMemoryBefore {
					logutil.Trace("gpu VRAM convergence", "percent", int(float32(freeMemoryNow-freeMemoryBefore)/float32(runner.vramSize)*100))
				} else {
					logutil.Trace("gpu VRAM convergence", "percent", 0)
				}
				// If we're within ~75% of the estimated memory usage recovered, bail out
				if float32(freeMemoryNow-freeMemoryBefore) > float32(runner.vramSize)*0.75 {
					slog.Debug(fmt.Sprintf("gpu VRAM free memory converged after %0.2f seconds", time.Since(start).Seconds()), "free_before", format.HumanBytes2(freeMemoryBefore), "free_now", format.HumanBytes2(freeMemoryNow), "runner", runner)
					finished <- struct{}{}
					return
				}
			case <-ctx.Done():
				slog.Debug("gpu VRAM usage didn't recover within timeout", "seconds", time.Since(start).Seconds(), "free_before", format.HumanBytes2(freeMemoryBefore), "free_now", format.HumanBytes2(freeMemoryNow), "runner", runner)
				finished <- struct{}{}
				return
			}
		}
	}()
	return finished
}

// LogValue may run from goroutines that already hold refMu (see the scheduler
// debug logs), so the unload-mutable fields are read only under TryLock and
// omitted when the lock is contended.
func (runner *runnerRef) LogValue() slog.Value {
	if runner == nil {
		return slog.StringValue("nil")
	}
	modelID := runner.modelPath
	if modelID == "" {
		modelID = runner.modelKey
	}
	attrs := []slog.Attr{}
	if runner.refMu.TryLock() {
		if m := runner.model.Load(); m != nil {
			attrs = append(attrs, slog.String("name", m.Name))
		}
		if len(runner.gpus) > 0 {
			attrs = append(attrs,
				slog.Any("inference", slices.Clone(runner.gpus)),
			)
		}
		attrs = append(attrs, slog.Int("pid", runner.pid))
		if runner.Options != nil {
			attrs = append(attrs, slog.Int("num_ctx", runner.Options.NumCtx))
		}
		runner.refMu.Unlock()
	}
	attrs = append(attrs,
		slog.String("size", format.HumanBytes2(runner.totalSize)),
		slog.String("vram", format.HumanBytes2(runner.vramSize)),
		slog.Int("parallel", runner.numParallel),
		slog.String("model", modelID),
	)
	return slog.GroupValue(attrs...)
}

// Implements discover.RunnerDiscovery
func (runner *runnerRef) GetPort() int {
	if runner.llama != nil {
		return runner.llama.GetPort()
	}
	return -1
}

func (runner *runnerRef) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if runner.llama != nil {
		return runner.llama.GetDeviceInfos(ctx)
	}
	return nil
}

func (runner *runnerRef) GetActiveDeviceIDs() []ml.DeviceID {
	return runner.gpus
}

func (runner *runnerRef) HasExited() bool {
	if runner.llama != nil {
		return runner.llama.HasExited()
	}
	return true
}

type ByDurationAndName []*runnerRef

func (a ByDurationAndName) Len() int      { return len(a) }
func (a ByDurationAndName) Swap(i, j int) { a[i], a[j] = a[j], a[i] }
func (a ByDurationAndName) Less(i, j int) bool {
	// Primary sort by session duration (uint64 to handle negatives)
	d1 := uint64(a[i].sessionDuration)
	d2 := uint64(a[j].sessionDuration)
	if d1 != d2 {
		return d1 < d2
	}
	// Secondary sort by model key/path lex order
	n1 := a[i].modelPath
	if n1 == "" {
		n1 = a[i].modelKey
	}
	n2 := a[j].modelPath
	if n2 == "" {
		n2 = a[j].modelKey
	}
	return n1 < n2
}

// TODO - future consideration to pick runners based on size
// type BySize []*runnerRef
// func (a BySize) Len() int           { return len(a) }
// func (a BySize) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }
// func (a BySize) Less(i, j int) bool { return a[i].vramSize < a[j].vramSize }

// evictAllAndWait synchronously expires every currently loaded runner except
// the one being loaded (matched by modelKey) and waits for all unload events
// to drain. Returns false if the context was cancelled mid-wait so the caller
// can exit the scheduling loop. Used by the OOM retry path in processPending.
func (s *Scheduler) evictAllAndWait(ctx context.Context, keepKey string) bool {
	s.loadedMu.Lock()
	runnersToExpire := make([]*runnerRef, 0, len(s.loaded))
	for key, r := range s.loaded {
		baseKey := runnerBaseKey(r)
		if baseKey == "" {
			baseKey = key
		}
		if key == keepKey || baseKey == keepKey {
			continue
		}
		runnersToExpire = append(runnersToExpire, r)
	}
	s.loadedMu.Unlock()

	if len(runnersToExpire) == 0 {
		return true
	}

	slog.Info("evicting all other loaded models for OOM retry", "count", len(runnersToExpire))
	for _, runner := range runnersToExpire {
		runner.refMu.Lock()
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		runner.sessionDuration = 0
		if runner.refCount <= 0 {
			s.expiredCh <- runner
		}
		runner.refMu.Unlock()
	}

	// Wait for every unload event. Each runner produces exactly one
	// unloadedCh signal when its cleanup finishes.
	for range runnersToExpire {
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler during evict-all wait")
			return false
		case <-s.unloadedCh:
		}
	}
	return true
}

func (s *Scheduler) expireRunnersForRuntimeOOM(model *Model, err error) {
	if !llm.IsOutOfMemory(err) {
		return
	}

	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, runner := range s.loaded {
		runners = append(runners, runner)
	}
	s.loadedMu.Unlock()

	if len(runners) == 0 {
		return
	}

	slog.Warn("runtime OOM detected; expiring loaded models to clear memory before next request", "model", schedulerModelKey(model), "error", err)
	for _, runner := range runners {
		runner.refMu.Lock()
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		runner.sessionDuration = 0
		if runner.refCount <= 0 {
			s.expiredCh <- runner
		}
		runner.refMu.Unlock()
	}
}

// findRunnerToUnload finds a runner to unload to make room for a new model
func (s *Scheduler) findRunnerToUnload() *runnerRef {
	s.loadedMu.Lock()
	runnerList := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		runnerList = append(runnerList, r)
	}
	s.loadedMu.Unlock()
	if len(runnerList) == 0 {
		slog.Debug("no loaded runner to unload")
		return nil
	}

	// In the future we can enhance the algorithm to be smarter about picking the optimal runner to unload
	// e.g., if we have multiple options, will one make room for the request?
	sort.Sort(ByDurationAndName(runnerList))

	// First try to find a runner that's already idle
	for _, runner := range runnerList {
		runner.refMu.Lock()
		rc := runner.refCount
		runner.refMu.Unlock()
		if rc == 0 {
			slog.Debug("found an idle runner to unload", "runner", runner)
			return runner
		}
	}
	// None appear idle, just wait for the one with the shortest duration
	slog.Debug("no idle runners, picking the shortest duration", "runner_count", len(runnerList), "runner", runnerList[0])
	return runnerList[0]
}

func (s *Scheduler) unloadAllRunners() {
	s.loadedMu.Lock()
	runners := make([]llm.LlamaServer, 0, len(s.loaded)+len(s.activeLoadingExtras)+1)
	if s.activeLoading != nil {
		slog.Debug("shutting down currently loading runner")
		runners = append(runners, s.activeLoading)
		s.activeLoading = nil
	}
	for _, extra := range s.activeLoadingExtras {
		if extra != nil {
			runners = append(runners, extra)
		}
	}
	s.activeLoadingExtras = nil
	for model, runner := range s.loaded {
		if runner.llama != nil {
			slog.Debug("shutting down runner", "model", model)
			runners = append(runners, runner.llama)
		}
	}
	s.loadedMu.Unlock()

	var stops sync.WaitGroup
	for _, runner := range runners {
		stops.Go(func() { runner.Close() })
	}
	stops.Wait()
}

func (s *Scheduler) expireRunner(model *Model) {
	modelKey := schedulerModelKey(model)
	var runners []*runnerRef
	seen := make(map[*runnerRef]struct{})

	s.loadedMu.Lock()
	for _, runner := range s.loadedRunnersForKeyLocked(modelKey) {
		if _, ok := seen[runner]; !ok {
			seen[runner] = struct{}{}
			runners = append(runners, runner)
		}
	}
	if len(runners) == 0 && model != nil && model.Name != "" {
		for _, runner := range s.loaded {
			if m := runner.model.Load(); m != nil && m.Name == model.Name {
				if _, ok := seen[runner]; !ok {
					seen[runner] = struct{}{}
					runners = append(runners, runner)
				}
			}
		}
	}
	s.loadedMu.Unlock()

	for _, runner := range runners {
		runner.refMu.Lock()
		runner.expiresAt = time.Now()
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		runner.sessionDuration = 0
		if runner.refCount <= 0 {
			s.expiredCh <- runner
		}
		runner.refMu.Unlock()
	}
}

// loadedModel is a point-in-time snapshot of a loaded runner's state, safe to
// use without holding any scheduler locks.
type loadedModel struct {
	model         *Model
	runner        string
	size          int64
	sizeVRAM      int64
	contextLength int
	expiresAt     time.Time
}

// loadedModels returns a snapshot of the currently loaded models for status
// reporting without exposing the scheduler's internal runner bookkeeping.
// Replicas of one logical model pool are aggregated into one row.
func (s *Scheduler) loadedModels() []loadedModel {
	type keyedRunner struct {
		key    string
		runner *runnerRef
	}
	s.loadedMu.Lock()
	runners := make([]keyedRunner, 0, len(s.loaded))
	for key, r := range s.loaded {
		runners = append(runners, keyedRunner{key: key, runner: r})
	}
	s.loadedMu.Unlock()

	// refMu must not be acquired while holding loadedMu: the expiration path
	// locks them in the opposite order.
	poolIndex := make(map[string]int)
	models := make([]loadedModel, 0, len(runners))
	for _, kr := range runners {
		r := kr.runner
		if r == nil {
			continue
		}
		r.refMu.Lock()
		m := r.model.Load()
		if m == nil {
			// Unloaded after the snapshot above was taken
			r.refMu.Unlock()
			continue
		}
		totalSize := int64(r.totalSize)
		vramSize := int64(r.vramSize)
		contextLength := 0
		if r.llama != nil {
			contextLength = r.llama.ContextLength()
			total, vram := r.llama.MemorySize()
			totalSize = int64(total)
			vramSize = int64(vram)
		}
		expiresAt := r.expiresAt
		// The scheduler waits to set expiresAt, so a model that is still
		// loading may have the zero value. Estimate expiration from the
		// session duration instead.
		if expiresAt.IsZero() {
			expiresAt = time.Now().Add(r.sessionDuration)
		}
		r.refMu.Unlock()

		poolKey := runnerBaseKey(r)
		if poolKey == "" {
			poolKey = kr.key
		}
		if idx, ok := poolIndex[poolKey]; ok {
			lm := &models[idx]
			lm.size += totalSize
			lm.sizeVRAM += vramSize
			if contextLength > lm.contextLength {
				lm.contextLength = contextLength
			}
			if lm.expiresAt.IsZero() || (!expiresAt.IsZero() && expiresAt.Before(lm.expiresAt)) {
				lm.expiresAt = expiresAt
			}
			continue
		}
		poolIndex[poolKey] = len(models)
		models = append(models, loadedModel{
			model:         m,
			runner:        r.runner,
			size:          totalSize,
			sizeVRAM:      vramSize,
			contextLength: contextLength,
			expiresAt:     expiresAt,
		})
	}
	return models
}
