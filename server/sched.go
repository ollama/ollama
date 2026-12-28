package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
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
	schedAttempts   uint

	// numCtxAuto is true when the request, model and environment don't set a
	// context length. The model then gets the most that fits, and NumCtx is the
	// least that the request needs.
	numCtxAuto bool

	// tools is true when the request has tools, which need a larger context.
	tools bool

	// loadGPUs are the GPUs that need more free memory after a failed load.
	loadGPUs []ml.DeviceInfo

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

	// loadedMu protects loaded, activeLoading and leaveFree
	loadedMu sync.Mutex

	// activeLoading is the model that we are currently working on loading,
	// including by evicting one or more other models. We can only load
	// one model at a time but new requests to models that already loaded can
	// happen in parallel
	activeLoading llm.LlamaServer
	loaded        map[string]*runnerRef

	// leaveFree is how much more memory fit leaves free on the next load of models
	// that ran out of it with nothing left to unload.
	leaveFree map[string]uint64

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
	for _, runner := range runners {
		m := runner.model.Load()
		if m == nil || !model.ParseName(m.Name).EqualFold(name) {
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
		leaveFree:       make(map[string]uint64),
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

func (s *Scheduler) getRunner(c context.Context, m *Model, opts api.Options, sessionDuration *api.Duration, numCtxAuto bool, numBatchAuto bool, shift *bool, tools bool) (chan *runnerRef, chan error) {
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
		tools:           tools,
	}
	if numCtxAuto {
		req.opts.NumCtx = minAutoContext
		if tools {
			req.opts.NumCtx = minAutoContextTools
		}
	}

	key := schedulerModelKey(req.model)
	s.loadedMu.Lock()
	runner := s.loaded[key]
	s.loadedMu.Unlock()
	if runner != nil && !runner.needsReload(c, req) {
		req.useLoadedRunner(runner, s.finishedReqCh)
	} else {
		select {
		case s.pendingReqCh <- req:
		default:
			req.errCh <- ErrMaxQueue
		}
	}
	return req.successCh, req.errCh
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
			logutil.Trace("processing incoming request", "model", pending.model.ModelPath)

			var makingRoom []*runnerRef
			for {
				if pending.ctx.Err() != nil {
					slog.Debug("pending request cancelled or timed out, skipping scheduling")
					s.stopLoading() // an MLX runner may be waiting for room
					break
				}

				var runnerToExpire *runnerRef
				pendingKey := schedulerModelKey(pending.model)
				s.loadedMu.Lock()
				runner := s.loaded[pendingKey]
				loadedCount := len(s.loaded)
				runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(s.loaded))
				for _, r := range s.loaded {
					runnersSnapshot = append(runnersSnapshot, r)
				}
				s.loadedMu.Unlock()

				if runner != nil {
					if reason := runner.reloadReason(ctx, pending); reason != "" {
						slog.Info("reloading model", "reason", reason, "runner", runner)
						runnerToExpire = runner
					} else {
						// Runner is usable, return it
						logutil.Trace("using existing loaded runner", "model", pendingKey)
						pending.useLoadedRunner(runner, s.finishedReqCh)
						break
					}
				} else if maxRunners > 0 && loadedCount >= int(maxRunners) {
					slog.Debug("max runners achieved, unloading one to make room", "runner_count", loadedCount)
					runnerToExpire = s.findRunnerToUnload()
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
					s.updateFreeSpace(&systemInfo, gpus)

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

					runnerToExpire = s.findRunnerToUnload(pending.loadGPUs...)
				}

				if runnerToExpire == nil {
					// While we were performing load calculations, the loaded runner(s) unloaded in parallel
					// so findRunnerToUnload returned no runners.  We'll try again and the loadedCount should be zero
					slog.Debug("runner to expire was nil, retrying")
					continue
				}
				// Trigger an expiration to unload once it's done
				runnerToExpire.refMu.Lock()
				slog.Debug("resetting model to expire immediately to make room", "runner", runnerToExpire, "refCount", runnerToExpire.refCount)
				if runnerToExpire.expireTimer != nil {
					runnerToExpire.expireTimer.Stop()
					runnerToExpire.expireTimer = nil
				}
				runnerToExpire.unloading = true
				makingRoom = append(makingRoom, runnerToExpire)
				if runnerToExpire.refCount <= 0 {
					s.expiredCh <- runnerToExpire
				}
				runnerToExpire.refMu.Unlock()
				// Wait for the unload to happen
				slog.Debug("waiting for pending requests to complete and unload to occur", "runner", runnerToExpire)
				select {
				case <-ctx.Done():
					slog.Debug("shutting down scheduler pending loop")
					return
				case <-pending.ctx.Done():
					continue
				case <-s.unloadedCh:
					slog.Debug("unload completed", "runner", runnerToExpire)
					continue
				}
			}

			// The ones that are still loaded didn't have to make room after all.
			for _, runner := range makingRoom {
				runner.refMu.Lock()
				runner.unloading = false
				runner.refMu.Unlock()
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
			finishedKey := schedulerModelKey(finished.model)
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
				if runner.unloading || runner.sessionDuration <= 0 {
					slog.Debug("runner has gone idle, expiring to unload", "runner", runner)
					if runner.expireTimer != nil {
						runner.expireTimer.Stop()
						runner.expireTimer = nil
					}
					s.expiredCh <- runner
				} else if runner.expireTimer == nil {
					slog.Debug("runner with non-zero duration has gone idle, adding timer", "runner", runner, "duration", runner.sessionDuration)
					runner.expireTimer = time.AfterFunc(runner.sessionDuration, func() {
						slog.Debug("timer expired, expiring to unload", "runner", runner)
						runner.refMu.Lock()
						defer runner.refMu.Unlock()
						if runner.expireTimer != nil {
							runner.expireTimer.Stop()
							runner.expireTimer = nil
						}
						s.expiredCh <- runner
					})
					runner.expiresAt = time.Now().Add(runner.sessionDuration)
				} else {
					slog.Debug("runner with non-zero duration has gone idle, resetting timer", "runner", runner, "duration", runner.sessionDuration)
					runner.expireTimer.Reset(runner.sessionDuration)
					runner.expiresAt = time.Now().Add(runner.sessionDuration)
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

// load creates a new model based on req and loads it. If requireFull is true then the model must be loaded fully onto GPUs
// (if any). Returns whether the scheduler needs to evict a model to make this one fit.
func (s *Scheduler) load(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool {
	return s.loadOn(req, systemInfo, gpus, requireFull, !envconfig.SchedSpread())
}

// loadOn is load, trying the best single GPU before all of them if tryOneGPU is set.
func (s *Scheduler) loadOn(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull, tryOneGPU bool) bool {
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
	var fitContext, canSpread bool
	var minNumCtx int
	var partialGPU bool
	var leaveMore uint64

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

			if req.numCtxAuto {
				minNumCtx = req.opts.NumCtx
				// Fit doesn't count the RAM that layers kept off the GPU use, so
				// those get the minimum. So do all models if fit is turned off.
				partialGPU = explicitPartialGPUOffload(req.opts, f)
				fitContext = !partialGPU && !llm.FitDisabled()
			}

			if completion && req.numBatchAuto {
				req.opts.NumBatch = 0 // automatic
			}

			modelSize := modelFileSize(req.model.modelPaths()...)
			loadGpus, launchOpts, canSpread = selectLlamaServerPlacement(systemInfo, gpus, modelSize, tryOneGPU, req.opts)
			canSpread = canSpread && !explicitPartialGPUOffload(req.opts, f)
			hasRoom := hasRoomFor(modelSize, availableMemory(systemInfo, loadGpus...))
			launchOpts.NumBatch = llm.LlamaServerBatch(f, launchOpts)

			launchOpts = s.applyLlamaServerMmapDefaults(req, launchOpts, systemInfo, loadGpus, f.KV().BlockCount(), modelSize, hasRoom)

			config := llamaServerConfigForModel(req.model)
			config.ContextShift = launchContextShift(req.shift, req.model)
			config.FitContext = fitContext
			config.MaxCacheRAM = min(systemInfo.TotalMemory/8, llm.DefaultCacheRAM)
			loadGpus = reserveRAM(&config, systemInfo, loadGpus, modelSize)
			if fitContext {
				leaveFree := s.leaveFree[schedulerModelKey(req.model)]
				config.ReservedMemory += leaveFree
				config.KeepProjectorOnGPU = leaveFree == 0 // try a smaller context first
				total := systemInfo.TotalMemory
				for i := range loadGpus {
					loadGpus[i].ReservedMemory += leaveFree
					total = min(total, loadGpus[i].TotalMemory)
				}
				// Twice as much, counting the 1 GB it leaves anyway.
				if leaveMore = 2*leaveFree + format.GibiByte; leaveMore > total {
					leaveMore = 0
				}
			}
			llama, err = s.newServerFn(systemInfo, loadGpus, req.model.ModelPath, f, req.model.AdapterPaths, req.model.ProjectorPaths, launchOpts, numParallel, config)
			if err != nil {
				// some older models are not compatible with newer versions of llama.cpp
				// show a generalized compatibility error until there is a better way to
				// check for model compatibility
				if errors.Is(err, gguf.ErrUnsupported) || strings.Contains(err.Error(), "failed to load model") {
					err = fmt.Errorf("%v: this model may be incompatible with your version of Ollama. If you previously pulled this model, try updating it by running `ollama pull %s`", err, req.model.ShortName)
				}
			}
		} else {
			numCtx := req.opts.NumCtx
			if req.numCtxAuto {
				numCtx = 0 // report what fits
			}
			llama, err = mlxrunner.NewClient(req.model.ShortName, numCtx)
		}
		if err != nil {
			slog.Warn("failed to create server", "model", req.model.ShortName, "error", err)
			req.errCh <- err
			s.loadedMu.Unlock()
			return false
		}

		s.activeLoading = llama
		s.pruneCache()
	} else {
		wantPath := req.model.ModelPath
		if wantPath == "" {
			wantPath = req.model.ShortName
		}
		if s.activeLoading.ModelPath() != wantPath {
			panic(fmt.Errorf("attempting to load different model after eviction (original %v new %v)", s.activeLoading.ModelPath(), wantPath))
		}
	}

	s.loadedMu.Unlock()

	slog.Info("system memory", "total", format.HumanBytes2(systemInfo.TotalMemory), "free", format.HumanBytes2(systemInfo.FreeMemory), "free_swap", format.HumanBytes2(systemInfo.FreeSwap))
	for _, gpu := range loadGpus {
		slog.Info("gpu memory", "id", gpu.ID, "library", gpu.Library, "free", format.HumanBytes2(gpu.FreeMemory), "reserved", format.HumanBytes2(gpu.ReservedMemory))
	}

	mustFit := requireFull
	if !req.model.IsMLX() {
		// Only a model that shares these GPUs can make room.
		req.loadGPUs = loadGpus
		mustFit = requireFull && (len(loadGpus) > 0 || fitContext) && !explicitPartialGPUOffload(launchOpts, f) &&
			s.findRunnerToUnload(loadGpus...) != nil
	}

	gpuIDs, err := llama.Load(req.ctx, systemInfo, loadGpus, mustFit || canSpread)
	if err != nil {
		if canSpread && (errors.Is(err, llm.ErrLoadRequiredFull) || llm.IsOutOfMemory(err)) {
			s.stopLoading()
			return s.loadOn(req, systemInfo, gpus, requireFull, false)
		}
		if errors.Is(err, llm.ErrLoadRequiredFull) {
			if !mustFit {
				// No other models loaded, yet we still don't fit, so report an error
				slog.Info("model is too large for system memory", "requireFull", mustFit)
				s.stopLoading()
				req.errCh <- err
				return false
			}
			if !req.model.IsMLX() {
				// llama-server has already exited. Start it again once there is room.
				s.stopLoading()
			}
			return true
		}

		slog.Warn("Load failed", "model", req.model.ModelPath, "error", err)
		s.stopLoading()

		if llm.IsOutOfMemory(err) {
			if s.findRunnerToUnload() != nil {
				// It didn't fit after all, so unload a model and try again.
				req.loadGPUs = nil
				return true
			}
			if fitContext && s.leaveMoreFree(req.model, leaveMore) {
				return true
			}
			if !req.model.IsMLX() {
				err = fmt.Errorf("not enough memory to load %s with a context length of %d", req.model.ShortName, llama.ContextLength())
			}
		}

		req.errCh <- err
		return false
	}
	logTemplateSelection(req.model)

	// Determine if we have discrete GPUs which we should monitor VRAM usage on during shutdown
	discreteGPUs := false
iGPUScan:
	for _, devid := range gpuIDs {
		for _, dev := range loadGpus {
			if dev.DeviceID == devid {
				if !dev.Integrated {
					discreteGPUs = true
					break iGPUScan
				}
			}
		}
	}

	totalSize, vramSize := llama.MemorySize()
	trainContext := modelTrainContext(f)
	if effectiveNumCtx := llama.ContextLength(); req.model.ModelPath != "" && effectiveNumCtx > 0 {
		req.opts.NumCtx = effectiveNumCtx
	}
	runnerName := req.model.Runner
	if req.model.IsMLX() && runnerName == "" {
		runnerName = manifest.RunnerMLX
	} else if llm.IsLlamaCPP(llama) {
		// The loaded process is authoritative: a llama.cpp server may serve
		// the model even when the manifest metadata says ggml.
		runnerName = manifest.RunnerLlamaCPP
	}
	runner := &runnerRef{
		modelPath:       req.model.ModelPath,
		modelKey:        schedulerModelKey(req.model),
		llama:           llama,
		Options:         &req.opts,
		sessionDuration: sessionDuration,
		gpus:            gpuIDs,
		discreteGPUs:    discreteGPUs,
		runner:          runnerName,
		totalSize:       totalSize,
		vramSize:        vramSize,
		loading:         true,
		pid:             llama.Pid(),
		numCtxAuto:      req.numCtxAuto,
		minNumCtx:       minNumCtx,
		partialGPU:      partialGPU,
		leaveMore:       leaveMore,
		numBatchAuto:    req.numBatchAuto,
		useMMapAuto:     req.useMMapAuto,
		contextShift:    req.model.ModelPath != "" && launchContextShift(req.shift, req.model),
		trainContext:    trainContext,
	}
	runner.model.Store(req.model)
	runner.numParallel = numParallel
	runner.refMu.Lock() // hold lock until running or aborted

	s.loadedMu.Lock()
	oldRunner := s.loaded[runner.modelKey]
	s.loadedMu.Unlock()
	if oldRunner != nil {
		// Shouldn't happen, but safeguard against leaking a runner.
		// Never wait for refMu or Close while holding loadedMu.
		slog.Warn("model was still loaded", "old_runner", oldRunner, "new_runner", runner)
		oldRunner.refMu.Lock()
		oldRunner.unload()
		oldRunner.refMu.Unlock()
	}
	s.loadedMu.Lock()
	s.activeLoading = nil
	s.loaded[runner.modelKey] = runner
	delete(s.leaveFree, runner.modelKey) // later loads start from scratch
	slog.Info("loaded runners", "count", len(s.loaded))
	s.loadedMu.Unlock()

	go func() {
		defer runner.refMu.Unlock()
		if req.model.IsMLX() {
			err = llama.WaitUntilRunning(req.ctx)
		}
		if err != nil {
			slog.Error("error loading MLX runner", "error", err)
			req.errCh <- err
			slog.Debug("triggering expiration for failed load", "runner", runner)
			s.expiredCh <- runner
			return
		}
		slog.Debug("finished setting up", "runner", runner)
		runner.unloaded = metrics.FromContext(req.ctx).ModelLoaded(lastMemorySize(llama))
		if runner.pid < 0 {
			runner.pid = llama.Pid()
		}
		runner.refCount++
		runner.loading = false
		go func() {
			<-req.ctx.Done()
			slog.Debug("context for request finished")
			s.finishedReqCh <- req
		}()
		req.successCh <- runner
	}()

	return false
}

// stopLoading stops the model that is loading, if there is one.
func (s *Scheduler) stopLoading() {
	s.loadedMu.Lock()
	llama := s.activeLoading
	s.loadedMu.Unlock()
	if llama == nil {
		return
	}
	llama.Close()
	s.loadedMu.Lock()
	s.activeLoading = nil
	s.loadedMu.Unlock()
}

// The least context to load automatically, without and with tools. llama-server
// moves layers to the CPU rather than fit less.
const (
	minAutoContext      = 4096
	minAutoContextTools = 16384
)

// leaveMoreFree has fit leave more memory free on the next load of a model that ran
// out of it with nothing left to unload. Fit also measures again what is free. If there
// is no more to leave, that didn't help. Then it starts over with 0, and returns false.
func (s *Scheduler) leaveMoreFree(m *Model, leaveFree uint64) bool {
	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	key := schedulerModelKey(m)
	if s.leaveFree[key] != leaveFree { // already set if several requests failed at once
		slog.Warn("model ran out of memory, changing how much to leave free", "model", m.ShortName, "leave_free", format.HumanBytes2(leaveFree+format.GibiByte))
		s.leaveFree[key] = leaveFree
	}
	return leaveFree > 0
}

func explicitPartialGPUOffload(opts api.Options, f *gguf.Model) bool {
	if opts.NumGPU <= 0 || f == nil {
		return false
	}

	return uint64(opts.NumGPU) < f.KV().BlockCount()+1
}

// smallContextMemory is enough for a small context next to a model's weights,
// and the 1 GB that llama-server leaves free.
const smallContextMemory = 2 * format.GibiByte

func hasRoomFor(modelSize, available uint64) bool {
	return modelSize+smallContextMemory <= available
}

// reserveRAM has fit leave RAM free that it doesn't know is needed, without a GPU
// or on a Linux GPU that shares the RAM. Macs and Windows leave enough already. See
// llama/README.md.
func reserveRAM(config *llm.LlamaServerConfig, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelSize uint64) []ml.DeviceInfo {
	free := systemInfo.FreeMemory
	// Room for past prompts, and a twentieth to spare. A context that was asked for
	// can use that too.
	var keep uint64
	if config.FitContext {
		keep = config.MaxCacheRAM + systemInfo.TotalMemory/20
	}

	if len(gpus) == 0 {
		if config.FitContext {
			// The model and its context can use half of the RAM. Fit starts from all
			// the RAM in the machine, leaves 1 GB of it, and doesn't count weights
			// that are rearranged for the CPU.
			budget := min(systemInfo.TotalMemory/2, free-min(free, keep)) + format.GibiByte
			config.ReservedMemory = systemInfo.PhysicalMemory - min(systemInfo.PhysicalMemory, budget) + modelSize
		}
		return gpus
	}

	gpus = slices.Clone(gpus)
	for i := range gpus {
		gpu := &gpus[i]
		if !gpu.Integrated || runtime.GOOS != "linux" {
			continue
		}
		usable := availableMemory(systemInfo, *gpu)
		// In a container, llama-server sees the free memory of the whole machine.
		gpu.ReservedMemory += gpu.FreeMemory - usable
		reserve := keep - min(keep, free-usable) // less the RAM this GPU can't use anyway
		// Never so much that layers move to the CPU, which wouldn't save any RAM.
		gpu.ReservedMemory += min(reserve, usable-min(usable, modelSize+smallContextMemory))
	}
	return gpus
}

// loadedMemory returns how much memory the loaded models use on this GPU.
func (s *Scheduler) loadedMemory(gpu ml.DeviceInfo) (used uint64) {
	s.loadedMu.Lock()
	runners := slices.Collect(maps.Values(s.loaded))
	s.loadedMu.Unlock()

	for _, r := range runners {
		r.refMu.Lock()
		if r.llama != nil {
			used += r.llama.VRAMByGPU(gpu.DeviceID)
		}
		r.refMu.Unlock()
	}
	return used
}

// availableMemory returns how much memory is free on these GPUs. A GPU that shares
// the RAM can report a fixed or old number, but can't have more than is free there.
func availableMemory(systemInfo ml.SystemInfo, gpus ...ml.DeviceInfo) uint64 {
	var shared, discrete uint64
	for _, gpu := range gpus {
		if gpu.Integrated {
			shared += gpu.FreeMemory
		} else {
			discrete += gpu.FreeMemory
		}
	}
	if systemInfo.TotalMemory > 0 {
		shared = min(shared, systemInfo.FreeMemory)
	}
	return discrete + shared
}

// selectLlamaServerPlacement picks the GPUs to load a model on. canSpread is true
// if it picked one but could use more should the model not fit.
func selectLlamaServerPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelSize uint64, tryOneGPU bool, opts api.Options) (selected []ml.DeviceInfo, launchOpts api.Options, canSpread bool) {
	launchOpts = opts
	if len(gpus) <= 1 || opts.NumGPU == 0 {
		return gpus, launchOpts, false
	}

	groups := ml.ByLibrary(gpus)
	if len(groups) == 0 {
		return gpus, launchOpts, false
	}

	if opts.MainGPU != nil {
		gpu, available, ok := bestExplicitMainGPU(systemInfo, groups, *opts.MainGPU)
		if !ok {
			selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
			slog.Warn("requested main_gpu is outside the selected GPU group; passing value through to llama-server",
				"main_gpu", *opts.MainGPU,
				"gpu_count", len(selected))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts, false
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
		return selected, launchOpts, false
	}

	group := bestGPUGroupByAvailableMemory(systemInfo, groups)
	if tryOneGPU && modelSize > 0 {
		gpu, available, ok := bestSingleGPU(systemInfo, groups, modelSize)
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
				"model_size", format.HumanBytes2(modelSize),
				"available", format.HumanBytes2(available))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts, len(group) > 1
		}
	}

	logSelectedGPUGroup(gpus, group)
	return group, launchOpts, false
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
		candidateAvailable := availableMemory(systemInfo, candidate)
		if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
			gpu = candidate
			available = candidateAvailable
			ok = true
		}
	}

	return gpu, available, ok
}

// bestSingleGPU returns the best GPU with room for the model.
func bestSingleGPU(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, modelSize uint64) (gpu ml.DeviceInfo, available uint64, ok bool) {
	for _, group := range groups {
		for _, candidate := range group {
			candidateAvailable := availableMemory(systemInfo, candidate)
			if !hasRoomFor(modelSize, candidateAvailable) {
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
		available := availableMemory(systemInfo, group...)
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

func logSelectedGPUGroup(all, selected []ml.DeviceInfo) {
	if len(selected) == 0 || len(selected) == len(all) {
		return
	}

	slog.Info("selecting GPU backend for llama-server model",
		"library", selected[0].Library,
		"gpu_count", len(selected),
		"available_gpu_count", len(all))
}

func (s *Scheduler) applyLlamaServerMmapDefaults(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, blockCount, modelSize uint64, hasRoom bool) api.Options {
	if reason := disableMmapDefaultReason(runtime.GOOS, req.opts, gpus, blockCount, hasRoom); reason != "" {
		useMmap := false
		req.opts.UseMMap = &useMmap
		req.useMMapAuto = true
		slog.Info("disabling mmap for llama-server load by default",
			"model", req.model.ModelPath,
			"reason", reason)
	} else {
		s.maybeDisableMmapForHostPressure(req, systemInfo, gpus, modelSize, hasRoom)
	}

	launchOpts.UseMMap = req.opts.UseMMap
	return launchOpts
}

func disableMmapDefaultReason(goos string, opts api.Options, gpus []ml.DeviceInfo, blockCount uint64, hasRoom bool) string {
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
		if opts.NumGPU < 0 && !hasRoom {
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

func (s *Scheduler) maybeDisableMmapForHostPressure(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelSize uint64, hasRoom bool) {
	loadedMmapSize := s.loadedMmapModelSizeLocked()
	if !disableMmapForHostPressure(runtime.GOOS, req.opts, systemInfo, gpus, modelSize, loadedMmapSize, hasRoom) {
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
	)
}

func disableMmapForHostPressure(goos string, opts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelSize, loadedMmapSize uint64, hasRoom bool) bool {
	if opts.UseMMap != nil || goos != "linux" || modelSize == 0 || systemInfo.FreeMemory == 0 || !allDiscreteGPUs(gpus) {
		return false
	}

	// Only back off mmap when we still expect the model to fit on discrete GPU.
	// If VRAM is already tight, disabling mmap can make partial CPU offload
	// worse by turning file-backed mappings into anonymous memory.
	if !hasRoom {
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

// updateFreeSpace takes what the loaded models use off each GPU's free memory,
// and has llama-server leave that much free where it can't see it.
func (s *Scheduler) updateFreeSpace(systemInfo *ml.SystemInfo, allGpus []ml.DeviceInfo) {
	for i := range allGpus {
		gpu := &allGpus[i]
		used := s.loadedMemory(*gpu)
		// Reported free memory can lag behind, so use the smaller number.
		gpu.FreeMemory = min(gpu.FreeMemory, gpu.TotalMemory-min(gpu.TotalMemory, used))

		// These only save a failed load. If they're wrong and the model runs out
		// of memory, load unloads another model or leaves more free.
		gpu.ReservedMemory = envconfig.GpuOverhead()
		if runtime.GOOS == "windows" && gpu.Integrated && gpu.TotalMemory <= systemInfo.TotalMemory {
			// This GPU uses the computer's RAM, so count what other apps use too.
			used = max(used, gpu.TotalMemory-min(gpu.TotalMemory, systemInfo.FreeMemory))
		}
		if gpu.Library == "Metal" || runtime.GOOS == "windows" || isWSL() {
			// A new llama-server only sees its own memory use here.
			gpu.ReservedMemory += used
		}
		if gpu.Integrated && systemInfo.TotalMemory < systemInfo.PhysicalMemory {
			// A container's limit doesn't count what models use on a GPU that shares
			// the RAM. Keep them all within it anyway.
			systemInfo.FreeMemory -= min(systemInfo.FreeMemory, used)
		}
	}
}

// isWSL reports whether this is Linux in Windows, which manages the GPU memory.
var isWSL = sync.OnceValue(func() bool {
	_, err := os.Stat("/dev/dxg")
	return err == nil
})

// TODO consolidate sched_types.go
type runnerRef struct {
	refMu    sync.Mutex
	refCount uint // prevent unloading if > 0

	llama        llm.LlamaServer
	unloaded     func()
	pid          int
	loading      bool          // True only during initial load, then false forever
	unloading    bool          // Has to make room, so new requests wait for their turn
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
	numParallel  int
	numCtxAuto   bool
	minNumCtx    int    // least context it was loaded for, 0 if that wasn't automatic
	partialGPU   bool   // num_gpu kept part of it off the GPU, so it got that minimum
	leaveMore    uint64 // memory to leave free next time if it runs out, 0 if there's no more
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
	if runner.unloading {
		return "it has to make room for an earlier request"
	}

	// Don't reload runner if num_gpu=-1 was provided
	optsExisting := runner.Options.Runner
	optsNew := req.opts.Runner
	optsNew.NumCtx = effectiveContext(optsNew.NumCtx, runner.trainContext)
	if req.numCtxAuto {
		limited := !runner.numCtxAuto || runner.partialGPU && req.opts.NumGPU < 0
		if limited && (runner.trainContext == 0 || optsExisting.NumCtx < runner.trainContext) {
			return "an earlier request limited the context, and this one gets the most that fits"
		}
		if runner.minNumCtx > 0 && runner.minNumCtx < req.opts.NumCtx && optsExisting.NumCtx < optsNew.NumCtx {
			return "request has tools, which need a larger context"
		}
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

func (s *Scheduler) expireRunnersForRuntimeOOM(model *Model, err error) {
	if !llm.IsOutOfMemory(err) {
		return
	}

	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, runner := range s.loaded {
		runners = append(runners, runner)
	}
	alone := s.activeLoading == nil && len(runners) == 1
	s.loadedMu.Unlock()

	if len(runners) == 0 {
		return
	}
	if alone && runners[0].minNumCtx > 0 {
		s.leaveMoreFree(model, runners[0].leaveMore)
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
// on the given GPUs, or on any if none are given.
func (s *Scheduler) findRunnerToUnload(gpus ...ml.DeviceInfo) *runnerRef {
	s.loadedMu.Lock()
	runnerList := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		runnerList = append(runnerList, r)
	}
	s.loadedMu.Unlock()
	if len(gpus) > 0 {
		runnerList = slices.DeleteFunc(runnerList, func(r *runnerRef) bool {
			r.refMu.Lock()
			defer r.refMu.Unlock()
			return !slices.ContainsFunc(gpus, func(gpu ml.DeviceInfo) bool {
				return gpu.Integrated || slices.Contains(r.gpus, gpu.DeviceID)
			})
		})
	}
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
	runners := make([]llm.LlamaServer, 0, len(s.loaded)+1)
	if s.activeLoading != nil {
		slog.Debug("shutting down currently loading runner")
		runners = append(runners, s.activeLoading)
		s.activeLoading = nil
	}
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

	s.loadedMu.Lock()
	if runner, ok := s.loaded[modelKey]; ok {
		runners = append(runners, runner)
	} else if model != nil && model.Name != "" {
		for _, runner := range s.loaded {
			if m := runner.model.Load(); m != nil && m.Name == model.Name {
				runners = append(runners, runner)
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
func (s *Scheduler) loadedModels() []loadedModel {
	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		runners = append(runners, r)
	}
	s.loadedMu.Unlock()

	// refMu must not be acquired while holding loadedMu: the expiration path
	// locks them in the opposite order.
	models := make([]loadedModel, 0, len(runners))
	for _, r := range runners {
		r.refMu.Lock()
		m := r.model.Load()
		if m == nil {
			// Unloaded after the snapshot above was taken
			r.refMu.Unlock()
			continue
		}
		lm := loadedModel{
			model:     m,
			runner:    r.runner,
			size:      int64(r.totalSize),
			sizeVRAM:  int64(r.vramSize),
			expiresAt: r.expiresAt,
		}
		if r.llama != nil {
			lm.contextLength = r.llama.ContextLength()
			total, vram := r.llama.MemorySize()
			lm.size = int64(total)
			lm.sizeVRAM = int64(vram)
		}
		// The scheduler waits to set expiresAt, so a model that is still
		// loading may have the zero value. Estimate expiration from the
		// session duration instead.
		if lm.expiresAt.IsZero() {
			lm.expiresAt = time.Now().Add(r.sessionDuration)
		}
		r.refMu.Unlock()
		models = append(models, lm)
	}
	return models
}
