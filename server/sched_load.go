package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
)

var errRetryLoad = errors.New("retry load after out of memory")

// Backend errors can contain arbitrary input or generated text. Only log
// fixed categories, while returning the original error to the caller.
func loadFailureReason(err error) string {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	case errors.Is(err, context.Canceled):
		return "canceled"
	case errors.Is(err, gguf.ErrUnsupported):
		return "unsupported"
	case llm.IsOutOfMemory(err):
		return "load_oom"
	default:
		return "backend"
	}
}

func runnerParallelism(m *Model, completion bool) int {
	// MLX handles its own batching, including non-generation requests.
	if !completion && !m.IsMLX() {
		return 1
	}
	return max(int(envconfig.NumParallel()), 1)
}

// load owns the candidate process until it is ready. Every unsuccessful
// attempt closes its own candidate, including a deferred MLX full-fit load.
func (s *Scheduler) load(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, residents []*runnerRef) (*runnerRef, error) {
	completion := req.model.CheckCapabilities(model.CapabilityCompletion) == nil
	numParallel := runnerParallelism(req.model, completion)
	requireFull := len(residents) > 0
	var llama llm.LlamaServer
	var f *gguf.Model
	var err error
	loadGpus := gpus
	var launchOpts api.Options

	if req.model.IsMLX() {
		llama, err = mlxrunner.NewClient(req.model.ShortName, req.opts.NumCtx, req.numCtxAuto)
	} else {
		f, err = llm.LoadModel(req.model.ModelPath, 1024, req.model.ModelShardPaths...)
		if err != nil {
			return nil, err
		}
		loadGpus, launchOpts, err = req.llamaServerPlacement(systemInfo, gpus, residents, f, completion, numParallel)
		if err != nil {
			return nil, err
		}
		if err := req.ctx.Err(); err != nil {
			return nil, err
		}
		config := llamaServerConfigForModel(req.model)
		config.ContextShift = launchContextShift(req.shift, req.model)
		llama, err = s.newServerFn(systemInfo, loadGpus, req.model.ModelPath, f, req.model.AdapterPaths, req.model.ProjectorPaths, launchOpts, numParallel, config)
		if err != nil && (errors.Is(err, gguf.ErrUnsupported) || strings.Contains(err.Error(), "failed to load model")) {
			err = fmt.Errorf("%w: this model may be incompatible with your version of Ollama. If you previously pulled this model, try updating it by running `ollama pull %s`", err, req.model.ShortName)
		}
	}
	if err != nil {
		return nil, err
	}
	s.pruneCache()
	logLoadMemory(systemInfo, loadGpus)
	gpuIDs, err := llama.Load(req.ctx, systemInfo, loadGpus, requireFull)
	if err != nil {
		llama.Close()
		if !req.oomRetryAttempted && llm.IsOutOfMemory(err) {
			if f != nil && req.reduceAutoNumCtxForLoadOOM(f, numParallel, completion, systemInfo, loadGpus, launchOpts) {
				return nil, errRetryLoad
			}
			if requireFull {
				return nil, errRetryLoad
			}
		}
		return nil, err
	}
	// llama.cpp already waits for readiness inside Load. MLX starts
	// asynchronously, so wait for it before publishing the runner.
	if !llm.IsLlamaCPP(llama) {
		if req.onLoad != nil {
			req.onLoad()
		}
		if err := llama.WaitUntilRunning(req.ctx); err != nil {
			llama.Close()
			return nil, err
		}
	}
	logTemplateSelection(req.model)
	discreteGPUs := slices.ContainsFunc(loadGpus, func(g ml.DeviceInfo) bool {
		return !g.Integrated && slices.Contains(gpuIDs, g.DeviceID)
	})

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
	opts := req.opts
	return &runnerRef{
		numParallel:  numParallel,
		llama:        llama,
		Options:      &opts,
		gpus:         gpuIDs,
		discreteGPUs: discreteGPUs,
		runner:       runnerName,
		totalSize:    totalSize,
		vramSize:     vramSize,
		numCtxAuto:   req.numCtxAuto,
		numBatchAuto: req.numBatchAuto,
		useMMapAuto:  req.useMMapAuto,
		contextShift: req.model.ModelPath != "" && launchContextShift(req.shift, req.model),
		trainContext: trainContext,
	}, nil
}

func logLoadMemory(sys ml.SystemInfo, gpus []ml.DeviceInfo) {
	slog.Info("system memory", "total", format.HumanBytes2(sys.TotalMemory),
		"free", format.HumanBytes2(sys.FreeMemory), "free_swap", format.HumanBytes2(sys.FreeSwap))
	overhead := envconfig.GpuOverhead()
	for i, gpu := range gpus {
		reserved := overhead + gpu.MinimumMemory()
		available := gpu.FreeMemory - min(gpu.FreeMemory, reserved)
		slog.Info("gpu memory", "index", i, "library", gpu.Library,
			"available", format.HumanBytes2(available), "free", format.HumanBytes2(gpu.FreeMemory),
			"minimum", format.HumanBytes2(gpu.MinimumMemory()), "overhead", format.HumanBytes2(overhead))
	}
}

func discoveryRunners(rs []*runnerRef) []ml.FilteredRunnerDiscovery {
	runners := make([]ml.FilteredRunnerDiscovery, len(rs))
	for i, r := range rs {
		runners[i] = r
	}
	return runners
}

// Establish the baseline before closing the process. Recovery must observe
// the remaining devices without querying the runner we just terminated.
func (s *Scheduler) closeRunner(ctx context.Context, r *runnerRef, residents []*runnerRef) (uint64, bool) {
	check := r.discreteGPUs && len(r.gpus) > 0 && !(len(r.gpus) == 1 && r.gpus[0].Library == "Metal")
	var before uint64
	if check {
		before = r.freeVRAM(s.getGpuFn(ctx, discoveryRunners(residents)))
	}
	if err := r.llama.Close(); err != nil {
		slog.Warn("scheduler", "event", "close_failed", "runner_id", r.id)
	}
	return before, check && ctx.Err() == nil
}

func (s *Scheduler) waitForVRAMRecovery(ctx context.Context, r *runnerRef, before uint64, residents []*runnerRef) {
	runners := discoveryRunners(residents)
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			slog.Debug("scheduler", "event", "vram_wait_ended", "runner_id", r.id, "timeout", ctx.Err() == context.DeadlineExceeded)
			return
		case <-ticker.C:
			now := r.freeVRAM(s.getGpuFn(ctx, runners))
			if now > before && float64(now-before) > float64(r.vramSize)*0.75 {
				return
			}
		}
	}
}

// A change on an unrelated device cannot signal this runner's recovery.
func (r *runnerRef) freeVRAM(gpus []ml.DeviceInfo) uint64 {
	var free uint64
	for _, gpu := range gpus {
		if slices.Contains(r.gpus, gpu.DeviceID) || (len(gpus) == 1 && gpu.DeviceID == (ml.DeviceID{})) {
			free += gpu.FreeMemory
		}
	}
	return free
}
