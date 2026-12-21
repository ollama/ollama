package server

import (
	"context"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

type runnerRef struct {
	// These fields belong exclusively to the event loop.
	refCount        uint
	sessionDuration time.Duration
	expiresAt       time.Time
	keepAliveAfter  uint64 // Only newer requests can supersede an explicit unload.
	unhealthy       bool

	// All other fields are immutable after the runner is published. Discovery,
	// placement and status workers may safely hold a reference across unloads.
	model        *Model
	modelKey     string
	llama        llm.LlamaServer
	id           uint64        // Scheduler-local ID of the request that loaded this runner.
	gpus         []ml.DeviceID // Recorded at time of provisioning
	discreteGPUs bool          // True if any device is a discrete GPU - used to skip VRAM recovery check for iGPUs
	runner       string
	vramSize     uint64
	totalSize    uint64

	numParallel  int
	numCtxAuto   bool
	numBatchAuto bool
	useMMapAuto  bool
	contextShift bool
	trainContext int
	*api.Options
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

func minimumRunnerContextLength(m *Model) int {
	if m.CheckCapabilities(model.CapabilityVision) == nil || len(m.ProjectorPaths) > 0 {
		// multimodal models require at least 2048 context
		return 2048
	}
	return 4
}

// reloadReason compares launch requirements. Health is checked separately
// while holding a temporary reference to the runner.
func (runner *runnerRef) reloadReason(req *LlmRequest) string {
	if runner.unhealthy {
		return "runner did not respond"
	}
	if runner.Options == nil {
		return "runner has no options"
	}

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
	// An automatic GPU count accepts the existing placement.
	if optsNew.NumGPU < 0 {
		optsExisting.NumGPU = -1
		optsNew.NumGPU = -1
	}

	if req.model.ModelPath != "" && resolveContextShift(req.shift, req.model) && !runner.contextShift {
		return "request needs context shift, which the loaded runner was launched without"
	}

	loaded := runner.model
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
	return ""
}

func (runner *runnerRef) LogValue() slog.Value {
	// A model key can contain a private path. Only expose the local ID.
	if runner == nil {
		return slog.Value{}
	}
	return slog.Uint64Value(runner.id)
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

// Models are read-only after resolution, so manifest checks can use this
// snapshot even after the runner has gone away.
func (s *Scheduler) loadedModelsForName(name model.Name, requestedRunner string) []*Model {
	var candidates []*Model
	s.do(func() {
		for _, r := range s.loaded {
			candidates = append(candidates, r.model)
		}
		if s.starting != nil {
			candidates = append(candidates, s.starting.request.model)
		}
	})
	var models []*Model
	for _, m := range candidates {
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

// loadedModel is a point-in-time snapshot for status reporting.
type loadedModel struct {
	model         *Model
	runner        string
	size          int64
	sizeVRAM      int64
	contextLength int
	expiresAt     time.Time
}

func (s *Scheduler) loadedModels() []loadedModel {
	var models []loadedModel
	var runners []*runnerRef
	s.do(func() {
		runners = s.runners()
		for _, r := range runners {
			expires := r.expiresAt
			if expires.IsZero() {
				expires = time.Now().Add(r.sessionDuration)
			}
			models = append(models, loadedModel{
				model: r.model, runner: r.runner, expiresAt: expires,
				size: int64(r.totalSize), sizeVRAM: int64(r.vramSize),
			})
		}
	})
	// MemorySize can contact an MLX subprocess. Do it outside the event loop.
	for i, r := range runners {
		if r.llama != nil {
			models[i].contextLength = r.llama.ContextLength()
			total, vram := r.llama.MemorySize()
			models[i].size = int64(total)
			models[i].sizeVRAM = int64(vram)
		}
	}
	return models
}
