package mlxrunner

import (
	"encoding/json"
	"log/slog"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

func useUncachedMetalWeightReads(weights int64) bool {
	if !mlx.MetalIsAvailable() {
		return false
	}
	limit, _ := mlx.MaxRecommendedWorkingSetSize()
	var memory discover.MemoryHeadroom
	if monitor, err := discover.NewMemoryMonitor(); err == nil {
		defer monitor.Close()
		memory, _ = monitor.Read()
	}
	uncached := shouldUseUncachedWeightReads(weights, int64(limit), memory)
	slog.Debug("MLX Metal weight loading", "uncached", uncached, "weights", weights, "working_set", limit,
		"available_ram", memory.AvailableRAM, "pressure", memory.Pressure)
	return uncached
}

func shouldUseUncachedWeightReads(weights, metalLimit int64, memory discover.MemoryHeadroom) bool {
	if weights <= 0 || metalLimit <= 0 && memory.RAMLimit <= 0 {
		return false
	}
	budget := metalLimit
	if memory.RAMLimit > 0 {
		budget = max(0, memory.AvailableRAM)
		if metalLimit > 0 {
			budget = min(budget, metalLimit)
		}
		if memory.Pressure >= discover.PressureElevated && memory.FreeMemoryAboveTarget != nil {
			budget = min(budget, max(0, *memory.FreeMemoryAboveTarget))
		}
	}
	// The same weights may occupy both the file cache and MLX buffers
	// during startup. Avoid caching the read if two copies may exceed the budget.
	return weights > budget/2
}

// modelGPUBytes excludes tensor layers the model will read from host storage,
// and counts the host memory that serves them.
// The selection uses each model's loader rules so a GPU-resident fallback is
// still counted in the admission estimate.
func modelGPUBytes(m *manifest.Manifest) (uint64, error) {
	var total uint64
	for _, layer := range m.TensorLayers() {
		total += uint64(layer.Size)
	}
	if _, ok := m.ConfigLayer("config.json"); !ok {
		return total, nil
	}
	var config struct {
		Architectures []string `json:"architectures"`
	}
	data, err := m.ReadConfig("config.json")
	if err == nil {
		_ = json.Unmarshal(data, &config)
	}
	// Unknown or unreadable configs use the conservative all-GPU estimate.
	if len(config.Architectures) != 1 {
		return total, nil
	}
	selectHostTensors, ok := model.HostBackedTensorSelector(config.Architectures[0])
	if !ok {
		return total, nil
	}
	root, err := model.OpenManifest(m)
	if err != nil {
		return 0, err
	}
	names, cacheBytes, err := selectHostTensors(root)
	if err != nil {
		return 0, err
	}
	hostBacked := make(map[string]bool, len(names))
	for _, name := range names {
		hostBacked[name] = true
	}
	resident := cacheBytes
	for _, layer := range m.TensorLayers() {
		if !hostBacked[layer.Name] {
			resident += uint64(layer.Size)
		}
	}
	return resident, nil
}
