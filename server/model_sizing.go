package server

import (
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
)

// Windows are ordered by preference. Budgets cover a nearly full prompt,
// including prefill, and assume one sequence. Each card must fit independently.
type runWindow struct {
	contextK int
	giB      float64
}

type runProfile struct {
	model       string
	hostGiB     int
	minContextK int // Smaller windows are only used if memory drops after selection.
	windows     []runWindow
}

// Single-card 9B and larger thresholds are extrapolated from ROCm runs.
// Keep the quantizations fixed: bare tags can select a different runner.
var discrete48GiBProfiles = []runProfile{
	{"qwen4:35b-a3b-q4_K_M", 19, 256, []runWindow{{256, 30}, {128, 26.25}, {64, 24.25}, {32, 23.25}}},
}

var discreteProfiles = []runProfile{
	{"qwen3.5:35b-a3b-q4_K_M", 21, 128, []runWindow{{256, 27}, {128, 24.5}, {64, 23}, {32, 22}}},
	{"gemma4:26b-a4b-it-mtp-q4_K_M", 17, 64, []runWindow{{64, 21.25}, {32, 19.75}}},
	{"qwen3.5:9b-q4_K_M", 6, 64, []runWindow{{256, 16}, {128, 12}, {64, 9.25}, {32, 7.75}}},
}

var cudaProfiles = []runProfile{
	{"gemma4:e4b-it-q4_K_M", 6, 64, []runWindow{{128, 6.75}, {64, 5.75}, {32, 5}}},
	{"gemma4:e2b-it-q4_K_M", 4, 32, []runWindow{{64, 3.75}, {32, 3.5}}},
}

var radeonProfiles = []runProfile{
	{"gemma4:e4b-it-q4_K_M", 6, 64, []runWindow{{64, 6.75}, {32, 6.25}}},
	{"gemma4:e2b-it-q4_K_M", 4, 32, []runWindow{{64, 4.5}, {32, 4}}},
}

// The two-card measurements used hybrid placement and substantial host RAM.
var dual3060Profiles = []runProfile{
	{"qwen3.5:35b-a3b-q4_K_M", 21, 128, []runWindow{{256, 11}}},
}

var metalMLXProfiles = []runProfile{
	{"qwen4:35b-a3b-nvfp4", 0, 256, []runWindow{{256, 48}, {128, 39}, {64, 34}, {32, 32}}},
	{"qwen3.5:35b-a3b-nvfp4", 0, 128, []runWindow{{128, 29}, {64, 26}, {32, 24}}},
}

var metalGGUFProfiles = []runProfile{
	{"qwen4:35b-a3b-q4_K_M", 0, 256, []runWindow{{256, 35}, {128, 29}, {64, 26}, {32, 24}}},
	{"qwen3.5:9b-q4_K_M", 0, 64, []runWindow{{256, 20}, {128, 14}, {64, 10}, {32, 8}}},
	{"gemma4:e2b-it-q4_K_M", 0, 16, []runWindow{{32, 3.5}, {16, 3}}},
}

type runSizing struct {
	api.LocalModelRecommendation
	profile runProfile
	library string
	cards   int
	mlx     bool
}

func (s *runSizing) recommendation() *api.LocalModelRecommendation {
	if s == nil {
		return nil
	}
	return &s.LocalModelRecommendation
}

func (s *runSizing) matches(m *Model) bool {
	if s == nil || m.Config.RemoteHost != "" || m.Config.RemoteModel != "" || !strings.EqualFold(m.ShortName, s.Model) {
		return false
	}
	if s.mlx {
		return m.IsMLX()
	}
	return m.isGGUF()
}

func (p runProfile) window(device, host float64, ceiling int) int {
	if host >= float64(p.hostGiB) {
		for _, w := range p.windows {
			if w.contextK<<10 <= ceiling && w.giB <= device {
				return w.contextK << 10
			}
		}
	}
	return 0
}

func runMemoryBudget(gpus []ml.DeviceInfo, system ml.SystemInfo) (device, host float64) {
	host = float64(min(system.TotalMemory, system.FreeMemory)) / format.GibiByte
	reserve := envconfig.GpuOverhead()
	for i, gpu := range gpus {
		free := min(gpu.TotalMemory, gpu.FreeMemory)
		if gpu.Integrated {
			free = min(free, system.FreeMemory, system.TotalMemory)
		}
		if free <= reserve || free-reserve <= gpu.MinimumMemory() {
			return 0, 0
		}
		available := float64(free-reserve-gpu.MinimumMemory()) / format.GibiByte
		if i == 0 || available < device {
			device = available
		}
	}
	return device, host
}

func sizeRunModel(gpus []ml.DeviceInfo, system ml.SystemInfo, mlx bool) *runSizing {
	if len(gpus) == 0 || envconfig.NumParallel() > 1 || envconfig.ContextLength() != 0 {
		return nil
	}
	device, host := runMemoryBudget(gpus, system)
	library := gpus[0].Library
	pick := func(profiles []runProfile, useMLX bool) *runSizing {
		for _, p := range profiles {
			window := p.window(device, host, 256<<10)
			if window >= p.minContextK<<10 {
				return &runSizing{
					LocalModelRecommendation: api.LocalModelRecommendation{Model: p.model, ContextLength: window},
					profile:                  p,
					library:                  library,
					cards:                    len(gpus),
					mlx:                      useMLX,
				}
			}
		}
		return nil
	}
	if len(gpus) == 2 {
		for _, gpu := range gpus {
			if gpu.Library != "CUDA" || gpu.Integrated || !strings.Contains(gpu.Name+" "+gpu.Description, "RTX 3060") {
				return nil
			}
		}
		return pick(dual3060Profiles, false)
	}
	if len(gpus) != 1 {
		return nil
	}
	if library == "Metal" && gpus[0].Integrated {
		// Leave at least a quarter of unified memory for the OS and other apps.
		device = min(device, 0.75*float64(system.TotalMemory)/format.GibiByte)
		if mlx {
			if rec := pick(metalMLXProfiles, true); rec != nil {
				return rec
			}
		}
		return pick(metalGGUFProfiles, false)
	}
	if gpus[0].Integrated || (library != "CUDA" && library != "ROCm") {
		return nil
	}
	// Drivers can report slightly less than 48 GiB. The window still depends on free memory.
	if gpus[0].TotalMemory > 47*format.GibiByte {
		if rec := pick(discrete48GiBProfiles, false); rec != nil {
			return rec
		}
	}
	if rec := pick(discreteProfiles, false); rec != nil {
		return rec
	}
	if library == "CUDA" {
		return pick(cudaProfiles, false)
	}
	return pick(radeonProfiles, false)
}

func (s *runSizing) loadContext(gpus []ml.DeviceInfo, system ml.SystemInfo) int {
	if len(gpus) != s.cards {
		return 4096
	}
	for _, gpu := range gpus {
		if gpu.Library != s.library || gpu.Integrated != (s.library == "Metal") {
			return 4096
		}
	}
	device, host := runMemoryBudget(gpus, system)
	return max(4096, s.profile.window(device, host, s.ContextLength))
}
