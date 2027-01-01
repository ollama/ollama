package discover

import (
	"context"
	"log/slog"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/ml"
)

type bootstrapCandidate struct {
	dir     string
	dirs    []string
	backend string
}

type (
	probeDevicesFunc     func(firstAttemptCtx, retryParentCtx context.Context, timeout time.Duration, ollamaLibDirs []string, extraEnvs map[string]string) ([]ml.DeviceInfo, error)
	validationResultFunc func([]ml.DeviceInfo) bool
)

func bootstrapCandidates(libDirs map[string]struct{}, requested, jetpack string) []bootstrapCandidate {
	candidates := make([]bootstrapCandidate, 0, len(libDirs))
	for dir := range libDirs {
		candidate := bootstrapCandidate{dir: dir}
		if dir != "" {
			if requested != "" && !strings.HasPrefix(requested, "mlx_") && filepath.Base(dir) != requested {
				slog.Debug("skipping available library at user's request", "requested", requested, "libDir", dir)
				continue
			} else if jetpack != "" && filepath.Base(dir) != "cuda_"+jetpack {
				continue
			} else if jetpack == "" && strings.Contains(filepath.Base(dir), "cuda_jetpack") {
				slog.Debug("jetpack not detected (set JETSON_JETPACK or OLLAMA_LLM_LIBRARY to override), skipping", "libDir", dir)
				continue
			} else if !envconfig.EnableVulkan(true) && strings.Contains(filepath.Base(dir), "vulkan") {
				continue
			}
			candidate.dirs = []string{ml.LibOllamaPath, dir}
			candidate.backend = filepath.Base(dir)
		} else {
			candidate.dirs = []string{ml.LibOllamaPath}
		}
		candidates = append(candidates, candidate)
	}
	return candidates
}

func bootstrapTimeoutFor(goos string) time.Duration {
	if goos == "windows" {
		// On Windows with Defender enabled, AV scanning of the DLLs
		// takes place sequentially and this can significantly increase
		// the time it takes to do the initial discovery pass.
		// Subsequent loads will be faster as the scan results are cached.
		return 90 * time.Second
	}
	// Typically bootstrapping takes < 1s, but on some systems, with devices
	// in low power/idle mode, initialization can take multiple seconds. We
	// set a longer timeout just for bootstrap discovery to reduce the chance
	// of giving up too quickly.
	return 30 * time.Second
}

func probeBootstrapCandidate(
	ctx context.Context,
	candidate bootstrapCandidate,
	extraEnvs map[string]string,
	timeout time.Duration,
	probe probeDevicesFunc,
) ([]ml.DeviceInfo, error) {
	ctx1stPass, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	discovered, err := probe(ctx1stPass, ctx, timeout, candidate.dirs, extraEnvs)
	if filepath.Base(candidate.dirs[len(candidate.dirs)-1]) == "cuda_v12" {
		discovered = filterOldCUDADriver(ctx, discovered)
	}
	return discovered, err
}

func discoverBootstrapDevices(
	ctx context.Context,
	platform backendCachePlatform,
	candidates []bootstrapCandidate,
	probe probeDevicesFunc,
) []ml.DeviceInfo {
	if devices, ok := tryCachedBootstrapDevices(ctx, platform, candidates, probe); ok {
		return devices
	}

	// A hint is only safe to save when every CUDA probe completed. A failed or
	// timed out probe can return no devices, which is indistinguishable from a
	// backend that found no GPU and could cache an older backend by mistake.
	var cudaProbeFailed atomic.Bool
	trackedProbe := func(firstAttemptCtx, retryParentCtx context.Context, timeout time.Duration, ollamaLibDirs []string, extraEnvs map[string]string) ([]ml.DeviceInfo, error) {
		discovered, err := probe(firstAttemptCtx, retryParentCtx, timeout, ollamaLibDirs, extraEnvs)
		if err != nil && len(ollamaLibDirs) > 0 && validBackendName(filepath.Base(ollamaLibDirs[len(ollamaLibDirs)-1])) {
			cudaProbeFailed.Store(true)
		}
		return discovered, err
	}

	// For our initial discovery pass, we gather all the known GPUs through
	// all the libraries that were detected. This pass may include GPUs that
	// are enumerated, but not actually supported.
	// We run this in serial to avoid potentially initializing a GPU multiple
	// times concurrently leading to memory contention.
	timeout := bootstrapTimeoutFor(platform.goos)
	var discovered []ml.DeviceInfo
	for _, candidate := range candidates {
		candidateDevices, err := probeBootstrapCandidate(ctx, candidate, nil, timeout, trackedProbe)
		if err != nil {
			slog.Debug("bootstrap GPU discovery probe failed", "backend", candidate.backend, "error", err)
		}
		discovered = append(discovered, candidateDevices...)
	}

	devices := finalizeBootstrapDevices(ctx, discovered, trackedProbe, nil)
	if !cudaProbeFailed.Load() {
		saveBackendHintBestEffort(platform, candidates, devices)
	}
	return devices
}

func finalizeBootstrapDevices(ctx context.Context, firstPass []ml.DeviceInfo, probe probeDevicesFunc, validate validationResultFunc) []ml.DeviceInfo {
	devices := filterIntegratedGPUs(firstPass)

	// In the second pass, we more deeply initialize the GPUs to weed out devices that
	// aren't supported by a given library. We run this phase in parallel to speed up discovery.
	// Only devices that need verification are included in this pass.
	slog.Debug("evaluating which, if any, devices to filter out", "initial_count", len(devices))
	ctx2ndPass, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	var wg sync.WaitGroup
	needsDelete := make([]bool, len(devices))
	supportedMu := sync.Mutex{}
	supported := make(map[string]map[string]map[string]int) // [Library][libDir][ID] = pre-deletion devices index
	for i := range devices {
		libDir := devices[i].LibraryPath[len(devices[i].LibraryPath)-1]
		if !devices[i].NeedsInitValidation() {
			// No need to validate, add to the supported map
			supportedMu.Lock()
			if _, ok := supported[devices[i].Library]; !ok {
				supported[devices[i].Library] = make(map[string]map[string]int)
			}
			if _, ok := supported[devices[i].Library][libDir]; !ok {
				supported[devices[i].Library][libDir] = make(map[string]int)
			}
			supported[devices[i].Library][libDir][devices[i].ID] = i
			supportedMu.Unlock()
			continue
		}
		slog.Debug("verifying if device is supported", "library", libDir, "description", devices[i].Description, "compute", devices[i].Compute(), "id", devices[i].ID, "pci_id", devices[i].PCIID)
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			extraEnvs := ml.GetDevicesEnv(devices[i : i+1])
			devices[i].AddInitValidation(extraEnvs)
			validated, probeErr := probe(ctx2ndPass, ctx, 30*time.Second, devices[i].LibraryPath, extraEnvs)
			if probeErr != nil {
				slog.Debug("device validation probe failed",
					"id", devices[i].ID,
					"libdir", devices[i].LibraryPath[len(devices[i].LibraryPath)-1],
					"library", devices[i].Library,
					"error", probeErr,
				)
			}
			if probeErr != nil || len(validated) == 0 || (validate != nil && !validate(validated)) {
				slog.Debug("filtering device which didn't fully initialize",
					"id", devices[i].ID,
					"libdir", devices[i].LibraryPath[len(devices[i].LibraryPath)-1],
					"pci_id", devices[i].PCIID,
					"library", devices[i].Library,
				)
				needsDelete[i] = true
			} else {
				supportedMu.Lock()
				if _, ok := supported[devices[i].Library]; !ok {
					supported[devices[i].Library] = make(map[string]map[string]int)
				}
				if _, ok := supported[devices[i].Library][libDir]; !ok {
					supported[devices[i].Library][libDir] = make(map[string]int)
				}
				supported[devices[i].Library][libDir][devices[i].ID] = i
				supportedMu.Unlock()
			}
		}(i)
	}
	wg.Wait()
	logutil.Trace("supported GPU library combinations before filtering", "supported", supported)

	// Mark for deletion any overlaps - favoring the library version that can cover all GPUs if possible
	filterOverlapByLibrary(supported, needsDelete)

	// Any Libraries that utilize numeric IDs need adjusting based on any possible filtering taking place
	postFilteredID := map[string]int{}
	for i := 0; i < len(needsDelete); i++ {
		if needsDelete[i] {
			logutil.Trace("removing unsupported or overlapping GPU combination", "libDir", devices[i].LibraryPath[len(devices[i].LibraryPath)-1], "description", devices[i].Description, "compute", devices[i].Compute(), "pci_id", devices[i].PCIID)
			devices = append(devices[:i], devices[i+1:]...)
			needsDelete = append(needsDelete[:i], needsDelete[i+1:]...)
			i--
		} else {
			if _, ok := postFilteredID[devices[i].Library]; !ok {
				postFilteredID[devices[i].Library] = 0
			}
			if _, err := strconv.Atoi(devices[i].ID); err == nil {
				// Replace the numeric ID with the post-filtered IDs
				slog.Debug("adjusting filtering IDs", "FilterID", devices[i].ID, "new_ID", strconv.Itoa(postFilteredID[devices[i].Library]))
				devices[i].FilterID = devices[i].ID
				devices[i].ID = strconv.Itoa(postFilteredID[devices[i].Library])
			}
			remapFilterIDForUserVisibleDevices(&devices[i])
			postFilteredID[devices[i].Library]++
		}
	}

	// Now filter out any overlap with different libraries (favor CUDA/HIP over others)
	for i := 0; i < len(devices); i++ {
		for j := i + 1; j < len(devices); j++ {
			switch devices[i].Compare(devices[j]) {
			case ml.SameBackendDevice:
				devices = append(devices[:j], devices[j+1:]...)
				j--
				continue
			case ml.DuplicateDevice:
				var droppedDevice ml.DeviceInfo
				if devices[i].PreferredLibrary(devices[j]) {
					droppedDevice = devices[j]
				} else {
					droppedDevice = devices[i]
					devices[i] = devices[j]
				}
				devices = append(devices[:j], devices[j+1:]...)
				j--

				typeStr := "discrete"
				if droppedDevice.Integrated {
					typeStr = "iGPU"
				}
				slog.Debug("dropping duplicate device",
					"id", droppedDevice.ID,
					"library", droppedDevice.Library,
					"compute", droppedDevice.Compute(),
					"name", droppedDevice.Name,
					"description", droppedDevice.Description,
					"libdirs", strings.Join(droppedDevice.LibraryPath, ","),
					"driver", droppedDevice.Driver(),
					"pci_id", droppedDevice.PCIID,
					"type", typeStr,
					"total", format.HumanBytes2(droppedDevice.TotalMemory),
					"available", format.HumanBytes2(droppedDevice.FreeMemory),
				)
				continue
			}
		}
	}

	return devices
}
