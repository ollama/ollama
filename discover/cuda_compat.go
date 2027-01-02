package discover

import (
	"context"
	"encoding/json"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/ollama/ollama/ml"
)

const (
	cudaV12RuntimeMajor = 12

	minFatbinCompressionCUDARuntimeMinor  = 4
	minFatbinCompressionNVIDIADriverMajor = 550

	minPTXJITCUDARuntimeMinor  = 8
	minPTXJITNVIDIADriverMajor = 570
)

type cudaBuild struct {
	Major         int      `json:"major"`
	Minor         int      `json:"minor"`
	Architectures []string `json:"architectures"`
}

func readCUDABuild(libDirs []string) cudaBuild {
	// The last directory contains the backend being probed.
	if len(libDirs) > 0 {
		data, err := os.ReadFile(filepath.Join(libDirs[len(libDirs)-1], "cuda.json"))
		var build cudaBuild
		if err == nil && json.Unmarshal(data, &build) == nil && build.Major > 0 {
			return build
		}
	}

	// Older installations only have the runtime library and directory names, so
	// Minor may be cudaRuntimeMinorUnknown.
	major, minor, _ := cudaRuntimeVersion(libDirs)
	return cudaBuild{Major: major, Minor: minor}
}

// minorAtLeast treats an unknown minor version as new enough. Guessing low would
// skip the driver floors and let llama-server abort while JITing PTX for a
// driver that can't consume it.
func (b cudaBuild) minorAtLeast(minor int) bool {
	return b.Minor == cudaRuntimeMinorUnknown || b.Minor >= minor
}

func (b cudaBuild) needsJIT(dev ml.DeviceInfo) bool {
	if len(b.Architectures) == 0 {
		// Older builds may only have PTX for Maxwell and Pascal.
		return dev.ComputeMajor > 0 && dev.ComputeMajor < 7
	}
	arch := strconv.Itoa(dev.ComputeMajor*10 + dev.ComputeMinor)
	// An unsuffixed architecture includes both machine code and PTX.
	return slices.Contains(b.Architectures, arch+"-virtual") &&
		!slices.Contains(b.Architectures, arch+"-real") && !slices.Contains(b.Architectures, arch)
}

func filterOldCUDADriver(_ context.Context, devices []ml.DeviceInfo) []ml.DeviceInfo {
	i := slices.IndexFunc(devices, func(dev ml.DeviceInfo) bool { return dev.Library == "CUDA" })
	if i < 0 {
		return devices
	}

	driver := nvidiaDriverMajorFromDevices(devices)
	if driver == 0 {
		slog.Warn("could not verify NVIDIA driver compatibility for CUDA")
		return devices
	}

	if driver >= minPTXJITNVIDIADriverMajor {
		return devices
	}

	// Each discovery pass probes one backend, which can be a custom build.
	build := readCUDABuild(devices[i].LibraryPath)
	if build.Major != cudaV12RuntimeMajor || !build.minorAtLeast(minFatbinCompressionCUDARuntimeMinor) {
		return devices
	}

	filtered := devices[:0]
	for _, dev := range devices {
		if dev.Library != "CUDA" {
			filtered = append(filtered, dev)
			continue
		}
		if driver < minFatbinCompressionNVIDIADriverMajor {
			slog.Warn("NVIDIA driver too old",
				"device", dev.Description, "compute", dev.Compute(), "driver", driver, "required_driver", "550 or newer")
			continue
		}
		if build.minorAtLeast(minPTXJITCUDARuntimeMinor) && build.needsJIT(dev) {
			slog.Warn("NVIDIA driver too old",
				"device", dev.Description, "compute", dev.Compute(), "driver", driver, "required_driver", "570 or newer")
			continue
		}
		filtered = append(filtered, dev)
	}
	return filtered
}

func nvidiaDriverMajorFromDevices(devices []ml.DeviceInfo) int {
	for _, dev := range devices {
		if dev.Library == "CUDA" && dev.NVIDIADriverMajor > 0 {
			return dev.NVIDIADriverMajor
		}
	}
	return 0
}
