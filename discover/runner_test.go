package discover

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func TestFilterOverlapByLibrary(t *testing.T) {
	type testcase struct {
		name string
		inp  map[string]map[string]map[string]int
		exp  []bool
	}
	for _, tc := range []testcase{
		{
			name: "empty",
			inp:  map[string]map[string]map[string]int{},
			exp:  []bool{}, // needs deletion
		},
		{
			name: "single no overlap",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
				},
			},
			exp: []bool{false},
		},
		{
			name: "100% overlap pick 2nd",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 2,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 3,
					},
				},
			},
			exp: []bool{true, true, false, false},
		},
		{
			name: "100% overlap pick 1st",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 2,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 3,
					},
				},
			},
			exp: []bool{false, false, true, true},
		},
		{
			name: "partial overlap pick older",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
					"cuda_v12": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 1,
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 2,
					},
				},
			},
			exp: []bool{true, false, false},
		},
		{
			name: "no overlap",
			inp: map[string]map[string]map[string]int{
				"CUDA": {
					"cuda_v13": {
						"GPU-d7b00605-c0c8-152d-529d-e03726d5dc52": 0,
					},
					"cuda_v12": {
						"GPU-cd6c3216-03d2-a8eb-8235-2ffbf571712e": 1,
					},
				},
			},
			exp: []bool{false, false},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			needsDelete := make([]bool, len(tc.exp))
			filterOverlapByLibrary(tc.inp, needsDelete)
			for i, exp := range tc.exp {
				if needsDelete[i] != exp {
					t.Fatalf("expected: %v\ngot: %v", tc.exp, needsDelete)
				}
			}
		})
	}
}

func TestRecordPersistentRunnerEnv(t *testing.T) {
	devices := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "Metal", ID: "0"}},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"}},
	}

	recordPersistentRunnerEnv(devices, map[string]string{
		"GGML_METAL_TENSOR_DISABLE": "1",
		"CUDA_VISIBLE_DEVICES":      "1",
	})

	if got := devices[0].RunnerEnvOverrides["GGML_METAL_TENSOR_DISABLE"]; got != "1" {
		t.Fatalf("Metal RunnerEnvOverrides = %q, want %q", got, "1")
	}

	if _, ok := devices[0].RunnerEnvOverrides["CUDA_VISIBLE_DEVICES"]; ok {
		t.Fatal("unexpected CUDA_VISIBLE_DEVICES in Metal RunnerEnvOverrides")
	}

	if devices[1].RunnerEnvOverrides != nil {
		t.Fatalf("unexpected RunnerEnvOverrides recorded for non-Metal device: %#v", devices[1].RunnerEnvOverrides)
	}
}

func TestFilterIntegratedGPUs(t *testing.T) {
	devices := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, Description: "NVIDIA integrated", Integrated: true},
		{DeviceID: ml.DeviceID{Library: "Metal", ID: "0"}, Description: "Apple GPU", Integrated: true},
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"}, Description: "AMD Radeon(TM) Graphics", Integrated: true},
		{DeviceID: ml.DeviceID{Library: "ROCm", ID: "0"}, Description: "AMD Radeon 780M", Integrated: true, GFXTarget: "gfx1103"},
		{DeviceID: ml.DeviceID{Library: "ROCm", ID: "1"}, Description: "AMD Radeon 8060S Graphics", Integrated: true, GFXTarget: "gfx1151"},
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "1"}, Description: "AMD Radeon RX 6800"},
	}

	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		t.Setenv("OLLAMA_IGPU_ENABLE", "false")
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{
			{Library: "CUDA", ID: "0"},
			{Library: "Metal", ID: "0"},
			{Library: "Vulkan", ID: "0"},
			{Library: "ROCm", ID: "0"},
			{Library: "ROCm", ID: "1"},
			{Library: "Vulkan", ID: "1"},
		}
		assertDeviceIDs(t, got, want)
		return
	}

	t.Run("auto admits only allowlisted integrated GPUs", func(t *testing.T) {
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{
			{Library: "CUDA", ID: "0"},
			{Library: "ROCm", ID: "1"},
			{Library: "Vulkan", ID: "1"},
		}
		assertDeviceIDs(t, got, want)
	})

	t.Run("explicit true admits all integrated GPUs", func(t *testing.T) {
		t.Setenv("OLLAMA_IGPU_ENABLE", "true")
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{
			{Library: "CUDA", ID: "0"},
			{Library: "Metal", ID: "0"},
			{Library: "Vulkan", ID: "0"},
			{Library: "ROCm", ID: "0"},
			{Library: "ROCm", ID: "1"},
			{Library: "Vulkan", ID: "1"},
		}
		assertDeviceIDs(t, got, want)
	})

	t.Run("explicit false drops integrated GPUs", func(t *testing.T) {
		t.Setenv("OLLAMA_IGPU_ENABLE", "false")
		got := filterIntegratedGPUs(append([]ml.DeviceInfo{}, devices...))
		want := []ml.DeviceID{{Library: "Vulkan", ID: "1"}}
		assertDeviceIDs(t, got, want)
	})
}

func assertDeviceIDs(t *testing.T, got []ml.DeviceInfo, want []ml.DeviceID) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d devices, want %d: %#v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].DeviceID != want[i] {
			t.Fatalf("device %d = %#v, want %#v", i, got[i].DeviceID, want[i])
		}
	}
}

func TestRemapFilterIDForUserVisibleDevices(t *testing.T) {
	tests := []struct {
		name       string
		env        map[string]string
		device     ml.DeviceInfo
		wantID     string
		wantFilter string
	}{
		{
			name: "cuda numeric parent filter",
			env:  map[string]string{"CUDA_VISIBLE_DEVICES": "1"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				FilterID: "0",
			},
			wantID:     "0",
			wantFilter: "1",
		},
		{
			name: "cuda uuid parent filter",
			env:  map[string]string{"CUDA_VISIBLE_DEVICES": "GPU-f3a94ab8-b31d-61ff-9fbb-ce91ac1cdd95"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				FilterID: "0",
			},
			wantID:     "0",
			wantFilter: "GPU-f3a94ab8-b31d-61ff-9fbb-ce91ac1cdd95",
		},
		{
			name: "rocm hip parent filter",
			env:  map[string]string{"HIP_VISIBLE_DEVICES": "2,0"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "ROCm", ID: "1"},
				FilterID: "1",
			},
			wantID:     "1",
			wantFilter: "0",
		},
		{
			name: "vulkan parent filter",
			env:  map[string]string{"GGML_VK_VISIBLE_DEVICES": "1"},
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"},
				FilterID: "0",
			},
			wantID:     "0",
			wantFilter: "1",
		},
		{
			name: "no parent filter keeps internal filter id",
			device: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				FilterID: "3",
			},
			wantID:     "0",
			wantFilter: "3",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for key, value := range tt.env {
				t.Setenv(key, value)
			}

			remapFilterIDForUserVisibleDevices(&tt.device)

			if tt.device.ID != tt.wantID {
				t.Fatalf("ID = %q, want %q", tt.device.ID, tt.wantID)
			}
			if tt.device.FilterID != tt.wantFilter {
				t.Fatalf("FilterID = %q, want %q", tt.device.FilterID, tt.wantFilter)
			}
		})
	}
}

func TestNormalizeROCmDiscoveryEnv(t *testing.T) {
	tests := []struct {
		name        string
		env         map[string]string
		extra       map[string]string
		wantROCR    string
		wantSource  string
		wantOrdinal string
		wantSame    bool
	}{
		{
			name:        "hip becomes rocr",
			env:         map[string]string{"HIP_VISIBLE_DEVICES": "2"},
			wantROCR:    "2",
			wantSource:  "HIP_VISIBLE_DEVICES",
			wantOrdinal: "0",
		},
		{
			name:        "gpu ordinal becomes rocr",
			env:         map[string]string{"GPU_DEVICE_ORDINAL": "3"},
			wantROCR:    "3",
			wantSource:  "GPU_DEVICE_ORDINAL",
			wantOrdinal: "0",
		},
		{
			name:        "cuda numeric becomes rocr",
			env:         map[string]string{"CUDA_VISIBLE_DEVICES": "2,0"},
			wantROCR:    "2,0",
			wantSource:  "CUDA_VISIBLE_DEVICES",
			wantOrdinal: "0,1",
		},
		{
			name:     "rocr wins",
			env:      map[string]string{"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "2"},
			wantSame: true,
		},
		{
			name:     "cuda uuid does not become rocr",
			env:      map[string]string{"CUDA_VISIBLE_DEVICES": "GPU-f3a94ab8-b31d-61ff-9fbb-ce91ac1cdd95"},
			wantSame: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for key, value := range tt.env {
				t.Setenv(key, value)
			}

			got := normalizeDiscoveryEnvForGOOS("linux", []string{"/lib/ollama", "/lib/ollama/rocm_v7_2"}, tt.extra)

			if tt.wantSame {
				if got != nil && got["ROCR_VISIBLE_DEVICES"] != "" {
					t.Fatalf("ROCR_VISIBLE_DEVICES = %q, want unset", got["ROCR_VISIBLE_DEVICES"])
				}
				return
			}
			if got["ROCR_VISIBLE_DEVICES"] != tt.wantROCR {
				t.Fatalf("ROCR_VISIBLE_DEVICES = %q, want %q", got["ROCR_VISIBLE_DEVICES"], tt.wantROCR)
			}
			if got[tt.wantSource] != tt.wantOrdinal {
				t.Fatalf("%s = %q, want %q", tt.wantSource, got[tt.wantSource], tt.wantOrdinal)
			}
		})
	}
}

func TestBootstrapDevicesWithStatusWatchdogReturnsResult(t *testing.T) {
	want := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}}}
	devices, _, err := runBootstrapDevicesWithStatusWatchdog(
		t.Context(),
		[]string{"/lib/ollama", "/lib/ollama/cuda_v12"},
		nil,
		func(context.Context, []string, map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
			return want, nil, nil
		},
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(devices) != 1 || devices[0].DeviceID != want[0].DeviceID {
		t.Fatalf("devices = %#v, want %#v", devices, want)
	}
}

func TestBootstrapDevicesWithStatusWatchdogReturnsOnDeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()

	started := make(chan struct{})
	release := make(chan struct{})
	finished := make(chan struct{})

	_, _, err := runBootstrapDevicesWithStatusWatchdog(
		ctx,
		[]string{"/lib/ollama", "/lib/ollama/rocm_v7_2"},
		nil,
		func(context.Context, []string, map[string]string) ([]ml.DeviceInfo, *llm.StatusWriter, error) {
			close(started)
			defer close(finished)
			<-release
			return nil, nil, nil
		},
	)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want context deadline exceeded", err)
	}
	close(release)

	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("discovery function was not called")
	}
	select {
	case <-finished:
	case <-time.After(time.Second):
		t.Fatal("discovery function did not finish after release")
	}
}

func TestSameRefreshDeviceTopologyAndBackendChanges(t *testing.T) {
	const gib = 1024 * 1024 * 1024

	tests := []struct {
		name     string
		updated  ml.DeviceInfo
		existing ml.DeviceInfo
		want     bool
	}{
		{
			name: "matches by PCI ID even when device index changes",
			updated: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:    "0000:02:00.0",
			},
			existing: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"},
				PCIID:    "0000:02:00.0",
			},
			want: true,
		},
		{
			name: "rejects different PCI ID at same index",
			updated: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:    "0000:03:00.0",
			},
			existing: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:    "0000:01:00.0",
			},
			want: false,
		},
		{
			name: "rejects backend change on same PCI ID",
			updated: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"},
				PCIID:    "0000:01:00.0",
			},
			existing: ml.DeviceInfo{
				DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:    "0000:01:00.0",
			},
			want: false,
		},
		{
			name: "PCI-less fallback matches same GPU",
			updated: ml.DeviceInfo{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Description: "NVIDIA GeForce RTX 4090",
				TotalMemory: 24 * gib,
			},
			existing: ml.DeviceInfo{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:       "0000:01:00.0",
				Description: "NVIDIA GeForce RTX 4090",
				TotalMemory: 24 * gib,
			},
			want: true,
		},
		{
			name: "PCI-less fallback rejects different GPU shifted into same index",
			updated: ml.DeviceInfo{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Description: "NVIDIA GeForce RTX 3060",
				TotalMemory: 12 * gib,
			},
			existing: ml.DeviceInfo{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:       "0000:01:00.0",
				Description: "NVIDIA GeForce RTX 4090",
				TotalMemory: 24 * gib,
			},
			want: false,
		},
		{
			name: "PCI-less fallback rejects different memory size with same description",
			updated: ml.DeviceInfo{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Description: "NVIDIA GeForce RTX 4060 Ti",
				TotalMemory: 8 * gib,
			},
			existing: ml.DeviceInfo{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				PCIID:       "0000:01:00.0",
				Description: "NVIDIA GeForce RTX 4060 Ti",
				TotalMemory: 16 * gib,
			},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := sameRefreshDevice(tt.updated, tt.existing); got != tt.want {
				t.Fatalf("sameRefreshDevice() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestGPUDevicesRefreshSkipsBootstrapServerSpawn(t *testing.T) {
	if runtime.GOOS == "windows" || (runtime.GOOS == "darwin" && runtime.GOARCH == "arm64") {
		t.Skip("shell fake llama-server test is for non-darwin/arm64 unix")
	}

	const mib = 1024 * 1024

	setupRefreshEnv := func(t *testing.T, script string, initial []ml.DeviceInfo, nativeFn func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error)) string {
		t.Helper()
		tmpDir := t.TempDir()
		logFile := filepath.Join(tmpDir, "invocations.log")
		fakeServer := filepath.Join(tmpDir, "llama-server")
		body := strings.ReplaceAll(script, "__LOG__", logFile)
		if err := os.WriteFile(fakeServer, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}

		origLibPath := ml.LibOllamaPath
		origDevices := devices
		origLibDirs := libDirs
		origBootstrapped := bootstrapped
		origProbe := probeNativeDevices
		t.Cleanup(func() {
			deviceMu.Lock()
			ml.LibOllamaPath = origLibPath
			devices = origDevices
			libDirs = origLibDirs
			bootstrapped = origBootstrapped
			probeNativeDevices = origProbe
			deviceMu.Unlock()
		})

		copied := append([]ml.DeviceInfo(nil), initial...)
		for i := range copied {
			copied[i].LibraryPath = []string{tmpDir}
		}

		deviceMu.Lock()
		ml.LibOllamaPath = tmpDir
		devices = copied
		libDirs = map[string]struct{}{"": {}}
		bootstrapped = true
		probeNativeDevices = nativeFn
		deviceMu.Unlock()

		return logFile
	}

	fakeListScript := `#!/bin/sh
echo "$*" >> __LOG__
for arg in "$@"; do
  if [ "$arg" = "--list-devices" ]; then
    echo "Available devices:"
    echo "  CUDA0: NVIDIA GeForce RTX 3050 Ti Laptop GPU (3792 MiB, 3100 MiB free)"
    exit 0
  fi
done
echo "system_info: n_threads = 4 | CUDA : ARCHS = 860 |" >&2
`

	t.Run("native probe success avoids llama-server and matches reordered PCI IDs", func(t *testing.T) {
		logFile := setupRefreshEnv(t, fakeListScript, []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Name:        "CUDA0",
				Description: "GPU A",
				PCIID:       "0000:01:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  1000 * mib,
			},
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "1"},
				Name:        "CUDA1",
				Description: "GPU B",
				PCIID:       "0000:02:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  2000 * mib,
			},
		}, func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error) {
			return []nativeProbeDevice{
				{
					Library:     "CUDA",
					Index:       0,
					Name:        "CUDA0",
					Description: "GPU B",
					DeviceID:    "0000:02:00.0",
					TotalMemory: 8000 * mib,
					FreeMemory:  6500 * mib,
				},
				{
					Library:     "CUDA",
					Index:       1,
					Name:        "CUDA1",
					Description: "GPU A",
					DeviceID:    "0000:01:00.0",
					TotalMemory: 8000 * mib,
					FreeMemory:  7100 * mib,
				},
			}, "", nil
		})

		got := GPUDevices(t.Context(), nil)
		if len(got) != 2 {
			t.Fatalf("got %d devices, want 2", len(got))
		}
		if got[0].FreeMemory != 7100*mib || got[1].FreeMemory != 6500*mib {
			t.Fatalf("FreeMemory = [%d, %d], want [%d, %d]", got[0].FreeMemory, got[1].FreeMemory, 7100*mib, 6500*mib)
		}
		if _, err := os.Stat(logFile); !errors.Is(err, os.ErrNotExist) {
			raw, _ := os.ReadFile(logFile)
			t.Fatalf("native refresh should not invoke llama-server, got:\n%s", string(raw))
		}
	})

	t.Run("driver-only native probe without GGML free memory falls back to list-devices without port spawn", func(t *testing.T) {
		logFile := setupRefreshEnv(t, fakeListScript, []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Name:        "CUDA0",
				Description: "NVIDIA GeForce RTX 3050 Ti Laptop GPU",
				PCIID:       "0000:01:00.0",
				TotalMemory: 3792 * mib,
				FreeMemory:  1000 * mib,
			},
		}, func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error) {
			// Matches real failure when libggml-cuda.so fails to load and only
			// cuInit driver metadata succeeds (Name == "", FreeMemory == 0).
			return []nativeProbeDevice{{
				Library:     "CUDA",
				Index:       0,
				Description: "NVIDIA GeForce RTX 3050 Ti Laptop GPU",
				DeviceID:    "0000:01:00.0",
				TotalMemory: 3792 * mib,
			}}, "", nil
		})

		got := GPUDevices(t.Context(), nil)
		if len(got) != 1 || got[0].FreeMemory != 3100*mib {
			t.Fatalf("got %#v, want FreeMemory=%d", got, uint64(3100*mib))
		}
		raw, err := os.ReadFile(logFile)
		if err != nil {
			t.Fatalf("expected fallback llama-server --list-devices invocation: %v", err)
		}
		invocations := strings.TrimSpace(string(raw))
		if strings.Contains(invocations, "--port") {
			t.Fatalf("refresh spawned bootstrap llama-server --port subprocess:\n%s", invocations)
		}
		if !strings.Contains(invocations, "--list-devices") {
			t.Fatalf("expected --list-devices fallback, got:\n%s", invocations)
		}
	})

	t.Run("missing device and failed fallback preserve prior free memory without corruption", func(t *testing.T) {
		failScript := `#!/bin/sh
echo "$*" >> __LOG__
exit 1
`
		setupRefreshEnv(t, failScript, []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Name:        "CUDA0",
				Description: "GPU A",
				PCIID:       "0000:01:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  4200 * mib,
			},
		}, func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error) {
			return nil, "", errors.New("probe failed")
		})

		got := GPUDevices(t.Context(), nil)
		if len(got) != 1 || got[0].FreeMemory != 4200*mib {
			t.Fatalf("got %#v, want stale FreeMemory=%d preserved", got, uint64(4200*mib))
		}
	})

	t.Run("partial native topology drop updates surviving GPU and preserves dropped GPU", func(t *testing.T) {
		logFile := setupRefreshEnv(t, fakeListScript, []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Name:        "CUDA0",
				Description: "GPU A",
				PCIID:       "0000:01:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  1111 * mib,
			},
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "1"},
				Name:        "CUDA1",
				Description: "GPU A",
				PCIID:       "0000:02:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  2222 * mib,
			},
		}, func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error) {
			// GPU 0000:01:00.0 vanished; GPU 0000:02:00.0 shifted to index 0.
			return []nativeProbeDevice{{
				Library:     "CUDA",
				Index:       0,
				Name:        "CUDA0",
				Description: "GPU A",
				DeviceID:    "0000:02:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  7777 * mib,
			}}, "", nil
		})

		got := GPUDevices(t.Context(), nil)
		if len(got) != 2 {
			t.Fatalf("got %d devices, want 2", len(got))
		}
		if got[0].FreeMemory != 1111*mib {
			t.Fatalf("vanished GPU FreeMemory = %d, want preserved %d", got[0].FreeMemory, uint64(1111*mib))
		}
		if got[1].FreeMemory != 7777*mib {
			t.Fatalf("surviving GPU FreeMemory = %d, want updated %d", got[1].FreeMemory, uint64(7777*mib))
		}
		if _, err := os.Stat(logFile); !errors.Is(err, os.ErrNotExist) {
			t.Fatal("authoritative GGML native refresh should not invoke PCI-less llama-server fallback")
		}
	})

	t.Run("backend mismatch on same PCI ID does not overwrite CUDA free memory", func(t *testing.T) {
		setupRefreshEnv(t, fakeListScript, []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Name:        "CUDA0",
				Description: "GPU A",
				PCIID:       "0000:01:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  3333 * mib,
			},
		}, func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error) {
			return []nativeProbeDevice{{
				Library:     "Vulkan",
				Index:       0,
				Name:        "Vulkan0",
				Description: "GPU A",
				DeviceID:    "0000:01:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  999 * mib,
			}}, "", nil
		})

		got := GPUDevices(t.Context(), nil)
		if len(got) != 1 || got[0].FreeMemory != 3333*mib {
			t.Fatalf("got %#v, want CUDA FreeMemory=%d untouched by Vulkan refresh", got, uint64(3333*mib))
		}
	})

	t.Run("partial backend native probe falls back for missing backend and rejects free > total", func(t *testing.T) {
		hybridScript := `#!/bin/sh
echo "$*" >> __LOG__
echo "Available devices:"
echo "  CUDA0: GPU CUDA (8000 MiB, 9999 MiB free)"
echo "  Vulkan0: GPU Vulkan (4000 MiB, 3400 MiB free)"
`
		logFile := setupRefreshEnv(t, hybridScript, []ml.DeviceInfo{
			{
				DeviceID:    ml.DeviceID{Library: "CUDA", ID: "0"},
				Name:        "CUDA0",
				Description: "GPU CUDA",
				PCIID:       "0000:01:00.0",
				TotalMemory: 8000 * mib,
				FreeMemory:  1000 * mib,
			},
			{
				DeviceID:    ml.DeviceID{Library: "Vulkan", ID: "0"},
				Name:        "Vulkan0",
				Description: "GPU Vulkan",
				PCIID:       "0000:00:02.0",
				TotalMemory: 4000 * mib,
				FreeMemory:  500 * mib,
			},
		}, func(context.Context, string, []string, map[string]string) ([]nativeProbeDevice, string, error) {
			return []nativeProbeDevice{
				{
					Library:     "CUDA",
					Index:       0,
					Name:        "CUDA0",
					Description: "GPU CUDA",
					DeviceID:    "0000:01:00.0",
					TotalMemory: 8000 * mib,
					FreeMemory:  7200 * mib,
				},
				// Corrupt entry (FreeMemory > TotalMemory) must be ignored.
				{
					Library:     "Vulkan",
					Index:       0,
					Name:        "Vulkan0",
					Description: "GPU Vulkan",
					DeviceID:    "0000:00:02.0",
					TotalMemory: 4000 * mib,
					FreeMemory:  5000 * mib,
				},
			}, "", nil
		})

		got := GPUDevices(t.Context(), nil)
		if len(got) != 2 {
			t.Fatalf("got %d devices, want 2", len(got))
		}
		if got[0].FreeMemory != 7200*mib {
			t.Fatalf("CUDA FreeMemory = %d, want native %d", got[0].FreeMemory, uint64(7200*mib))
		}
		if got[1].FreeMemory != 3400*mib {
			t.Fatalf("Vulkan FreeMemory = %d, want fallback %d", got[1].FreeMemory, uint64(3400*mib))
		}
		raw, err := os.ReadFile(logFile)
		if err != nil || !strings.Contains(string(raw), "--list-devices") {
			t.Fatalf("expected --list-devices fallback for missing Vulkan backend, got err=%v log=%q", err, string(raw))
		}
	})
}

func BenchmarkNativeRefreshDevices(b *testing.B) {
	const mib = 1024 * 1024
	input := []nativeProbeDevice{
		{Library: "CUDA", Index: 0, Name: "CUDA0", Description: "RTX 3050 Ti", DeviceID: "0000:01:00.0", TotalMemory: 3792 * mib, FreeMemory: 3500 * mib},
		{Library: "HIP", Index: 0, Name: "ROCm0", Description: "RX 7900 XTX", DeviceID: "0000:03:00.0", TotalMemory: 24576 * mib, FreeMemory: 22000 * mib},
	}
	libDirs := []string{"/usr/lib/ollama", "/usr/lib/ollama/cuda_v13"}
	b.ReportAllocs()
	for b.Loop() {
		_ = nativeRefreshDevices(input, libDirs)
	}
}

func BenchmarkParseLlamaServerRefreshDevices(b *testing.B) {
	output := "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3050 Ti Laptop GPU (3792 MiB, 3500 MiB free)\n  CUDA1: NVIDIA GeForce RTX 4090 (24564 MiB, 23000 MiB free)\n"
	libDirs := []string{"/usr/lib/ollama", "/usr/lib/ollama/cuda_v13"}
	b.ReportAllocs()
	for b.Loop() {
		_ = parseLlamaServerRefreshDevices(output, nil, libDirs)
	}
}
