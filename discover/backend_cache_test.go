package discover

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/ml"
)

type testProbeCall struct {
	dirs      []string
	backend   string
	extraEnvs map[string]string
}

type testProbeRecorder struct {
	mu      sync.Mutex
	calls   []testProbeCall
	handler func(testProbeCall) ([]ml.DeviceInfo, error)
}

func (r *testProbeRecorder) probe(_ context.Context, _ context.Context, _ time.Duration, dirs []string, extraEnvs map[string]string) ([]ml.DeviceInfo, error) {
	call := testProbeCall{dirs: append([]string(nil), dirs...), backend: filepath.Base(dirs[len(dirs)-1])}
	if extraEnvs != nil {
		call.extraEnvs = make(map[string]string, len(extraEnvs))
		for k, v := range extraEnvs {
			call.extraEnvs[k] = v
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.calls = append(r.calls, call)
	return r.handler(call)
}

func (r *testProbeRecorder) reset(handler func(testProbeCall) ([]ml.DeviceInfo, error)) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.calls = nil
	if handler == nil {
		handler = defaultTestProbe
	}
	r.handler = handler
}

func (r *testProbeRecorder) snapshot() []testProbeCall {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]testProbeCall(nil), r.calls...)
}

type testHintEnv struct {
	root       string
	cachePath  string
	platform   backendCachePlatform
	candidates []bootstrapCandidate
	probe      *testProbeRecorder
}

func newTestHintEnv(t *testing.T) *testHintEnv {
	t.Helper()
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "llama-server.exe"), []byte("runtime"), 0o644); err != nil {
		t.Fatal(err)
	}
	env := &testHintEnv{
		root:      root,
		cachePath: filepath.Join(t.TempDir(), "ollama", "gpu-discovery.json"),
		probe:     &testProbeRecorder{handler: defaultTestProbe},
		platform: backendCachePlatform{
			goos:        "windows",
			libraryRoot: root,
			display: displayIdentity{
				InstanceID:    `pci\ven_10de&dev_2684&subsys_146b0000&rev_a1\4&abc123&0&0008`,
				DriverVersion: "32.0.15.7652",
			},
		},
	}
	env.platform.cachePath = env.cachePath
	env.platform.config = discoveryConfigFor("windows", "amd64", func(string) string { return "" })
	for _, backend := range []string{"cuda_v12", "cuda_v13", "vulkan"} {
		env.addCandidate(t, backend)
	}
	return env
}

func (e *testHintEnv) addCandidate(t *testing.T, backend string) bootstrapCandidate {
	t.Helper()
	dir := filepath.Join(e.root, backend)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	name := "ggml-vulkan.dll"
	if strings.HasPrefix(backend, "cuda") {
		name = "ggml-cuda.dll"
	}
	if err := os.WriteFile(filepath.Join(dir, name), []byte(backend+" binary"), 0o644); err != nil {
		t.Fatal(err)
	}
	candidate := bootstrapCandidate{dir: dir, dirs: []string{e.root, dir}, backend: backend}
	e.candidates = append(e.candidates, candidate)
	return candidate
}

func testCUDAProbeDevice(dirs []string, freeMemory, totalMemory uint64) ml.DeviceInfo {
	return ml.DeviceInfo{
		DeviceID:          ml.DeviceID{ID: "0", Library: "CUDA"},
		Name:              "CUDA0",
		Description:       "NVIDIA GeForce RTX 4090",
		PCIID:             "0000:01:00.0",
		TotalMemory:       totalMemory,
		FreeMemory:        freeMemory,
		ComputeMajor:      8,
		ComputeMinor:      9,
		DriverMajor:       12,
		DriverMinor:       0,
		NVIDIADriverMajor: 570,
		LibraryPath:       append([]string(nil), dirs...),
	}
}

func testVulkanProbeDevice(dirs []string, freeMemory, totalMemory uint64) ml.DeviceInfo {
	return ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "0", Library: "Vulkan"},
		Name:        "Vulkan0",
		Description: "NVIDIA GeForce RTX 4090",
		PCIID:       "0000:01:00.0",
		TotalMemory: totalMemory,
		FreeMemory:  freeMemory,
		LibraryPath: append([]string(nil), dirs...),
	}
}

func defaultTestProbe(call testProbeCall) ([]ml.DeviceInfo, error) {
	if call.backend == "vulkan" {
		return []ml.DeviceInfo{testVulkanProbeDevice(call.dirs, 50<<20, 100<<20)}, nil
	}
	return []ml.DeviceInfo{testCUDAProbeDevice(call.dirs, 50<<20, 100<<20)}, nil
}

func (e *testHintEnv) seedHint(t *testing.T) gpuDiscoveryHint {
	t.Helper()
	e.probe.reset(nil)
	devices := discoverBootstrapDevices(t.Context(), e.platform, e.candidates, e.probe.probe)
	if len(devices) != 1 || devices[0].Library != "CUDA" {
		t.Fatalf("seed discovery = %#v, want single CUDA device", devices)
	}
	hint, err := loadGPUHints(e.cachePath)
	if err != nil {
		t.Fatalf("load seeded hint: %v", err)
	}
	return hint
}

func writeRawHint(t *testing.T, path string, hint gpuDiscoveryHint) {
	t.Helper()
	data, err := json.Marshal(hint)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func assertAllBackendsProbed(t *testing.T, candidates []bootstrapCandidate, calls []testProbeCall) {
	t.Helper()
	seen := map[string]bool{}
	for _, call := range calls {
		if len(call.extraEnvs) == 0 {
			seen[call.backend] = true
		}
	}
	for _, candidate := range candidates {
		if !seen[candidate.backend] {
			t.Fatalf("backend %q was not probed during full discovery; calls=%#v", candidate.backend, calls)
		}
	}
}

func TestBackendHintHitProbesOnlyCachedBackendWithFreshMemory(t *testing.T) {
	env := newTestHintEnv(t)
	hint := env.seedHint(t)
	if hint.Backend != "cuda_v13" {
		t.Fatalf("seed backend = %q, want cuda_v13", hint.Backend)
	}
	data, err := os.ReadFile(env.cachePath)
	if err != nil {
		t.Fatal(err)
	}
	for _, forbidden := range []string{"free_memory", "total_memory", "instance_id", "driver_version", "ggml"} {
		if strings.Contains(string(data), forbidden) {
			t.Fatalf("cache file must not contain %q: %s", forbidden, data)
		}
	}

	// Candidate order can change between daemon starts.
	env.candidates[0], env.candidates[1] = env.candidates[1], env.candidates[0]
	env.probe.reset(func(call testProbeCall) ([]ml.DeviceInfo, error) {
		if call.extraEnvs["GGML_CUDA_INIT"] == "1" {
			return []ml.DeviceInfo{testCUDAProbeDevice(call.dirs, 99<<20, 100<<20)}, nil
		}
		return []ml.DeviceInfo{testCUDAProbeDevice(call.dirs, 77<<20, 100<<20)}, nil
	})
	devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
	if len(devices) != 1 {
		t.Fatalf("cached discovery returned %d devices, want 1", len(devices))
	}
	got := devices[0]
	if got.Library != "CUDA" || filepath.Base(got.LibraryPath[len(got.LibraryPath)-1]) != "cuda_v13" {
		t.Fatalf("cached result = %#v, want CUDA from cuda_v13", got)
	}
	if got.FreeMemory != 77<<20 {
		t.Fatalf("FreeMemory = %d, want fresh live value %d", got.FreeMemory, uint64(77<<20))
	}
	calls := env.probe.snapshot()
	if len(calls) != 2 || calls[0].backend != "cuda_v13" || calls[1].backend != "cuda_v13" {
		t.Fatalf("probe calls = %d, want 2 cached backend probes: %#v", len(calls), calls)
	}
	if calls[0].extraEnvs != nil || calls[1].extraEnvs["GGML_CUDA_INIT"] != "1" {
		t.Fatalf("unexpected extra environments: %#v %#v", calls[0].extraEnvs, calls[1].extraEnvs)
	}
}

func TestBackendHintValidationResultFallback(t *testing.T) {
	tests := []struct {
		name   string
		result func(testProbeCall) []ml.DeviceInfo
	}{
		{
			name:   "empty result",
			result: func(testProbeCall) []ml.DeviceInfo { return nil },
		},
		{
			name: "wrong GPU identity",
			result: func(call testProbeCall) []ml.DeviceInfo {
				device := testCUDAProbeDevice(call.dirs, 50<<20, 100<<20)
				device.PCIID = "0000:02:00.0"
				return []ml.DeviceInfo{device}
			},
		},
		{
			name: "multiple devices",
			result: func(call testProbeCall) []ml.DeviceInfo {
				first := testCUDAProbeDevice(call.dirs, 50<<20, 100<<20)
				second := testCUDAProbeDevice(call.dirs, 40<<20, 90<<20)
				second.ID = "1"
				second.PCIID = "0000:02:00.0"
				return []ml.DeviceInfo{first, second}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newTestHintEnv(t)
			env.seedHint(t)

			phase := 0
			env.probe.reset(func(call testProbeCall) ([]ml.DeviceInfo, error) {
				if phase == 0 && call.backend == "cuda_v13" && len(call.extraEnvs) == 0 {
					phase = 1
					return []ml.DeviceInfo{testCUDAProbeDevice(call.dirs, 77<<20, 100<<20)}, nil
				}
				if phase == 1 && call.backend == "cuda_v13" && call.extraEnvs["GGML_CUDA_INIT"] == "1" {
					phase = 2
					return tt.result(call), nil
				}
				return defaultTestProbe(call)
			})
			devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
			if phase != 2 {
				t.Fatalf("phase = %d, want fast probe and validation to run", phase)
			}
			if len(devices) != 1 || devices[0].Library != "CUDA" {
				t.Fatalf("fallback result = %#v, want single CUDA device", devices)
			}
			calls := env.probe.snapshot()
			if len(calls) != 7 {
				t.Fatalf("probe calls = %d, want 7 (fast probe, rejected validation, full discovery): %#v", len(calls), calls)
			}
			assertAllBackendsProbed(t, env.candidates, calls[2:])
		})
	}
}

func TestBackendHintInvalidationFallback(t *testing.T) {
	tests := []struct {
		name      string
		mutate    func(t *testing.T, env *testHintEnv, hint gpuDiscoveryHint)
		wantCalls int
	}{
		{
			name: "missing cache",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				if err := os.Remove(env.cachePath); err != nil {
					t.Fatal(err)
				}
			},
			wantCalls: 5,
		},
		{
			name: "corrupt cache",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				if err := os.WriteFile(env.cachePath, []byte("{"), 0o600); err != nil {
					t.Fatal(err)
				}
			},
			wantCalls: 5,
		},
		{
			name: "wrong version",
			mutate: func(t *testing.T, env *testHintEnv, hint gpuDiscoveryHint) {
				hint.Version++
				writeRawHint(t, env.cachePath, hint)
			},
			wantCalls: 5,
		},
		{
			name: "backend traversal",
			mutate: func(t *testing.T, env *testHintEnv, hint gpuDiscoveryHint) {
				hint.Backend = "../" + hint.Backend
				writeRawHint(t, env.cachePath, hint)
			},
			wantCalls: 5,
		},
		{
			name: "changed config",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				env.platform.config.Vulkan = "1"
			},
			wantCalls: 5,
		},
		{
			name: "changed display driver",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				env.platform.display.DriverVersion = "99.99.99.9999"
			},
			wantCalls: 5,
		},
		{
			name: "changed display hardware",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				env.platform.display.InstanceID = `pci\ven_10de&dev_9999&subsys_146b0000&rev_a1\4&abc123&0&0008`
			},
			wantCalls: 5,
		},
		{
			name: "changed runtime file",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				if err := os.WriteFile(filepath.Join(env.root, "llama-server.exe"), []byte("new runtime binary"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			wantCalls: 5,
		},
		{
			name: "changed cached backend file",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				if err := os.WriteFile(filepath.Join(env.root, "cuda_v13", "ggml-cuda.dll"), []byte("new backend binary"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			wantCalls: 5,
		},
		{
			name: "changed alternative backend file",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				if err := os.WriteFile(filepath.Join(env.root, "cuda_v12", "ggml-cuda.dll"), []byte("updated alternative binary"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			wantCalls: 5,
		},
		{
			name: "added alternative backend",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				env.addCandidate(t, "cuda_v14")
			},
			wantCalls: 7,
		},
		{
			name: "overrides present",
			mutate: func(t *testing.T, env *testHintEnv, _ gpuDiscoveryHint) {
				env.platform.overridesPresent = true
			},
			wantCalls: 5,
		},
		{
			name: "changed GPU identity",
			mutate: func(t *testing.T, env *testHintEnv, hint gpuDiscoveryHint) {
				hint.GPU.Description = "NVIDIA GeForce RTX 4080"
				writeRawHint(t, env.cachePath, hint)
			},
			wantCalls: 6,
		},
		{
			name: "changed driver identity",
			mutate: func(t *testing.T, env *testHintEnv, hint gpuDiscoveryHint) {
				hint.GPU.NVIDIADriverMajor = 580
				writeRawHint(t, env.cachePath, hint)
			},
			wantCalls: 6,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newTestHintEnv(t)
			hint := env.seedHint(t)
			tt.mutate(t, env, hint)
			env.probe.reset(nil)
			devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
			if len(devices) != 1 || devices[0].Library != "CUDA" {
				t.Fatalf("fallback result = %#v, want single CUDA device", devices)
			}
			calls := env.probe.snapshot()
			if len(calls) != tt.wantCalls {
				t.Fatalf("probe calls = %d, want %d: %#v", len(calls), tt.wantCalls, calls)
			}
			assertAllBackendsProbed(t, env.candidates, calls)
		})
	}
}

func TestBackendHintPersistenceEligibility(t *testing.T) {
	tests := []struct {
		name      string
		setup     func(t *testing.T, env *testHintEnv, handler *func(testProbeCall) ([]ml.DeviceInfo, error))
		wantCache bool
	}{
		{name: "eligible Windows single NVIDIA CUDA", wantCache: true},
		{
			name: "non-Windows",
			setup: func(_ *testing.T, env *testHintEnv, _ *func(testProbeCall) ([]ml.DeviceInfo, error)) {
				env.platform.goos = "linux"
			},
		},
		{
			name: "override",
			setup: func(_ *testing.T, env *testHintEnv, _ *func(testProbeCall) ([]ml.DeviceInfo, error)) {
				env.platform.overridesPresent = true
			},
		},
		{
			name: "single backend candidate",
			setup: func(_ *testing.T, env *testHintEnv, _ *func(testProbeCall) ([]ml.DeviceInfo, error)) {
				env.candidates = env.candidates[1:2]
			},
		},
		{
			name: "uncertain display inventory",
			setup: func(_ *testing.T, env *testHintEnv, _ *func(testProbeCall) ([]ml.DeviceInfo, error)) {
				env.platform.displayErr = errors.New("multiple present display devices")
			},
		},
		{
			name: "multi-GPU result",
			setup: func(_ *testing.T, env *testHintEnv, handler *func(testProbeCall) ([]ml.DeviceInfo, error)) {
				env.candidates = env.candidates[:2]
				*handler = func(call testProbeCall) ([]ml.DeviceInfo, error) {
					first := testCUDAProbeDevice(call.dirs, 50<<20, 100<<20)
					second := testCUDAProbeDevice(call.dirs, 40<<20, 90<<20)
					second.ID = "1"
					second.PCIID = "0000:02:00.0"
					return []ml.DeviceInfo{first, second}, nil
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newTestHintEnv(t)
			handler := defaultTestProbe
			if tt.setup != nil {
				tt.setup(t, env, &handler)
			}
			env.probe.reset(handler)
			devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
			if len(devices) == 0 {
				t.Fatal("expected devices")
			}
			_, err := os.Stat(env.cachePath)
			cacheExists := err == nil
			if err != nil && !os.IsNotExist(err) {
				t.Fatalf("stat cache: %v", err)
			}
			if cacheExists != tt.wantCache {
				t.Fatalf("cache exists = %v, want %v", cacheExists, tt.wantCache)
			}
		})
	}
}

func TestBackendHintBestEffortSaveFailure(t *testing.T) {
	env := newTestHintEnv(t)
	blocker := filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(blocker, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	env.platform.cachePath = filepath.Join(blocker, "gpu-discovery.json")
	env.probe.reset(nil)
	devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
	if len(devices) != 1 || devices[0].Library != "CUDA" {
		t.Fatalf("discovery = %#v, want single CUDA device", devices)
	}
}

func TestBackendHintNotSavedWhenCUDAProbeFails(t *testing.T) {
	for _, tt := range []struct {
		name    string
		timeout bool
	}{
		{name: "probe error"},
		{name: "probe timeout", timeout: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			env := newTestHintEnv(t)
			env.probe.reset(func(call testProbeCall) ([]ml.DeviceInfo, error) {
				if call.backend == "cuda_v13" {
					if tt.timeout {
						return nil, context.DeadlineExceeded
					}
					return nil, errors.New("probe failed")
				}
				return defaultTestProbe(call)
			})
			devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
			if len(devices) != 1 || devices[0].Library != "CUDA" {
				t.Fatalf("discovery = %#v, want single usable CUDA device", devices)
			}
			if backend := filepath.Base(devices[0].LibraryPath[len(devices[0].LibraryPath)-1]); backend != "cuda_v12" {
				t.Fatalf("discovery backend = %q, want usable fallback cuda_v12", backend)
			}
			if _, err := os.Stat(env.cachePath); !os.IsNotExist(err) {
				t.Fatalf("cache exists or stat failed unexpectedly: %v", err)
			}
			calls := env.probe.snapshot()
			assertAllBackendsProbed(t, env.candidates[:2], calls)
		})
	}
}

func TestBackendHintNotSavedWhenCUDAValidationFails(t *testing.T) {
	env := newTestHintEnv(t)
	env.probe.reset(func(call testProbeCall) ([]ml.DeviceInfo, error) {
		if call.backend == "cuda_v13" && call.extraEnvs["GGML_CUDA_INIT"] == "1" {
			return nil, errors.New("validation probe failed")
		}
		return defaultTestProbe(call)
	})
	devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
	if len(devices) != 1 || devices[0].Library != "CUDA" {
		t.Fatalf("discovery = %#v, want single usable CUDA device", devices)
	}
	if backend := filepath.Base(devices[0].LibraryPath[len(devices[0].LibraryPath)-1]); backend != "cuda_v12" {
		t.Fatalf("discovery backend = %q, want usable fallback cuda_v12", backend)
	}
	if _, err := os.Stat(env.cachePath); !os.IsNotExist(err) {
		t.Fatalf("cache exists or stat failed unexpectedly: %v", err)
	}
}

func TestBackendHintSavedWhenNonCUDAProbeFails(t *testing.T) {
	env := newTestHintEnv(t)
	env.probe.reset(func(call testProbeCall) ([]ml.DeviceInfo, error) {
		if call.backend == "vulkan" {
			return nil, errors.New("vulkan probe failed")
		}
		return defaultTestProbe(call)
	})
	devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
	if len(devices) != 1 || devices[0].Library != "CUDA" {
		t.Fatalf("discovery = %#v, want single CUDA device", devices)
	}
	if _, err := loadGPUHints(env.cachePath); err != nil {
		t.Fatalf("load hint: %v", err)
	}
}

func TestBackendHintProbeFailureFallsBackToFullDiscovery(t *testing.T) {
	for _, tt := range []struct {
		name    string
		timeout bool
	}{
		{name: "probe error"},
		{name: "probe timeout", timeout: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			env := newTestHintEnv(t)
			hint := env.seedHint(t)
			if hint.Backend != "cuda_v13" {
				t.Fatalf("seed backend = %q, want cuda_v13", hint.Backend)
			}
			phase := 0
			env.probe.reset(func(call testProbeCall) ([]ml.DeviceInfo, error) {
				if phase == 0 && call.backend == hint.Backend && len(call.extraEnvs) == 0 {
					phase = 1
					if tt.timeout {
						return nil, context.DeadlineExceeded
					}
					return nil, errors.New("hint probe failed")
				}
				return defaultTestProbe(call)
			})
			devices := discoverBootstrapDevices(t.Context(), env.platform, env.candidates, env.probe.probe)
			if phase != 1 {
				t.Fatal("cached hint probe did not run")
			}
			if len(devices) != 1 || devices[0].Library != "CUDA" {
				t.Fatalf("fallback discovery = %#v, want single CUDA device", devices)
			}
			calls := env.probe.snapshot()
			if len(calls) != 6 {
				t.Fatalf("probe calls = %d, want 6 (failed hint probe + full discovery): %#v", len(calls), calls)
			}
			assertAllBackendsProbed(t, env.candidates, calls)
		})
	}
}

func TestGPUHintsPersistenceAndCorruption(t *testing.T) {
	env := newTestHintEnv(t)
	hint := env.seedHint(t)
	loaded, err := loadGPUHints(env.cachePath)
	if err != nil || loaded != hint {
		t.Fatalf("load hint = %#v, %v; want %#v", loaded, err, hint)
	}

	corrupt := []struct {
		name string
		data []byte
	}{
		{name: "empty", data: nil},
		{name: "invalid JSON", data: []byte("{")},
		{name: "trailing data", data: append(mustJSON(t, hint), []byte("{}")...)},
		{name: "unknown field", data: []byte(`{"version":1,"backend":"cuda_v13","static_digest":"","gpu":{},"extra":true}`)},
		{name: "wrong version", data: func() []byte { h := hint; h.Version++; return mustJSON(t, h) }()},
		{name: "bad digest", data: func() []byte { h := hint; h.StaticDigest = "not-a-digest"; return mustJSON(t, h) }()},
		{name: "backend traversal", data: func() []byte { h := hint; h.Backend = `..\\cuda_v13`; return mustJSON(t, h) }()},
		{name: "missing driver", data: func() []byte { h := hint; h.GPU.NVIDIADriverMajor = 0; return mustJSON(t, h) }()},
	}
	for _, tt := range corrupt {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "gpu-discovery.json")
			if err := os.WriteFile(path, tt.data, 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := loadGPUHints(path); err == nil {
				t.Fatal("loadGPUHints succeeded, want error")
			}
		})
	}
	if err := saveGPUHints(filepath.Join(t.TempDir(), "bad.json"), gpuDiscoveryHint{}); err == nil {
		t.Fatal("saveGPUHints accepted invalid hint")
	}
}

func mustJSON(t *testing.T, value any) []byte {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestDiscoveryConfigAndOverrides(t *testing.T) {
	values := map[string]string{"OLLAMA_VULKAN": " false ", "OLLAMA_IGPU_ENABLE": `"1"`}
	lookup := func(key string) string { return values[key] }
	config := discoveryConfigFor("windows", "amd64", lookup)
	if config.Vulkan != "false" || config.IntegratedGPU != "1" {
		t.Fatalf("config = %#v", config)
	}
	if discoveryOverridesPresent(lookup) {
		t.Fatal("empty override reported present")
	}
	for _, key := range []string{
		"OLLAMA_LLM_LIBRARY", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
		"ROCR_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
		"HSA_OVERRIDE_GFX_VERSION", "GGML_BACKEND_PATH",
	} {
		values[key] = "1"
		if !discoveryOverridesPresent(lookup) {
			t.Fatalf("override %s not detected", key)
		}
		values[key] = ""
	}
}
