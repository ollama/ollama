package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

func sizingDevice(library string, gib uint64) ml.DeviceInfo {
	return ml.DeviceInfo{
		DeviceID: ml.DeviceID{Library: library}, Integrated: library == "Metal",
		TotalMemory: gib * format.GibiByte, FreeMemory: gib * format.GibiByte,
	}
}

func sizingHost(gib uint64) ml.SystemInfo {
	return ml.SystemInfo{TotalMemory: gib * format.GibiByte, FreeMemory: gib * format.GibiByte}
}

func sizingDefaults(t *testing.T) {
	t.Helper()
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "")
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
}

func TestRunSizing(t *testing.T) {
	sizingDefaults(t)
	const (
		e2  = "gemma4:e2b-it-q4_K_M"
		e4  = "gemma4:e4b-it-q4_K_M"
		q9  = "qwen3.5:9b-q4_K_M"
		q35 = "qwen3.5:35b-a3b-q4_K_M"
		q4  = "qwen4:35b-a3b-q4_K_M"
	)
	for _, tc := range []struct {
		library          string
		total, free, ram uint64
		mlx              bool
		name             string
		contextK         int
	}{
		{"CUDA", 4, 4, 8, false, e2, 32},
		{"CUDA", 6, 6, 16, false, e2, 64},
		{"CUDA", 8, 8, 16, false, e4, 128},
		{"ROCm", 8, 8, 16, false, e4, 64},
		{"CUDA", 12, 12, 16, false, q9, 64},
		{"CUDA", 16, 16, 16, false, q9, 128},
		{"CUDA", 20, 20, 32, false, q9, 256},
		{"CUDA", 24, 24, 32, false, "gemma4:26b-a4b-it-mtp-q4_K_M", 64},
		{"CUDA", 32, 28, 32, false, q35, 256},
		{"CUDA", 32, 32, 32, false, q35, 256},
		{"CUDA", 40, 40, 32, false, q35, 256},
		{"CUDA", 47, 47, 32, false, q35, 256},
		{"CUDA", 48, 48, 32, false, q4, 256},
		{"CUDA", 48, 28, 32, false, q35, 256},
		{"ROCm", 32, 32, 32, false, q35, 256},
		{"ROCm", 45, 40, 48, false, q35, 256},
		{"ROCm", 48, 40, 48, false, q4, 256},
		{"ROCm", 45, 40, 8, false, q9, 256},
		{"Metal", 8, 8, 8, true, e2, 32},
		{"Metal", 16, 16, 16, true, q9, 64},
		{"Metal", 24, 24, 24, true, q9, 128},
		{"Metal", 32, 32, 32, true, q9, 256},
		{"Metal", 48, 48, 48, true, "qwen3.5:35b-a3b-nvfp4", 128},
		{"Metal", 64, 64, 64, true, "qwen4:35b-a3b-nvfp4", 256},
		{"Metal", 128, 128, 128, false, q4, 256},
		{"Metal", 256, 256, 256, true, "qwen4:35b-a3b-nvfp4", 256},
		{"CUDA", 8, 0, 16, false, "", 0},
		{"Vulkan", 24, 24, 32, false, "", 0},
	} {
		gpu := sizingDevice(tc.library, tc.total)
		gpu.FreeMemory = tc.free * format.GibiByte
		got := sizeRunModel([]ml.DeviceInfo{gpu}, sizingHost(tc.ram), tc.mlx).recommendation()
		if got == nil && tc.name == "" {
			continue
		}
		if got == nil || got.Model != tc.name || got.ContextLength != tc.contextK<<10 {
			t.Errorf("%+v: got %+v", tc, got)
		}
	}
}

func TestRunSizingLimits(t *testing.T) {
	sizingDefaults(t)
	host := sizingHost(64)
	gpu := sizingDevice("CUDA", 12)
	gpu.Name = "GeForce RTX 3060"
	pair := []ml.DeviceInfo{gpu, gpu}
	s := sizeRunModel(pair, host, false)
	if s == nil || s.Model != "qwen3.5:35b-a3b-q4_K_M" || s.ContextLength != 256<<10 {
		t.Fatalf("dual 3060 pick: %+v", s)
	}
	pair[1].FreeMemory = 10 * format.GibiByte
	for _, gpus := range [][]ml.DeviceInfo{nil, pair, {gpu, sizingDevice("ROCm", 12)}, {gpu, gpu, gpu}, {sizingDevice("CUDA", 16), gpu}} {
		if got := sizeRunModel(gpus, host, false); got != nil {
			t.Errorf("unsupported topology %+v got %+v", gpus, got)
		}
	}
	gpu = sizingDevice("CUDA", 48)
	gpu.TotalMemory -= 256 * format.MebiByte
	gpu.FreeMemory = 30*format.GibiByte + gpu.MinimumMemory()
	s = sizeRunModel([]ml.DeviceInfo{gpu}, host, false)
	if s == nil || !strings.HasPrefix(s.Model, "qwen4:") {
		t.Fatalf("exact budget: %+v", s)
	}
	gpu.FreeMemory--
	if got := s.loadContext([]ml.DeviceInfo{gpu}, host); got != 128<<10 {
		t.Errorf("context one byte under budget = %d", got)
	}
	gpu = sizingDevice("Metal", 128)
	host.FreeMemory = 12 * format.GibiByte
	if got := sizeRunModel([]ml.DeviceInfo{gpu}, host, true); got == nil || got.ContextLength != 64<<10 {
		t.Fatalf("expected one shared RAM budget: %+v", got)
	}
	for name, value := range map[string]string{
		"OLLAMA_GPU_OVERHEAD":   "18446744073709551615",
		"OLLAMA_CONTEXT_LENGTH": "8192",
		"OLLAMA_NUM_PARALLEL":   "2",
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv(name, value)
			if got := sizeRunModel([]ml.DeviceInfo{gpu}, host, true); got != nil {
				t.Errorf("unexpected pick %+v", got)
			}
		})
	}
}

func TestRunSizingMatchesRunner(t *testing.T) {
	sizingDefaults(t)
	for _, mlx := range []bool{false, true} {
		pick := sizeRunModel([]ml.DeviceInfo{sizingDevice("Metal", 128)}, sizingHost(128), mlx)
		m := &Model{ShortName: pick.Model}
		if mlx {
			m.Config.ModelFormat = manifest.FormatSafetensors
		} else {
			m.Config.ModelFormat = manifest.FormatGGUF
		}
		if !pick.matches(m) {
			t.Errorf("unexpected format for %s", pick.Model)
		}
		m.Config.RemoteHost = "https://example.com"
		if pick.matches(m) {
			t.Error("a remote alias matched the local recommendation")
		}
		m.Config.RemoteHost = ""
		if mlx {
			m.Config.ModelFormat = manifest.FormatGGUF
		} else {
			m.Config.ModelFormat = manifest.FormatSafetensors
		}
		if pick.matches(m) {
			t.Error("a different runner matched the local recommendation")
		}
	}
}

func TestRunPickerCatalogIsolation(t *testing.T) {
	setupModelRecommendationsTestEnv(t, "")
	sizingDefaults(t)
	cache := newModelRecommendationsCache()
	cache.set([]api.ModelRecommendation{{Model: "cached", Description: "cached model"}})
	var refreshes atomic.Int32
	cache.client = &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		refreshes.Add(1)
		return jsonHTTPResponse(http.StatusOK, `{"recommendations":[{"model":"updated","description":"new model"}]}`), nil
	})}
	s := &Server{
		modelCaches: &modelCaches{recommendations: cache},
		runSizing:   sizeRunModel([]ml.DeviceInfo{sizingDevice("CUDA", 8)}, sizingHost(16), false),
	}
	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	get := func(path string) json.RawMessage {
		t.Helper()
		w := httptest.NewRecorder()
		router.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		waitForCacheIdle(t, cache)
		if w.Code != http.StatusOK {
			t.Fatalf("%s: %d %s", path, w.Code, w.Body)
		}
		var body struct {
			Local           json.RawMessage           `json:"local"`
			Recommendations []api.ModelRecommendation `json:"recommendations"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		if names := modelRecommendationNames(body.Recommendations); !slices.Equal(names, []string{"cached"}) {
			t.Fatalf("%s: got %v", path, names)
		}
		return body.Local
	}
	if got := get("/api/experimental/run-picker"); got == nil || refreshes.Load() != 0 {
		t.Fatalf("run picker returned %s, triggered %d refreshes", got, refreshes.Load())
	}
	if got := get("/api/experimental/model-recommendations"); got != nil || refreshes.Load() != 1 {
		t.Fatalf("shared catalog returned local=%s, triggered %d refreshes", got, refreshes.Load())
	}
}

func TestRunSizingLoopback(t *testing.T) {
	sizingDefaults(t)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "1")
	s := &Server{sched: InitScheduler(t.Context()), defaultNumCtx: 4096}
	s.runSizing = sizeRunModel([]ml.DeviceInfo{sizingDevice("CUDA", 8)}, sizingHost(16), false)
	name := s.runSizing.Model
	for _, tag := range []string{name, "other:latest"} {
		writeShowManifestVariant(t, tag, manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
			ModelFormat: manifest.FormatGGUF, Capabilities: []string{"completion"},
		}, map[string]any{"general.architecture": "llama", "llama.context_length": uint32(131072)})
	}
	s.sched.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{sizingDevice("CUDA", 7)}
	}
	s.sched.getSystemInfoFn = func() ml.SystemInfo { return sizingHost(16) }
	loads := make(chan *LlmRequest, 1)
	s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		loads <- req
		req.successCh <- &runnerRef{llama: &mockRunner{contextLength: req.opts.NumCtx}}
		return false
	}
	s.sched.Run(t.Context())
	router := gin.New()
	router.GET("/api/experimental/run-picker", s.RunPickerExperimentalHandler)
	router.POST("/api/chat", s.ChatHandler)
	server := httptest.NewServer(router)
	defer server.Close()
	base, _ := url.Parse(server.URL)
	client := api.NewClient(base, server.Client())
	recs, err := client.RunPickerExperimental(t.Context())
	if err != nil || recs.Local == nil || recs.Local.Model != name || recs.Local.ContextLength != 128<<10 ||
		!slices.Equal(modelRecommendationNames(recs.Recommendations), modelRecommendationNames(defaultModelRecommendations)) {
		t.Fatalf("recommendations = %+v, %v", recs, err)
	}
	for _, tc := range []struct {
		name    string
		req     api.ChatRequest
		context int
		auto    bool
	}{
		{"ordinary client", api.ChatRequest{Model: name}, 4096, true},
		{"opt in under pressure", api.ChatRequest{Model: name, UseRecommendedContext: true}, 64 << 10, true},
		{"explicit context", api.ChatRequest{Model: name, UseRecommendedContext: true, Options: map[string]any{"num_ctx": 8192}}, 8192, false},
		{"explicit offload", api.ChatRequest{Model: name, UseRecommendedContext: true, Options: map[string]any{"num_gpu": 0}}, 4096, true},
		{"other model", api.ChatRequest{Model: "other", UseRecommendedContext: true}, 4096, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := client.Chat(t.Context(), &tc.req, func(api.ChatResponse) error { return nil }); err != nil {
				t.Fatal(err)
			}
			req := <-loads
			if req.opts.NumCtx != tc.context || req.numCtxAuto != tc.auto {
				t.Errorf("loaded num_ctx=%d automatic=%v", req.opts.NumCtx, req.numCtxAuto)
			}
		})
	}

	// Overrides can appear after the picker response, e.g. while pulling.
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "16384")
	checkOverride := func(want int) {
		t.Helper()
		if err := client.Chat(t.Context(), &api.ChatRequest{Model: name, UseRecommendedContext: true}, func(api.ChatResponse) error { return nil }); err != nil {
			t.Fatal(err)
		}
		if got := <-loads; got.opts.NumCtx != want || got.numCtxAuto || got.sizing != nil {
			t.Errorf("override %d, got %d automatic=%v", want, got.opts.NumCtx, got.numCtxAuto)
		}
	}
	checkOverride(16384)
	params, err := manifest.NewLayer(strings.NewReader(`{"num_ctx":32768}`), "application/vnd.ollama.image.params")
	if err != nil {
		t.Fatal(err)
	}
	writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat: manifest.FormatGGUF, Capabilities: []string{"completion"},
	}, map[string]any{"general.architecture": "llama", "llama.context_length": uint32(131072)}, params)
	checkOverride(32768)
}

func TestRunSizingMLXEviction(t *testing.T) {
	sizingDefaults(t)
	host := sizingHost(128)
	gpus := []ml.DeviceInfo{sizingDevice("Metal", 128)}
	pick := sizeRunModel(gpus, host, true)
	m := &Model{ShortName: pick.Model}
	m.Config.ModelFormat = manifest.FormatSafetensors
	m.Config.Capabilities = []string{"completion"}
	req := &LlmRequest{ctx: t.Context(), model: m, opts: api.DefaultOptions(), numCtxAuto: true, sizing: pick, errCh: make(chan error, 1)}
	gpus[0].FreeMemory = 8 * format.GibiByte
	req.opts.NumCtx = pick.loadContext(gpus, host)
	s := InitScheduler(t.Context())
	client := &mockLlm{modelPath: pick.Model, contextLength: req.opts.NumCtx, loadErr: llm.ErrLoadRequiredFull}
	s.activeLoading = client
	if !s.load(req, host, gpus, true) {
		t.Fatal("expected eviction")
	}
	gpus[0].FreeMemory = gpus[0].TotalMemory
	if got := pick.loadContext(gpus, host); got != 256<<10 || got == client.ContextLength() {
		t.Fatalf("expected a larger window after eviction, got %d", got)
	}
	if s.activeLoading != nil || !client.closeCalled.Load() {
		t.Fatal("retry would reuse the MLX client with its pre-eviction context")
	}
}

func TestRunSizingRunnerReuse(t *testing.T) {
	m := &Model{Name: "test", ModelPath: "test"}
	opts := api.DefaultOptions()
	opts.NumCtx = 64 << 10
	r := &runnerRef{llama: &mockRunner{}, Options: &opts, numCtxAuto: true, recommended: true, contextShift: true}
	r.model.Store(m)
	req := &LlmRequest{model: m, opts: opts, numCtxAuto: true, sizing: &runSizing{}}
	req.opts.NumCtx = 128 << 10
	if reason := r.reloadReason(t.Context(), req); reason != "" {
		t.Fatal(reason)
	}
	req.sizing = nil
	req.opts.NumCtx = 4096
	if !r.needsReload(t.Context(), req) {
		t.Fatal("normal client inherited recommended window")
	}
	r.recommended = false
	req.sizing = &runSizing{}
	if !r.needsReload(t.Context(), req) {
		t.Fatal("sized run inherited unrelated window")
	}
}
