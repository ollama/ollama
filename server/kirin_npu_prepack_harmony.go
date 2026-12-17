//go:build harmonyos

package server

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int (*kirin_npu_prepack_progress_fn)(uint32_t completed_units, uint32_t total_units, void *user_data);

typedef struct kirin_npu_probe_info {
	uint32_t struct_size;
	int32_t  supported;
	int32_t  cache_ready;
	uint64_t estimated_cache_bytes;
	uint64_t layout_schema_hash;
	char     model_tag[64];
	char     reason[128];
} kirin_npu_probe_info_t;

typedef struct kirin_npu_prepack_params {
	uint32_t                      struct_size;
	const char                   *gguf_path;
	const char                   *cache_dir;
	uint32_t                      n_threads;
	uint32_t                      force_rebuild;
	kirin_npu_prepack_progress_fn progress_cb;
	void                         *user_data;
} kirin_npu_prepack_params_t;

typedef int32_t (*kirin_npu_probe_gguf_fn)(const char *gguf_path, const char *cache_dir, kirin_npu_probe_info_t *out_info);
typedef int32_t (*kirin_npu_prepack_gguf_fn)(const kirin_npu_prepack_params_t *params, char *out_cache_path, size_t out_cache_path_cap);

extern int goKirinNPUPrepackProgress(uint32_t completed, uint32_t total, uintptr_t handle);

static int kirin_npu_progress_trampoline(uint32_t completed, uint32_t total, void *user_data) {
	return goKirinNPUPrepackProgress(completed, total, (uintptr_t)user_data);
}

static void *kirin_npu_dlopen(const char *path) {
	return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}

static void *kirin_npu_dlsym(void *handle, const char *sym) {
	return dlsym(handle, sym);
}

static int32_t kirin_npu_call_probe(void *fn_ptr, const char *gguf_path, const char *cache_dir, kirin_npu_probe_info_t *out_info) {
	kirin_npu_probe_gguf_fn fn = (kirin_npu_probe_gguf_fn)fn_ptr;
	out_info->struct_size = (uint32_t)sizeof(kirin_npu_probe_info_t);
	return fn(gguf_path, cache_dir, out_info);
}

static int32_t kirin_npu_call_prepack(
	void *fn_ptr,
	const char *gguf_path,
	const char *cache_dir,
	uint32_t n_threads,
	uint32_t force_rebuild,
	uintptr_t cb_handle,
	char *out_path,
	size_t out_cap)
{
	kirin_npu_prepack_gguf_fn fn = (kirin_npu_prepack_gguf_fn)fn_ptr;
	kirin_npu_prepack_params_t p;
	memset(&p, 0, sizeof(p));
	p.struct_size   = (uint32_t)sizeof(p);
	p.gguf_path     = gguf_path;
	p.cache_dir     = cache_dir;
	p.n_threads     = n_threads;
	p.force_rebuild = force_rebuild;
	if (cb_handle != 0) {
		p.progress_cb = kirin_npu_progress_trampoline;
		p.user_data   = (void *)cb_handle;
	}
	return fn(&p, out_path, out_cap);
}
*/
import "C"

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"runtime/cgo"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/manifest"
)

type kirinNPUPrepackHandle struct {
	once      sync.Once
	probeFn   unsafe.Pointer
	prepackFn unsafe.Pointer
	path      string
	ready     bool
}

var kirinNPUPrepacker kirinNPUPrepackHandle

type kirinNPUPrepackProgressState struct {
	ctx            context.Context
	fn             func(api.ProgressResponse)
	estimatedBytes int64
}

//export goKirinNPUPrepackProgress
func goKirinNPUPrepackProgress(completed C.uint32_t, total C.uint32_t, handle C.uintptr_t) C.int {
	if handle == 0 {
		return 0
	}
	st, ok := cgo.Handle(handle).Value().(*kirinNPUPrepackProgressState)
	if !ok || st == nil {
		return 0
	}
	if st.ctx != nil && st.ctx.Err() != nil {
		return 1
	}
	if st.fn != nil && total > 0 {
		var done int64
		if st.estimatedBytes > 0 {
			done = (st.estimatedBytes * int64(completed)) / int64(total)
		} else {
			done = int64(completed)
		}
		tot := st.estimatedBytes
		if tot <= 0 {
			tot = int64(total)
		}
		st.fn(api.ProgressResponse{
			Status:    "preparing NPU cache",
			Total:     tot,
			Completed: done,
		})
	}
	return 0
}

func isKirinPrepackEnvDisabled(key string) bool {
	v, ok := os.LookupEnv(key)
	if !ok {
		return false
	}
	v = strings.TrimSpace(strings.ToLower(v))
	return v == "0" || v == "false" || v == "no" || v == "off"
}

func resolveKirinNPUPluginCandidates() []string {
	var candidates []string
	if custom := strings.TrimSpace(os.Getenv("LLAMA_KIRIN_NPU_PLUGIN")); custom != "" {
		candidates = append(candidates, custom)
	}
	if exe, err := os.Executable(); err == nil && exe != "" {
		exeDir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Clean(filepath.Join(exeDir, "..", "lib", "libllama-kirin-npu.so")),
			filepath.Join(exeDir, "libllama-kirin-npu.so"),
		)
	}
	candidates = append(candidates, "libllama-kirin-npu.so")
	return candidates
}

func resolveKirinNPUCacheDirServer() string {
	if existing := strings.TrimSpace(os.Getenv("LLAMA_KIRIN_NPU_CACHE_DIR")); existing != "" {
		return existing
	}
	if modelsDir := envconfig.Models(); modelsDir != "" {
		dir := filepath.Join(modelsDir, "kirin-npu-cache")
		if err := os.MkdirAll(dir, 0o755); err == nil {
			return dir
		}
	}
	dir := filepath.Join(os.TempDir(), "kirin-npu-cache")
	_ = os.MkdirAll(dir, 0o755)
	return dir
}

func (h *kirinNPUPrepackHandle) init() bool {
	if runtime.GOARCH != "arm64" {
		return false
	}
	if isKirinPrepackEnvDisabled("LLAMA_KIRIN_NPU") || isKirinPrepackEnvDisabled("LLAMA_KIRIN_NPU_PREPACK") {
		return false
	}
	h.once.Do(func() {
		for _, cand := range resolveKirinNPUPluginCandidates() {
			if strings.Contains(cand, string(os.PathSeparator)) {
				if info, err := os.Stat(cand); err != nil || info.IsDir() {
					continue
				}
			}
			cpath := C.CString(cand)
			dl := C.kirin_npu_dlopen(cpath)
			C.free(unsafe.Pointer(cpath))
			if dl == nil {
				continue
			}
			cProbe := C.CString("kirin_npu_probe_gguf")
			cPrepack := C.CString("kirin_npu_prepack_gguf")
			pFn := C.kirin_npu_dlsym(dl, cProbe)
			rFn := C.kirin_npu_dlsym(dl, cPrepack)
			C.free(unsafe.Pointer(cProbe))
			C.free(unsafe.Pointer(cPrepack))
			if pFn != nil && rFn != nil {
				h.probeFn = pFn
				h.prepackFn = rFn
				h.path = cand
				h.ready = true
				slog.Info("kirin-npu: prepack interface ready", "plugin", cand)
				return
			}
		}
	})
	return h.ready
}

func prepareKirinNPUCacheForBlob(ctx context.Context, ggufPath string, fn func(api.ProgressResponse)) {
	if isQwen4X90Blob(ggufPath) {
		return
	}
	if ggufPath == "" || !kirinNPUPrepacker.init() {
		return
	}
	cacheDir := resolveKirinNPUCacheDirServer()
	cGGUF := C.CString(ggufPath)
	defer C.free(unsafe.Pointer(cGGUF))
	cDir := C.CString(cacheDir)
	defer C.free(unsafe.Pointer(cDir))

	var info C.kirin_npu_probe_info_t
	st := C.kirin_npu_call_probe(kirinNPUPrepacker.probeFn, cGGUF, cDir, &info)
	if st != 0 || info.supported == 0 {
		return
	}
	tag := C.GoString(&info.model_tag[0])
	if info.cache_ready != 0 {
		slog.Info("kirin-npu: compatible .x90pack cache already ready", "model_tag", tag, "blob", filepath.Base(ggufPath))
		return
	}

	t0 := time.Now()
	slog.Info("kirin-npu: pre-repacking supported GGUF for Kirin X90 NPU",
		"model_tag", tag, "blob", filepath.Base(ggufPath), "cache_dir", cacheDir)
	if fn != nil {
		fn(api.ProgressResponse{
			Status:    "preparing NPU cache",
			Total:     int64(info.estimated_cache_bytes),
			Completed: 0,
		})
	}

	state := &kirinNPUPrepackProgressState{
		ctx:            ctx,
		fn:             fn,
		estimatedBytes: int64(info.estimated_cache_bytes),
	}
	cbHandle := cgo.NewHandle(state)
	defer cbHandle.Delete()

	var outBuf [1024]C.char
	rc := C.kirin_npu_call_prepack(
		kirinNPUPrepacker.prepackFn,
		cGGUF,
		cDir,
		0,
		0,
		C.uintptr_t(cbHandle),
		&outBuf[0],
		C.size_t(len(outBuf)),
	)
	if rc == 0 {
		outPath := C.GoString(&outBuf[0])
		slog.Info("kirin-npu: pre-repack completed",
			"model_tag", tag, "cache", outPath, "duration", time.Since(t0).Round(time.Millisecond))
		if fn != nil {
			fn(api.ProgressResponse{Status: "NPU cache ready"})
		}
	} else {
		slog.Warn("kirin-npu: pre-repack did not complete (will repack lazily on load)",
			"status", int(rc), "blob", filepath.Base(ggufPath))
	}
}

func isKirinNPUPrepackMediaType(mediaType string) bool {
	return mediaType == "application/vnd.ollama.image.model" ||
		mediaType == "application/vnd.ollama.image.projector"
}

func prepareKirinNPUCacheForLayers(ctx context.Context, layers []manifest.Layer, fn func(api.ProgressResponse)) {
	for _, layer := range layers {
		if !isKirinNPUPrepackMediaType(layer.MediaType) || layer.Digest == "" {
			continue
		}
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			continue
		}
		prepareKirinNPUCacheForBlob(ctx, blobPath, fn)
	}
}

func prepareKirinNPUCacheForModelLayers(ctx context.Context, layers []*modelLayer, fn func(api.ProgressResponse)) {
	for _, layer := range layers {
		if layer == nil || !isKirinNPUPrepackMediaType(layer.MediaType) || layer.Digest == "" {
			continue
		}
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			continue
		}
		prepareKirinNPUCacheForBlob(ctx, blobPath, fn)
	}
}

func removeKirinNPUCacheForBlobs(digests ...string) {
	if runtime.GOARCH != "arm64" || len(digests) == 0 {
		return
	}
	cacheDir := resolveKirinNPUCacheDirServer()
	if cacheDir == "" {
		return
	}
	for _, digest := range digests {
		blobPath, err := manifest.BlobsPath(digest)
		if err != nil {
			continue
		}
		cpath := filepath.Join(cacheDir, filepath.Base(blobPath)+".x90pack")
		if err := os.Remove(cpath); err == nil {
			slog.Info("kirin-npu: removed orphaned .x90pack cache", "path", cpath)
		} else if !errors.Is(err, os.ErrNotExist) {
			slog.Debug("kirin-npu: could not remove .x90pack cache", "path", cpath, "error", err)
		}
	}
}

func pruneKirinNPUCache() {
	if runtime.GOARCH != "arm64" {
		return
	}
	cacheDir := resolveKirinNPUCacheDirServer()
	if cacheDir == "" {
		return
	}
	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		return
	}
	blobsDir := filepath.Join(envconfig.Models(), "blobs")
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		fullPath := filepath.Join(cacheDir, name)
		// Clean up stale temp files left by an interrupted prepack on previous startup.
		if strings.Contains(name, ".x90pack.tmp.") {
			if err := os.Remove(fullPath); err == nil {
				slog.Info("kirin-npu: removed stale .x90pack temp file", "path", fullPath)
			}
			continue
		}
		if !strings.HasSuffix(name, ".x90pack") {
			continue
		}
		blobName := strings.TrimSuffix(name, ".x90pack")
		if _, err := os.Stat(filepath.Join(blobsDir, blobName)); errors.Is(err, os.ErrNotExist) {
			if err := os.Remove(fullPath); err == nil {
				slog.Info("kirin-npu: pruned orphaned .x90pack cache", "path", fullPath)
			}
		}
	}
}

func hasKirinNPUPluginBinary() bool {
	if runtime.GOARCH != "arm64" || isKirinPrepackEnvDisabled("LLAMA_KIRIN_NPU") {
		return false
	}
	for _, candidate := range resolveKirinNPUPluginCandidates() {
		if !strings.ContainsRune(candidate, filepath.Separator) {
			continue
		}
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return true
		}
	}
	return false
}

func isCloudRecommendationName(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	return strings.HasSuffix(lower, ":cloud") || strings.HasSuffix(lower, "-cloud")
}

func mergeKirinNPUModelRecommendations(recs []api.ModelRecommendation) []api.ModelRecommendation {
	if qwen4X90Available() {
		recs = recommendQwen4X90(recs)
	}
	if !hasKirinNPUPluginBinary() {
		return recs
	}
	const npuModel = "qwen3.5:9b"
	npuRec := api.ModelRecommendation{
		Model:       npuModel,
		Description: "Kirin NPU accelerated reasoning, coding, and visual understanding locally",
		VRAMBytes:   6 * 1024 * 1024 * 1024,
		Thinking: &api.ModelRecommendationThinking{
			Values:  []any{false, true},
			Default: true,
		},
	}
	for _, r := range recs {
		if strings.EqualFold(strings.TrimSpace(r.Model), npuModel) {
			npuRec = r
			break
		}
	}
	out := make([]api.ModelRecommendation, 0, len(recs)+1)
	inserted := false
	for _, r := range recs {
		name := strings.TrimSpace(r.Model)
		if strings.EqualFold(name, npuModel) || strings.EqualFold(name, "qwen3.5:4b") {
			continue
		}
		if !inserted && !isCloudRecommendationName(r.Model) {
			out = append(out, npuRec)
			inserted = true
		}
		out = append(out, r)
	}
	if !inserted {
		out = append(out, npuRec)
	}
	return out
}

func isKirinNPUCacheReadyForGGUF(ggufPath string) bool {
	if isQwen4X90Blob(ggufPath) {
		return qwen4X90Ready(ggufPath)
	}
	if ggufPath == "" || !hasKirinNPUPluginBinary() {
		return false
	}
	cacheDir := resolveKirinNPUCacheDirServer()
	if cacheDir == "" {
		return false
	}
	cacheFile := filepath.Join(cacheDir, filepath.Base(ggufPath)+".x90pack")
	if info, err := os.Stat(cacheFile); err != nil || info.IsDir() || info.Size() == 0 {
		return false
	}
	if !kirinNPUPrepacker.init() {
		return false
	}
	cGGUF := C.CString(ggufPath)
	defer C.free(unsafe.Pointer(cGGUF))
	cDir := C.CString(cacheDir)
	defer C.free(unsafe.Pointer(cDir))

	var info C.kirin_npu_probe_info_t
	st := C.kirin_npu_call_probe(kirinNPUPrepacker.probeFn, cGGUF, cDir, &info)
	return st == 0 && info.supported != 0 && info.cache_ready != 0
}

const (
	kirinNPUMaxBatchSlots     = 16
	kirinNPUDefaultBatchSlots = 4
	kirinNPUMaxTotalKVTokens  = 282624 // 12 banks * 368 pages * 64 tokens
)

func kirinNPUSafeParallelCap(numCtx int, requested int, explicit bool) int {
	limit := kirinNPUMaxBatchSlots
	if numCtx > 0 {
		byKV := kirinNPUMaxTotalKVTokens / numCtx
		if byKV < limit {
			limit = byKV
		}
	}
	if limit < 1 {
		limit = 1
	}
	target := requested
	if !explicit {
		target = kirinNPUDefaultBatchSlots
	}
	if target < 1 {
		target = 1
	}
	if target > limit {
		target = limit
	}
	return target
}

func kirinNPUResolveParallel(modelPath string, modelFamily string, numCtx int, requested int) (int, bool) {
	if modelFamily != "qwen35" || modelPath == "" || !hasKirinNPUPluginBinary() {
		return 0, false
	}
	if !kirinNPUPrepacker.init() {
		return 0, false
	}
	cGGUF := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cGGUF))
	cDir := C.CString(resolveKirinNPUCacheDirServer())
	defer C.free(unsafe.Pointer(cDir))

	var info C.kirin_npu_probe_info_t
	if C.kirin_npu_call_probe(kirinNPUPrepacker.probeFn, cGGUF, cDir, &info) != 0 || info.supported == 0 {
		return 0, false
	}
	_, explicit := os.LookupEnv("OLLAMA_NUM_PARALLEL")
	return kirinNPUSafeParallelCap(numCtx, requested, explicit), true
}
