package discover

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/ollama/ollama/ml"
)

const (
	gpuHintVersion       = 1
	maxGPUHintBytes      = 64 << 10
	displayClassNVIDIAID = `ven_10de`
)

type backendCachePlatform struct {
	goos             string
	libraryRoot      string
	cachePath        string
	cachePathErr     error
	config           discoveryConfig
	overridesPresent bool
	display          displayIdentity
	displayErr       error
}

type discoveryConfig struct {
	GOOS          string `json:"goos"`
	GOARCH        string `json:"goarch"`
	Vulkan        string `json:"vulkan,omitempty"`
	IntegratedGPU string `json:"integrated_gpu,omitempty"`
}

type displayIdentity struct {
	InstanceID    string `json:"instance_id"`
	DriverVersion string `json:"driver_version"`
}

type fileFingerprint struct {
	Name            string `json:"name"`
	Size            int64  `json:"size"`
	ModTimeUnixNano int64  `json:"mod_time_unix_nano"`
}

type candidateFingerprint struct {
	Name  string            `json:"name"`
	Files []fileFingerprint `json:"files"`
}

type staticDiscoveryInputs struct {
	Config     discoveryConfig        `json:"config"`
	Display    displayIdentity        `json:"display"`
	RootFiles  []fileFingerprint      `json:"root_files"`
	Candidates []candidateFingerprint `json:"candidates"`
}

type gpuIdentity struct {
	PCIID             string `json:"pci_id"`
	Description       string `json:"description"`
	ComputeMajor      int    `json:"compute_major"`
	ComputeMinor      int    `json:"compute_minor"`
	DriverMajor       int    `json:"driver_major,omitempty"`
	DriverMinor       int    `json:"driver_minor,omitempty"`
	NVIDIADriverMajor int    `json:"nvidia_driver_major,omitempty"`
}

// A hint selects which installed backend to probe first. Device memory and
// library paths always come from the current discovery run.
type gpuDiscoveryHint struct {
	Version      int         `json:"version"`
	Backend      string      `json:"backend"`
	StaticDigest string      `json:"static_digest"`
	GPU          gpuIdentity `json:"gpu"`
}

func discoveryConfigFor(goos, goarch string, lookup func(string) string) discoveryConfig {
	value := func(key string) string {
		return strings.Trim(strings.TrimSpace(lookup(key)), "\"'")
	}
	return discoveryConfig{
		GOOS:          goos,
		GOARCH:        goarch,
		Vulkan:        value("OLLAMA_VULKAN"),
		IntegratedGPU: value("OLLAMA_IGPU_ENABLE"),
	}
}

func discoveryOverridesPresent(lookup func(string) string) bool {
	for _, key := range []string{
		"OLLAMA_LLM_LIBRARY",
		"CUDA_VISIBLE_DEVICES",
		"HIP_VISIBLE_DEVICES",
		"ROCR_VISIBLE_DEVICES",
		"GGML_VK_VISIBLE_DEVICES",
		"GPU_DEVICE_ORDINAL",
		"HSA_OVERRIDE_GFX_VERSION",
		"GGML_BACKEND_PATH",
	} {
		if strings.TrimSpace(lookup(key)) != "" {
			return true
		}
	}
	return false
}

func validBackendName(name string) bool {
	if name == "" || name == "." || name == ".." || len(name) > 128 {
		return false
	}
	if strings.ContainsAny(name, `/\:`) || filepath.Base(name) != name {
		return false
	}
	return strings.HasPrefix(strings.ToLower(name), "cuda")
}

func validDisplayIdentity(display displayIdentity) bool {
	instanceID := strings.ToLower(strings.TrimSpace(display.InstanceID))
	return strings.HasPrefix(instanceID, `pci\`) &&
		strings.Contains(instanceID, displayClassNVIDIAID) &&
		strings.TrimSpace(display.DriverVersion) != ""
}

func fingerprintTopLevelFiles(dir string) ([]fileFingerprint, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	files := make([]fileFingerprint, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		if !entry.Type().IsRegular() {
			return nil, fmt.Errorf("non-regular runtime file %q", entry.Name())
		}
		info, err := entry.Info()
		if err != nil {
			return nil, err
		}
		files = append(files, fileFingerprint{
			Name:            entry.Name(),
			Size:            info.Size(),
			ModTimeUnixNano: info.ModTime().UnixNano(),
		})
	}
	if len(files) == 0 {
		return nil, errors.New("no top-level runtime files")
	}
	return files, nil
}

// Include every eligible backend so installing or updating an alternative
// triggers a new comparison. The candidate map has no stable iteration order.
func staticDiscoveryDigest(platform backendCachePlatform, candidates []bootstrapCandidate) (string, error) {
	rootFiles, err := fingerprintTopLevelFiles(platform.libraryRoot)
	if err != nil {
		return "", err
	}
	candidateFingerprints := make([]candidateFingerprint, 0, len(candidates))
	for _, candidate := range candidates {
		dir := candidate.dir
		if dir == "" {
			dir = platform.libraryRoot
		}
		files, err := fingerprintTopLevelFiles(dir)
		if err != nil {
			return "", err
		}
		name := candidate.backend
		if name == "" {
			name = "."
		}
		candidateFingerprints = append(candidateFingerprints, candidateFingerprint{Name: name, Files: files})
	}
	sort.Slice(candidateFingerprints, func(i, j int) bool {
		return candidateFingerprints[i].Name < candidateFingerprints[j].Name
	})
	inputs := staticDiscoveryInputs{
		Config:     platform.config,
		Display:    platform.display,
		RootFiles:  rootFiles,
		Candidates: candidateFingerprints,
	}
	data, err := json.Marshal(inputs)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

func gpuIdentityFromDevice(device ml.DeviceInfo) (gpuIdentity, error) {
	if device.Library != "CUDA" {
		return gpuIdentity{}, fmt.Errorf("expected CUDA device, got %q", device.Library)
	}
	identity := gpuIdentity{
		PCIID:             strings.ToLower(strings.TrimSpace(device.PCIID)),
		Description:       strings.TrimSpace(device.Description),
		ComputeMajor:      device.ComputeMajor,
		ComputeMinor:      device.ComputeMinor,
		DriverMajor:       device.DriverMajor,
		DriverMinor:       device.DriverMinor,
		NVIDIADriverMajor: device.NVIDIADriverMajor,
	}
	if !identity.valid() {
		return gpuIdentity{}, errors.New("incomplete CUDA GPU identity")
	}
	return identity, nil
}

func (identity gpuIdentity) valid() bool {
	return identity.PCIID != "" && identity.Description != "" &&
		identity.ComputeMajor > 0 && identity.ComputeMinor >= 0 &&
		identity.DriverMajor >= 0 && identity.DriverMinor >= 0 &&
		identity.NVIDIADriverMajor > 0
}

func validDigest(digest string) bool {
	if len(digest) != sha256.Size*2 {
		return false
	}
	_, err := hex.DecodeString(digest)
	return err == nil
}

func (hint gpuDiscoveryHint) valid() bool {
	return hint.Version == gpuHintVersion &&
		validBackendName(hint.Backend) &&
		validDigest(hint.StaticDigest) &&
		hint.GPU.valid()
}

func loadGPUHints(path string) (gpuDiscoveryHint, error) {
	if path == "" {
		return gpuDiscoveryHint{}, errors.New("empty GPU hint path")
	}
	file, err := os.Open(path)
	if err != nil {
		return gpuDiscoveryHint{}, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxGPUHintBytes+1))
	if err != nil {
		return gpuDiscoveryHint{}, err
	}
	if len(data) > maxGPUHintBytes {
		return gpuDiscoveryHint{}, errors.New("GPU hint file too large")
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	var hint gpuDiscoveryHint
	if err := decoder.Decode(&hint); err != nil {
		return gpuDiscoveryHint{}, err
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return gpuDiscoveryHint{}, errors.New("trailing data in GPU hint file")
	}
	if !hint.valid() {
		return gpuDiscoveryHint{}, errors.New("invalid GPU hint")
	}
	return hint, nil
}

func saveGPUHints(path string, hint gpuDiscoveryHint) error {
	if path == "" {
		return errors.New("empty GPU hint path")
	}
	if !hint.valid() {
		return errors.New("refusing to save invalid GPU hint")
	}
	data, err := json.MarshalIndent(hint, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	file, err := os.CreateTemp(dir, ".gpu-discovery-*.tmp")
	if err != nil {
		return err
	}
	tmpName := file.Name()
	defer os.Remove(tmpName)
	if _, err := file.Write(data); err != nil {
		file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(tmpName, path)
}

func matchHintCandidate(candidates []bootstrapCandidate, backend string) (bootstrapCandidate, bool) {
	if !validBackendName(backend) {
		return bootstrapCandidate{}, false
	}
	var matched bootstrapCandidate
	matches := 0
	for _, candidate := range candidates {
		if candidate.dir != "" && candidate.backend != "" && strings.EqualFold(candidate.backend, backend) {
			matched = candidate
			matches++
		}
	}
	if matches != 1 || !validBackendName(matched.backend) {
		return bootstrapCandidate{}, false
	}
	return matched, true
}

func candidateForDevice(candidates []bootstrapCandidate, device ml.DeviceInfo) (bootstrapCandidate, bool) {
	if len(device.LibraryPath) == 0 {
		return bootstrapCandidate{}, false
	}
	return matchHintCandidate(candidates, filepath.Base(device.LibraryPath[len(device.LibraryPath)-1]))
}

func hintMatchesDevice(device ml.DeviceInfo, candidate bootstrapCandidate, hint gpuDiscoveryHint) bool {
	if device.Library != "CUDA" || len(device.LibraryPath) == 0 {
		return false
	}
	if !strings.EqualFold(filepath.Base(device.LibraryPath[len(device.LibraryPath)-1]), candidate.backend) {
		return false
	}
	identity, err := gpuIdentityFromDevice(device)
	return err == nil && identity == hint.GPU
}

func (p backendCachePlatform) canUseHint(candidates []bootstrapCandidate) bool {
	return p.goos == "windows" && len(candidates) > 1 && !p.overridesPresent &&
		p.cachePath != "" && p.cachePathErr == nil && p.displayErr == nil && validDisplayIdentity(p.display)
}

func tryCachedBootstrapDevices(
	ctx context.Context,
	platform backendCachePlatform,
	candidates []bootstrapCandidate,
	probe probeDevicesFunc,
) ([]ml.DeviceInfo, bool) {
	if !platform.canUseHint(candidates) {
		return nil, false
	}
	hint, err := loadGPUHints(platform.cachePath)
	if err != nil {
		slog.Debug("GPU backend hint unavailable", "error", err)
		return nil, false
	}
	candidate, ok := matchHintCandidate(candidates, hint.Backend)
	if !ok {
		slog.Debug("GPU backend hint refers to unavailable backend", "backend", hint.Backend)
		return nil, false
	}
	digest, err := staticDiscoveryDigest(platform, candidates)
	if err != nil || digest != hint.StaticDigest {
		slog.Debug("GPU backend hint invalidated by current hardware, driver, runtime, or config", "backend", hint.Backend)
		return nil, false
	}

	live, err := probeBootstrapCandidate(ctx, candidate, nil, bootstrapTimeoutFor(platform.goos), probe)
	if err != nil {
		slog.Debug("GPU backend hint probe failed; falling back to full discovery", "backend", hint.Backend, "error", err)
		return nil, false
	}
	if len(live) != 1 || !hintMatchesDevice(live[0], candidate, hint) {
		slog.Debug("GPU backend hint probe did not match cached device", "backend", hint.Backend, "devices", len(live))
		return nil, false
	}
	validate := func(result []ml.DeviceInfo) bool {
		return len(result) == 1 && hintMatchesDevice(result[0], candidate, hint)
	}
	finalized := finalizeBootstrapDevices(ctx, live, probe, validate)
	if len(finalized) != 1 || !hintMatchesDevice(finalized[0], candidate, hint) {
		slog.Debug("GPU backend hint failed deep validation", "backend", hint.Backend, "devices", len(finalized))
		return nil, false
	}
	slog.Debug("using cached GPU backend hint", "backend", hint.Backend)
	return finalized, true
}

func saveBackendHintBestEffort(platform backendCachePlatform, candidates []bootstrapCandidate, devices []ml.DeviceInfo) {
	if !platform.canUseHint(candidates) {
		return
	}
	if len(devices) != 1 || devices[0].Library != "CUDA" {
		return
	}
	candidate, ok := candidateForDevice(candidates, devices[0])
	if !ok || !validBackendName(candidate.backend) {
		return
	}
	digest, err := staticDiscoveryDigest(platform, candidates)
	if err != nil {
		slog.Debug("not caching GPU backend hint", "error", err)
		return
	}
	gpu, err := gpuIdentityFromDevice(devices[0])
	if err != nil {
		slog.Debug("not caching GPU backend hint", "error", err)
		return
	}
	hint := gpuDiscoveryHint{
		Version:      gpuHintVersion,
		Backend:      candidate.backend,
		StaticDigest: digest,
		GPU:          gpu,
	}
	if !hint.valid() {
		return
	}
	if err := saveGPUHints(platform.cachePath, hint); err != nil {
		slog.Debug("failed to cache GPU backend hint", "error", err)
	}
}
