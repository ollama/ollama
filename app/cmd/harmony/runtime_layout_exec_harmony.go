//go:build harmonyos

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// Existing executable builds retain their previous paths/identity/context.
// Native service mode provides separate implementations, never runtime fallback.
func harmonyRuntimeLayout(exe string) (harmonyRuntimePaths, error) {
	bin := filepath.Dir(exe)
	server := filepath.Clean(filepath.Join(bin, "..", "lib", "ollama", "llama-server"))
	components := map[string]string{
		"ollama-app": exe, "ollama": filepath.Join(bin, "ollama"), "llama-server": server,
		"pico-service-launcher": filepath.Join(bin, "pico-service-launcher"), "pico-storage-probe": filepath.Join(bin, "pico-storage-probe"),
	}
	// Measure the binaries visible to this process after an HNP upgrade.
	// Older CPU-only and 9B packages do not have a Qwen4 worker pair.
	runners := filepath.Dir(server)
	for _, path := range []string{
		filepath.Join(runners, "..", "libllama-kirin-npu.so"),
		filepath.Join(runners, "ollama-qwen4-x90"),
		filepath.Join(runners, "ollama-qwen4-x90-long"),
	} {
		fi, err := os.Stat(path)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return harmonyRuntimePaths{}, err
		}
		if !fi.Mode().IsRegular() {
			return harmonyRuntimePaths{}, fmt.Errorf("invalid runtime component %s", filepath.Base(path))
		}
		components[filepath.Base(path)] = path
	}
	if (components["ollama-qwen4-x90"] == "") != (components["ollama-qwen4-x90-long"] == "") {
		return harmonyRuntimePaths{}, fmt.Errorf("incomplete Qwen4 X90 runtime")
	}
	return harmonyRuntimePaths{BinRoot: bin, Server: server, Components: components}, nil
}
func harmonySelfShutdownIdentity(exe string) (serverIdentity, error) {
	return serverProcess(os.Getpid(), exe)
}
func harmonyAppContext(parent context.Context) (context.Context, context.CancelFunc) {
	return executableAppContext(parent)
}
func configureHarmonyCore(c *harmonyCore) *harmonyCore { return c }
func configureHarmonyServer(*harmonyServer)            {}
func harmonyManagedInspect(context.Context, string, string) (harmonyModelFile, bool, error) {
	return harmonyModelFile{}, false, nil
}
func harmonyManagedStorageProbe(context.Context, int, unix.Stat_t, string) (*storageNativeResult, string, bool, error) {
	return nil, "", false, nil
}
