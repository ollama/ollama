package llm

import (
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

// TestStartLlamaServerUnifiedKVForParallelSlots verifies that parallel
// generation slots use a unified KV cache so non-adjacent slots do not
// regress decode throughput, while single-slot requests keep the default.
func TestStartLlamaServerUnifiedKVForParallelSlots(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("test uses a shell script as the llama-server binary")
	}

	dir := t.TempDir()
	exe := filepath.Join(dir, "llama-server")
	if err := os.WriteFile(exe, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	oldLibOllamaPath := ml.LibOllamaPath
	ml.LibOllamaPath = dir
	t.Cleanup(func() { ml.LibOllamaPath = oldLibOllamaPath })

	tests := []struct {
		name        string
		numParallel int
		decision    bool
		want        bool
	}{
		{name: "single slot omits unified kv", numParallel: 1, want: false},
		{name: "two parallel slots enable unified kv", numParallel: 2, want: true},
		{name: "three parallel slots enable unified kv", numParallel: 3, want: true},
		{name: "four parallel slots enable unified kv", numParallel: 4, want: true},
		{name: "decision keeps unified kv", numParallel: 1, decision: true, want: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cmd, _, err := startLlamaServer(llamaServerLaunchConfig{
				modelPath:   filepath.Join(dir, "model.gguf"),
				opts:        api.Options{Runner: api.Runner{NumCtx: 2048}},
				numParallel: tt.numParallel,
				decision:    tt.decision,
			}, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			defer func() {
				_ = cmd.Process.Kill()
				_ = cmd.Wait()
			}()

			if got := slices.Contains(cmd.Args, "--kv-unified"); got != tt.want {
				t.Fatalf("startLlamaServer args = %v, --kv-unified = %v, want %v", cmd.Args, got, tt.want)
			}
		})
	}
}
