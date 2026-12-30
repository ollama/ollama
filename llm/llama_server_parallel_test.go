package llm

import (
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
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
		numCtx      int
		decision    bool
		want        bool
	}{
		{name: "single slot omits unified kv", numParallel: 1, want: false},
		{name: "two parallel slots enable unified kv", numParallel: 2, want: true},
		{name: "three parallel slots use the requested context cap", numParallel: 3, numCtx: 2051, want: true},
		{name: "four parallel slots enable unified kv", numParallel: 4, want: true},
		{name: "decision keeps unified kv", numParallel: 1, decision: true, want: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			numCtx := tt.numCtx
			if numCtx == 0 {
				numCtx = 2048
			}
			cmd, _, err := startLlamaServer(llamaServerLaunchConfig{
				modelPath:   filepath.Join(dir, "model.gguf"),
				opts:        api.Options{Runner: api.Runner{NumCtx: numCtx}},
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
			capIndex := slices.Index(cmd.Args, "--kv-unified-per-slot")
			if tt.want && !tt.decision {
				if capIndex == -1 || capIndex+1 == len(cmd.Args) || cmd.Args[capIndex+1] != strconv.Itoa(numCtx) {
					t.Fatalf("startLlamaServer args = %v, want a per-slot cap of %d", cmd.Args, numCtx)
				}
			} else if capIndex != -1 {
				t.Fatalf("startLlamaServer args = %v, want no per-slot cap", cmd.Args)
			}
			ctxIndex := slices.Index(cmd.Args, "-c")
			if ctxIndex == -1 || ctxIndex+1 == len(cmd.Args) || cmd.Args[ctxIndex+1] != strconv.Itoa(numCtx*tt.numParallel) {
				t.Fatalf("startLlamaServer args = %v, want total context %d", cmd.Args, numCtx*tt.numParallel)
			}
		})
	}
}
