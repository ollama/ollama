package mlx

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// TestLoadUncachedUsesReader fails if uncached loads silently fall back to
// the stock loader: only the uncached reader reports short reads this way.
func TestLoadUncachedUsesReader(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("only macOS loads uncached")
	}
	path := filepath.Join(t.TempDir(), "short.safetensors")
	if err := os.WriteFile(path, []byte("short"), 0o644); err != nil {
		t.Fatal(err)
	}
	withMLXThread(t, func(t *mlxthreadtest.T) {
		_, err := loadSafetensors(path, true)
		if err == nil || !strings.Contains(err.Error(), "[mlx_io_reader]") {
			t.Fatalf("loadSafetensors(uncached) error = %v, want one from the uncached reader", err)
		}
	})
}

func TestLoadUncachedMatchesSource(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.safetensors")
	withMLXThread(t, func(t *mlxthreadtest.T) {
		// Odd sizes put later payloads at unaligned file offsets, and the
		// last tensor spans several aligned bounce-buffer reads.
		want := map[string][]float32{
			"a": make([]float32, 3),
			"b": make([]float32, 1001),
			"c": make([]float32, 3<<20+7),
		}
		arrays := make(map[string]*Array, len(want))
		for name, values := range want {
			for i := range values {
				values[i] = float32(i%9973) + float32(len(name))
			}
			arrays[name] = FromValues(values, len(values))
			Eval(arrays[name])
		}
		if err := SaveSafetensors(path, arrays); err != nil {
			t.Fatalf("SaveSafetensors() error = %v", err)
		}

		got := 0
		for name, arr := range LoadUncached(path) {
			Eval(arr)
			if !slices.Equal(arr.Floats(), want[name]) {
				t.Fatalf("tensor %q differs from the saved values", name)
			}
			got++
		}
		if got != len(want) {
			t.Fatalf("loaded %d tensors, want %d", got, len(want))
		}
	})
}
