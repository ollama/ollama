package mlxrunner

import (
	"errors"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestWindowsRetentionObserver(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("requires a CUDA device")
		}
		host, err := newParallelMemoryMonitor()
		if errors.Is(err, errors.ErrUnsupported) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer host.Close()
		observer := &retentionMonitor{memory: host}
		memory, err := observer.Read()
		if err != nil {
			t.Fatal(err)
		}
		if memory.sampledAt.IsZero() || memory.limit < 0 || memory.available.commit == math.MaxInt64 || memory.available.device == math.MaxInt64 {
			t.Fatalf("invalid observation: %+v", memory)
		}
		t.Logf("Windows iGPU observation: %+v", memory)
	})
}
