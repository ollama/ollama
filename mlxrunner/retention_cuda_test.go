//go:build linux || windows

package mlxrunner

import (
	"errors"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDAUnsupportedRetention(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("CUDA device required")
		}
		monitor, err := newParallelMemoryMonitor()
		if err == nil {
			monitor.Close()
			t.Skip("requires unsupported GPU memory monitoring")
		}
		if !errors.Is(err, errors.ErrUnsupported) {
			t.Fatal(err)
		}
		s := &batchScheduler{}
		s.slots = []*batchSlot{{cache: &prefixCache{}}}
		s.r = &Runner{parallel: 4}
		s.trimSnapshots(nil, -1)
		if s.retention == nil || s.retention.enabled() || s.retention.checkTimer(false) != nil {
			t.Fatal("scheduler enabled adaptive history without an observer")
		}
		r := &Runner{parallel: 4}
		if got := r.snapshotLimit(); got != 2<<30 {
			t.Fatalf("history allowance per slot = %d, want 2 GiB", got)
		}
	})
}
