package mlxrunner

import (
	"errors"
	"fmt"
	"log/slog"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/mlx"
)

// Prefill and drafting also allocate buffers outside the cache. Reserve a shared
// 4 GiB: the measured 4k–64k workloads on M2/M5 Macs included about 3 GiB of
// additional temporary prefill storage on the older, smaller Mac.
const parallelWorkspace = 4 << 30

// num_ctx is a sizing hint. Requests can still use the full trained context.
func parallelContextLength(trained, requested int) int {
	length := min(trained, 256*1024)
	if requested > 0 {
		length = min(length, requested)
	}
	return length
}

func defaultParallelism(fullContextBytes, headroom int64) int {
	if fullContextBytes <= 0 || headroom <= parallelWorkspace {
		return 1
	}
	for _, parallel := range []int{8, 4, 2} {
		if fullContextBytes <= (headroom-parallelWorkspace)/int64(parallel) {
			return parallel
		}
	}
	return 1
}

func (r *Runner) configureParallelism(monitor *discover.MemoryMonitor) {
	if r.parallel > 0 {
		return
	}
	r.parallel = 1
	if r.fullContextBytes <= 0 || monitor == nil {
		return
	}
	memory, err := readGPUMemory(monitor)
	if err == nil && memory.GPU.Integrated && memory.Pressure == discover.PressureUnknown {
		// Cumulative OS counters need a baseline before reporting activity.
		// A known first observation, including Metal's, needs no second read.
		memory, err = readGPUMemory(monitor)
	}
	if err != nil {
		return
	}
	headroom, err := parallelMemoryHeadroom(memory)
	if err != nil {
		return
	}
	r.parallel = defaultParallelism(r.fullContextBytes, headroom)
	slog.Info("MLX automatic parallelism", "parallel", r.parallel, "context_length", r.contextLength,
		"projected_context_length", parallelContextLength(r.contextLength, r.parallelContext),
		"full_context_bytes", r.fullContextBytes, "workspace", parallelWorkspace, "headroom", headroom)
}

// Startup sizing owns a short-lived monitor, separate from runtime retention's
// pressure baseline. No observation is consumed before the weights are loaded.
func newParallelMemoryMonitor() (*discover.MemoryMonitor, error) {
	device, err := mlx.DefaultDevice().ID()
	if err != nil {
		return nil, err
	}
	return discover.NewMemoryMonitor(&device)
}

func parallelMemoryHeadroom(memory discover.MemoryHeadroom) (int64, error) {
	if memory.GPU == nil {
		return 0, fmt.Errorf("GPU memory observation unavailable")
	}
	switch memory.GPU.Library {
	case "Metal":
		return metalParallelHeadroom(memory)
	case "CUDA":
		return cudaParallelHeadroom(memory)
	default:
		return 0, fmt.Errorf("%w: MLX parallel sizing for %s", errors.ErrUnsupported, memory.GPU.Library)
	}
}
