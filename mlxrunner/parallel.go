package mlxrunner

import (
	"log/slog"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/mlx"
)

// Prefill and drafting also allocate buffers outside the cache. Reserve a shared
// 4 GiB: the measured 4k–64k workloads on M2/M5 Macs included about 3 GiB of
// additional temporary prefill storage on the older, smaller Mac.
const parallelWorkspace = 4 << 30

// Agents need at least this much context, so never report less.
const minServingContext = 16 << 10

// servingWorkspace is what a prompt needs besides memory for each token.
const servingWorkspace = 1 << 30

// servingContextLength returns how long a context can get in the available
// memory. bytesPerToken is what the cache and reading a prompt need for each token.
func servingContextLength(trained int, bytesPerToken, available int64) int {
	return min(trained, max(minServingContext, int((available-servingWorkspace)/bytesPerToken)))
}

// attentionShape is the shape of a model's attention over the whole context.
type attentionShape struct {
	heads, kvHeads, keyDim, valueDim int
	dtype                            mlx.DType
}

// widest keeps the attention with the most heads.
func (a *attentionShape) widest(q, k, v *mlx.Array) {
	if q.Dim(1) > a.heads {
		*a = attentionShape{q.Dim(1), k.Dim(1), k.Dim(3), v.Dim(3), q.DType()}
	}
}

// scratchPerToken measures the memory that attention takes for each token of
// context while it reads a chunk of a prompt. For some shapes MLX keeps a score
// for every pair of tokens. That depends on the GPU and on the size of the chunk,
// so this also tries a shorter one, like the last of a prompt.
func (a attentionShape) scratchPerToken() (perToken int64) {
	if a.heads == 0 {
		return 0
	}
	const long, short = 4096, 3072
	chunk := prefillChunkSize()
	if mlx.CUDAIsAvailable() {
		// Skip the live probe if materialized attention scores could exhaust
		// currently free VRAM during load (e.g. while another model is resident).
		qkv := int64(a.heads*chunk*a.keyDim+a.kvHeads*long*(a.keyDim+a.valueDim)) * 4
		scores := int64(a.heads) * int64(chunk) * int64(long) * 8 // score + softmax
		if free, err := mlx.FreeMemory(); err != nil || int64(free) < qkv+scores {
			return 0
		}
	}
	scratch := func(chunk, context int) (bytes int) {
		mlx.Scoped(func() {
			q := mlx.Zeros(a.dtype, 1, a.heads, chunk, a.keyDim)
			k := mlx.Zeros(a.dtype, 1, a.kvHeads, context, a.keyDim)
			v := mlx.Zeros(a.dtype, 1, a.kvHeads, context, a.valueDim)
			mlx.Eval(q, k, v)
			mlx.DefaultStream().Synchronize() // the last measurement can still hold memory
			before := mlx.ActiveMemory()
			bytes = mlx.MeasurePeakMemory(func() {
				mlx.Eval(mlx.FastScaledDotProductAttention(q, k, v, 1, mlx.FastSDPANoWindow, "causal", nil))
			}) - before
		})
		return bytes
	}
	for _, chunk := range []int{chunk, chunk * 3 / 4} {
		perToken = max(perToken, int64(scratch(chunk, long)-scratch(chunk, short))/(long-short))
	}
	mlx.DefaultStream().Synchronize()
	mlx.ClearCache()
	return perToken
}

// configureContext picks the context to report: the one that was asked for, or
// how long it can get before the GPU runs out of memory. Requests can still use
// the full trained context, but that's slow once it doesn't fit.
func (r *Runner) configureContext() {
	r.servingContext = r.contextLength
	if r.requestedContext > 0 {
		r.servingContext = min(r.contextLength, r.requestedContext)
		return
	}
	if r.cacheContextBytes <= 0 {
		return
	}
	available, err := availableMemory(r.otherModels)
	if err != nil {
		slog.Warn("Unable to read free GPU memory; reporting the full context", "error", err)
		return
	}
	cache := r.cacheContextBytes / int64(parallelContextLength(r.contextLength, 0))
	scratch := r.attention.scratchPerToken()
	bytesPerToken := cache + scratch
	if bytesPerToken <= 0 {
		return
	}
	r.servingContext = servingContextLength(r.contextLength, bytesPerToken, available)
	r.fullMemory = uint64(int64(mlx.ActiveMemory()) + servingWorkspace + int64(r.contextLength)*bytesPerToken)
	slog.Info("MLX context", "context_length", r.servingContext, "max", r.contextLength, "available", available, "cache_per_token", cache, "scratch_per_token", scratch)
}

// availableMemory returns how much more memory this process can use on the GPU,
// without the other models. A Mac doesn't count what they use.
func availableMemory(otherModels int64) (int64, error) {
	overhead := int64(envconfig.GpuOverhead())
	if mlx.CUDAIsAvailable() {
		free, err := mlx.FreeMemory()
		return int64(free) + otherModels - overhead, err
	}
	limit, err := mlx.MaxRecommendedWorkingSetSize()
	return int64(limit) - int64(mlx.ActiveMemory()) - overhead, err
}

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

func (r *Runner) configureParallelism() {
	if r.parallel > 0 {
		return
	}
	r.parallel = 1
	// Automatic capacity is qualified on Metal. Other backends retain the
	// existing serial default until their device budgets are qualified too.
	if !mlx.MetalIsAvailable() || r.fullContextBytes <= 0 {
		return
	}
	available, err := availableMemory(r.otherModels)
	if err != nil {
		return
	}
	monitor, err := discover.NewMemoryMonitor()
	if err != nil {
		return
	}
	defer monitor.Close()
	memory, err := monitor.Read()
	if err != nil || memory.Pressure >= discover.PressureElevated || memory.FreeMemoryAboveTarget != nil && *memory.FreeMemoryAboveTarget < 0 {
		return
	}
	headroom := min(available, memory.AvailableRAM)
	r.parallel = defaultParallelism(r.fullContextBytes, headroom)
	slog.Info("MLX automatic parallelism", "parallel", r.parallel, "context_length", r.contextLength,
		"projected_context_length", parallelContextLength(r.contextLength, r.requestedContext),
		"full_context_bytes", r.fullContextBytes, "workspace", parallelWorkspace, "headroom", headroom)
}
