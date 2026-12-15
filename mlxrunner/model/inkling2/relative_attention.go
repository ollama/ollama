package inkling2

import (
	"math"
	"sync"

	"github.com/ollama/ollama/mlx"
)

var relativeAttentionParts = sync.OnceValue(func() int {
	if !mlx.MetalIsAvailable() {
		return 0
	}
	return relativeAttentionSplitParts(mlx.KernelArchitecture())
})

// relativeAttentionSplitParts is how many partial sums the split decode kernel
// reduces over the keys, or 0 to keep the stock graph. Larger GPUs split
// wider, as MLX's two-pass vector SDPA does.
func relativeAttentionSplitParts(architecture string) int {
	generation, size := mlx.AppleGPU(architecture)
	switch {
	case generation == 0:
		return 0
	case size == 'd':
		return 128
	case size == 's':
		return 64
	default:
		return 32
	}
}

// relativePositionAttention applies causal attention to one ordered sequence of
// BF16 keys and values. Q has shape [1, heads, queries, width], and K and V
// have shape [1, kvHeads, keys, width]. The queries cover the final positions
// of K. Each group of heads/kvHeads query heads shares one KV head.
//
// For a query and key separated by d positions, table[0, head, query, d]
// adds a score bias. Distances past the end of the table contribute zero.
// Each query also has a learned sink of shape [1, heads, queries, 1] with
// zero value. The query dtype (BF16 or FP32) controls the shifted bias, partial
// numerators and output. K, V, the bias table and sink stay in BF16.
// A positive window limits history to that many keys including the query's
// own position. Zero allows its entire history. Unsupported inputs return nil.
//
// The kernel reads its inputs in place. It is fastest when K and V are windows
// of a cache buffer that share one layout of contiguous 128-channel rows with a
// head stride of whole rows, and Q, the table and the sink are views with a
// contiguous last axis. Other layouts are read through their strides, one key
// at a time.
func relativePositionAttention(q, k, v, table, sink *mlx.Array, window int, scale float32) *mlx.Array {
	if !relativeAttentionShapes(q, k, v, table, sink, window) {
		return nil
	}
	queries := q.Dim(2)
	if queries > 8 {
		return relativeAttentionPrefill(q, k, v, table, sink, window, scale)
	}
	sharing := q.Dim(1) / k.Dim(1)
	if m := relativeBlockSplit(queries, k.Dim(2), window, sharing); m > 0 {
		// The first m queries see histories that single-token decode splits
		// with a different kernel or partition count; give them their own
		// launch.
		query := func(x *mlx.Array, from, to int) *mlx.Array {
			return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from, to), mlx.Slice())
		}
		keys := k.Dim(2) - (queries - m)
		early := relativePositionAttention(query(q, 0, m), query(k, 0, keys), query(v, 0, keys), query(table, 0, m), query(sink, 0, m), window, scale)
		late := relativePositionAttention(query(q, m, queries), k, v, query(table, m, queries), query(sink, m, queries), window, scale)
		if early == nil || late == nil {
			return nil
		}
		return mlx.Concatenate([]*mlx.Array{early, late}, 2)
	}
	kernel, parts := relativeSplitFor(queries, k, window, sharing)
	return relativeAttentionSplitMerge(kernel, parts, q, k, v, table, sink, window, scale)
}

// relativePositionAttentionBlock applies the tiled bias and flash attention that
// prefill uses to one block of up to eight queries over the newest keys of a
// cached history, which is how CUDA serves a decode block: one bias build and
// one attention call for the whole block replace the mask, softmax and two
// GEMVs the FP32 graph runs for each query. Q, K, V, the table and the sink
// take the shapes RelativePositionAttention documents, with the queries the
// final rows of K. Elsewhere Metal's split decode kernels serve the block, so
// this returns nil, as it does for one query, an FP32 query, a head width the
// flash kernel does not take.
func relativePositionAttentionBlock(q, k, v, table, sink *mlx.Array, window int, scale float32) *mlx.Array {
	if !relativeAttentionShapes(q, k, v, table, sink, window) || !relativeAttentionTiledBlock(q) {
		return nil
	}
	// A decode block is a prefill tile that happens to be 2..8 rows. Pad the key
	// extent up to the multiple of 256 above it so one flash plan covers every
	// round the block spans; the leading keys are masked by the CUDA tile bias.
	// Without that launch (or without a window to bound the history) the block
	// takes the unpadded route.
	if window > 0 && k.Dim(2) < window {
		if extent := (k.Dim(2) + 255) / 256 * 256; extent > k.Dim(2) {
			pad := func(x *mlx.Array) *mlx.Array {
				return mlx.PadConstant(x, []int{2}, []int{extent - k.Dim(2)}, []int{0})
			}
			if out := relativeAttentionTilesLeading(q, pad(k), pad(v), table, sink, extent-k.Dim(2), window, scale); out != nil {
				return out
			}
		}
	}
	return relativeAttentionPrefill(q, k, v, table, sink, window, scale)
}

// relativeAttentionTiledBlock reports whether a short block of queries takes the
// prefill route's tiled bias and flash attention. CUDA has no split decode
// kernel and its flash SDPA is BF16 or FP16 only, so there a block of two or
// more BF16 queries costs one bias build and one attention call instead of a
// mask, softmax and two GEMVs per query. Elsewhere Metal's split kernels serve
// the block.
func relativeAttentionTiledBlock(q *mlx.Array) bool {
	return q.Dim(2) > 1 && q.DType() == mlx.DTypeBFloat16 && mlx.CUDAIsAvailable() && !mlx.MetalIsAvailable()
}

// relativeBlockSplit returns how many leading queries of a block over keys take
// a different kernel or partition count than its last query when each is
// decoded alone, or 0 when the whole block agrees. Partials depend only on a
// query's own keys, the kernel and the partition count, so a block that agrees
// matches single-token decode.
func relativeBlockSplit(queries, keys, window, sharing int) int {
	visible := func(n int) int {
		if window > 0 {
			return min(n, window)
		}
		return n
	}
	lastKernel, lastParts := relativeSplit(1, visible(keys), sharing)
	for j := range queries - 1 {
		if kernel, parts := relativeSplit(1, visible(keys-(queries-1-j)), sharing); kernel == lastKernel && parts == lastParts {
			return j
		}
	}
	return queries - 1
}

// relativeAttentionSplitMerge runs one split-pass kernel over parts partitions
// and merges the partial sums.
func relativeAttentionSplitMerge(kernel *mlx.Kernel, parts int, q, k, v, table, sink *mlx.Array, window int, scale float32) *mlx.Array {
	heads, queries := q.Dim(1), q.Dim(2)
	partials := relativeAttentionSplitPass(kernel, q, k, v, table, sink, window, scale, parts)
	if partials == nil {
		return nil
	}
	output, ok := relativeAttentionMerge.ApplyMetal(mlx.KernelLaunch{
		Inputs:  partials,
		DTypes:  []mlx.KernelDTypeArg{{Name: "T", DType: q.DType()}},
		Ints:    []mlx.KernelIntArg{{Name: "Parts", Value: parts}},
		Outputs: []mlx.KernelOutput{{Name: "relative_result", Shape: []int32{1, int32(heads), int32(queries), 128}, DType: q.DType()}},
		Grid:    [3]int{1024, heads * queries, 1}, ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return output[0]
}

// relativeMergeSlots is the most requests relativePositionAttentionGated merges
// in one launch.
const relativeMergeSlots = 4

// relativePositionAttentionGated runs relativePositionAttention for one to four
// requests of up to eight queries (element i of q, k, v, table and sink) and
// applies the sigmoid output gate as it merges the partial sums. gate is BF16
// [requests, queries, heads*128] with a contiguous last axis; it may be a column
// view of a wider projection. The BF16 result has the gate's shape and holds
// attention * sigmoid(gate), with each request's queries before its heads.
// It returns nil when relativePositionAttention would decline any request, or
// would split a request's block where the kernel or partition count changes.
func relativePositionAttentionGated(q, k, v, table, sink []*mlx.Array, gate *mlx.Array, window int, scale float32) *mlx.Array {
	requests := len(q)
	if requests < 1 || requests > relativeMergeSlots || len(k) != requests || len(v) != requests || len(table) != requests ||
		len(sink) != requests || gate == nil || gate.DType() != mlx.DTypeBFloat16 || gate.NumDims() != 3 ||
		gate.Dim(0) != requests || uint64(gate.Size()) > math.MaxUint32 {
		return nil
	}
	heads, queries := q[0].Dim(1), q[0].Dim(2)
	if gate.Dim(1) != queries || gate.Dim(2) != heads*128 {
		return nil
	}
	for i := range requests {
		if !relativeAttentionShapes(q[i], k[i], v[i], table[i], sink[i], window) || q[i].Dim(2) > 8 ||
			q[i].DType() != q[0].DType() || q[i].Dim(1) != q[0].Dim(1) || q[i].Dim(2) != q[0].Dim(2) {
			return nil
		}
		// A block that straddles a kernel or partition-count change takes the
		// separate route, which splits it as single-token decode would.
		if relativeBlockSplit(queries, k[i].Dim(2), window, heads/k[i].Dim(1)) > 0 {
			return nil
		}
	}
	// Each request splits as it would alone, so its sums do not depend on the
	// other requests' history lengths.
	inputs := make([]*mlx.Array, 0, 2*relativeMergeSlots+1)
	for i := range requests {
		kernel, p := relativeSplitFor(queries, k[i], window, heads/k[i].Dim(1))
		partials := relativeAttentionSplitPass(kernel, q[i], k[i], v[i], table[i], sink[i], window, scale, p)
		if partials == nil {
			return nil
		}
		inputs = append(inputs, partials...)
	}
	// The kernel binds unused request slots to the first request's partials
	// but never reads them.
	for range relativeMergeSlots - requests {
		inputs = append(inputs, inputs[0], inputs[1])
	}
	output, ok := relativeAttentionMergeGated.ApplyMetal(mlx.KernelLaunch{
		Inputs:  append(inputs, gate),
		DTypes:  []mlx.KernelDTypeArg{{Name: "T", DType: q[0].DType()}},
		Ints:    []mlx.KernelIntArg{{Name: "Queries", Value: queries}, {Name: "Heads", Value: heads}},
		Outputs: []mlx.KernelOutput{{Name: "relative_gated", Shape: []int32{int32(requests), int32(queries), int32(heads * 128)}, DType: mlx.DTypeBFloat16}},
		Grid:    [3]int{1024, requests * heads * queries, 1}, ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return output[0]
}

// relativeAttentionShapes checks the shapes and dtypes every relative
// attention route requires.
func relativeAttentionShapes(q, k, v, table, sink *mlx.Array, window int) bool {
	for i, a := range []*mlx.Array{q, k, v, table, sink} {
		if a == nil || a.NumDims() != 4 || a.Dim(0) != 1 {
			return false
		}
		if dtype := a.DType(); dtype != mlx.DTypeBFloat16 && !(i == 0 && dtype == mlx.DTypeFloat32) {
			return false
		}
		if size := a.Size(); size == 0 || uint64(size) > math.MaxUint32 {
			return false
		}
	}
	heads, queries, width := q.Dim(1), q.Dim(2), q.Dim(3)
	kvHeads, keys := k.Dim(1), k.Dim(2)
	return keys >= queries && heads%kvHeads == 0 && window >= 0 && window <= math.MaxInt32 &&
		k.Dim(3) == width && v.Dim(1) == kvHeads && v.Dim(2) == keys && v.Dim(3) == width &&
		table.Dim(1) == heads && table.Dim(2) == queries && sink.Dim(1) == heads && sink.Dim(2) == queries && sink.Dim(3) == 1
}

// relativeAttentionVisible returns the most keys any query of k can see.
func relativeAttentionVisible(k *mlx.Array, window int) int {
	if window > 0 {
		return min(k.Dim(2), window)
	}
	return k.Dim(2)
}

// relativeSplit returns this device's split-pass kernel and partition count
// for queries over visible keys with sharing query heads per KV head (nil and
// zero where it has none).
func relativeSplit(queries, visible, sharing int) (*mlx.Kernel, int) {
	base := relativeAttentionParts()
	if base == 0 {
		return nil, 0
	}
	return relativeSplitConfig(base, queries, visible, sharing, mlx.KernelArchitecture())
}

// relativeSplitFor picks the split for a block of queries over k. The shared
// kernel numbers key blocks from the start of the view the queries share, which
// matches each query's single-token decode only without a window.
func relativeSplitFor(queries int, k *mlx.Array, window, sharing int) (*mlx.Kernel, int) {
	kernel, parts := relativeSplit(queries, relativeAttentionVisible(k, window), sharing)
	if window > 0 && (kernel == relativeAttentionSharedPart || kernel == relativeAttentionMMAPart) {
		kernel = relativeAttentionBlockPart
	}
	return kernel, parts
}

// relativeSplitConfig tunes the split pass by architecture generation, then
// size class, then shape. base is the device's native partition count. The
// partition count follows the visible keys and query heads per KV head, not
// the number of queries, so a query's sums match single-token decode;
// relativePositionAttention splits a block that crosses a history length where
// the kernel or count changes.
func relativeSplitConfig(base, queries, visible, sharing int, architecture string) (*mlx.Kernel, int) {
	generation, size := mlx.AppleGPU(architecture)
	if sharing < 1 || sharing > relativeMaxSharing {
		return nil, 0
	}
	wide := sharing > relativeBlockedMaxSharing
	switch {
	case wide && generation >= 16 && size == 's':
		return nil, 0
	case !wide && generation >= 17 && (size == 's' || size == 'd'):
		// M5 Pro, Max and Ultra. Up to 4K keys (sliding windows, short
		// contexts) the blocked kernel with half the base count: on M5 Ultra
		// it took 8-row verification over a 1K window from 0.51 to 0.35 ms
		// for eight layers, against the per-key kernel at 128. Past 4K keys
		// the matrix kernel serves decode and verification alike, so a
		// verified query keeps its decode sums: on M5 Ultra at 128K keys it
		// took eight layers of 8-row verification from 16.4 to 5.3 ms and
		// decode from 4.9 to 4.6 ms. Ultra keeps the base count there. Pro
		// and Max take half of it up to 16K keys, which cut M5 Max 8-row
		// verification by 8-12% against the base count, and twice it beyond.
		if visible <= 4096 {
			return relativeAttentionBlockPart, base / 2
		}
		if size == 'd' {
			return relativeAttentionMMAPart, base
		}
		if visible <= 16384 {
			return relativeAttentionMMAPart, base / 2
		}
		return relativeAttentionMMAPart, 2 * base
	case generation >= 16 && size == 's':
		// M4 Pro and Max: the blocked kernels were faster at every width and
		// history, and staging keys for a block of queries paid off past 4K
		// keys. Half the base count up to 4K keys, the base count up to 16K,
		// twice it beyond.
		kernel := relativeAttentionBlockPart
		if queries > 1 && visible > 4096 {
			kernel = relativeAttentionSharedPart
		}
		if visible <= 4096 {
			return kernel, base / 2
		} else if visible <= 16384 {
			return kernel, base
		}
		return kernel, 2 * base
	}
	// M2 Ultra: the per-key kernel was faster. M3 Ultra was mixed with an earlier
	// blocked version. Base GPUs, Pro/Max GPUs before M4 and groups wider than
	// Mini's on M5 Ultra take the per-key kernel too, unmeasured. It partitions
	// as MLX's vector SDPA would.
	return relativeAttentionPart, relativeVectorParts(base, visible, sharing, size)
}

const (
	// relativeMaxSharing caps query heads per KV head: the split kernels hold
	// each head's query, sums and partial numerator in registers.
	relativeMaxSharing = 8
	// relativeBlockedMaxSharing is the widest group the blocked and matrix
	// kernels run; they were tuned for Mini's three heads per KV head.
	relativeBlockedMaxSharing = 4
)

// MLX's vector SDPA picks its partition count from the visible keys and the
// query heads sharing a KV head. These are the head counts where its choice
// leaves the device's base count.
const (
	mlxUltraNarrowSharing = 2 // Ultra, at most this many: 256 past 8K keys
	mlxUltraWideSharing   = 6 // Ultra, at least: 512 from 16K keys, 1024 from 64K
	mlxProMaxWideSharing  = 5 // Pro/Max, at least: 128 to 1024 as keys grow past 1K
	mlxBaseWideSharing    = 4 // other GPUs, at least: twice the base count
)

// relativeVectorParts is the partition count MLX's two-pass vector SDPA uses
// for one query over visible keys with sharing query heads per KV head
// (sdpa_vector_2pass in mlx/backend/metal/scaled_dot_product_attention.cpp);
// base is the device's native count. Mini's three heads per KV head always
// take base.
func relativeVectorParts(base, visible, sharing int, size byte) int {
	const k = 1024
	switch size {
	case 'd': // Ultra
		switch {
		case sharing <= mlxUltraNarrowSharing && visible > 8*k:
			return 256
		case sharing < mlxUltraWideSharing || visible < 16*k:
			return base
		case visible < 64*k:
			return 512
		}
		return 1024
	case 's': // Pro and Max
		switch {
		case sharing < mlxProMaxWideSharing || visible <= 1*k:
			return base
		case visible <= 8*k:
			return 128
		case visible <= 32*k:
			return 256
		case visible <= 64*k:
			return 512
		}
		return 1024
	}
	if sharing >= mlxBaseWideSharing {
		return 2 * base
	}
	return base
}

func relativeAttentionSplitPass(kernel *mlx.Kernel, q, k, v, table, sink *mlx.Array, window int, scale float32, parts int) []*mlx.Array {
	heads, queries, width := q.Dim(1), q.Dim(2), q.Dim(3)
	kvHeads, keys := k.Dim(1), k.Dim(2)
	// The split kernels serve every history length. Under 1024 keys MLX's
	// vector SDPA reads the history in one pass, so the sums agree with it to
	// rounding rather than bit for bit; the stock graph there also widens the
	// history to FP32 and builds a dense mask per query, which cost more than
	// the attention itself.
	if (window > 0 && window < 1024) || kernel == nil || parts <= 0 {
		return nil
	}
	sharing := heads / kvHeads
	// The Metal shader assigns four channels to each SIMD lane. relativeSplit
	// picks the partition count, matching MLX's for the per-key kernel.
	if width != 128 || sharing > relativeMaxSharing {
		return nil
	}
	rows := heads * queries
	if uint64(rows) > math.MaxUint32/uint64(parts*width) {
		return nil
	}
	launch := mlx.KernelLaunch{
		Inputs: []*mlx.Array{q, k, v, table, sink, mlx.FromValue(keys), mlx.FromValue(window), mlx.FromValue(scale)},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: q.DType()}},
		Ints:   []mlx.KernelIntArg{{Name: "Queries", Value: queries}, {Name: "Distances", Value: table.Dim(3)}, {Name: "Sharing", Value: heads / k.Dim(1)}, {Name: "Parts", Value: parts}},
		Outputs: []mlx.KernelOutput{
			{Name: "relative_numerators", Shape: []int32{int32(rows), int32(parts), 128}, DType: q.DType()},
			{Name: "relative_statistics", Shape: []int32{int32(rows), int32(parts), 2}, DType: mlx.DTypeFloat32},
		},
		Grid: [3]int{32 * parts, kvHeads * queries, 1}, ThreadGroup: [3]int{128, 1, 1},
	}
	switch kernel {
	case relativeAttentionSharedPart:
		// One threadgroup of at most 256 threads per partition and KV head,
		// one SIMD group per query.
		launch.Grid, launch.ThreadGroup = [3]int{32 * queries * parts, kvHeads, 1}, [3]int{32 * queries, 1, 1}
	case relativeAttentionMMAPart:
		// One threadgroup per partition and KV head.
		groups := (sharing*queries+7)/8 + relativeMMAStagers
		launch.Grid, launch.ThreadGroup = [3]int{32 * groups * parts, kvHeads, 1}, [3]int{32 * groups, 1, 1}
		launch.Ints = append(launch.Ints, mlx.KernelIntArg{Name: "Groups", Value: groups})
	}
	partials, ok := kernel.ApplyMetal(launch)
	if !ok {
		return nil
	}
	return partials
}

// Stock vector SDPA takes a dense mask for learned distances and per-query sinks.
// Apply the bias while reading each key and round the partial numerator as MLX does.
// Inputs keep their layout, so cache windows and transposed tables need no copy.
// One SIMD group serves the query heads that share a KV head: it loads each key
// and value row once and runs every head's reduction over it in the same order.
var relativeAttentionPart = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_part",
	Inputs:  []string{"query", "keys", "values", "relative", "sink", "extent", "window", "scale"},
	Outputs: []string{"numerators", "statistics"},
	Strided: true,
	Metal: mlx.KernelSource{Source: `
uint lane = thread_index_in_simdgroup;
uint shard = thread_position_in_grid.x / 32;
uint proposal = thread_position_in_grid.y % Queries;
uint group = thread_position_in_grid.y / Queries;
uint end = uint(extent) - Queries + proposal + 1;
uint visible = window ? min(end, uint(window)) : end;
uint component = lane * 4;
// K and V share whole 128-channel rows; the head stride is a whole number of
// rows, which keeps each lane's four channels aligned for combined loads.
long head_stride = keys_strides[1];
long last = group * Sharing + Sharing - 1;
long limit = long(0xFFFFFFFFu);
bool supported = head_stride >= 0 && head_stride % 128 == 0 &&
	keys_strides[2] == 128 && keys_strides[3] == 1 && values_strides[1] == head_stride &&
	values_strides[2] == 128 && values_strides[3] == 1 &&
	relative_strides[1] >= 0 && relative_strides[2] >= 0 && relative_strides[3] == 1 &&
	sink_strides[1] >= 0 && sink_strides[2] >= 0 &&
	query_strides[1] >= 0 && query_strides[2] >= 0 && query_strides[3] == 1 &&
	group * head_stride + long(extent) * 128 <= limit &&
	last * relative_strides[1] + proposal * relative_strides[2] + Distances <= limit &&
	last * sink_strides[1] + proposal * sink_strides[2] < limit &&
	last * query_strides[1] + proposal * query_strides[2] + 128 <= limit;
` + relativeSplitUnsupported + `
uint offset = group * (uint(head_stride) / 128) * 128;
` + relativeSplitQuery + `
for (uint i = shard; i < visible; i += Parts) {
	uint base = offset + (i + end - visible) * 128 + component;
	float4 k, v;
	for (uint j = 0; j < 4; j++) {
		k[j] = float(keys[base + j]);
		v[j] = float(values[base + j]);
	}
	uint distance = visible - i - 1;
	for (uint s = 0; s < Sharing; s++) {
		float dot = 0.0f;
		for (uint j = 0; j < 4; j++) {
			dot = fma(q[s][j], k[j], dot);
		}
		float bias = distance < Distances ? float(relative[bias_row[s] + distance]) : 0.0f;
		bias = float(T(bias - shift[s]));
		float score = simd_sum(dot) + bias;
		float next = max(peak[s], score);
		float prior = fast::exp(peak[s] - next);
		float prob = fast::exp(score - next);
		for (uint j = 0; j < 4; j++) {
			value[s][j] = fma(value[s][j], prior, prob * v[j]);
		}
		weight[s] = fma(weight[s], prior, prob);
		peak[s] = next;
	}
}
` + relativeSplitEpilogue},
})

// The split pass scores keys in blocks of eight, numbered by key position;
// block b belongs to partition b mod Parts, so each query's partial sums depend
// only on its own keys and the partition count, not on how many queries share
// the launch. A lane accumulates its four channels of all eight dot products,
// and one transposing reduction leaves lane l with the score of key
// (l >> 2) & 7, so the SIMD group updates the softmax for eight keys at once
// instead of reducing and updating once per key.

// relativeSplitUnsupported computes one query's partial sums when the including
// kernel's layout check fails: it reads every input through its strides, one key
// at a time, and takes the keys numbered shard mod Parts. Each key still belongs
// to one partition, so the merge is unchanged. The check depends only on the
// launch, so a whole threadgroup takes this path before any barrier.
const relativeSplitUnsupported = `
if (!supported) {
` + relativeSplitUnsupportedQuery + relativeSplitEpilogue + `
	return;
}
`

// relativeSplitUnsupportedQuery is relativeSplitUnsupported's sums for one
// query, without the epilogue.
const relativeSplitUnsupportedQuery = `
	float4 q[Sharing], value[Sharing];
	float shift[Sharing], peak[Sharing], weight[Sharing];
	long bias_row[Sharing];
	for (uint s = 0; s < Sharing; s++) {
		long head = group * Sharing + s;
		bias_row[s] = head * relative_strides[1] + long(proposal) * relative_strides[2];
		shift[s] = float(sink[head * sink_strides[1] + long(proposal) * sink_strides[2]]);
		long query_row = head * query_strides[1] + long(proposal) * query_strides[2];
		for (uint j = 0; j < 4; j++) {
			q[s][j] = float(query[query_row + long(component + j) * query_strides[3]]) * scale;
		}
		peak[s] = shard == 0 ? 0.0f : -INFINITY;
		weight[s] = shard == 0 ? 1.0f : 0.0f;
		value[s] = float4(0.0f);
	}
	for (uint i = shard; i < visible; i += Parts) {
		long key = long(i + end - visible);
		float4 k, v;
		for (uint j = 0; j < 4; j++) {
			long channel = long(component + j);
			k[j] = float(keys[group * keys_strides[1] + key * keys_strides[2] + channel * keys_strides[3]]);
			v[j] = float(values[group * values_strides[1] + key * values_strides[2] + channel * values_strides[3]]);
		}
		uint distance = visible - i - 1;
		for (uint s = 0; s < Sharing; s++) {
			float dot = 0.0f;
			for (uint j = 0; j < 4; j++) {
				dot = fma(q[s][j], k[j], dot);
			}
			float bias = distance < Distances ? float(relative[bias_row[s] + long(distance) * relative_strides[3]]) : 0.0f;
			bias = float(T(bias - shift[s]));
			float score = simd_sum(dot) + bias;
			float next = max(peak[s], score);
			float prior = fast::exp(peak[s] - next);
			float prob = fast::exp(score - next);
			for (uint j = 0; j < 4; j++) {
				value[s][j] = fma(value[s][j], prior, prob * v[j]);
			}
			weight[s] = fma(weight[s], prior, prob);
			peak[s] = next;
		}
	}
`

// relativeSplitQuery loads one query's heads, scaled, with their bias rows and
// sinks, and starts each head's running softmax.
const relativeSplitQuery = `
float4 q[Sharing], value[Sharing];
float shift[Sharing], peak[Sharing], weight[Sharing];
uint bias_row[Sharing];
for (uint s = 0; s < Sharing; s++) {
	uint head = group * Sharing + s;
	bias_row[s] = head * uint(relative_strides[1]) + proposal * uint(relative_strides[2]);
	shift[s] = float(sink[head * uint(sink_strides[1]) + proposal * uint(sink_strides[2])]);
	uint query_row = head * uint(query_strides[1]) + proposal * uint(query_strides[2]) + component;
	for (uint j = 0; j < 4; j++) {
		q[s][j] = float(query[query_row + j]) * scale;
	}
	// Partition 0 also carries the sink: a zero logit with no value.
	peak[s] = shard == 0 ? 0.0f : -INFINITY;
	weight[s] = shard == 0 ? 1.0f : 0.0f;
	value[s] = float4(0.0f);
}
`

// relativeSplitSupported sets supported when the history, bias, sink and
// query layouts fit the split kernels' indexing: unit-stride rows of 128 and
// every offset within 32 bits. It needs Row, extent and group.
const relativeSplitSupported = `
long head_stride = keys_strides[1];
long last_head = group * Sharing + Sharing - 1;
long last_query = Queries - 1;
long limit = long(0xFFFFFFFFu);
bool supported = head_stride >= 0 && head_stride % Row == 0 &&
	keys_strides[2] == Row && keys_strides[3] == 1 && values_strides[1] == head_stride &&
	values_strides[2] == Row && values_strides[3] == 1 &&
	relative_strides[1] >= 0 && relative_strides[2] >= 0 && relative_strides[3] == 1 &&
	sink_strides[1] >= 0 && sink_strides[2] >= 0 &&
	query_strides[1] >= 0 && query_strides[2] >= 0 && query_strides[3] == 1 &&
	group * head_stride + long(extent) * Row <= limit &&
	last_head * relative_strides[1] + last_query * relative_strides[2] + Distances <= limit &&
	last_head * sink_strides[1] + last_query * sink_strides[2] < limit &&
	last_head * query_strides[1] + last_query * query_strides[2] + Row <= limit;
`

// relativeSplitPrologue checks the layout and loads one query's heads. The
// including kernel defines lane, shard, proposal and group. Query-dependent
// bounds use the last query, so the check agrees across a threadgroup.
const relativeSplitPrologue = `
constexpr uint Row = 128;
uint end = uint(extent) - Queries + proposal + 1;
uint visible = window ? min(end, uint(window)) : end;
uint begin = end - visible;
uint first_end = uint(extent) - Queries + 1;
uint lo = window ? first_end - min(first_end, uint(window)) : 0;
uint hi = uint(extent);
uint component = lane * 4;
` + relativeSplitSupported + relativeSplitUnsupported + relativeSplitQuery + `
uint newest = hi - 1;
uint slot = (lane >> 2) & 7;
bool upper16 = (lane & 16) != 0, upper8 = (lane & 8) != 0, upper4 = (lane & 4) != 0;
uint first_block = lo / 8;
uint start_block = first_block + (shard + Parts - first_block % Parts) % Parts;
`

// relativeSplitBlock folds the eight keys from start into one query's sums.
// The including kernel defines RELATIVE_KEY(t) and RELATIVE_VALUE(t), which
// return this lane's four channels of key start + t as float4.
const relativeSplitBlock = `
if (start < end && start + 8 > begin) {
	float dots[Sharing][8];
	for (uint t = 0; t < 8; t++) {
		float4 k = RELATIVE_KEY(t);
		for (uint s = 0; s < Sharing; s++) {
			dots[s][t] = dot(q[s], k);
		}
	}
	uint index = start + slot;
	bool live = index >= begin && index < end;
	uint distance = end - 1 - index;
	float prob[Sharing];
	for (uint s = 0; s < Sharing; s++) {
		// Halve the eight partial dots across lane bits 4, 3 and 2, then
		// finish each sum across lane bits 0 and 1.
		float four[4], two[2];
		for (uint j = 0; j < 4; j++) {
			float keep = upper16 ? dots[s][j + 4] : dots[s][j];
			float give = upper16 ? dots[s][j] : dots[s][j + 4];
			four[j] = keep + simd_shuffle_xor(give, 16);
		}
		for (uint j = 0; j < 2; j++) {
			float keep = upper8 ? four[j + 2] : four[j];
			float give = upper8 ? four[j] : four[j + 2];
			two[j] = keep + simd_shuffle_xor(give, 8);
		}
		float score = (upper4 ? two[1] : two[0]) + simd_shuffle_xor(upper4 ? two[0] : two[1], 4);
		score += simd_shuffle_xor(score, 1);
		score += simd_shuffle_xor(score, 2);
		float bias = live && distance < Distances ? float(relative[bias_row[s] + distance]) : 0.0f;
		bias = float(T(bias - shift[s]));
		score = live ? score + bias : -INFINITY;
		float top = max(score, simd_shuffle_xor(score, 4));
		top = max(top, simd_shuffle_xor(top, 8));
		top = max(top, simd_shuffle_xor(top, 16));
		float next = max(peak[s], top);
		float prior = fast::exp(peak[s] - next);
		float p = fast::exp(score - next);
		float total = p + simd_shuffle_xor(p, 4);
		total += simd_shuffle_xor(total, 8);
		total += simd_shuffle_xor(total, 16);
		weight[s] = fma(weight[s], prior, total);
		peak[s] = next;
		value[s] *= prior;
		prob[s] = p;
	}
	for (uint t = 0; t < 8; t++) {
		float4 v = RELATIVE_VALUE(t);
		for (uint s = 0; s < Sharing; s++) {
			value[s] = fma(float4(simd_shuffle(prob[s], ushort(t * 4))), v, value[s]);
		}
	}
}
`

// relativeSplitEpilogue writes one query's partial sums.
const relativeSplitEpilogue = `
for (uint s = 0; s < Sharing; s++) {
	uint idx = ((group * Sharing + s) * Queries + proposal) * Parts + shard;
	if (lane == 0) {
		statistics[2 * idx] = peak[s];
		statistics[2 * idx + 1] = weight[s];
	}
	for (uint j = 0; j < 4; j++) {
		numerators[idx * 128 + component + j] = T(value[s][j]);
	}
}
`

// relativeAttentionBlockPart reads keys and values from device memory. Each
// SIMD group serves one query of one KV head and partition.
var relativeAttentionBlockPart = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_block_part",
	Inputs:  []string{"query", "keys", "values", "relative", "sink", "extent", "window", "scale"},
	Outputs: []string{"numerators", "statistics"},
	Strided: true,
	Metal: mlx.KernelSource{Source: `
uint lane = thread_index_in_simdgroup;
uint shard = thread_position_in_grid.x / 32;
uint proposal = thread_position_in_grid.y % Queries;
uint group = thread_position_in_grid.y / Queries;
` + relativeSplitPrologue + `
uint row_base = group * uint(head_stride) + component;
#define RELATIVE_LOAD(source, t) float4(float(source[row_base + min(start + (t), newest) * Row]), \
	float(source[row_base + min(start + (t), newest) * Row + 1]), \
	float(source[row_base + min(start + (t), newest) * Row + 2]), \
	float(source[row_base + min(start + (t), newest) * Row + 3]))
#define RELATIVE_KEY(t) RELATIVE_LOAD(keys, t)
#define RELATIVE_VALUE(t) RELATIVE_LOAD(values, t)
// Blocks start at this query's first visible key, as in single-token decode,
// so a windowed query's sums do not depend on where the block's view begins.
for (uint start = begin + shard * 8; start < end; start += Parts * 8) {
` + relativeSplitBlock + `
}
` + relativeSplitEpilogue},
})

// relativeAttentionSharedPart computes the same sums for blocks of queries over
// long histories, where reading the history once per query made the pass grow
// with the block width. One threadgroup per partition and KV head stages four
// of its blocks of keys and values at a time in threadgroup memory, and its
// SIMD groups, one per query, all score the staged blocks.
var relativeAttentionSharedPart = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_shared_part",
	Inputs:  []string{"query", "keys", "values", "relative", "sink", "extent", "window", "scale"},
	Outputs: []string{"numerators", "statistics"},
	Strided: true,
	Metal: mlx.KernelSource{Source: `
uint lane = thread_index_in_simdgroup;
uint proposal = simdgroup_index_in_threadgroup;
uint shard = threadgroup_position_in_grid.x;
uint group = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
` + relativeSplitPrologue + `
// Words per staged row: 16-byte chunks of a BF16 row.
constexpr uint Words = Row / 8;
threadgroup uint4 tile_keys[32 * 16], tile_values[32 * 16];
const device uint4* key_words = (const device uint4*)(keys + group * head_stride);
const device uint4* value_words = (const device uint4*)(values + group * head_stride);
const threadgroup bfloat16_t* staged_keys = (const threadgroup bfloat16_t*)tile_keys;
const threadgroup bfloat16_t* staged_values = (const threadgroup bfloat16_t*)tile_values;
#define RELATIVE_STAGED(source, t) float4(float(source[(sub + (t)) * Row + component]), \
	float(source[(sub + (t)) * Row + component + 1]), \
	float(source[(sub + (t)) * Row + component + 2]), \
	float(source[(sub + (t)) * Row + component + 3]))
#define RELATIVE_KEY(t) RELATIVE_STAGED(staged_keys, t)
#define RELATIVE_VALUE(t) RELATIVE_STAGED(staged_values, t)
for (uint batch = start_block; batch * 8 < hi; batch += 4 * Parts) {
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint c = tid; c < 32 * Words; c += 32 * Queries) {
		uint slot_row = c / Words;
		uint row = min((batch + (slot_row / 8) * Parts) * 8 + slot_row % 8, newest);
		tile_keys[c] = key_words[row * Words + c % Words];
		tile_values[c] = value_words[row * Words + c % Words];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint sub = 0; sub < 32; sub += 8) {
		uint start = (batch + (sub / 8) * Parts) * 8;
` + relativeSplitBlock + `
	}
}
` + relativeSplitEpilogue},
})

// relativeMergeSums reduces one row's partial softmax sums. The including
// kernel defines row, lane, component, parts, and nums and stats pointing at
// that request's partials. It leaves the denominator z (summed across the SIMD
// group) and each lane's share of four numerator channels from component.
const relativeMergeSums = `
uint first = row * parts;
float peak = -INFINITY;
for (uint p = lane; p < parts; p += 32) {
	peak = max(peak, stats[2 * (first + p)]);
}
peak = simd_max(peak);
float z = 0.0f;
float4 value(0.0f);
for (uint p = lane; p < parts; p += 32) {
	uint idx = first + p;
	float factor = fast::exp(stats[2 * idx] - peak);
	z = fma(stats[2 * idx + 1], factor, z);
	for (uint j = 0; j < 4; j++) {
		value[j] = fma(float(nums[idx * 128 + component + j]), factor, value[j]);
	}
}
z = simd_sum(z);
`

// MLX exposes only the final SDPA output. Merge the partial softmax sums and
// numerators in its native reduction order to reproduce the same output rounding.
var relativeAttentionMerge = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_merge",
	Inputs:  []string{"numerators", "statistics"},
	Outputs: []string{"output"},
	Metal: mlx.KernelSource{Source: `
uint row = thread_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint component = (thread_position_in_grid.x / 32) * 4;
auto nums = numerators;
auto stats = statistics;
constexpr uint parts = Parts;
` + relativeMergeSums + `
for (uint j = 0; j < 4; j++) {
	float answer = simd_sum(value[j]) / z;
	if (lane == 0) {
		uint idx = row * 128 + component + j;
		output[idx] = T(answer);
	}
}
`},
})

// relativeAttentionMergeGated merges one to four requests' partial sums and
// applies the attention output gate, so the gate and joining the requests need
// no launches of their own. The attention rounds to T before the gate, as the
// separate merge output does, and the sigmoid is evaluated the way MLX's
// elementwise sigmoid evaluates it, so the result matches the separate gate.
// The gate is read in place through its strides.
var relativeAttentionMergeGated = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_merge_gated",
	Inputs:  []string{"numerators", "statistics", "numerators1", "statistics1", "numerators2", "statistics2", "numerators3", "statistics3", "gate"},
	Outputs: []string{"output"},
	Strided: true,
	Metal: mlx.KernelSource{Source: `
uint request = thread_position_in_grid.y / (Heads * Queries);
uint row = thread_position_in_grid.y % (Heads * Queries);
uint lane = thread_index_in_simdgroup;
uint component = (thread_position_in_grid.x / 32) * 4;
uint head = row / Queries;
uint query = row % Queries;
// Evaluate the gate before the reduction so its load latency overlaps the
// merge. The sigmoid of -|g| cannot overflow; reflect it for positive g.
long gate_at = long(request) * gate_strides[0] + long(query) * gate_strides[1] +
	long(head * 128 + component) * gate_strides[2];
float4 opening;
for (uint j = 0; j < 4; j++) {
	float g = float(gate[gate_at + long(j) * gate_strides[2]]);
	float closed = 1 / (1 + metal::precise::exp(metal::abs(g)));
	opening[j] = g < 0 ? closed : 1 - closed;
}
// Each request's partition count is its statistics' middle dimension, so
// requests of different lengths share one pipeline.
auto nums = request == 0 ? numerators : request == 1 ? numerators1 : request == 2 ? numerators2 : numerators3;
auto stats = request == 0 ? statistics : request == 1 ? statistics1 : request == 2 ? statistics2 : statistics3;
uint parts = uint(request == 0 ? statistics_shape[1] : request == 1 ? statistics1_shape[1] : request == 2 ? statistics2_shape[1] : statistics3_shape[1]);
` + relativeMergeSums + `
uint at = ((request * Queries + query) * Heads + head) * 128 + component;
for (uint j = 0; j < 4; j++) {
	float answer = float(T(simd_sum(value[j]) / z));
	if (lane == 0) {
		output[at + j] = bfloat16_t(answer * opening[j]);
	}
}
`},
})
