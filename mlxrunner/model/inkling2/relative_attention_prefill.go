package inkling2

import (
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// Stock SDPA takes a dense bias for learned relative positions. Tiling the queries
// limits both the bias allocation and the attention work to the keys each tile can see.
func relativeAttentionPrefill(q, k, v, table, sink *mlx.Array, window int, scale float32) *mlx.Array {
	// Native matrix attention uses the same key-tile alignment for these widths.
	width := q.Dim(3)
	useCUDA := mlx.CUDAIsAvailable()
	if (width != 64 && width != 128) || (!useCUDA && !mlx.MetalIsAvailable()) {
		return nil
	}
	heads, queries, keys := q.Dim(1), q.Dim(2), k.Dim(2)
	const tile = 256
	cut := func(x *mlx.Array, start, end int) *mlx.Array {
		return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
	}
	sinks := mlx.Zeros(q.DType(), heads)
	var pieces []*mlx.Array
	for begin := 0; begin < queries; {
		end := min(queries, begin+tile)
		// Preserve the native matrix attention path on the final partial tile.
		if queries-end < 64 {
			end = queries
		}
		lastKey := keys - queries + end
		firstKey := 0
		if window > 0 {
			// Keep the first retained key on the original reduction boundary.
			firstKey = max(0, keys-queries+begin+1-window) / 64 * 64
		}
		n, span := end-begin, lastKey-firstKey
		if uint64(heads)*uint64(n)*uint64(span) > math.MaxUint32 {
			return nil
		}
		// Pass query-major tables so the mask kernel reads adjacent heads per query.
		launch := mlx.KernelLaunch{
			Inputs:  []*mlx.Array{cut(table, begin, end).Transpose(0, 2, 1, 3), cut(sink, begin, end).Transpose(0, 2, 1, 3), mlx.FromValue(n), mlx.FromValue(span), mlx.FromValue(window)},
			DTypes:  []mlx.KernelDTypeArg{{Name: "T", DType: q.DType()}},
			Ints:    []mlx.KernelIntArg{{Name: "Heads", Value: heads}, {Name: "Distances", Value: table.Dim(3)}},
			Outputs: []mlx.KernelOutput{{Name: "relative_bias", Shape: []int32{1, int32(heads), int32(n), int32(span)}, DType: q.DType()}},
			Grid:    [3]int{span, n, heads}, ThreadGroup: [3]int{256, 1, 1},
		}
		var bias []*mlx.Array
		if useCUDA {
			bias, _ = relativeAttentionMask.ApplyCUDA(launch)
		}
		if bias == nil {
			got, ok := relativeAttentionMask.ApplyMetal(launch)
			if !ok {
				return nil
			}
			bias = got
		}
		out := mlx.FastScaledDotProductAttentionWithSinks(cut(q, begin, end), cut(k, firstKey, lastKey), cut(v, firstKey, lastKey), scale, mlx.FastSDPANoWindow, "", bias[0], sinks)
		if begin == 0 && end == queries {
			return out
		}
		pieces = append(pieces, out)
		begin = end
	}
	return mlx.Concatenate(pieces, 2)
}

// relativePositionDecodeBias reuses the prefill mask shader for a single final query.
// All keys are causal for this row; the caller applies any sliding-window mask.
func relativePositionDecodeBias(table, sink *mlx.Array, keys int) *mlx.Array {
	if table == nil || sink == nil || keys < 1 || keys > math.MaxInt32 ||
		(!mlx.MetalIsAvailable() && !mlx.CUDAIsAvailable()) {
		return nil
	}
	if table.NumDims() != 4 || table.Dim(0) != 1 || table.Dim(2) != 1 ||
		table.DType() != mlx.DTypeBFloat16 || sink.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	heads, distances := table.Dim(1), table.Dim(3)
	if heads == 0 || distances == 0 || uint64(heads)*uint64(max(keys, distances)) > math.MaxUint32 ||
		sink.NumDims() != 4 || sink.Dim(0) != 1 || sink.Dim(1) != heads || sink.Dim(2) != 1 || sink.Dim(3) != 1 {
		return nil
	}
	launch := mlx.KernelLaunch{
		Inputs:  []*mlx.Array{table, sink, mlx.FromValue(1), mlx.FromValue(keys), mlx.FromValue(0)},
		DTypes:  []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeFloat32}},
		Ints:    []mlx.KernelIntArg{{Name: "Heads", Value: heads}, {Name: "Distances", Value: distances}},
		Outputs: []mlx.KernelOutput{{Name: "relative_bias", Shape: []int32{1, int32(heads), 1, int32(keys)}, DType: mlx.DTypeFloat32}},
		Grid:    [3]int{keys, 1, heads}, ThreadGroup: [3]int{256, 1, 1},
	}
	var result []*mlx.Array
	if mlx.CUDAIsAvailable() {
		result, _ = relativeAttentionMask.ApplyCUDA(launch)
	}
	if result == nil {
		got, ok := relativeAttentionMask.ApplyMetal(launch)
		if !ok {
			return nil
		}
		result = got
	}
	return result[0]
}

// The stock graph gathers distances, shifts by the sink and applies masks separately.
// Write the final bias for a visible query/key tile in one pass.
var relativeAttentionMask = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_mask",
	Inputs:  []string{"table", "sinks", "queries", "keys", "window"},
	Outputs: []string{"bias"},
	Metal: mlx.KernelSource{Source: `
uint3 pos = thread_position_in_grid;
int distance = int(keys) - int(queries) + int(pos.y) - int(pos.x);
uint row = pos.y * Heads + pos.z;
float relative = (distance >= 0 && distance < Distances) ? float(table[row * Distances + distance]) : 0.0f;
float shifted = relative - float(sinks[row]);
bool masked = distance < 0 || (window > 0 && distance >= window);
bias[(pos.z * queries + pos.y) * keys + pos.x] = T(masked ? -INFINITY : shifted);
`},
	CUDA: mlx.KernelSource{Source: relativeAttentionMaskCUDAInputs + `
// Metal dispatches an exact thread count; CUDA rounds the grid up to whole
// blocks, so a partial final block addresses keys past the end.
` + relativeAttentionMaskCUDABias + `
bool masked = distance < 0 || (windowValue > 0 && distance >= windowValue);
float biasValue = masked ? -INFINITY : shifted;
auto biasRow = static_cast<unsigned long long>(head) * queriesValue + query;
bias[biasRow * keysValue + key] = static_cast<T>(biasValue);
`},
})

const relativeAttentionMaskCUDAInputs = `
int key = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
int query = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
int head = static_cast<int>(blockIdx.z);
int queriesValue = static_cast<int>(*queries);
int keysValue = static_cast<int>(*keys);
int windowValue = static_cast<int>(*window);
`

const relativeAttentionMaskCUDABias = `if (key >= keysValue || query >= queriesValue) {
    return;
}
int distance = keysValue - queriesValue + query - key;
auto row = static_cast<unsigned long long>(query) * Heads + head;
float relative = (distance >= 0 && distance < Distances) ? static_cast<float>(table[row * Distances + distance]) : 0.0f;
float shifted = relative - static_cast<float>(sinks[row]);`

// relativePositionAttentionBF16Probabilities computes causal attention in reverse 128-key
// blocks. It expects BF16 query values widened to FP32. The tensor operations accumulate
// in FP32 and round the unnormalized probabilities to BF16 for the value product.
// firstKey is the absolute token position of the first retained key, including after eviction.
// The query tile height is the device plan's (relativePrefillTileRows).
func relativePositionAttentionBF16Probabilities(q, k, v, table, sink *mlx.Array, firstKey, window int, scale float32) *mlx.Array {
	return relativeAttentionPrefillCore(0, false, q, k, v, table, nil, sink, firstKey, window, scale)
}

// relativeAttentionInlineBias is the prefill core with the bias recomputed
// from profile [1, heads, queries, relDim] (the prologue's rounded relative
// rows, BF16) and projectionT [distances, relDim] (BF16) instead of read from
// a materialized table, at the same device tile height.
func relativeAttentionInlineBias(q, k, v, profile, projectionT, sink *mlx.Array, firstKey, window int, scale float32) *mlx.Array {
	return relativeAttentionPrefillCore(0, true, q, k, v, profile, projectionT, sink, firstKey, window, scale)
}

// relativeAttentionPrefillRows is the prefill core at an explicit query tile
// height, with the bias read from table, for tests.
func relativeAttentionPrefillRows(rows int, q, k, v, table, sink *mlx.Array, firstKey, window int, scale float32) *mlx.Array {
	return relativeAttentionPrefillCore(rows, false, q, k, v, table, nil, sink, firstKey, window, scale)
}

func relativeAttentionPrefillCore(rows int, inline bool, q, k, v, table, projectionT, sink *mlx.Array, firstKey, window int, scale float32) *mlx.Array {
	if firstKey < 0 || window < 1 || window > math.MaxInt32 {
		return nil
	}
	if inline && (projectionT == nil || projectionT.NumDims() != 2 || projectionT.DType() != mlx.DTypeBFloat16 ||
		table.NumDims() != 4 || table.Dim(3) != projectionT.Dim(1) || projectionT.Dim(1) > 32) {
		return nil
	}
	for i, a := range []*mlx.Array{q, k, v, table, sink} {
		if a == nil || a.NumDims() != 4 || a.Dim(0) != 1 || a.Size() < 1 || a.Size() > math.MaxInt32 {
			return nil
		}
		if (i == 0 && a.DType() != mlx.DTypeFloat32) || (i != 0 && a.DType() != mlx.DTypeBFloat16) {
			return nil
		}
	}
	const width, groups = 128, 4
	heads, queries, kvHeads, keys := q.Dim(1), q.Dim(2), k.Dim(1), k.Dim(2)
	if queries <= 8 || queries > keys || heads%kvHeads != 0 || q.Dim(3) != width || k.Dim(3) != width ||
		!slices.Equal(k.Dims(), v.Dims()) || !slices.Equal(table.Dims()[:3], q.Dims()[:3]) ||
		!slices.Equal(sink.Dims()[:3], q.Dims()[:3]) || sink.Dim(3) != 1 {
		return nil
	}
	if !mlx.HasMetalTensorOps() {
		return nil
	}
	tileRows := rows
	if tileRows == 0 {
		tileRows = relativePrefillTileRows(keys, window, mlx.KernelArchitecture())
	}
	leading := firstKey % width
	paddedKeys := (leading + keys + width - 1) / width * width
	paddedQueries := (queries + tileRows - 1) / tileRows * tileRows
	if paddedKeys > math.MaxInt32/kvHeads/width || paddedQueries > math.MaxInt32/heads/width {
		return nil
	}
	// Align physical key blocks to their original token positions, including the
	// first partial block of a sliding window. The shader masks both padded borders.
	if leading != 0 || paddedKeys != keys {
		trailing := paddedKeys - leading - keys
		k = mlx.PadConstant(k, []int{2}, []int{leading}, []int{trailing})
		v = mlx.PadConstant(v, []int{2}, []int{leading}, []int{trailing})
	}
	if paddedQueries != queries {
		q = mlx.PadConstant(q, []int{2}, []int{0}, []int{paddedQueries - queries})
	}
	inlineBias := 0
	if inline {
		inlineBias = 1
	}
	distances, relDim, projection := table.Dim(3), 1, table
	if inline {
		distances, relDim, projection = projectionT.Dim(0), projectionT.Dim(1), projectionT
	}
	shape := mlx.FromValues([]int32{int32(queries), int32(keys), int32(distances), int32(window), int32(leading), int32(heads / kvHeads), int32(paddedQueries), int32(paddedKeys)}, 8)
	result, ok := relativeAttentionBF16Probabilities.ApplyMetal(mlx.KernelLaunch{
		Inputs:  []*mlx.Array{q, k, v, table, sink, mlx.FromValue(scale), shape, projection},
		Ints:    []mlx.KernelIntArg{{Name: "Groups", Value: groups}, {Name: "Rows", Value: tileRows}, {Name: "InlineBias", Value: inlineBias}, {Name: "RelDim", Value: relDim}},
		Outputs: []mlx.KernelOutput{{Name: "attention", Shape: []int32{1, int32(heads), int32(queries), width}, DType: mlx.DTypeFloat32}},
		Grid:    [3]int{paddedQueries / tileRows * groups * 32, heads, 1}, ThreadGroup: [3]int{groups * 32, 1, 1},
	})
	if !ok {
		return nil
	}
	return result[0]
}

// relativePrefillTileRows is the prefill attention core's query tile height for
// a call over keys history keys with a window. 32 rows halve the K/V each
// threadgroup re-reads, which pays where the core is memory bound: on GPUs
// whose cores multiply matrices in hardware (generation 17 on), for
// full-history spans long enough for the device. Chained per-call timings,
// 2048 queries.
func relativePrefillTileRows(keys, window int, architecture string) int {
	generation, size := mlx.AppleGPU(architecture)
	switch {
	case generation < 17:
		// The core is compute bound there.
		return 16
	case window < keys:
		if size == 'g' {
			return 32
		}
		return 16
	case size == 'd' && keys <= 16384:
		return 16
	case size == 'p' && keys <= 8192:
		// A18 Pro: 3.7% slower at 4K keys, 1.6% at 8K; 3.8% faster at 16K.
		return 16
	}
	return 32
}

// Stock FP32 SDPA retains FP32 probabilities in the value product. Round each
// reverse tile's unnormalized probabilities to BF16 while preserving FP32 normalization.
var relativeAttentionBF16Probabilities = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_bf16_probabilities",
	Inputs:  []string{"query", "key", "value", "table", "sink", "scale", "shape", "projection"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: `
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
`, Source: `
using namespace mpp::tensor_ops;
using dims = dextents<int, 2>;
using strides = array<int, 2>;
constexpr int rows = Rows, width = 128, channels = width / Groups;
constexpr matmul2d_descriptor dotShape(rows, channels, width, false, true, true);
constexpr matmul2d_descriptor valueShape(rows, channels, width, false, false, true);
matmul2d<dotShape, execution_simdgroup> dot;
matmul2d<valueShape, execution_simdgroup> weightedValue;

const int Queries=shape[0], Keys=shape[1], Distances=shape[2], Window=shape[3];
const int Leading=shape[4], Sharing=shape[5], QPad=shape[6], KPad=shape[7];
const int head = threadgroup_position_in_grid.y;
const int rowStart = threadgroup_position_in_grid.x * rows;
const int group = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int columnStart = group * channels;
const int queryStart = Leading + Keys - Queries + rowStart;
const int newest = (queryStart + min(rows, Queries - rowStart) - 1) / width;
const int oldest = max(Leading, queryStart + 1 - Window) / width;

threadgroup float tile[rows * width], scalePrior[rows], denominator[rows], sinkWeight[rows];
threadgroup bfloat probabilities[rows * width];
float accumulator[rows][channels / 32] = {};
float peaks[rows / Groups], denominators[rows / Groups] = {};
for (int i = 0; i < rows / Groups; ++i) peaks[i] = -INFINITY;
tensor<device float, dims, tensor_inline> queries((device float*)query + (head * QPad + rowStart) * width,
    dims(width, rows), strides{1, width});
tensor<threadgroup float, dims, tensor_inline> output(tile + columnStart, dims(channels, rows), strides{1, width});
tensor<threadgroup bfloat, dims, tensor_inline> p(probabilities, dims(width, rows), strides{1, width});

for (int block = newest; block >= oldest; --block) {
    const int base = ((head / Sharing) * KPad + block * width) * width;
    tensor<device bfloat, dims, tensor_inline> keys((device bfloat*)key + base + columnStart * width,
        dims(width, channels), strides{1, width});
    dot.run(queries, keys, output);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SIMD group normalizes complete rows using the running 128-key maximum.
    for (int r = group; r < rows; r += Groups) {
        const int queryRow = rowStart + r, row = head * Queries + queryRow;
        float score[4], localMax = -INFINITY;
        // InlineBias: table holds each row's RelDim rounded relative profile
        // and projection the transposed [Distances, RelDim] projection; the
        // bias is the prologue's fma chain and BF16 rounding, recomputed.
        float profile[RelDim];
        // Blocks past the table's reach carry no bias; skip their profile loads.
        const bool biased = queryStart - (block * width + width - 1) < Distances;
        if (InlineBias && biased && queryRow < Queries) {
            for (int c = 0; c < RelDim; ++c) profile[c] = float(table[row * RelDim + c]);
       }
        for (int j = 0; j < 4; ++j) {
            const int col = lane + j * 32, keyIndex = block * width + col;
            const int distance = queryStart + r - keyIndex;
            score[j] = -INFINITY;
            if (queryRow < Queries && keyIndex >= Leading && distance >= 0 && distance < Window) {
                float relative = 0;
                if (distance < Distances) {
                    if (InlineBias && biased) {
                        float acc = 0.0f;
                        for (int c = 0; c < RelDim; ++c) acc = fma(profile[c], float(projection[distance * RelDim + c]), acc);
                        relative = float(bfloat(acc));
                    } else {
                        relative = float(table[row * Distances + distance]);
                    }
                }
                score[j] = fma(tile[r * width + col], float(scale), relative);
            }
            localMax = max(localMax, score[j]);
        }
        const int i = r / Groups;
        const float peak = max(peaks[i], simd_max(localMax));
        const float previous = isfinite(peaks[i]) ? fast::exp(peaks[i] - peak) : 0;
        float localSum = 0;
        for (int j = 0; j < 4; ++j) {
            const float weight = isfinite(score[j]) ? fast::exp(score[j] - peak) : 0;
            probabilities[r * width + lane + j * 32] = bfloat(weight);
            localSum += weight;
        }
        denominators[i] = fma(denominators[i], previous, simd_sum(localSum));
        peaks[i] = peak;
        if (lane == 0) {
            scalePrior[r] = previous;
            if (block == oldest && queryRow < Queries) {
                // Include the sink in the softmax denominator with a single reciprocal.
                const float gap = float(sink[row]) - peak;
                const float inverse = 1 / (denominators[i] + fast::exp(gap));
                denominator[r] = 1;
                sinkWeight[r] = inverse;
                if (inverse < FLT_MIN) {
                    // A large sink can flush the reciprocal even when the gated
                    // mean is normal. Normalize V before applying the sink there.
                    denominator[r] = denominators[i];
                    sinkWeight[r] = 1 / (1 + fast::exp(gap - fast::log(denominators[i])));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, dims, tensor_inline> values((device bfloat*)value + base + columnStart,
        dims(channels, width), strides{1, width});
    weightedValue.run(p, values, output);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < channels / 32; ++j) {
            accumulator[r][j] = fma(accumulator[r][j], scalePrior[r], tile[r * width + columnStart + lane + j*32]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (int r = 0; r < min(rows, Queries - rowStart); ++r) {
    const int offset = (head * Queries + rowStart + r) * width + columnStart + lane;
    for (int j = 0; j < channels / 32; ++j) out[offset + j * 32] = (accumulator[r][j] / denominator[r]) * sinkWeight[r];
}
`},
})

// relativeAttentionMaskLeading hides the padding a decode block adds in front of
// its history, so one flash plan serves every round the block spans. It is a CUDA
// kernel: the shared mask shader stays untouched for Metal, and a backend without
// this launch falls back to the unpadded route.
var relativeAttentionMaskLeading = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_mask_leading",
	Inputs:  []string{"table", "sinks", "queries", "keys", "window", "leading"},
	Outputs: []string{"bias"},
	CUDA: mlx.KernelSource{Source: relativeAttentionMaskCUDAInputs + `int leadingValue = static_cast<int>(*leading);
` + relativeAttentionMaskCUDABias + `
bool masked = key < leadingValue || distance < 0 || (windowValue > 0 && distance >= windowValue);
auto biasRow = static_cast<unsigned long long>(head) * queriesValue + query;
bias[biasRow * keysValue + key] = static_cast<T>(masked ? -INFINITY : shifted);
`},
})

// relativeAttentionTilesLeading is relativeAttentionPrefill with a padded key
// extent: the first leading keys of k and v are zeros that the bias masks. It
// returns nil where the leading mask cannot run.
func relativeAttentionTilesLeading(q, k, v, table, sink *mlx.Array, leading, window int, scale float32) *mlx.Array {
	width := q.Dim(3)
	if !mlx.CUDAIsAvailable() || (width != 64 && width != 128) {
		return nil
	}
	heads, queries, keys := q.Dim(1), q.Dim(2), k.Dim(2)
	sinks := mlx.Zeros(q.DType(), heads)
	const tile = 256
	cut := func(x *mlx.Array, start, end int) *mlx.Array {
		return x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, end), mlx.Slice())
	}
	var pieces []*mlx.Array
	for begin := 0; begin < queries; {
		end := min(queries, begin+tile)
		if queries-end < 64 {
			end = queries
		}
		lastKey := keys - queries + end
		firstKey := 0
		if window > 0 {
			firstKey = max(0, keys-queries+begin+1-window) / 64 * 64
		}
		n, span := end-begin, lastKey-firstKey
		if uint64(heads)*uint64(n)*uint64(span) > math.MaxUint32 {
			return nil
		}
		bias, ok := relativeAttentionMaskLeading.ApplyCUDA(mlx.KernelLaunch{
			Inputs:  []*mlx.Array{cut(table, begin, end).Transpose(0, 2, 1, 3), cut(sink, begin, end).Transpose(0, 2, 1, 3), mlx.FromValue(n), mlx.FromValue(span), mlx.FromValue(window), mlx.FromValue(max(0, leading-firstKey))},
			DTypes:  []mlx.KernelDTypeArg{{Name: "T", DType: q.DType()}},
			Ints:    []mlx.KernelIntArg{{Name: "Heads", Value: heads}, {Name: "Distances", Value: table.Dim(3)}},
			Outputs: []mlx.KernelOutput{{Name: "relative_bias", Shape: []int32{1, int32(heads), int32(n), int32(span)}, DType: q.DType()}},
			Grid:    [3]int{span, n, heads}, ThreadGroup: [3]int{256, 1, 1},
		})
		if !ok {
			return nil
		}
		out := mlx.FastScaledDotProductAttentionWithSinks(cut(q, begin, end), cut(k, firstKey, lastKey), cut(v, firstKey, lastKey), scale, mlx.FastSDPANoWindow, "", bias[0], sinks)
		if begin == 0 && end == queries {
			return out
		}
		pieces = append(pieces, out)
		begin = end
	}
	return mlx.Concatenate(pieces, 2)
}
