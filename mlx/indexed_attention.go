package mlx

import (
	"fmt"
	"math"
)

const indexedBlockAttentionMetalSource = `
uint row = threadgroup_position_in_grid.x;
uint simd_group = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

constexpr int SIMDGroups = 32;
constexpr int SIMDWidth = 32;
constexpr int ValuesPerLane = D / SIMDWidth;

thread float query[ValuesPerLane];
thread float values[ValuesPerLane];
threadgroup float outputs[SIMDGroups * SIMDWidth];
threadgroup float max_scores[SIMDGroups];
threadgroup float sum_scores[SIMDGroups];

int qlen = int(query_length);
int query_index = int(row % qlen);
int batch_head = int(row / qlen);
int batch = batch_head / QueryHeads;
int query_head = batch_head - batch * QueryHeads;
int kv_head = query_head / (QueryHeads / KVHeads);
int query_end = int(query_ends[batch * query_ends_strides[0] + query_index * query_ends_strides[1]]);
int key_count = int(key_length);

// The KV history is an offset slice of a capacity-sized buffer, so every input
// is read through its own strides: the view's data pointer carries the offset,
// and no input has to be made row contiguous before the launch.
const int64_t q_step = q_strides[3];
const int q_step32 = int(q_step);
auto query_ptr = q + batch * q_strides[0] + query_head * q_strides[1] +
                 query_index * q_strides[2] + lane * ValuesPerLane * q_step;
auto output_ptr = out + ((batch_head * qlen + query_index) * D) + simd_group * ValuesPerLane;

qsa_row_load<InT, ValuesPerLane>(query, query_ptr, q_step32, float(scale));
for (int i = 0; i < ValuesPerLane; ++i) {
  values[i] = 0.0f;
}

int64_t blocks_offset = batch * block_indices_strides[0] + query_index * block_indices_strides[1];
int64_t block_col = block_indices_strides[2];
// Loop-invariant parts of the strided addresses, so one multiply per selected
// token stays in the loop.
const int64_t k_step = k_strides[3];
const int64_t v_step = v_strides[3];
const int k_step32 = int(k_step);
const int v_step32 = int(v_step);
int64_t key_head = batch * k_strides[0] + kv_head * k_strides[1] + lane * ValuesPerLane * k_step;
int64_t key_row = k_strides[2];
int64_t value_head = batch * v_strides[0] + kv_head * v_strides[1] + lane * ValuesPerLane * v_step;
int64_t value_row = v_strides[2];
float max_score = -3.402823466e+38F;
float sum_score = 0.0f;

// Each SIMD group owns an interleaved subset of the selected tokens and
// accumulates an independent online-softmax state.
for (int selected = int(simd_group); selected < TopKBlocks * BlockSize; selected += SIMDGroups) {
  int block_slot = selected / BlockSize;
  int block_offset = selected - block_slot * BlockSize;
  int block = block_indices[blocks_offset + block_slot * block_col];
  int key_index = block * BlockSize + block_offset;
  bool valid = block >= 0 && key_index < key_count && key_index < query_end;

  float score = -INFINITY;
  if (valid) {
    auto key_ptr = k + key_head + key_index * key_row;
    score = qsa_row_dot<InT, ValuesPerLane>(query, key_ptr, k_step32);
    score = simd_sum(score);
  }

  float next_max = metal::max(max_score, score);
  float previous_factor = fast::exp(max_score - next_max);
  float weight = valid ? fast::exp(score - next_max) : 0.0f;
  max_score = next_max;
  sum_score = sum_score * previous_factor + weight;

  if (valid) {
    auto value_ptr = v + value_head + key_index * value_row;
    qsa_row_accumulate<InT, ValuesPerLane>(values, value_ptr, v_step32, previous_factor, weight);
  } else {
    for (int i = 0; i < ValuesPerLane; ++i) {
      values[i] *= previous_factor;
    }
  }
}

// QSA always attends the incomplete compression block after the selected
// complete blocks. At most BlockSize-1 SIMD groups have a valid tail token.
int tail_start = (query_end / BlockSize) * BlockSize;
int tail_index = tail_start + int(simd_group);
bool valid_tail = tail_index < query_end && tail_index < key_count;
if (valid_tail) {
  auto key_ptr = k + key_head + tail_index * key_row;
  float score = 0.0f;
  score = qsa_row_dot<InT, ValuesPerLane>(query, key_ptr, k_step32);
  score = simd_sum(score);

  float next_max = metal::max(max_score, score);
  float previous_factor = fast::exp(max_score - next_max);
  float weight = fast::exp(score - next_max);
  max_score = next_max;
  sum_score = sum_score * previous_factor + weight;

  auto value_ptr = v + value_head + tail_index * value_row;
  qsa_row_accumulate<InT, ValuesPerLane>(values, value_ptr, v_step32, previous_factor, weight);
}

if (lane == 0) {
  max_scores[simd_group] = max_score;
  sum_scores[simd_group] = sum_score;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

max_score = max_scores[lane];
float row_max = simd_max(max_score);
float row_factor = fast::exp(max_score - row_max);
float row_sum = simd_sum(sum_scores[lane] * row_factor);

// Transpose the lane-by-SIMD-group accumulators through threadgroup memory.
// Each SIMD group then reduces and writes one contiguous output segment.
for (int i = 0; i < ValuesPerLane; ++i) {
  outputs[lane * SIMDWidth + simd_group] = values[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  values[i] = simd_sum(outputs[simd_group * SIMDWidth + lane] * row_factor);
  values[i] /= row_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (lane == 0) {
  for (int i = 0; i < ValuesPerLane; ++i) {
    output_ptr[i] = static_cast<InT>(values[i]);
  }
}
`

// The CUDA translation of indexedBlockAttentionMetalSource. One thread block
// owns one query row and its warps replay the Metal SIMD groups, each holding
// an independent online-softmax state over an interleaved subset of the
// selected tokens. Rows index blockIdx.x: the row count of a long prefill
// exceeds CUDA's 65535 grid.y limit. Scalars arrive as pointers, where Metal
// scalarizes zero-dimensional inputs.
const indexedBlockAttentionCUDASource = `
constexpr int Warps = 32;
constexpr int ValuesPerLane = D / 32;

int lane = static_cast<int>(threadIdx.x) & 31;
int warp = static_cast<int>(threadIdx.x) >> 5;
int row = static_cast<int>(blockIdx.x);

// Warps * (Warps + 1) keeps the lane-by-warp transpose bank-conflict free.
__shared__ float outputs[Warps * (Warps + 1)];
__shared__ float max_scores[Warps];
__shared__ float sum_scores[Warps];

int qlen = *query_length;
int query_index = row % qlen;
int batch_head = row / qlen;
int batch = batch_head / QueryHeads;
int query_head = batch_head - batch * QueryHeads;
int kv_head = query_head / (QueryHeads / KVHeads);
int query_end = static_cast<int>(query_ends[batch * query_ends_strides[0] + query_index * query_ends_strides[1]]);
int key_count = *key_length;
float q_scale = *scale;

// The KV history is an offset slice of a capacity-sized buffer, so every input
// is read through its own strides: the view's data pointer carries the offset,
// and no input has to be made row contiguous before the launch.
const int64_t q_step = q_strides[3];
const int q_step32 = int(q_step);
const InT* query_ptr = q + batch * q_strides[0] + query_head * q_strides[1] +
                       static_cast<size_t>(query_index) * q_strides[2] + lane * ValuesPerLane * q_step;
InT* output_ptr = out + (static_cast<size_t>(batch_head) * qlen + query_index) * D + warp * ValuesPerLane;

float query[ValuesPerLane];
float values[ValuesPerLane];
qsa_row_load<InT, ValuesPerLane>(query, query_ptr, q_step32, q_scale);
#pragma unroll
for (int i = 0; i < ValuesPerLane; ++i) {
  values[i] = 0.0f;
}

int64_t blocks_offset = batch * block_indices_strides[0] + query_index * block_indices_strides[1];
int64_t block_col = block_indices_strides[2];
// Loop-invariant parts of the strided addresses, so one multiply per selected
// token stays in the loop.
const int64_t k_step = k_strides[3];
const int64_t v_step = v_strides[3];
const int k_step32 = int(k_step);
const int v_step32 = int(v_step);
int64_t key_head = batch * k_strides[0] + kv_head * k_strides[1] + lane * ValuesPerLane * k_step;
int64_t key_row = k_strides[2];
int64_t value_head = batch * v_strides[0] + kv_head * v_strides[1] + lane * ValuesPerLane * v_step;
int64_t value_row = v_strides[2];
float max_score = -3.402823466e+38F;
float sum_score = 0.0f;

// Each warp owns an interleaved subset of the selected tokens and
// accumulates an independent online-softmax state.
for (int selected = warp; selected < TopKBlocks * BlockSize; selected += Warps) {
  int block_slot = selected / BlockSize;
  int block_offset = selected - block_slot * BlockSize;
  int block = block_indices[blocks_offset + block_slot * block_col];
  int key_index = block * BlockSize + block_offset;
  bool valid = block >= 0 && key_index < key_count && key_index < query_end;

  float score = -cuda::std::numeric_limits<float>::infinity();
  if (valid) {
    const InT* key_ptr = k + key_head + static_cast<size_t>(key_index) * key_row;
    score = qsa_row_dot<InT, ValuesPerLane>(query, key_ptr, k_step32);
    score = index_attention_warp_sum(score);
  }

  float next_max = fmaxf(max_score, score);
  float previous_factor = __expf(max_score - next_max);
  float weight = valid ? __expf(score - next_max) : 0.0f;
  max_score = next_max;
  sum_score = sum_score * previous_factor + weight;

  if (valid) {
    const InT* value_ptr = v + value_head + static_cast<size_t>(key_index) * value_row;
    qsa_row_accumulate<InT, ValuesPerLane>(values, value_ptr, v_step32, previous_factor, weight);
  } else {
#pragma unroll
    for (int i = 0; i < ValuesPerLane; ++i) {
      values[i] *= previous_factor;
    }
  }
}

// The selected complete blocks are followed by the query's incomplete
// causal block. At most BlockSize-1 warps hold a valid tail token.
int tail_start = (query_end / BlockSize) * BlockSize;
int tail_index = tail_start + warp;
bool valid_tail = tail_index < query_end && tail_index < key_count;
if (valid_tail) {
  const InT* key_ptr = k + key_head + static_cast<size_t>(tail_index) * key_row;
  float score = 0.0f;
  score = qsa_row_dot<InT, ValuesPerLane>(query, key_ptr, k_step32);
  score = index_attention_warp_sum(score);

  float next_max = fmaxf(max_score, score);
  float previous_factor = __expf(max_score - next_max);
  float weight = __expf(score - next_max);
  max_score = next_max;
  sum_score = sum_score * previous_factor + weight;

  const InT* value_ptr = v + value_head + static_cast<size_t>(tail_index) * value_row;
  qsa_row_accumulate<InT, ValuesPerLane>(values, value_ptr, v_step32, previous_factor, weight);
}

if (lane == 0) {
  max_scores[warp] = max_score;
  sum_scores[warp] = sum_score;
}
__syncthreads();

max_score = max_scores[lane];
float row_max = index_attention_warp_max(max_score);
float row_factor = __expf(max_score - row_max);
float row_sum = index_attention_warp_sum(sum_scores[lane] * row_factor);

// Transpose the lane-by-warp accumulators through shared memory. Each warp
// then reduces and writes one contiguous output segment.
#pragma unroll
for (int i = 0; i < ValuesPerLane; ++i) {
  outputs[lane * (Warps + 1) + warp] = values[i];
  __syncthreads();
  values[i] = index_attention_warp_sum(outputs[warp * (Warps + 1) + lane] * row_factor);
  values[i] /= row_sum;
  __syncthreads();
}

if (lane == 0) {
#pragma unroll
  for (int i = 0; i < ValuesPerLane; ++i) {
    output_ptr[i] = static_cast<InT>(values[i]);
  }
}
`

// Metal's simd_sum and simd_max: full-warp reductions every lane can read.
const indexedBlockAttentionCUDAHeader = `
__device__ __forceinline__ float index_attention_warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return __shfl_sync(0xffffffff, value, 0);
}

__device__ __forceinline__ float index_attention_warp_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
  }
  return __shfl_sync(0xffffffff, value, 0);
}

// One lane's share of a key row: dense when the head axis is the contiguous
// one, the general stride otherwise. Width is a compile-time lane width so the
// dense walk stays unrolled.
template <typename T, int Width>
__device__ __forceinline__ float qsa_row_dot(const float* query, const T* row, int step) {
  float acc = 0.0f;
  if (step == 1) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      acc += query[i] * static_cast<float>(row[i]);
    }
  } else {
    for (int i = 0; i < Width; ++i) {
      acc += query[i] * static_cast<float>(row[i * step]);
    }
  }
  return acc;
}

template <typename T, int Width>
__device__ __forceinline__ void qsa_row_accumulate(float* values, const T* row, int step,
                                                  float previous_factor, float weight) {
  if (step == 1) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      values[i] = values[i] * previous_factor + weight * static_cast<float>(row[i]);
    }
  } else {
    for (int i = 0; i < Width; ++i) {
      values[i] = values[i] * previous_factor + weight * static_cast<float>(row[i * step]);
    }
  }
}

template <typename T, int Width>
__device__ __forceinline__ void qsa_row_load(float* query, const T* row, int step, float scale) {
  if (step == 1) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      query[i] = scale * static_cast<float>(row[i]);
    }
  } else {
    for (int i = 0; i < Width; ++i) {
      query[i] = scale * static_cast<float>(row[i * step]);
    }
  }
}
`

// query_length arrives as a runtime scalar: as a template int every distinct
// query width (each prefill tail size, each decode verify width) compiles a
// separate kernel.
const indexedBlockAttentionMetalHeader = `
#include <metal_simdgroup>
using namespace metal;

// One lane's share of a key row: dense when the head axis is the contiguous
// one, the general stride otherwise. Width is a compile-time lane width so the
// dense walk stays unrolled.
template <typename T, int Width>
static inline float qsa_row_dot(thread const float* query, const device T* row, int step) {
  float acc = 0.0f;
  if (step == 1) {
    for (int i = 0; i < Width; ++i) {
      acc += query[i] * static_cast<float>(row[i]);
    }
  } else {
    for (int i = 0; i < Width; ++i) {
      acc += query[i] * static_cast<float>(row[i * step]);
    }
  }
  return acc;
}

template <typename T, int Width>
static inline void qsa_row_accumulate(thread float* values, const device T* row, int step,
                                      float previous_factor, float weight) {
  if (step == 1) {
    for (int i = 0; i < Width; ++i) {
      values[i] = values[i] * previous_factor + weight * static_cast<float>(row[i]);
    }
  } else {
    for (int i = 0; i < Width; ++i) {
      values[i] = values[i] * previous_factor + weight * static_cast<float>(row[i * step]);
    }
  }
}

template <typename T, int Width>
static inline void qsa_row_load(thread float* query, const device T* row, int step, float scale) {
  if (step == 1) {
    for (int i = 0; i < Width; ++i) {
      query[i] = scale * static_cast<float>(row[i]);
    }
  } else {
    for (int i = 0; i < Width; ++i) {
      query[i] = scale * static_cast<float>(row[i * step]);
    }
  }
}
`

var indexedBlockAttention = &gpuKernel{
	name:    "indexed_block_scaled_dot_product_attention",
	inputs:  []string{"q", "k", "v", "block_indices", "query_ends", "scale", "key_length", "block_size", "query_length"},
	outputs: []string{"out"},
	// q and the KV history are views (a transpose and an offset slice of the
	// capacity buffer); strides bind them in place instead of copying a whole
	// history per layer per forward.
	strided: true,
	metal: gpuSource{
		source: indexedBlockAttentionMetalSource,
		header: indexedBlockAttentionMetalHeader,
	},
	cuda: gpuSource{
		source: indexedBlockAttentionCUDASource,
		header: indexedBlockAttentionCUDAHeader,
	},
	fallback: func(launch gpuLaunch) []*Array {
		in := launch.inputs
		return []*Array{indexedBlockScaledDotProductAttentionGraph(
			in[0], in[1], in[2], in[3], in[4], int(in[7].Int()), in[5].Float(),
		)}
	},
}

func indexedTokenScaledDotProductAttentionGraph(q, k, v, indices, valid *Array, scale float32) *Array {
	outputType := q.DType()
	B, queryHeads, L, D := int32(q.Dim(0)), int32(q.Dim(1)), int32(q.Dim(2)), int32(q.Dim(3))
	kvHeads, K := int32(k.Dim(1)), int32(k.Dim(2))
	repeats := queryHeads / kvHeads

	offsets := make([]int32, B)
	for i := range offsets {
		offsets[i] = int32(i) * K
	}
	logical := Add(indices, FromValues(offsets, int(B), 1, 1))
	gather := func(history *Array) *Array {
		flattened := Reshape(Transpose(history, 1, 0, 2, 3), kvHeads, B*K, D)
		return Transpose(Take(flattened, logical, 1), 1, 0, 2, 3, 4)
	}
	selectedK, selectedV := gather(k), gather(v)

	qr := Reshape(q, B, kvHeads, repeats, L, 1, D)
	kr := Transpose(ExpandDims(selectedK, 2), 0, 1, 2, 3, 5, 4)
	scores := Squeeze(Matmul(qr.AsType(DTypeFloat32), kr.AsType(DTypeFloat32)), 4)
	scores = MulScalar(scores, scale)
	mask := ExpandDims(ExpandDims(valid, 1), 1)
	fill := AddScalar(Zeros(scores.DType(), scores.Dims()...), -float32(math.MaxFloat32))
	scores = Where(mask, scores, fill)
	probs := SoftmaxAxis(scores, -1, true)

	vr := ExpandDims(selectedV.AsType(DTypeFloat32), 2)
	out := Matmul(ExpandDims(probs, 4), vr)
	out = Squeeze(out, 4)
	return Reshape(out, B, queryHeads, L, D).AsType(outputType)
}

func indexedBlockScaledDotProductAttentionGraph(q, k, v, blockIndices, queryEnds *Array, blockSize int, scale float32) *Array {
	B, L, topK := int32(blockIndices.Dim(0)), int32(blockIndices.Dim(1)), int32(blockIndices.Dim(2))
	keyLength := k.Dim(2)

	offsets := Reshape(Arange(0, float64(blockSize), 1, DTypeInt32), 1, 1, 1, int32(blockSize))
	indices := Add(MulScalar(ExpandDims(blockIndices, -1), float32(blockSize)), offsets)
	validBlocks := ExpandDims(blockIndices.Greater(FromValue(-1)), -1)
	queryLimit := ExpandDims(ExpandDims(queryEnds, -1), -1)
	valid := Mul(validBlocks.AsType(DTypeInt32), indices.Less(queryLimit).AsType(DTypeInt32))
	valid = Mul(valid, indices.Less(FromValue(keyLength)).AsType(DTypeInt32))
	indices = Reshape(indices, B, L, topK*int32(blockSize))
	valid = Reshape(valid, B, L, topK*int32(blockSize))

	tailWidth := blockSize - 1
	if tailWidth > 0 {
		tailOffsets := Reshape(Arange(0, float64(tailWidth), 1, DTypeInt32), 1, 1, int32(tailWidth))
		tailStart := MulScalar(ExpandDims(FloorDivideScalar(queryEnds, int32(blockSize)), -1), float32(blockSize))
		tail := Add(tailStart, tailOffsets)
		tailValid := Mul(tail.Less(ExpandDims(queryEnds, -1)).AsType(DTypeInt32), tail.Less(FromValue(keyLength)).AsType(DTypeInt32))
		indices = Concatenate([]*Array{indices, tail}, -1)
		valid = Concatenate([]*Array{valid, tailValid}, -1)
	}

	validMask := valid.Greater(FromValue(0))
	indices = Where(validMask, indices, Zeros(DTypeInt32, indices.Dims()...)).AsType(DTypeInt32)
	return indexedTokenScaledDotProductAttentionGraph(q, k, v, indices, validMask, scale)
}

// IndexedBlockScaledDotProductAttention attends to a per-query list of
// complete K/V blocks followed by that query's incomplete causal block.
// q is [B, QH, L, D], k and v are [B, KVH, K, D], blockIndices is
// [B, L, TopK], and queryEnds is [B, L]. Negative block indices are ignored.
// A finite initial online-softmax maximum keeps SIMD groups with no valid
// selected token from evaluating -Inf - -Inf.
func IndexedBlockScaledDotProductAttention(q, k, v, blockIndices, queryEnds *Array, blockSize int, scale float32) *Array {
	if q == nil || k == nil || v == nil || blockIndices == nil || queryEnds == nil ||
		q.NumDims() != 4 || k.NumDims() != 4 || v.NumDims() != 4 ||
		blockIndices.NumDims() != 3 || queryEnds.NumDims() != 2 || blockSize <= 0 {
		panic("mlx.IndexedBlockScaledDotProductAttention: invalid inputs")
	}
	B, queryHeads, L, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	kvHeads, keyLength := k.Dim(1), k.Dim(2)
	if k.Dim(0) != B || v.Dim(0) != B || v.Dim(1) != kvHeads || v.Dim(2) != keyLength ||
		k.Dim(3) != D || v.Dim(3) != D || queryHeads%kvHeads != 0 ||
		blockIndices.Dim(0) != B || blockIndices.Dim(1) != L ||
		queryEnds.Dim(0) != B || queryEnds.Dim(1) != L {
		panic(fmt.Sprintf(
			"mlx.IndexedBlockScaledDotProductAttention: incompatible shapes q=%v k=%v v=%v blocks=%v queryEnds=%v",
			q.Dims(), k.Dims(), v.Dims(), blockIndices.Dims(), queryEnds.Dims(),
		))
	}
	// The tensor-unit path reuses each gathered block across the heads that
	// share it, and declines shapes it does not cover.
	if out := indexedBlockScaledDotProductAttentionMma(q, k, v, blockIndices, queryEnds, blockSize, scale); out != nil {
		return out
	}
	// Every row count takes the per-query kernel: with the history bound in
	// place the graph is slower at every row on both backends.
	// The kernel launches 1024 threads per query row on the grid's x axis.
	if B*queryHeads*L > math.MaxInt32/1024 || blockSize > 32 || D%32 != 0 ||
		q.DType() != k.DType() || q.DType() != v.DType() ||
		(q.DType() != DTypeBFloat16 && q.DType() != DTypeFloat16) ||
		blockIndices.DType() != DTypeInt32 || queryEnds.DType() != DTypeInt32 {
		return indexedBlockScaledDotProductAttentionGraph(q, k, v, blockIndices, queryEnds, blockSize, scale)
	}
	return indexedBlockScaledDotProductAttentionKernel(q, k, v, blockIndices, queryEnds, blockSize, scale)
}

// indexedBlockScaledDotProductAttentionKernel launches the per-query kernel,
// which falls back to the graph if no backend can run it. Query rows index the
// grid's x axis on both backends: a long prefill's row count exceeds CUDA's
// grid y limit.
func indexedBlockScaledDotProductAttentionKernel(q, k, v, blockIndices, queryEnds *Array, blockSize int, scale float32) *Array {
	B, queryHeads, L, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	kvHeads, keyLength, topK := k.Dim(1), k.Dim(2), blockIndices.Dim(2)
	rows := B * queryHeads * L
	return indexedBlockAttention.run(gpuLaunch{
		dtypes: []gpuDTypeArg{{"InT", q.DType()}},
		ints: []gpuIntArg{
			{"D", D},
			{"QueryHeads", queryHeads},
			{"KVHeads", kvHeads},
			{"BlockSize", blockSize},
			{"TopKBlocks", topK},
		},
		outputs: []gpuOutputSpec{{
			"INDEXED_BLOCK_SCALED_DOT_PRODUCT_ATTENTION",
			[]int32{int32(B), int32(queryHeads), int32(L), int32(D)},
			q.DType(),
		}},
		grid:        [3]int{1024 * rows, 1, 1},
		threadGroup: [3]int{1024, 1, 1},
		inputs: []*Array{
			q, k, v, blockIndices, queryEnds,
			FromValue(scale), FromValue(keyLength), FromValue(blockSize),
			FromValue(L),
		},
	})[0]
}
