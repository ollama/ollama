package mlx

// Block-indexed attention on Metal 4 tensor ops, which run on every Apple GPU
// from macOS 26 and on the M5's neural accelerators. One threadgroup owns one
// query position: the repeat heads of a single KV head are the M rows, so the
// gathered K/V blocks are read once for every head that shares them, and each
// 32-key step runs QK^T and PV as simdgroup matrix products instead of
// per-key dot products. The per-query block list is walked in order, so the
// semantics match IndexedBlockScaledDotProductAttention exactly.

const indexedBlockAttentionMmaMetalSource = `
using namespace mpp::tensor_ops;
using dims = dextents<int, 2>;
using strides = array<int, 2>;
constexpr int PerStep = Keys / BlockSize;       // selected blocks per step
constexpr int Threads = SimdGroups * 32;

constexpr matmul2d_descriptor dotShape(Rows, Keys, D, false, true, false);
matmul2d<dotShape, execution_simdgroups<SimdGroups>> dot;
constexpr matmul2d_descriptor valueShape(Rows, D, Keys, false, false, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<valueShape, execution_simdgroups<SimdGroups>> value;

threadgroup bfloat kv[Keys * D] __attribute__((aligned(16)));
threadgroup float scores[Rows * Keys] __attribute__((aligned(16)));
threadgroup bfloat probs[Rows * Keys];
threadgroup float rowMax[Rows], rowSum[Rows], rowScale[Rows];

const int position = threadgroup_position_in_grid.y;
const int batchHead = threadgroup_position_in_grid.z;
const int kvHead = batchHead % KVHeads;
const int batch = batchHead / KVHeads;
const int tid = thread_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;
const int warp = simdgroup_index_in_threadgroup;

// The inputs are views (the K/V history is a prefix of the cache's capacity
// buffer), so each is read through its own strides instead of being copied
// row contiguous before every launch. Only the output is dense.
const int length = QueryLength;
const int queryEnd = query_ends[batch * query_ends_strides[0] + position * query_ends_strides[1]];
const int64_t blocksBase = batch * block_indices_strides[0] + position * block_indices_strides[1];
const int64_t blockCol = block_indices_strides[2];
const int64_t keyHead = batch * k_strides[0] + kvHead * k_strides[1];
const int64_t valueHead = batch * v_strides[0] + kvHead * v_strides[1];
const size_t outBase = (size_t)((batch * QueryHeads + kvHead * Rows) * length + position) * D;

// The repeat heads' query rows are one tensor over the head axis.
const int64_t queryBase = batch * q_strides[0] + kvHead * Rows * q_strides[1] + position * q_strides[2];
tensor<device InT, dims, tensor_inline> queryT((device InT*)q + queryBase, dims(D, Rows),
                                               strides{int(q_strides[3]), int(q_strides[1])});
tensor<threadgroup bfloat, dims, tensor_inline> keyT(kv, dims(D, Keys), strides{1, D});
tensor<threadgroup float, dims, tensor_inline> scoreT(scores, dims(Keys, Rows), strides{1, Keys});
tensor<threadgroup bfloat, dims, tensor_inline> probT(probs, dims(Keys, Rows), strides{1, Keys});
tensor<threadgroup bfloat, dims, tensor_inline> valueT(kv, dims(D, Keys), strides{1, D});
using stagedT = tensor<threadgroup bfloat, dims, tensor_inline>;

if (tid < Rows) {
  rowMax[tid] = -3.402823466e+38F;
  rowSum[tid] = 0.0f;
}
const int blockSteps = (TopK + PerStep - 1) / PerStep;
const int steps = blockSteps + 1;
const int tailStart = (queryEnd / BlockSize) * BlockSize;

auto accumulator = value.template get_destination_cooperative_tensor<stagedT, stagedT, float>();
#pragma unroll
for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
  if (accumulator.is_valid_element(i)) accumulator[i] = 0.0f;
}

for (int step = 0; step < steps; ++step) {
  const bool tail = step == blockSteps;
  const int firstBlock = step * PerStep;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Stage this step's keys. Invalid slots are zeroed so masked probabilities
  // never multiply an uninitialized value. Each thread owns a fixed slice of
  // one key row, so the address arithmetic happens once per step.
  qsaStageStep<D, Keys, Threads, InT>(tail, firstBlock, tailStart, queryEnd, KeyLength, TopK,
                                     BlockSize, block_indices, blocksBase, blockCol,
                                     (const device InT*)k, keyHead, k_strides[2], k_strides[3], kv, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  dot.run(queryT, keyT, scoreT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Online softmax over this step's keys. Every row shares the block list, so
  // the visibility test only depends on the lane's key slot.
  for (int r = warp; r < Rows; r += SimdGroups) {
    int key;
    bool valid;
    qsaKeyFor(lane, tail, firstBlock, tailStart, queryEnd, KeyLength, TopK, BlockSize,
              block_indices, blocksBase, blockCol, key, valid);
    const bool use = valid && lane < Keys;
    const float scaled = use ? scores[r * Keys + lane] * scale : -INFINITY;
    const float peak = metal::max(rowMax[r], simd_max(scaled));
    const float previous = fast::exp(rowMax[r] - peak);
    const float weight = use ? fast::exp(scaled - peak) : 0.0f;
    const float total = simd_sum(weight);
    if (lane < Keys) probs[r * Keys + lane] = bfloat(weight);
    if (lane == 0) {
      rowSum[r] = rowSum[r] * previous + total;
      rowMax[r] = peak;
      rowScale[r] = previous;
    }
  }
  // Values replace the keys: the products are done with this step's keys.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  qsaStageStep<D, Keys, Threads, InT>(tail, firstBlock, tailStart, queryEnd, KeyLength, TopK,
                                     BlockSize, block_indices, blocksBase, blockCol,
                                     (const device InT*)v, valueHead, v_strides[2], v_strides[3], kv, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Fold in the previous steps' accumulator under the new row maximum. Rows
  // whose maximum held keep a factor of one, so the multiply is skipped there.
  #pragma unroll
  for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
    if (accumulator.is_valid_element(i)) {
      auto index = accumulator.get_multidimensional_index(i);
      const float factor = rowScale[index[1]];
      if (factor != 1.0f) accumulator[i] *= factor;
    }
  }
  value.run(probT, valueT, accumulator);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
  if (accumulator.is_valid_element(i)) {
    auto index = accumulator.get_multidimensional_index(i);
    const float total = rowSum[index[1]];
    ((device InT*)out)[outBase + (size_t)index[1] * length * D + index[0]] =
        InT(total > 0.0f ? accumulator[i] / total : 0.0f);
  }
}
`

var indexedBlockAttentionMma = &gpuKernel{
	name:    "indexed_block_attention_mma",
	inputs:  []string{"q", "k", "v", "block_indices", "query_ends", "QueryLength", "QueryHeads", "KVHeads", "TopK", "KeyLength", "scale"},
	outputs: []string{"out"},
	strided: true,
	metal: gpuSource{
		source: indexedBlockAttentionMmaMetalSource,
		header: `
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Resolves one staged slot to its absolute key index and visibility. The tail
// step covers the query's incomplete compression block, which follows the
// selected complete blocks and is at most blockSize-1 keys wide.
static inline void qsaKeyFor(int slot, bool tail, int firstBlock, int tailStart, int queryEnd,
                             int keyLength, int topK, int blockSize, const device int* blockIndices,
                             int64_t blocksBase, int64_t blockCol, thread int& key, thread bool& valid) {
  key = 0;
  valid = false;
  if (tail) {
    key = tailStart + slot;
    valid = key < queryEnd && key < keyLength;
    return;
  }
  const int slotBlock = firstBlock + slot / blockSize;
  if (slotBlock >= topK) return;
  const int block = blockIndices[blocksBase + slotBlock * blockCol];
  key = block * blockSize + slot % blockSize;
  valid = block >= 0 && key < queryEnd && key < keyLength;
}

// Copies one step's keys or values into the staged window. Each thread owns a
// fixed slice of one key row so the address arithmetic runs once per step.
// Rows move as 16-byte units when the head dimension is the contiguous axis
// and the row starts stay unit aligned, and element by element otherwise.
template <int D, int Keys, int Threads, typename InT>
static inline void qsaStageStep(bool tail, int firstBlock, int tailStart, int queryEnd,
                                int keyLength, int topK, int blockSize,
                                const device int* blockIndices, int64_t blocksBase, int64_t blockCol,
                                const device InT* src, int64_t head, int64_t rowStride, int64_t colStride,
                                threadgroup bfloat* kv, int tid) {
  constexpr int Units = D / 8;              // 16-byte units per key row
  constexpr int PerKey = Threads / Keys;    // threads sharing one key row
  constexpr int PerThread = Units / PerKey;
  static_assert(PerKey >= 1 && Units % PerKey == 0, "staging split must tile a key row");
  const int slot = tid / PerKey;
  const int chunk = tid % PerKey;
  int key;
  bool valid;
  qsaKeyFor(slot, tail, firstBlock, tailStart, queryEnd, keyLength, topK, blockSize,
            blockIndices, blocksBase, blockCol, key, valid);
  threadgroup bfloat* dst = kv + slot * D + chunk * PerThread * 8;
  if (!valid) {
    for (int i = 0; i < PerThread; ++i) ((threadgroup uint4*)dst)[i] = uint4(0);
    return;
  }
  const device InT* row = src + head + key * rowStride + chunk * PerThread * 8 * colStride;
  if (colStride == 1 && head % 8 == 0 && rowStride % 8 == 0) {
    for (int i = 0; i < PerThread; ++i) ((threadgroup uint4*)dst)[i] = ((const device uint4*)row)[i];
  } else {
    for (int i = 0; i < PerThread * 8; ++i) dst[i] = bfloat(row[i * colStride]);
  }
}
`,
	},
}

// The tensor-unit path needs the repeat heads as M rows, so it owns a whole
// query position per threadgroup. Its cost is nearly flat in query length,
// so it wins on wide chunks, but measured on M5 with Qwen4 shapes the
// per-query kernel is faster for speculative verify rounds of three to five
// rows, so those stay below this gate. Eight cooperative SIMD groups measured
// fastest for the 32-key staged window.
const (
	indexedBlockAttentionMmaMinQueryLength = 6
	indexedBlockAttentionMmaKeys           = 32
	indexedBlockAttentionMmaSimdGroups     = 8
)

// indexedBlockScaledDotProductAttentionMma returns nil when the shape is not
// one the tensor-unit kernel covers or Metal declines the launch.
func indexedBlockScaledDotProductAttentionMma(q, k, v, blockIndices, queryEnds *Array, blockSize int, scale float32) *Array {
	if !hasMetalTensorOps() {
		return nil
	}
	B, queryHeads, L, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	kvHeads, keyLength, topK := k.Dim(1), k.Dim(2), blockIndices.Dim(2)
	if L < indexedBlockAttentionMmaMinQueryLength {
		return nil
	}
	repeats := queryHeads / kvHeads
	if D != 256 || repeats != 8 || blockSize < 1 || blockSize > 16 || 32%blockSize != 0 ||
		topK < 1 || B < 1 || L < 1 || keyLength < 1 ||
		q.DType() != DTypeBFloat16 || k.DType() != q.DType() || v.DType() != q.DType() ||
		blockIndices.DType() != DTypeInt32 || queryEnds.DType() != DTypeInt32 {
		return nil
	}
	outs, ok := indexedBlockAttentionMma.applyMetal(gpuLaunch{
		dtypes: []gpuDTypeArg{{"InT", q.DType()}},
		ints: []gpuIntArg{
			{"D", D},
			{"Rows", repeats},
			{"BlockSize", blockSize},
			{"Keys", indexedBlockAttentionMmaKeys},
			{"SimdGroups", indexedBlockAttentionMmaSimdGroups},
		},
		outputs: []gpuOutputSpec{{
			"INDEXED_BLOCK_ATTENTION_MMA",
			[]int32{int32(B), int32(queryHeads), int32(L), int32(D)},
			q.DType(),
		}},
		grid:        [3]int{indexedBlockAttentionMmaSimdGroups * 32, L, B * kvHeads},
		threadGroup: [3]int{indexedBlockAttentionMmaSimdGroups * 32, 1, 1},
		inputs: []*Array{
			q, k, v, blockIndices, queryEnds,
			FromValue(L), FromValue(queryHeads), FromValue(kvHeads), FromValue(topK), FromValue(keyLength), FromValue(scale),
		},
	})
	if !ok {
		return nil
	}
	return outs[0]
}
