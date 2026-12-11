package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
)

// Prefill attention for QSA (Qwen Sparse Attention) over the blocks the
// indexer selected. The existing MMA kernel gives one threadgroup a single
// query position and stages every gathered K/V block in threadgroup memory, so
// a prefill chunk pays a staging pass plus several barriers per 32 keys, per
// position. This kernel gives a threadgroup Tile consecutive query positions
// of one KV head instead: it unions their selected blocks into per-position
// bitsets, then walks the block axis in Keys-wide strides over the K/V history
// directly from device memory, skipping the strides no position selected. The
// QK^T and PV products run as tensor-unit matmuls Tile*Repeats rows deep, the
// scores tile lives in threadgroup memory, and the online softmax keeps one
// state per row, staging its probabilities inside the score tile's bytes
// behind a warp-local barrier so no prob store can land on another lane's
// score load. Each row still sees exactly its own valid keys — its selected
// blocks plus its incomplete causal block — so the softmax matches the
// existing path within bf16 reduction order.
//
// The kernel engages while the selections stay dense: a Keys-wide window
// stride pays its matmuls on every key of every window it touches, so once
// selections spread thinner than about one block in five, the per-query
// kernel the indexed-attention entry dispatches to holds the lead. The walk
// stays unstaged: the threadgroup window a 32KB budget allows pays it back
// in step count.

const (
	// qsaRangeTile is the query positions per threadgroup. A tile
	// amortizes the K/V reads over its positions; the union of a tile's
	// selections grows with the tile, so the tile stays small enough that
	// the union stays close to one query's own selection.
	qsaRangeTile = 4
	// qsaRangeKeys is the key stride of the walk: the contiguous history
	// rows one step's matmuls read.
	qsaRangeKeys = 128
	// qsaRangeMinQueryLength bounds the kernel to prefill-sized chunks,
	// sitting above the deepest verify forward's rows (dflash2Depth + 1 =
	// 8) and far below the 2 KiB prefill chunk: decode and verify rows
	// keep the existing per-query kernels, whose per-position
	// threadgroups fit short chunks better.
	qsaRangeMinQueryLength = 24
	// qsaRangeMinDensity is the selection density below which the kernel
	// declines: a Keys-wide window stride pays its matmuls on masked keys
	// once selections spread thinner than this — a fifth of the blocks
	// plus slack.
	qsaRangeMinDensity = 0.22
)

// qsaRangeWordsBuckets are the compiled bitset window sizes, in 32-block
// words. The smallest window that covers the key history is used, so a
// session compiles a new variant only when its context crosses a bucket.
var qsaRangeWordsBuckets = []int{64, 128, 256, 512}

// qsaRangeThreadgroupBudget is the threadgroup memory a launch may
// allocate: the 32KB window every Apple GPU offers, less slack. The score
// tile and the bitsets must fit it.
func qsaRangeThreadgroupBudget() int { return 32256 }

// qsaRangePlan picks the bitset window for a launch, reporting whether the
// kernel can take the shape at all: the selection density must stay above
// qsaRangeMinDensity and everything must fit the threadgroup budget.
func qsaRangePlan(keyLength, blockSize, topK int) (window int, ok bool) {
	if keyLength < 1 || blockSize < 1 || qsaRangeKeys%blockSize != 0 {
		return 0, false
	}
	blocks := (keyLength-1)/blockSize + 1
	if float64(topK) < qsaRangeMinDensity*float64(blocks) {
		return 0, false
	}
	lastBlock := (keyLength - 1) / blockSize
	needed := lastBlock/32 + 1
	for _, window := range qsaRangeWordsBuckets {
		if needed > window {
			continue
		}
		bytes := qsaRangeTile*8*qsaRangeKeys*4 + qsaRangeTile*window*4 + 3*qsaRangeTile*8*4 + 256
		if bytes+window*8 <= qsaRangeThreadgroupBudget() {
			return window, true
		}
		return 0, false
	}
	return 0, false
}

// qsaRangeAttention runs the range-walking kernel on one sparse-attention
// call. It returns nil when Metal tensor ops are absent or the shape is
// outside the kernel's reach, and the caller keeps the existing path.
func qsaRangeAttention(q, k, v, blockIndices, queryEnds *mlx.Array, keyLength, blockSize int, scale float32) *mlx.Array {
	window, ok := qsaRangePlan(keyLength, blockSize, blockIndices.Dim(2))
	if !ok {
		return nil
	}
	return qsaRangeLaunch(q, k, v, blockIndices, queryEnds, keyLength, blockSize, scale, window)
}

// qsaRangeLaunch runs the kernel on one sparse-attention call without the
// selection-density gate qsaRangeAttention applies.
func qsaRangeLaunch(q, k, v, blockIndices, queryEnds *mlx.Array, keyLength, blockSize int, scale float32, window int) *mlx.Array {
	if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
		return nil
	}
	if q.NumDims() != 4 || k.NumDims() != 4 || v.NumDims() != 4 ||
		blockIndices.NumDims() != 3 || queryEnds.NumDims() != 2 ||
		q.DType() != mlx.DTypeBFloat16 || k.DType() != q.DType() || v.DType() != q.DType() ||
		blockIndices.DType() != mlx.DTypeInt32 || queryEnds.DType() != mlx.DTypeInt32 {
		return nil
	}
	B, queryHeads, L, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	kvHeads, historyLen, topK := k.Dim(1), k.Dim(2), blockIndices.Dim(2)
	repeats := queryHeads / kvHeads
	if D != 256 || repeats != 8 || queryHeads%kvHeads != 0 ||
		L < qsaRangeMinQueryLength || keyLength < 1 || keyLength != historyLen ||
		blockSize < 1 || blockSize > 16 ||
		k.Dim(0) != B || v.Dim(0) != B || v.Dim(1) != kvHeads || v.Dim(2) != historyLen ||
		k.Dim(3) != D || v.Dim(3) != D ||
		blockIndices.Dim(0) != B || blockIndices.Dim(1) != L ||
		queryEnds.Dim(0) != B || queryEnds.Dim(1) != L {
		return nil
	}
	// The query rows of one tile become one dense block: position-major
	// over the repeat heads, the layout the tensor units read a query tile
	// through. The tensor units read whole tiles, so the positions pad with
	// zeros to a tile multiple. One copy materializes it per layer per forward.
	positions := mlx.Transpose(mlx.Reshape(q, int32(B), int32(kvHeads), int32(repeats), int32(L), int32(D)), 0, 1, 3, 2, 4)
	padded := (L + qsaRangeTile - 1) / qsaRangeTile * qsaRangeTile
	if padded > L {
		positions = mlx.PadConstant(positions, []int{2}, []int{0}, []int{padded - L})
	}
	swizzled := mlx.Reshape(positions, int32(B), int32(kvHeads), int32(padded*repeats), int32(D))
	out, ok := qsaRangeKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{
			swizzled, k, v, blockIndices, queryEnds,
			mlx.FromValue(L), mlx.FromValue(queryHeads), mlx.FromValue(kvHeads),
			mlx.FromValue(topK), mlx.FromValue(keyLength), mlx.FromValue(scale),
		},
		Ints: []mlx.KernelIntArg{
			{Name: "D", Value: D},
			{Name: "Rows", Value: qsaRangeTile * repeats},
			{Name: "Tile", Value: qsaRangeTile},
			{Name: "Repeats", Value: repeats},
			{Name: "BlockSize", Value: blockSize},
			{Name: "Keys", Value: qsaRangeKeys},
			{Name: "Words", Value: window},
		},
		Outputs: []mlx.KernelOutput{{
			Name: "out", Shape: []int32{int32(B), int32(queryHeads), int32(L), int32(D)}, DType: q.DType(),
		}},
		Grid:        [3]int{8 * 32, (L + qsaRangeTile - 1) / qsaRangeTile, B * kvHeads},
		ThreadGroup: [3]int{8 * 32, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var qsaRangeKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "qwen4_exp_qsa_range_attention",
	Inputs: []string{
		"q", "k", "v", "block_indices", "query_ends",
		"QueryLength", "QueryHeads", "KVHeads", "TopK", "KeyLength", "scale",
	},
	Outputs: []string{"out"},
	// q and the K/V history are views; strides bind them without a copy.
	Strided: true,
	Metal: mlx.KernelSource{Header: `
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
`, Source: `
using namespace mpp::tensor_ops;
using dims = dextents<int, 2>;
using strides = array<int, 2>;
constexpr int RangeThreads = 8 * 32;
constexpr int PerStep = Keys / BlockSize;       // blocks one step walks
constexpr int StepWords = (PerStep + 31) / 32;   // bitset words per step
constexpr int KeysPerLane = Keys / 32;

constexpr matmul2d_descriptor dotShape(Rows, Keys, D, false, true, false);
matmul2d<dotShape, execution_simdgroups<8>> dot;
constexpr matmul2d_descriptor valueShape(Rows, D, Keys, false, false, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<valueShape, execution_simdgroups<8>> value;

threadgroup float scores[Rows * Keys] __attribute__((aligned(16)));
threadgroup float rowMax[Rows], rowSum[Rows], rowScale[Rows];
// One bitset per tile position over the walked blocks, plus the tile's
// per-position query ends.
threadgroup uint sets[Tile][Words];
threadgroup int ends[Tile];

const int band = threadgroup_position_in_grid.y;
const int batchHead = threadgroup_position_in_grid.z;
const int kvHead = batchHead % KVHeads;
const int batch = batchHead / KVHeads;
const int tid = thread_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;
const int warp = simdgroup_index_in_threadgroup;

const int length = int(QueryLength);
const int tileStart = band * Tile;

// The inputs are views (the K/V history is a prefix of the cache's capacity
// buffer), so each is read through its own strides. The query tile arrives
// swizzled to [B, KV heads, L * Repeats, D], whose rows m = position *
// Repeats + repeat make one tile's rows a dense block.
const int64_t qBase = batch * q_strides[0] + kvHead * q_strides[1] +
                      (int64_t)tileStart * Repeats * q_strides[2];
tensor<device bfloat16_t, dims, tensor_inline> queryT((device bfloat16_t*)q + qBase, dims(D, Rows),
                                                      strides{int(q_strides[3]), int(q_strides[2])});
// The probabilities live inside the score tile, one row's share inside that
// row's own bytes: a row's writes never reach another row's scores, which
// other warps may still be reading.
tensor<threadgroup bfloat, dims, tensor_inline> probT((threadgroup bfloat*)scores, dims(Keys, Rows), strides{1, 2 * Keys});
using stagedT = tensor<threadgroup bfloat, dims, tensor_inline>;

const int64_t keyHead = batch * k_strides[0] + kvHead * k_strides[1];
const int64_t valueHead = batch * v_strides[0] + kvHead * v_strides[1];
const int64_t blocksBase = batch * block_indices_strides[0] + tileStart * block_indices_strides[1];
const int64_t blockRow = block_indices_strides[1];
const int64_t blockCol = block_indices_strides[2];
const int64_t endsBase = batch * query_ends_strides[0];
const int64_t endsCol = query_ends_strides[1];

// Zero the bitsets, then set one bit per selected block and one for a
// position's incomplete causal block when its tail holds keys.
for (int i = tid; i < Tile * Words; i += RangeThreads) ((threadgroup uint*)sets)[i] = 0;
for (int pos = tid; pos < Tile; pos += RangeThreads) ends[pos] = 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int pos = tid; pos < Tile; pos += RangeThreads) {
  const int p = tileStart + pos;
  if (p >= length) continue;
  ends[pos] = int(query_ends[endsBase + p * endsCol]);
}
for (int idx = tid; idx < Tile * TopK; idx += RangeThreads) {
  const int pos = idx / TopK;
  const int p = tileStart + pos;
  if (p >= length) continue;
  const int block = int(block_indices[blocksBase + pos * blockRow + (idx % TopK) * blockCol]);
  if (block < 0 || block * BlockSize >= KeyLength) continue;
  atomic_fetch_or_explicit((threadgroup atomic_uint*)&sets[pos][block / 32],
                           1u << (block % 32), memory_order_relaxed);
}
for (int pos = tid; pos < Tile; pos += RangeThreads) {
  const int p = tileStart + pos;
  if (p >= length) continue;
  const int end = ends[pos];
  if (end % BlockSize == 0 || end > KeyLength) continue;
  const int block = end / BlockSize;
  if (block * BlockSize >= KeyLength) continue;
  atomic_fetch_or_explicit((threadgroup atomic_uint*)&sets[pos][block / 32],
                           1u << (block % 32), memory_order_relaxed);
}

for (int r = warp; r < Rows; r += 8) {
  if (lane == 0) {
    rowMax[r] = -3.402823466e+38F;
    rowSum[r] = 0.0f;
  }
}
auto accumulator = value.template get_destination_cooperative_tensor<stagedT, stagedT, float>();
#pragma unroll
for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
  if (accumulator.is_valid_element(i)) accumulator[i] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// The walk covers every block up to the furthest key this tile can see.
int bandEnd = 0;
for (int pos = 0; pos < Tile; ++pos) {
  const int p = tileStart + pos;
  if (p < length && ends[pos] > bandEnd) bandEnd = ends[pos];
}
const int lastBlock = bandEnd > 0 ? (bandEnd - 1) / BlockSize : -1;
const int steps = lastBlock / PerStep + 1;

for (int step = 0; step < steps; ++step) {
  const int firstBlock = step * PerStep;
  // Skip the strides of the block axis no position selected: a skipped step
  // touches no shared state, so it needs no barrier.
  uint any = 0;
  for (int w = 0; w < StepWords; ++w) {
    const int word = firstBlock / 32 + w;
    if (word >= Words) break;
    for (int pos = 0; pos < Tile; ++pos) any |= sets[pos][word];
  }
  if (any == 0) continue;

  const int firstKey = firstBlock * BlockSize;
  // The barrier closes the previous step's value pass over the shared state
  // before this step's matmuls rewrite it.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The last step may hold fewer live keys than Keys: the history ends at
  // KeyLength, and the capacity buffer's rows past it hold stale bytes a
  // masked score would leave unread but the value pass would multiply in.
  // The extents keep both matmuls' reads inside the history — the value
  // pass reduces over the rows its right operand covers, and the dot
  // computes the columns its destination covers, its operand extents alone
  // not bounding the column reads. The stale score columns a shrunk
  // destination leaves are never read: validity keeps every score read
  // below liveKeys, and the prob store rewrites the whole tile before the
  // value pass reads it. Every block that set a bit starts before
  // KeyLength, so a step that runs holds at least one live key.
  const int liveKeys = metal::min(Keys, KeyLength - firstKey);
  tensor<threadgroup float, dims, tensor_inline> scoreT(scores, dims(liveKeys, Rows), strides{1, Keys});
  tensor<device bfloat16_t, dims, tensor_inline> keyT(
      (device bfloat16_t*)k + keyHead + (int64_t)firstKey * k_strides[2],
      dims(D, liveKeys), strides{int(k_strides[3]), int(k_strides[2])});
  dot.run(queryT, keyT, scoreT);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Online softmax over this step's keys, one warp per row group. Each lane
  // owns KeysPerLane consecutive keys of its rows; validity is the row's
  // position's own bitset and causal end, so every row still sees exactly
  // the keys the reference attention does.
  for (int r = warp; r < Rows; r += 8) {
    const int pos = r / Repeats;
    const int end = ends[pos];
    float s[KeysPerLane];
    bool valid[KeysPerLane];
    #pragma unroll
    for (int i = 0; i < KeysPerLane; ++i) {
      const int j = lane * KeysPerLane + i;
      const int block = firstBlock + j / BlockSize;
      const int key = firstKey + j;
      valid[i] = key >= 0 && key < end && key < KeyLength &&
                  ((sets[pos][block / 32] >> (block % 32)) & 1u) != 0;
      s[i] = valid[i] ? scores[r * Keys + j] * float(scale) : -INFINITY;
    }
    float peak = rowMax[r];
    #pragma unroll
    for (int i = 0; i < KeysPerLane; ++i) peak = metal::max(peak, s[i]);
    peak = simd_max(peak);
    const float previous = fast::exp(rowMax[r] - peak);
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < KeysPerLane; ++i) {
      s[i] = fast::exp(s[i] - peak);
      total += s[i];
    }
    total = simd_sum(total);
    // The probabilities land inside the score tile's bytes — prob 2b and
    // 2b+1 occupy score b's four bytes — so this lane's prob store of the
    // row overlaps other lanes' score loads of the same row, and only
    // instruction distance would keep the store from landing before a
    // slower lane's load reads it. The warp-local barrier completes every
    // lane's loads before the first store; the rows are warp-private, so
    // no wider sync is needed.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < KeysPerLane; ++i) {
      const int j = lane * KeysPerLane + i;
      ((threadgroup bfloat*)scores)[j + 2 * r * Keys] = bfloat(s[i]);
    }
    if (lane == 0) {
      rowSum[r] = rowSum[r] * previous + total;
      rowMax[r] = peak;
      rowScale[r] = previous;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Fold the previous steps' accumulator under the new row maxima. Rows
  // whose maximum held keep a factor of one, so the multiply is skipped.
  #pragma unroll
  for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
    if (accumulator.is_valid_element(i)) {
      auto index = accumulator.get_multidimensional_index(i);
      const float factor = rowScale[index[1]];
      if (factor != 1.0f) accumulator[i] *= factor;
    }
  }
  tensor<device bfloat16_t, dims, tensor_inline> valueT(
      (device bfloat16_t*)v + valueHead + (int64_t)firstKey * v_strides[2],
      dims(D, liveKeys), strides{int(v_strides[3]), int(v_strides[2])});
  value.run(probT, valueT, accumulator);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
  if (accumulator.is_valid_element(i)) {
    auto index = accumulator.get_multidimensional_index(i);
    const int m = index[1];
    const int pos = tileStart + m / Repeats;
    if (pos >= length) continue;
    const float total = rowSum[m];
    const int head = kvHead * Repeats + m % Repeats;
    ((device bfloat16_t*)out)[((size_t)(batch * QueryHeads + head) * length + pos) * D + index[0]] =
        bfloat16_t(total > 0.0f ? accumulator[i] / total : 0.0f);
  }
}
`},
})
