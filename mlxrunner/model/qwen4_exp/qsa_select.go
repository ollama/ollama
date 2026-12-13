package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
)

// The indexer's compressed-block top-k in one launch per query. The stock
// path reduces the four indexer heads' scores, masks the blocks outside the
// query's causal history with -MaxFloat, and takes the top-k with
// Argpartition — which MLX implements as a full merge sort of every block
// per query, on top of several full passes of elementwise glue over the
// four-head score tensor. This kernel reads that score tensor once, does the
// ReLU head-sum in registers, and selects the top blocks directly.
//
// Each block's rank is packed with its index into one 64-bit key, the rank
// above the one's-complement of the block index, so descending key order is
// descending rank with the lower index first among equal ranks — the same
// stable order MLX's merge sort leaves the stock path with. The ranks order
// blocks as the stock path's sort of the negated, masked head-sums does:
//   - a visible block ranks two plus the fp32 bits of its non-negative ReLU
//     head-sum, divided exactly as the graph path divides it (non-negative
//     fp32 bit patterns compare as unsigned integers);
//   - a block outside the query's history ranks one, as its -MaxFloat mask
//     sorts after every score, and is written back as the stock path's -1;
//   - a visible block with a NaN head score ranks zero: MLX's ReLU keeps NaN
//     and its sort places NaN after every number.
//
// Keys are unique, and the selection is a pair of binary searches over the
// key space (the ranks, then the index bits of the boundary rank) followed
// by a collection pass, all over per-thread registers: the selected set and
// its order are exact, not sampled.

const (
	// qsaSelectTopK is the compiled selection width, the model's
	// IndexerBudget/IndexerCompressRatio. Other budgets keep the stock path.
	qsaSelectTopK = 512
	// qsaSelectMaxBlocks is the longest history the kernel covers, in
	// compressed blocks; longer histories keep the stock path.
	qsaSelectMaxBlocks = 32 * 256
	// qsaSelectWideBlocks is where the wide register variant starts to pay:
	// below it the stock path still holds the lead, so the kernel declines
	// rather than lose.
	qsaSelectWideBlocks = 2560
)

// qsaSelectKeysFor picks the compiled per-thread key capacity for a history:
// the narrow variant holds eight keys in registers without pressure, the
// wide one pays for the range only where the stock sort's cost has grown.
// Zero declines the launch.
func qsaSelectKeysFor(blocks int) int {
	switch {
	case blocks <= 8*256:
		return 8
	case blocks >= qsaSelectWideBlocks && blocks <= qsaSelectMaxBlocks:
		return 32
	}
	return 0
}

// qsaSelectBlocks selects each query's top selectedCount blocks from the
// indexer's raw four-head scores. It returns [B, L, selectedCount] int32 in
// descending score order (ties to the lower block), with -1 where the
// stock path marks a slot invalid, or nil when the shape is outside the
// kernel's reach. The head divisor matches the graph path's reduced scores
// bit for bit: the division can merge nearby scores into ties, and the
// selected set must see the same ties the stock sort does.
func qsaSelectBlocks(scores4, queryEnds *mlx.Array, selectedCount, ratio int, divisor float32) *mlx.Array {
	if !mlx.MetalIsAvailable() {
		return nil
	}
	if selectedCount != qsaSelectTopK || ratio < 1 || ratio > 16 ||
		scores4.NumDims() != 4 || queryEnds.NumDims() != 2 ||
		scores4.DType() != mlx.DTypeFloat32 || queryEnds.DType() != mlx.DTypeInt32 {
		return nil
	}
	B, heads, L, blocks := scores4.Dim(0), scores4.Dim(1), scores4.Dim(2), scores4.Dim(3)
	keysPerThread := qsaSelectKeysFor(blocks)
	if B < 1 || heads < 1 || L < 1 || blocks <= selectedCount ||
		keysPerThread == 0 ||
		queryEnds.Dim(0) != B || queryEnds.Dim(1) != L {
		return nil
	}
	out, ok := qsaSelectKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{scores4, queryEnds, mlx.FromValue(divisor)},
		Ints: []mlx.KernelIntArg{
			{Name: "Ratio", Value: ratio},
			{Name: "TopK", Value: qsaSelectTopK},
			{Name: "KeysPerThread", Value: keysPerThread},
		},
		Outputs: []mlx.KernelOutput{{
			Name: "selected", Shape: []int32{int32(B), int32(L), int32(selectedCount)}, DType: mlx.DTypeInt32,
		}},
		Grid:        [3]int{256, L, B},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var qsaSelectKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_qsa_select",
	Inputs:  []string{"scores", "query_ends", "divisor"},
	Outputs: []string{"selected"},
	Strided: true,
	Metal: mlx.KernelSource{Header: `
#include <metal_simdgroup>
using namespace metal;

// Count the keys whose rank is at least bound, over the calling thread's
// registers. Every probe costs two barriers: the warp partials,
// then the total the next probe and the loop bounds read. All callers probe
// uniformly, so the barriers are legal.
template <int Keys>
static inline uint qsaSelectCount(const thread uint64_t* keys, bool byBits, uint bound, uint atScore,
                                  uint lane, uint warp, int tid,
                                  threadgroup uint* partials, threadgroup int* total) {
  uint count = 0;
  #pragma unroll
  for (int k = 0; k < Keys; ++k) {
    if (keys[k] == 0) continue;
    const uint bits = uint(keys[k] >> 21);
    if (byBits ? bits >= bound : (bits == atScore && uint(keys[k] & 0x1FFFFF) >= bound)) ++count;
  }
  count = simd_sum(count);
  if (lane == 0) partials[warp] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint sum = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += partials[w];
    *total = int(sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return uint(*total);
}
`, Source: `
using namespace metal;

constexpr int Threads = 256;
constexpr int Warps = 8;
// One block's rank and index packed into a unique key: the rank above the
// one's-complement of the block index, so descending key order is
// descending rank with lower index first among ties. Blocks count at most
// 256*KeysPerThread, well inside the 21 index bits, so a block's key is never
// zero: only an unused register slot's is.
constexpr int IndexBits = 21;
constexpr uint IndexMask = (1u << IndexBits) - 1;

threadgroup uint64_t list[TopK] __attribute__((aligned(16)));
threadgroup uint partials[Warps];
threadgroup int lo, hi, mid, bound, total;
threadgroup atomic_int slot;

const int batch = threadgroup_position_in_grid.z;
const int position = threadgroup_position_in_grid.y;
const int tid = thread_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;
const int warp = simdgroup_index_in_threadgroup;

// Every dimension but the selection width is read at runtime, so a session
// compiles one pipeline and no launch recompiles.
const int heads = int(scores_shape[1]);
const int blocks = int(scores_shape[3]);
const int perThread = (blocks + Threads - 1) / Threads;

// The query's visible blocks: floor(end / ratio), clamped to the history.
const int end = int(query_ends[batch * query_ends_strides[0] + position * query_ends_strides[1]]);
int visible = end / Ratio;
if (visible > blocks) visible = blocks;

// One key per block this thread owns, in registers: blocks strided by
// Threads keep each warp's loads coalesced, and the head loop walks the
// four score streams one block at a time.
uint64_t key[KeysPerThread];
uint myBits = 0;
{
  const device float* base = (const device float*)scores +
      batch * scores_strides[0] + position * scores_strides[2];
  const int blockStride = int(scores_strides[3]);
  for (int k = 0; k < KeysPerThread; ++k) {
    const int block = tid + k * Threads;
    key[k] = 0;
    if (k >= perThread || block >= blocks) continue;
    uint rank = 1;
    if (block < visible) {
      // The ReLU keeps NaN, as MLX's does, so one check covers the heads.
      float sum = 0.0f;
      for (int h = 0; h < heads; ++h) {
        const float s = base[h * scores_strides[1] + block * blockStride];
        sum += s <= 0.0f ? 0.0f : s;
      }
      const float score = sum / float(divisor);
      rank = isnan(score) ? 0 : as_type<uint>(score) + 2;
    }
    key[k] = ((uint64_t)rank) << IndexBits | (uint64_t)(IndexMask - block);
    myBits = metal::max(myBits, rank);
  }
}

// The boundary rank: the largest rank with at least TopK keys at or above
// it. Every block holds a key and there are more blocks than TopK, so rank
// zero always qualifies.
myBits = simd_max(myBits);
if (lane == 0) partials[warp] = myBits;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  uint peak = 0;
  #pragma unroll
  for (int w = 0; w < Warps; ++w) peak = metal::max(peak, partials[w]);
  lo = 0;
  hi = int(peak) + 1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
while (lo + 1 < hi) {
  if (tid == 0) mid = int(((uint)lo + (uint)hi) / 2);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (qsaSelectCount<KeysPerThread>(key, true, uint(mid), 0, lane, warp, tid, partials, &total) >= TopK) {
    if (tid == 0) lo = mid;
  } else {
    if (tid == 0) hi = mid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint boundaryBits = uint(lo);
const uint above = qsaSelectCount<KeysPerThread>(key, true, boundaryBits + 1, 0, lane, warp, tid, partials, &total);

// The index cut inside the boundary rank: the need-th largest index
// complement among the keys at that rank.
uint need = 0;
uint indexCut = 0;
if (above < TopK) {
  need = TopK - above;
  if (tid == 0) {
    lo = 0;
    hi = int(IndexMask) + 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  while (lo + 1 < hi) {
    if (tid == 0) mid = int(((uint)lo + (uint)hi) / 2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qsaSelectCount<KeysPerThread>(key, false, uint(mid), boundaryBits, lane, warp, tid, partials, &total) >= need) {
      if (tid == 0) lo = mid;
    } else {
      if (tid == 0) hi = mid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  indexCut = uint(lo);
}

// Collect exactly the selected keys: everything above the boundary rank
// plus the boundary rank's top indexes.
for (int i = tid; i < TopK; i += Threads) list[i] = 0;
if (tid == 0) atomic_store_explicit(&slot, 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int k = 0; k < KeysPerThread; ++k) {
  if (key[k] == 0) continue;
  const uint bits = uint(key[k] >> IndexBits);
  const uint comp = uint(key[k] & IndexMask);
  if (bits > boundaryBits || (need > 0 && bits == boundaryBits && comp >= indexCut)) {
    const int s = atomic_fetch_add_explicit(&slot, 1, memory_order_relaxed);
    if (s < TopK) list[s] = key[k];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Bitonic sort ascending: the lowest ranks land first, so the write-back
// walks the list from the far end to emit descending rank order with the
// lowest index first among ties.
for (int size = 2; size <= TopK; size <<= 1) {
  for (int stride = size >> 1; stride >= 1; stride >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < TopK; i += Threads) {
      const int j = i ^ stride;
      if (j > i) {
        const bool up = (i & size) == 0;
        const bool greater = list[i] > list[j];
        if (greater == up) {
          const uint64_t tmp = list[i];
          list[i] = list[j];
          list[j] = tmp;
        }
      }
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int length = int(scores_shape[2]);
for (int i = tid; i < TopK; i += Threads) {
  const uint64_t k = list[TopK - 1 - i];
  ((device int*)selected)[(size_t)(batch * length + position) * TopK + i] =
      (k >> IndexBits) == 1 ? -1 : int(IndexMask - uint(k & IndexMask));
}
`},
})
