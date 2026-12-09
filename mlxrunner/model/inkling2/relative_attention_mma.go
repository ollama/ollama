package inkling2

import "github.com/ollama/ollama/mlx"

// relativeMMAGroups is the fewest SIMD groups per threadgroup of
// relativeAttentionMMAPart. The first ceil(Sharing*queries/8) groups score a
// batch of keys, eight query rows each, while relativeMMAStagers more stage the
// next batch into the other half of a double buffer: staging alone, a decode
// row's group cannot keep enough loads in flight. On M5 Max at 128K keys three
// stagers beat one, two and four for one to eight queries.
const relativeMMAGroups = 4

// relativeMMAStagers is the SIMD groups that only stage keys and values.
const relativeMMAStagers = 3

// relativeAttentionMMAPart computes the split pass of the long-history global
// layers with SIMD-group matrix products. The per-key and blocked kernels give
// every query row its own SIMD group, so their reductions, softmax updates and
// value products repeat for each row of a verification block and the pass grows
// with the block width even when the history is read once. Here one
// threadgroup per partition and KV head stages two blocks of eight keys and
// values at a time, and each SIMD group multiplies eight query rows (query heads
// times queries, padded) by each staged block at once: an 8x128 by 128x8 score
// product, an online softmax across the block's eight keys, and an 8x8 by
// 8x128 value product.
//
// Keys go to partitions in the blocked kernels' order (block b to partition
// b mod Parts, numbered from the first key) and every row starts its softmax
// as they do, so a row's partial sums depend only on its own keys, the
// partition count and its position in the 8-row product, never on the other
// rows: a query's sums are the same alone (decode) as in a verification block,
// whatever row it occupies. Products accumulate in FP32; the partial
// numerators round to T as the other split kernels' do, for the same merge.
// It serves only unwindowed histories.
var relativeAttentionMMAPart = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_mma_part",
	Inputs:  []string{"query", "keys", "values", "relative", "sink", "extent", "window", "scale"},
	Outputs: []string{"numerators", "statistics"},
	Strided: true,
	Metal: mlx.KernelSource{Header: "#include <metal_simdgroup_matrix>\n", Source: `
constexpr uint Row = 128;
constexpr uint Rows = Sharing * Queries;
constexpr uint Tiles = (Rows + 7) / 8;
// SIMD groups past Tiles stage the next batch while the first Tiles score the
// current one.
static_assert(Groups > Tiles, "too few SIMD groups");
constexpr uint Threads = 32 * Groups;
constexpr uint Producers = 32 * (Groups - Tiles);
// Blocks of eight keys staged per batch: two beat one, four and eight.
constexpr uint Blocks = 2;
constexpr uint Keys = 8 * Blocks;
uint lane = thread_index_in_simdgroup;
uint tile = simdgroup_index_in_threadgroup;
uint shard = threadgroup_position_in_grid.x;
uint group = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
uint hi = uint(extent);
long head_stride = keys_strides[1];
long last_head = group * Sharing + Sharing - 1;
long last_query = Queries - 1;
long limit = long(0xFFFFFFFFu);
bool supported = window == 0 && head_stride >= 0 && head_stride % Row == 0 &&
	keys_strides[2] == Row && keys_strides[3] == 1 && values_strides[1] == head_stride &&
	values_strides[2] == Row && values_strides[3] == 1 &&
	relative_strides[1] >= 0 && relative_strides[2] >= 0 && relative_strides[3] == 1 &&
	sink_strides[1] >= 0 && sink_strides[2] >= 0 &&
	query_strides[1] >= 0 && query_strides[2] >= 0 && query_strides[3] == 1 &&
	group * head_stride + long(extent) * Row <= limit &&
	last_head * relative_strides[1] + last_query * relative_strides[2] + Distances <= limit &&
	last_head * sink_strides[1] + last_query * sink_strides[2] < limit &&
	last_head * query_strides[1] + last_query * query_strides[2] + Row <= limit;
if (!supported) {
	// The per-key path, one query per SIMD group in turn.
	uint component = lane * 4;
	for (uint proposal = tile; proposal < Queries; proposal += Groups) {
		uint end = hi - Queries + proposal + 1;
		uint visible = window ? min(end, uint(window)) : end;
` + relativeSplitUnsupportedQuery + relativeSplitEpilogue + `
	}
	return;
}

// This lane's place in an 8x8 SIMD-group matrix: row fm, columns fn and fn + 1.
const uint qid = lane / 4;
const uint fm = (qid & 4) + ((lane / 2) % 4);
const uint fn = (qid & 2) * 2 + (lane % 2) * 2;

// The lane's query row: query head group * Sharing + s at proposal.
const uint row = tile * 8 + fm;
const bool real = row < Rows;
const uint s = real ? row / Queries : 0;
const uint proposal = real ? row % Queries : 0;
const uint head = group * Sharing + s;
const uint end = hi - Queries + proposal + 1;
const uint bias_row = head * uint(relative_strides[1]) + proposal * uint(relative_strides[2]);
const float shift = float(sink[head * uint(sink_strides[1]) + proposal * uint(sink_strides[2])]);

// Query fragments, scaled as the other split kernels scale them.
simdgroup_matrix<float, 8, 8> qf[16];
{
	const uint query_row = head * uint(query_strides[1]) + proposal * uint(query_strides[2]);
	_Pragma("clang loop unroll(full)")
	for (uint c = 0; c < 16; c++) {
		qf[c].thread_elements()[0] = real ? float(query[query_row + 8 * c + fn]) * scale : 0.0f;
		qf[c].thread_elements()[1] = real ? float(query[query_row + 8 * c + fn + 1]) * scale : 0.0f;
	}
}
simdgroup_matrix<float, 8, 8> out[16];
_Pragma("clang loop unroll(full)")
for (uint c = 0; c < 16; c++) {
	out[c] = simdgroup_matrix<float, 8, 8>(0.0f);
}
// Partition 0 also carries the sink: a zero logit with no value.
float peak = shard == 0 ? 0.0f : -INFINITY;
float weight = shard == 0 ? 1.0f : 0.0f;

// Staged keys, transposed (channel-major), and values (key-major), double
// buffered. Fragments read two adjacent BF16 values as one word.
threadgroup bfloat16_t staged_keys[2][Row * Keys];
threadgroup uint4 tile_values[2][Keys * (Row / 8)];
const device uint4* key_words = (const device uint4*)(keys + group * head_stride);
const device uint4* value_words = (const device uint4*)(values + group * head_stride);
const uint newest = hi - 1;
// Stage one batch into buffer into with threads [first, first + count).
#define RELATIVE_MMA_STAGE(from, into, first, count) \
	for (uint c = tid - (first); c < Keys * (Row / 8); c += (count)) { \
		uint kslot = c % Keys, kword = c / Keys; \
		uint key = min(((from) + (kslot / 8) * Parts) * 8 + kslot % 8, newest); \
		uint4 k = key_words[key * (Row / 8) + kword]; \
		thread const bfloat16_t* kk = (thread const bfloat16_t*)&k; \
		for (uint e = 0; e < 8; e++) { \
			staged_keys[into][(kword * 8 + e) * Keys + kslot] = kk[e]; \
		} \
		uint vslot = c / (Row / 8), vword = c % (Row / 8); \
		uint vkey = min(((from) + (vslot / 8) * Parts) * 8 + vslot % 8, newest); \
		tile_values[into][c] = value_words[vkey * (Row / 8) + vword]; \
	}
// Keys: consecutive threads take consecutive keys, so the transposed stores
// fall in different banks. Values: consecutive words.
RELATIVE_MMA_STAGE(shard, 0, 0, Threads)
uint buffer = 0;
for (uint batch = shard; batch * 8 < hi; batch += Blocks * Parts, buffer ^= 1) {
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tile >= Tiles) {
		uint next = batch + Blocks * Parts;
		if (next * 8 < hi) {
			RELATIVE_MMA_STAGE(next, buffer ^ 1, 32 * Tiles, Producers)
		}
		continue;
	}
	const threadgroup uint* key_pairs = (const threadgroup uint*)staged_keys[buffer];
	const threadgroup uint* value_pairs = (const threadgroup uint*)tile_values[buffer];
	// Score the staged blocks, two independent accumulators each. Blocks past
	// the history score -inf for every row, so they add exact zeros below.
	float scores[Blocks][2];
	_Pragma("clang loop unroll(full)")
	for (uint b = 0; b < Blocks; b++) {
		const uint start = (batch + b * Parts) * 8;
		simdgroup_matrix<float, 8, 8> even(0.0f), odd(0.0f);
		_Pragma("clang loop unroll(full)")
		for (uint c = 0; c < 16; c += 2) {
			simdgroup_matrix<float, 8, 8> k0, k1;
			uint w0 = key_pairs[((8 * c + fm) * Keys + b * 8 + fn) / 2];
			uint w1 = key_pairs[((8 * (c + 1) + fm) * Keys + b * 8 + fn) / 2];
			k0.thread_elements()[0] = as_type<float>(w0 << 16);
			k0.thread_elements()[1] = as_type<float>(w0 & 0xFFFF0000u);
			k1.thread_elements()[0] = as_type<float>(w1 << 16);
			k1.thread_elements()[1] = as_type<float>(w1 & 0xFFFF0000u);
			simdgroup_multiply_accumulate(even, qf[c], k0, even);
			simdgroup_multiply_accumulate(odd, qf[c + 1], k1, odd);
		}
		_Pragma("clang loop unroll(full)")
		for (uint j = 0; j < 2; j++) {
			uint index = start + fn + j;
			bool live = real && index < end;
			uint distance = end - 1 - index;
			float bias = live && distance < Distances ? float(relative[bias_row + distance]) : 0.0f;
			bias = float(T(bias - shift));
			float dot = even.thread_elements()[j] + odd.thread_elements()[j];
			scores[b][j] = live ? dot + bias : -INFINITY;
		}
	}
	// One softmax update for the batch: the row's keys sit in this lane and
	// the lanes that differ from it in bits 0 and 3.
	float top = -INFINITY;
	_Pragma("clang loop unroll(full)")
	for (uint b = 0; b < Blocks; b++) {
		top = max(top, max(scores[b][0], scores[b][1]));
	}
	top = max(top, simd_shuffle_xor(top, 1));
	top = max(top, simd_shuffle_xor(top, 8));
	float next = max(peak, top);
	bool none = next == -INFINITY;
	float prior = none ? 1.0f : fast::exp(peak - next);
	float probs[Blocks][2];
	float total = 0.0f;
	_Pragma("clang loop unroll(full)")
	for (uint b = 0; b < Blocks; b++) {
		_Pragma("clang loop unroll(full)")
		for (uint j = 0; j < 2; j++) {
			probs[b][j] = none ? 0.0f : fast::exp(scores[b][j] - next);
			total += probs[b][j];
		}
	}
	total += simd_shuffle_xor(total, 1);
	total += simd_shuffle_xor(total, 8);
	weight = fma(weight, prior, total);
	peak = next;
	_Pragma("clang loop unroll(full)")
	for (uint c = 0; c < 16; c++) {
		out[c].thread_elements()[0] *= prior;
		out[c].thread_elements()[1] *= prior;
	}
	_Pragma("clang loop unroll(full)")
	for (uint b = 0; b < Blocks; b++) {
		simdgroup_matrix<float, 8, 8> prob;
		prob.thread_elements()[0] = probs[b][0];
		prob.thread_elements()[1] = probs[b][1];
		_Pragma("clang loop unroll(full)")
		for (uint c = 0; c < 16; c++) {
			simdgroup_matrix<float, 8, 8> vf;
			uint w = value_pairs[((b * 8 + fm) * Row + 8 * c + fn) / 2];
			vf.thread_elements()[0] = as_type<float>(w << 16);
			vf.thread_elements()[1] = as_type<float>(w & 0xFFFF0000u);
			simdgroup_multiply_accumulate(out[c], prob, vf, out[c]);
		}
	}
}
if (real) {
	uint idx = (head * Queries + proposal) * Parts + shard;
	if ((lane & 9) == 0) {
		statistics[2 * idx] = peak;
		statistics[2 * idx + 1] = weight;
	}
	for (uint c = 0; c < 16; c++) {
		numerators[idx * Row + 8 * c + fn] = T(out[c].thread_elements()[0]);
		numerators[idx * Row + 8 * c + fn + 1] = T(out[c].thread_elements()[1]);
	}
}
`},
})
