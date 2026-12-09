package qwen4_exp

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// qsaPrepared is what the full-attention layer feeds its caches and
// attention: q, k and v as [B, heads, L, head dim], the indexer query as [B,
// indexer heads, L, indexer head dim] and the raw indexer key as [B, indexer
// KV heads, L, indexer head dim].
type qsaPrepared struct {
	q, k, v, indexQ, indexK *mlx.Array
}

// qsaPrep normalizes and rotates one forward's projections in one launch, one
// SIMD group per row and head: the RMS norms of q, k and the indexer query,
// the rotation of their first ropeDim channels by cos and sin [rows, ropeDim],
// and the head-major layouts of all five outputs. The rotation may fuse a
// product into its add, so it can differ from the graph path's separately
// rounded operations by one BF16 ulp. qg is the [B, L, heads * 2 *
// head dim] query/gate projection, k and v the [B, L, KV heads * head dim]
// projections and index the [B, L, (indexer heads + indexer KV heads) *
// indexer head dim] projection. It returns false when the kernel cannot take
// the inputs. The row length is read from qg's shape at runtime, so every
// prompt length shares one compiled pipeline.
func qsaPrep(qg, k, v, index, cos, sin, qWeight, kWeight, indexQWeight *mlx.Array, cfg *Config) (qsaPrepared, bool) {
	if !mlx.MetalIsAvailable() || qg.NumDims() != 3 || qg.DType() != mlx.DTypeBFloat16 {
		return qsaPrepared{}, false
	}
	B, L := qg.Dim(0), qg.Dim(1)
	rows := B * L
	heads, kvHeads, headDim := int(cfg.NumAttentionHeads), int(cfg.NumKeyValueHeads), int(cfg.HeadDim)
	indexHeads, indexKVHeads, indexDim := int(cfg.IndexerNumHeads), int(cfg.IndexerKVHeads), int(cfg.IndexerHeadDim)
	ropeDim := int(cfg.RopeDim)
	if headDim != 256 || indexDim != 128 || ropeDim != 64 ||
		qg.Dim(2) != heads*2*headDim || k.Size() != rows*kvHeads*headDim || v.Size() != rows*kvHeads*headDim ||
		index.Size() < rows*(indexHeads+indexKVHeads)*indexDim || index.Dim(index.NumDims()-1) < (indexHeads+indexKVHeads)*indexDim ||
		cos.Size() != rows*ropeDim || sin.Size() != rows*ropeDim ||
		k.DType() != qg.DType() || v.DType() != qg.DType() || index.DType() != qg.DType() ||
		cos.DType() != qg.DType() || sin.DType() != qg.DType() ||
		qWeight.Size() != headDim || kWeight.Size() != headDim || indexQWeight.Size() != indexDim ||
		qWeight.DType() != qg.DType() || kWeight.DType() != qg.DType() || indexQWeight.DType() != qg.DType() {
		return qsaPrepared{}, false
	}
	slots := heads + 2*kvHeads + indexHeads + indexKVHeads
	dt := qg.DType()
	out, ok := qsaPrepKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{qg, k, v, index, cos, sin, qWeight, kWeight, indexQWeight},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: dt}},
		Ints: []mlx.KernelIntArg{
			{Name: "Heads", Value: heads},
			{Name: "KVHeads", Value: kvHeads},
			{Name: "IndexHeads", Value: indexHeads},
			{Name: "IndexKVHeads", Value: indexKVHeads},
			{Name: "IndexWidth", Value: index.Dim(index.NumDims() - 1)},
			{Name: "EpsBits", Value: int(math.Float32bits(cfg.RMSNormEps))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "q_out", Shape: []int32{int32(B), int32(heads), int32(L), int32(headDim)}, DType: dt},
			{Name: "k_out", Shape: []int32{int32(B), int32(kvHeads), int32(L), int32(headDim)}, DType: dt},
			{Name: "v_out", Shape: []int32{int32(B), int32(kvHeads), int32(L), int32(headDim)}, DType: dt},
			{Name: "iq_out", Shape: []int32{int32(B), int32(indexHeads), int32(L), int32(indexDim)}, DType: dt},
			{Name: "ik_out", Shape: []int32{int32(B), int32(indexKVHeads), int32(L), int32(indexDim)}, DType: dt},
		},
		Grid:        [3]int{32 * slots, rows, 1},
		ThreadGroup: [3]int{32, 1, 1},
	})
	if !ok {
		return qsaPrepared{}, false
	}
	return qsaPrepared{q: out[0], k: out[1], v: out[2], indexQ: out[3], indexK: out[4]}, true
}

var qsaPrepKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_qsa_prep",
	Inputs:  []string{"qg", "k", "v", "index", "cos", "sin", "q_weight", "k_weight", "iq_weight"},
	Outputs: []string{"q_out", "k_out", "v_out", "iq_out", "ik_out"},
	Metal: mlx.KernelSource{Source: `
// Lane l holds channels [Per * l, Per * l + Per) of a 256- or 128-wide head.
// The rotated half of the first 64 channels pairs channel c with c + 32 or
// c - 32, which for Per = 8 lives 4 lanes away and for Per = 4 8 lanes away.
uint lane = thread_index_in_simdgroup;
uint slot = threadgroup_position_in_grid.x;
uint row = threadgroup_position_in_grid.y;
uint seq_len = uint(qg_shape[1]);
uint b = row / seq_len, l = row % seq_len;
float eps = as_type<float>(uint(EpsBits));

const device T* src;
device T* dst;
const device T* w = nullptr;
uint dim, kind;
if (slot < Heads) {
    uint h = slot;
    src = qg + size_t(row) * (Heads * 512) + h * 512;
    dst = q_out + ((size_t(b) * Heads + h) * seq_len + l) * 256;
    w = q_weight; dim = 256; kind = 0;
} else if (slot < Heads + KVHeads) {
    uint h = slot - Heads;
    src = k + size_t(row) * (KVHeads * 256) + h * 256;
    dst = k_out + ((size_t(b) * KVHeads + h) * seq_len + l) * 256;
    w = k_weight; dim = 256; kind = 0;
} else if (slot < Heads + 2 * KVHeads) {
    uint h = slot - Heads - KVHeads;
    src = v + size_t(row) * (KVHeads * 256) + h * 256;
    dst = v_out + ((size_t(b) * KVHeads + h) * seq_len + l) * 256;
    dim = 256; kind = 1;
} else if (slot < Heads + 2 * KVHeads + IndexHeads) {
    uint h = slot - Heads - 2 * KVHeads;
    src = index + size_t(row) * IndexWidth + h * 128;
    dst = iq_out + ((size_t(b) * IndexHeads + h) * seq_len + l) * 128;
    w = iq_weight; dim = 128; kind = 0;
} else {
    uint h = slot - Heads - 2 * KVHeads - IndexHeads;
    src = index + size_t(row) * IndexWidth + (IndexHeads + h) * 128;
    dst = ik_out + ((size_t(b) * IndexKVHeads + h) * seq_len + l) * 128;
    dim = 128; kind = 1;
}
uint per = dim / 32;
uint base = lane * per;
float x[8];
for (uint i = 0; i < per; ++i) {
    x[i] = float(src[base + i]);
}
if (kind == 1) {
    for (uint i = 0; i < per; ++i) {
        dst[base + i] = T(x[i]);
    }
    return;
}
float sq = 0.0f;
for (uint i = 0; i < per; ++i) {
    sq += x[i] * x[i];
}
float inv = metal::precise::rsqrt(simd_sum(sq) / float(dim) + eps);
T y[8];
for (uint i = 0; i < per; ++i) {
    y[i] = w[base + i] * T(x[i] * inv);
}
// Rotation of channels [0, 64): out = y * cos + rotate_half(y) * sin with
// rotate_half(y)[c] = -y[c + 32] for c < 32 and y[c - 32] otherwise.
uint partnerLane = lane ^ (32 / per);
float p[8];
for (uint i = 0; i < per; ++i) {
    p[i] = simd_shuffle(float(y[i]), partnerLane);
}
if (base < 64) {
    const device T* c = cos + size_t(row) * 64;
    const device T* s = sin + size_t(row) * 64;
    for (uint i = 0; i < per; ++i) {
        uint ch = base + i;
        T rot = T(ch < 32 ? -p[i] : p[i]);
        y[i] = T(T(y[i] * c[ch]) + T(rot * s[ch]));
    }
}
for (uint i = 0; i < per; ++i) {
    dst[base + i] = y[i];
}
`},
})
