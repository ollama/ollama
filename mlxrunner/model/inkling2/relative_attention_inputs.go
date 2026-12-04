package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// relativeAttentionInputs prepares one layer's attention inputs from its
// projections. source [rows, tokens, stride] holds the query (heads*128),
// relative (heads*relDim), gate and sink (heads) columns in that order; k and
// v are [rows, tokens, kvHeads*128].
//
// The query and relative rows are scaled per head, clipped to an L2 norm and
// multiplied by the optional per-token temperature [rows, tokens]. Keys are
// clipped and values RMS normalized without a weight. Each result rounds to
// the source dtype. The relative rows then project through projection
// [relDim, distances] into a bias table.
//
// One SIMD group serves each (row, head, token) pair, with no barriers at
// all: each pair's reductions keep the stock summation order exactly
// (threadgroup_total<4> sums four 32-lane tree sums in group order, which four
// successive simd_sums over the same lanes reproduce element for element),
// and the rounded relative profile is broadcast with simd_shuffle, so the
// table's fma chain reads the same values in the same order. With no
// threadgroup memory and no barriers, any number of pairs can share a
// threadgroup and a partial last threadgroup simply returns early. For
// launches with few pairs (decode) Split SIMD groups share one pair: each
// repeats the pair's norms and stores its share of the query, key and
// value groups and of the bias table, which keeps the critical path near the
// stock layout's. (Per-group conditional stores over a register array crashed
// the Metal compiler service at Split 4 on macOS 27; strided loops that
// recompute the element compile.)
//
// It returns q [rows, heads, tokens, 128] in FP32, k and v
// [rows, kvHeads, tokens, 128], table [rows, heads, tokens, distances] and
// sink [rows, heads, tokens, 1], or nils when the Metal kernel cannot run.
func relativeAttentionInputs(source, k, v, queryScale, relativeScale, projection, temperature *mlx.Array, heads, kvHeads int, queryClip, relativeClip, epsilon float32,
) (q, keys, values, table, sink *mlx.Array) {
	return relativeAttentionInputsLaunch(0, 0, false, source, k, v, queryScale, relativeScale, projection, temperature,
		heads, kvHeads, queryClip, relativeClip, epsilon)
}

// relativeAttentionProfile is the prologue writing each (row, head,
// token)'s rounded relative profile [rows, heads, tokens, relDim] (BF16)
// in place of the bias table, for the prefill core that recomputes the bias
// from it.
func relativeAttentionProfile(source, k, v, queryScale, relativeScale, projection, temperature *mlx.Array, heads, kvHeads int, queryClip, relativeClip, epsilon float32,
) (q, keys, values, profile, sink *mlx.Array) {
	return relativeAttentionInputsLaunch(0, 0, true, source, k, v, queryScale, relativeScale, projection, temperature,
		heads, kvHeads, queryClip, relativeClip, epsilon)
}

func relativeAttentionInputsLaunch(groups, split int, profile bool, source, k, v, queryScale, relativeScale, projection, temperature *mlx.Array, heads, kvHeads int, queryClip, relativeClip, epsilon float32,
) (q, keys, values, table, sink *mlx.Array) {
	const width = 128
	if !mlx.MetalIsAvailable() || source == nil || k == nil || v == nil || source.NumDims() != 3 ||
		source.DType() != mlx.DTypeBFloat16 || k.DType() != source.DType() || v.DType() != source.DType() {
		return nil, nil, nil, nil, nil
	}
	rows, tokens, stride := source.Dim(0), source.Dim(1), source.Dim(2)
	relDim, distances := projection.Dim(0), projection.Dim(1)
	if heads < kvHeads || kvHeads < 1 || relDim < 1 || relDim > 32 || distances%width != 0 ||
		stride < heads*(2*width+relDim+1) || k.Size() != rows*tokens*kvHeads*width || v.Size() != k.Size() ||
		queryScale.Size() != heads*width || relativeScale.Size() != heads*relDim ||
		uint64(rows)*uint64(tokens)*uint64(heads)*uint64(distances) > math.MaxInt32 {
		return nil, nil, nil, nil, nil
	}
	pairs := rows * tokens * heads
	if groups == 0 && split == 0 {
		var wide bool
		groups, split, wide = relativePrologueConfig(pairs, mlx.KernelArchitecture())
		if wide && projection.DType() != mlx.DTypeFloat32 {
			projection = projection.AsType(mlx.DTypeFloat32)
		}
	}
	if groups < 1 || groups > 32 || split < 1 || split > 8 || pairs < 1 {
		return nil, nil, nil, nil, nil
	}
	hasTemperature := 0
	if temperature != nil {
		if temperature.Size() != rows*tokens || temperature.DType() != mlx.DTypeFloat32 {
			return nil, nil, nil, nil, nil
		}
		hasTemperature = 1
	} else {
		temperature = queryScale
	}
	shape := func(h, w int) []int32 { return []int32{int32(rows), int32(h), int32(tokens), int32(w)} }
	threadgroups := (pairs*split + groups - 1) / groups
	writeProfile, tableWidth := 0, distances
	if profile {
		writeProfile, tableWidth = 1, relDim
	}
	out, ok := relativeAttentionPrologue.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{source, k, v, queryScale, relativeScale, projection, temperature},
		Ints: []mlx.KernelIntArg{
			{Name: "Stride", Value: stride},
			{Name: "Heads", Value: heads},
			{Name: "KVHeads", Value: kvHeads},
			{Name: "RelDim", Value: relDim},
			{Name: "Distances", Value: distances},
			{Name: "HasTemperature", Value: hasTemperature},
			{Name: "QueryClipBits", Value: int(math.Float32bits(queryClip))},
			{Name: "RelativeClipBits", Value: int(math.Float32bits(relativeClip))},
			{Name: "EpsBits", Value: int(math.Float32bits(epsilon))},
			{Name: "SimdGroups", Value: groups},
			{Name: "Split", Value: split},
			{Name: "WriteProfile", Value: writeProfile},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "relative_q", Shape: shape(heads, width), DType: mlx.DTypeFloat32},
			{Name: "relative_k", Shape: shape(kvHeads, width), DType: source.DType()},
			{Name: "relative_v", Shape: shape(kvHeads, width), DType: source.DType()},
			{Name: "relative_table", Shape: shape(heads, tableWidth), DType: source.DType()},
			{Name: "relative_sink", Shape: shape(heads, 1), DType: source.DType()},
		},
		Grid:        [3]int{threadgroups * groups * 32, 1, 1},
		ThreadGroup: [3]int{groups * 32, 1, 1},
	})
	if !ok {
		return nil, nil, nil, nil, nil
	}
	return out[0], out[1], out[2], out[3], out[4]
}

// relativePrologueConfig returns the prologue's SIMD groups per
// threadgroup and SIMD groups per (row, head, token) pair for a launch of
// pairs pairs, and whether to read an FP32 copy of the projection.
func relativePrologueConfig(pairs int, architecture string) (groups, split int, wide bool) {
	generation, size := mlx.AppleGPU(architecture)
	// Apple7 (M1) and Apple8 (M2) GPUs convert BF16 in software: with the
	// BF16 projection every layout took 1.17-1.83x the stock time at 2048
	// tokens; the FP32 copy took 0.89-0.97x. Elsewhere the copy was neutral
	// to 3% slower. The model makes the copy once at load.
	wide = generation > 0 && generation < 15
	if generation == 14 {
		switch {
		case pairs <= 96:
			return 8, 8, wide
		case pairs <= 384:
			return 4, 4, wide
		}
		return 16, 1, wide
	}
	// One SIMD group per pair is fastest for chunks (0.74-0.85x the stock time
	// at 2048 tokens) but leaves decode and verify launches of 24 to 384 pairs
	// short of SIMD groups (1.4-2.9x); there several SIMD groups share a pair.
	split = 1
	switch size {
	case 'd':
		// Eight per pair through 384 pairs, two through 1536.
		if pairs <= 384 {
			split = 8
		} else if pairs <= 1536 {
			split = 2
		}
	case 's':
		// Eight per pair through 96 pairs, four through 384.
		if pairs <= 96 {
			split = 8
		} else if pairs <= 384 {
			split = 4
		}
	case 'p':
		// A18 Pro: 4 per pair 0.95x at 24 pairs, 2 per pair 0.90-0.92x at 48
		// and 96, one per pair 0.86x at 192, each pair in its own threadgroup
		// when split (two to four pairs per threadgroup were 3-12% slower).
		if pairs <= 24 {
			split = 4
		} else if pairs <= 96 {
			split = 2
		}
		if split > 1 {
			return split, split, wide
		}
	default:
		// M6, M1: 4 per pair through 192 pairs; at 384 one per pair was
		// 0.66-0.89x and 8 per pair 8-30% slower.
		if pairs <= 192 {
			split = 4
		}
	}
	return 8, split, wide
}

var relativeAttentionPrologue = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_attention_prologue",
	Inputs:  []string{"source", "k", "v", "query_scale", "relative_scale", "projection", "temperature"},
	Outputs: []string{"q_out", "k_out", "v_out", "table", "sink"},
	Metal: mlx.KernelSource{Source: `
constexpr uint Width = 128, Groups = Width / 32;
const uint lane = thread_index_in_simdgroup;
const uint unit = threadgroup_position_in_grid.x * SimdGroups + simdgroup_index_in_threadgroup;
const uint pair = unit / Split, part = unit % Split;
const uint tokens = source_shape[1];
// The bound reads the shape: as a template argument every new prompt length
// would compile another kernel.
if (pair >= uint(source_shape[0]) * Heads * tokens) return;
const uint row = pair / (Heads * tokens), rest = pair % (Heads * tokens);
const uint h = rest / tokens, t = rest % tokens;
const uint rt = row * tokens + t;
const size_t slot = (size_t(row) * Heads + h) * tokens + t;
const float tau = HasTemperature ? temperature[rt] : 1.0f;
const device auto* src = source + size_t(rt) * Stride;
// Query: lane holds one element of each of the stock kernel's four groups, so
// each simd_sum reproduces one group's 32-lane tree sum and the adds run in
// order. Every SIMD group of a pair computes the norm; each stores its share
// of the groups, recomputing those elements the same way.
{
    float qsum[Groups];
    for (uint g = 0; g < Groups; ++g) {
        const uint i = g * 32 + lane;
        const float x = float(src[h * Width + i]) * float(query_scale[h * Width + i]);
        qsum[g] = x * x;
    }
    float qnorm = 0.0f;
    for (uint g = 0; g < Groups; ++g) {
        const float partial = simd_sum(qsum[g]);
        qnorm = g == 0 ? partial : qnorm + partial;
    }
    float factor = as_type<float>(QueryClipBits) / (metal::precise::sqrt(qnorm) + 1e-6f);
    factor = min(factor, 1.0f);
    for (uint g = part; g < Groups; g += Split) {
        const uint i = g * 32 + lane;
        float value = float(src[h * Width + i]) * float(query_scale[h * Width + i]) * factor;
        if (HasTemperature) value = value * tau;
        q_out[slot * Width + i] = float(bfloat(value));
    }
    if (part == 0 && lane == 0) sink[slot] = src[2 * Heads * Width + Heads * RelDim + h];
}
// Relative profile and its bias table, split across the pair's SIMD groups.
// The rounded profile reaches every lane by simd_shuffle, so the table's fma
// chain reads the same values in the same order.
float rv = 0.0f;
if (lane < RelDim) rv = float(src[Heads * Width + h * RelDim + lane]) * float(relative_scale[h * RelDim + lane]);
float rnorm = simd_sum(rv * rv);
float rfactor = as_type<float>(RelativeClipBits) / (metal::precise::sqrt(rnorm) + 1e-6f);
rfactor = min(rfactor, 1.0f);
rv = rv * rfactor;
if (HasTemperature) rv = rv * tau;
const float rounded = float(bfloat(rv));
if (WriteProfile) {
    // The prefill core recomputes the bias from the rounded profile.
    if (part == 0 && lane < RelDim) table[slot * RelDim + lane] = bfloat(rounded);
}
float relative[RelDim];
for (uint j = 0; j < RelDim; ++j) relative[j] = simd_shuffle(rounded, ushort(j));
for (uint d = part * 32 + lane; !WriteProfile && d < Distances; d += Split * 32) {
    float acc = 0.0f;
    for (uint j = 0; j < RelDim; ++j) {
        acc = fma(relative[j], float(projection[j * Distances + d]), acc);
    }
    table[slot * Distances + d] = bfloat(acc);
}
if (h >= KVHeads) return;
// Key and value over the same four sets in the stock kernel's order, stored
// like the query.
const size_t kv = size_t(rt) * KVHeads * Width + h * Width;
const size_t out = ((size_t(row) * KVHeads + h) * tokens + t) * Width;
float ksum[Groups], vsum[Groups];
for (uint g = 0; g < Groups; ++g) {
    const uint i = g * 32 + lane;
    const float kx = float(k[kv + i]), vx = float(v[kv + i]);
    ksum[g] = kx * kx;
    vsum[g] = vx * vx;
}
float knorm = 0.0f, vnorm = 0.0f;
for (uint g = 0; g < Groups; ++g) {
    const float kp = simd_sum(ksum[g]), vp = simd_sum(vsum[g]);
    knorm = g == 0 ? kp : knorm + kp;
    vnorm = g == 0 ? vp : vnorm + vp;
}
float kfactor = as_type<float>(QueryClipBits) / (metal::precise::sqrt(knorm) + 1e-6f);
kfactor = min(kfactor, 1.0f);
float inv = metal::precise::rsqrt(vnorm / float(Width) + as_type<float>(EpsBits));
for (uint g = part; g < Groups; g += Split) {
    const uint i = g * 32 + lane;
    k_out[out + i] = bfloat(float(k[kv + i]) * kfactor);
    v_out[out + i] = bfloat(float(v[kv + i]) * inv);
}
`},
})
