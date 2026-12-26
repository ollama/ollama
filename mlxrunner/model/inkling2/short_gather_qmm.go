package inkling2

import (
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// shortGatherQMM returns GatherQMM(x, weight, scales, nil, nil, indices, true,
// group, bits, mode, nil, false) for NVFP4 (16, 4) or MXFP8 (32, 8) expert
// banks, reading each selected expert's weights once for all the routes that
// select it instead of once per route. indices [rows, topK] hold at most 128
// routes, or 512 on M5 and later. x is FP32 [rows, 1, 1, K],
// one vector per row, or [rows, topK, 1, K], one per route. The FP32 result is [rows, topK, 1, N].
// Each route keeps the lane order of GatherQMM's vector kernels, so its
// result does not depend on the routes that share its expert. With
// quantized activations, as Inkling's are, at its expert widths on M5 it
// matches GatherQMM bit for bit. Out-of-range indices give NaN. It returns
// nil when the Metal kernel cannot run.
func shortGatherQMM(x, weight, scales, indices *mlx.Array, mode string) *mlx.Array {
	plan, ok := planShortGather(x, weight, scales, indices, mode, mlx.KernelArchitecture())
	if !ok {
		return nil
	}
	return plan.qmm(x, weight, scales, indices)
}

// qmm runs shortGatherQMM's launch with the plan's inputs.
func (p shortGatherPlan) qmm(x, weight, scales, indices *mlx.Array) *mlx.Array {
	kernel := shortGatherNVFP4
	if p.mode == "mxfp8" {
		kernel = shortGatherMXFP8
	}
	inputs := []*mlx.Array{x, weight, scales, indices}
	if p.routes > 128 {
		table := shortGatherRouteTableFor(indices, p.chunk)
		if table == nil {
			return nil
		}
		kernel = shortGatherNVFP4Table
		if p.mode == "mxfp8" {
			kernel = shortGatherMXFP8Table
		}
		inputs = append(inputs, table)
	}
	out, ok := kernel.ApplyMetal(p.launch(inputs, nil,
		mlx.KernelOutput{Name: "short_gather_qmm", Shape: []int32{int32(p.rows), int32(p.topK), 1, int32(p.channels)}, DType: mlx.DTypeFloat32}))
	if !ok {
		return nil
	}
	return out[0]
}

// shortGatherNVFP4SwiGLU is shortGatherQMM for an NVFP4 gate/up bank with
// gate and up channels interleaved and one vector per row, finished as
// nvfp4SwiGLUQuantize finishes the products before it quantizes them. Each
// route's gate and up scale by
// xmax[route/xmaxStride] * maxima[ids[route]] / (denominator * maxProduct)
// and round to BF16; the softcapped SwiGLU (a cap of zero or less leaves its
// input uncapped) times the route's score rounds to BF16 again. It returns those values [rows*topK, N/2] in BF16, or nil when
// the Metal kernel cannot run.
func shortGatherNVFP4SwiGLU(x, weight, scales, indices, xmax, maxima, denominator, scores *mlx.Array, xmaxStride int,
	gateCap, upCap float32, maxProduct int,
) *mlx.Array {
	plan, ok := planShortGather(x, weight, scales, indices, "nvfp4", mlx.KernelArchitecture())
	if !ok {
		return nil
	}
	return plan.swiglu(x, weight, scales, indices, xmax, maxima, denominator, scores, xmaxStride, gateCap, upCap, maxProduct)
}

// swiglu runs shortGatherNVFP4SwiGLU's launch with the plan's inputs.
func (p shortGatherPlan) swiglu(x, weight, scales, indices, xmax, maxima, denominator, scores *mlx.Array, xmaxStride int,
	gateCap, upCap float32, maxProduct int,
) *mlx.Array {
	if p.mode != "nvfp4" || !p.epilogue || x.Dim(1) != 1 || xmax == nil || maxima == nil ||
		denominator == nil || scores == nil || maxima.DType() != mlx.DTypeFloat32 || denominator.DType() != mlx.DTypeFloat32 ||
		scores.DType() != mlx.DTypeFloat32 || xmax.DType() != mlx.DTypeFloat32 || maxima.Size() != weight.Dim(0) ||
		scores.Size() != p.routes || xmaxStride < 1 || xmax.Size()*xmaxStride != p.routes {
		return nil
	}
	// Kernels index every input; a 0-d array would arrive as a scalar.
	denominator = denominator.Reshape(1)
	kernel := shortGatherNVFP4SwiGLUKernel
	inputs := []*mlx.Array{x, weight, scales, indices, xmax, maxima, denominator, scores}
	if p.routes > 128 {
		table := shortGatherRouteTableFor(indices, p.chunk)
		if table == nil {
			return nil
		}
		kernel = shortGatherNVFP4SwiGLUTable
		inputs = append(inputs, table)
	}
	out, ok := kernel.ApplyMetal(p.launch(inputs,
		[]mlx.KernelIntArg{
			{Name: "XmaxStride", Value: xmaxStride},
			{Name: "MaxProduct", Value: maxProduct},
			{Name: "GateCapBits", Value: int(math.Float32bits(gateCap))},
			{Name: "UpCapBits", Value: int(math.Float32bits(upCap))},
		},
		mlx.KernelOutput{Name: "short_gather_swiglu", Shape: []int32{int32(p.routes), int32(p.channels / 2)}, DType: mlx.DTypeBFloat16}))
	if !ok {
		return nil
	}
	return out[0]
}

// shortGatherTuning is one short gather's launch geometry: each SIMD group
// computes outputs channels for a run of up to chunk routes that share an
// expert, simdgroups to a threadgroup.
type shortGatherTuning struct {
	outputs, simdgroups, chunk int
	// epilogue allows the NVFP4 gate/up gather to finish the SwiGLU itself.
	epilogue bool
}

// tuneShortGather chooses the geometry for rows of routes on a device
// architecture, or false to keep the stock GatherQMM. perRoute is true for
// one activation vector per route (the down product). Top-k routing picks an
// expert at most once per row, so at most rows routes share one.
func tuneShortGather(mode string, rows int, perRoute bool, architecture string) (shortGatherTuning, bool) {
	generation, _ := mlx.AppleGPU(architecture)
	if mode == "nvfp4" && generation < 17 && (generation != 15 || rows == 1) {
		// Pre-M5 custom NVFP4 gather tiles at every row count, gate/up tiles
		// of 4 outputs x 2 SIMD groups, no fused epilogue. M3-class: only
		// one-row products pay.
		t := shortGatherTuning{outputs: 4, simdgroups: 2, chunk: min(rows, 4)}
		if perRoute {
			t.simdgroups = 4
		}
		return t, true
	}
	if rows == 1 && generation < 15 {
		// One row shares no expert, and before M3 the stock kernel is faster.
		return shortGatherTuning{}, false
	}
	if mode == "mxfp8" {
		return shortGatherTuning{outputs: 4, simdgroups: 2, chunk: min(rows, 8)}, true
	}
	// NVFP4 runs stop at four routes, past which the larger tile costs more
	// than the repeated weight reads it saves.
	t := shortGatherTuning{outputs: 2, simdgroups: 2, chunk: min(rows, 4)}
	if perRoute {
		t.outputs, t.simdgroups = 4, 4
	}
	if generation >= 17 {
		// M5: a down product of up to four rows is faster with 8 channels per
		// threadgroup, and a gate/up product of more rows with 16.
		if perRoute && rows <= 4 {
			t.outputs, t.simdgroups = 2, 4
		} else if !perRoute && rows > 4 {
			t.outputs, t.simdgroups = 4, 4
		}
		// Before M5 the epilogue gather made forwards of 8 and 16 rows 1-2%
		// slower (M2 Ultra, M4 Pro).
		t.epilogue = true
	}
	return t, true
}

// shortGatherPlan is one validated shortGatherQMM launch.
type shortGatherPlan struct {
	shortGatherTuning
	mode                      string
	rows, topK, routes, width int
	channels, rowStep, lanes  int
	// e4m3Table decodes E4M3 bytes from a constant table, on M5-class GPUs.
	e4m3Table bool
}

// planShortGather validates a gather for a device architecture.
func planShortGather(x, weight, scales, indices *mlx.Array, mode, architecture string) (shortGatherPlan, bool) {
	if !mlx.MetalIsAvailable() || x == nil || weight == nil || scales == nil || indices == nil ||
		x.NumDims() != 4 || x.DType() != mlx.DTypeFloat32 || x.Dim(2) != 1 ||
		indices.NumDims() != 2 || (indices.DType() != mlx.DTypeUint32 && indices.DType() != mlx.DTypeInt32) ||
		weight.NumDims() != 3 || weight.DType() != mlx.DTypeUint32 || scales.NumDims() != 3 || scales.DType() != mlx.DTypeUint8 {
		return shortGatherPlan{}, false
	}
	p := shortGatherPlan{mode: mode, rows: indices.Dim(0), topK: indices.Dim(1), width: x.Dim(3), channels: weight.Dim(1), lanes: 8}
	experts := weight.Dim(0)
	p.routes = p.rows * p.topK
	generation, _ := mlx.AppleGPU(architecture)
	p.e4m3Table = generation >= 17
	maxRoutes := 128
	if generation >= 17 {
		// Reuse the route scan across channel tiles for wider verification
		// batches. Bound the temporary table and leave larger forwards
		// on the stock gather.
		maxRoutes = 512
	}
	if x.Dim(0) != p.rows || (x.Dim(1) != 1 && x.Dim(1) != p.topK) || p.routes < 1 || p.routes > maxRoutes ||
		experts < 1 || scales.Dim(0) != experts || scales.Dim(1) != p.channels {
		return shortGatherPlan{}, false
	}
	switch mode {
	case "nvfp4":
		if p.width%16 != 0 || weight.Dim(2) != p.width/8 || scales.Dim(2) != p.width/16 {
			return shortGatherPlan{}, false
		}
	case "mxfp8":
		if p.width%32 != 0 || weight.Dim(2) != p.width/4 || scales.Dim(2) != p.width/32 {
			return shortGatherPlan{}, false
		}
		if p.width%256 != 0 {
			p.lanes = 4
		}
	default:
		return shortGatherPlan{}, false
	}
	tuning, ok := tuneShortGather(mode, p.rows, x.Dim(1) != 1, architecture)
	if !ok || p.channels%(tuning.outputs*tuning.simdgroups) != 0 {
		return shortGatherPlan{}, false
	}
	p.shortGatherTuning = tuning
	p.rowStep = p.topK
	if x.Dim(1) != 1 {
		p.rowStep = 1
	}
	return p, true
}

func (p shortGatherPlan) launch(inputs []*mlx.Array, ints []mlx.KernelIntArg, output mlx.KernelOutput) mlx.KernelLaunch {
	table := 0
	if p.e4m3Table {
		table = 1
	}
	return mlx.KernelLaunch{
		Inputs: inputs,
		Ints: append([]mlx.KernelIntArg{
			{Name: "Width", Value: p.width},
			{Name: "RowStep", Value: p.rowStep},
			{Name: "Outputs", Value: p.outputs},
			{Name: "Simdgroups", Value: p.simdgroups},
			{Name: "Lanes", Value: p.lanes},
			{Name: "Chunk", Value: p.chunk},
			{Name: "E4M3Table", Value: table},
		}, ints...),
		Outputs:     []mlx.KernelOutput{output},
		Grid:        [3]int{p.channels / p.outputs * 32, p.routes, 1},
		ThreadGroup: [3]int{32 * p.simdgroups, 1, 1},
	}
}

// shortGatherRouteTableFor computes each expert run once per launch. Each
// row holds a count and up to chunk routes. Callers validate the indices.
func shortGatherRouteTableFor(indices *mlx.Array, chunk int) *mlx.Array {
	routes := indices.Size()
	out, ok := shortGatherRouteTable.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{indices},
		Ints:        []mlx.KernelIntArg{{Name: "Chunk", Value: chunk}},
		Outputs:     []mlx.KernelOutput{{Name: "table", Shape: []int32{int32(routes), int32(chunk + 1)}, DType: mlx.DTypeUint32}},
		Grid:        [3]int{32, routes, 1},
		ThreadGroup: [3]int{32, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var shortGatherRouteTable = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_gather_route_table",
	Inputs:  []string{"indices"},
	Outputs: []string{"table"},
	Metal: mlx.KernelSource{Header: shortGatherHeader, Source: `
const uint lane = thread_index_in_simdgroup, route = threadgroup_position_in_grid.y;
uint routes[Chunk] = {};
const uint count = expert_run<Chunk>(indices, indices_shape[0] * indices_shape[1],
                                    route, uint(indices[route]), lane, routes);
const uint offset = route * (Chunk + 1);
if (lane < Chunk) table[offset + lane + 1] = routes[lane];
if (lane == 0) table[offset] = count;
`},
})

// The route-table kernels read each expert run from the table that
// shortGatherRouteTableFor computes once per launch.
var (
	shortGatherNVFP4Table       = newShortGatherTableKernel(shortGatherNVFP4, shortGatherPrefix+shortGatherTableRun+shortGatherSuffix)
	shortGatherMXFP8Table       = newShortGatherTableKernel(shortGatherMXFP8, shortGatherPrefix+shortGatherTableRun+shortGatherSuffix)
	shortGatherNVFP4SwiGLUTable = newShortGatherTableKernel(shortGatherNVFP4SwiGLUKernel,
		shortGatherSwiGLUPrefix+shortGatherTableRun+shortGatherSwiGLUSuffix)
)

func newShortGatherTableKernel(base *mlx.Kernel, source string) *mlx.Kernel {
	spec := base.Spec()
	return mlx.NewKernel(mlx.KernelSpec{
		Name:    spec.Name + "_table",
		Inputs:  append(slices.Clone(spec.Inputs), "route_table"),
		Outputs: spec.Outputs,
		Metal:   mlx.KernelSource{Source: source, Header: spec.Metal.Header},
	})
}

// shortGatherHeader collects the routes that select one expert. Every
// threadgroup ballots all routes; the routes of an expert form runs of Chunk
// in route order, and only the first route of a run computes it.
var shortGatherHeader = `
#include <metal_stdlib>
using namespace metal;
` + e4m3Decode + e4m3Lookup + `
// Fewer than 8 indices arrive in constant memory.
template <uint Chunk, typename Indices>
inline uint expert_run(Indices indices, uint total, uint route, uint expert, uint lane, thread uint (&routes)[Chunk]) {
    uint rank = 0, count = 0;
    for (uint window = 0; window < total; window += 32) {
        uint peer = window + lane;
        bool same = peer < total && uint(indices[peer]) == expert;
        uint matching = uint(static_cast<simd_vote::vote_t>(simd_ballot(same)));
        if (window + 32 <= route) {
            rank += popcount(matching);
            continue;
        }
        if (window <= route) {
            uint before = (1u << (route - window)) - 1u;
            if ((rank + popcount(matching & before)) % Chunk != 0) return 0;
            matching &= ~before;
        }
        while (matching != 0 && count < Chunk) {
            routes[count++] = window + ctz(matching);
            matching &= matching - 1;
        }
        if (count == Chunk) break;
    }
    return count;
}

// Select a register by per-lane indices without dynamic indexing.
template <uint Outputs, uint Chunk>
inline float pick_dot(thread const float (&dots)[Outputs][Chunk], uint out, uint j) {
    float value = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint o = 0; o < Outputs; ++o) {
        _Pragma("clang loop unroll(full)")
        for (uint t = 0; t < Chunk; ++t) value = o == out && t == j ? dots[o][t] : value;
    }
    return value;
}

template <uint Chunk>
inline uint pick_route(thread const uint (&routes)[Chunk], uint j) {
    uint route = routes[0];
    _Pragma("clang loop unroll(full)")
    for (uint t = 1; t < Chunk; ++t) route = t == j ? routes[t] : route;
    return route;
}
`

// shortGatherSource is the kernel body shared by both formats. Each format's
// gather_dots fills dots[out][j] in every lane for channel first + out of
// route routes[j], j < count; lanes then store one value each.
const shortGatherSource = shortGatherPrefix + shortGatherRun + shortGatherSuffix

const shortGatherPrefix = `
const uint channels = weight_shape[1];
const uint route = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
const uint first = (threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup) * Outputs;
const uint expert = uint(indices[route]);
if (expert >= uint(weight_shape[0])) {
    if (lane < Outputs) y[ulong(route) * channels + first + lane] = NAN;
    return;
}
uint routes[Chunk];
`

const shortGatherRun = `const uint count = expert_run<Chunk>(indices, indices_shape[0] * indices_shape[1], route, expert, lane, routes);
if (count == 0) return;
`

const shortGatherTableRun = `const uint at = route * (Chunk + 1);
const uint count = route_table[at];
if (count == 0) return;
for (uint i = 0; i < count; ++i) routes[i] = route_table[at + 1 + i];
`

const shortGatherSuffix = `float dots[Outputs][Chunk] = {};
gather_dots<Chunk, Outputs, Chunk, Width, RowStep, Lanes, E4M3Table>(count, x, weight, scales, ulong(expert) * channels + first,
                                                                     routes, lane, dots);
const uint j = lane / Outputs, out = lane % Outputs;
if (j < count) y[ulong(pick_route(routes, j)) * channels + first + out] = pick_dot(dots, out, j);
`

// shortGatherSwiGLUSource finishes NVFP4 gate/up pairs with the same lane order.
const shortGatherSwiGLUSource = shortGatherSwiGLUPrefix + shortGatherRun + shortGatherSwiGLUSuffix

const shortGatherSwiGLUPrefix = `
const uint channels = weight_shape[1];
const uint route = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
const uint first = (threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup) * Outputs;
const uint expert = uint(indices[route]);
if (expert >= uint(weight_shape[0])) {
    if (lane < Outputs / 2) y[ulong(route) * (channels / 2) + first / 2 + lane] = bfloat(NAN);
    return;
}
uint routes[Chunk];
`

const shortGatherSwiGLUSuffix = `float dots[Outputs][Chunk] = {};
gather_dots<Chunk, Outputs, Chunk, Width, RowStep, Lanes, E4M3Table>(count, x, weight, scales, ulong(expert) * channels + first,
                                                                     routes, lane, dots);
if (lane < count * (Outputs / 2)) {
    const uint j = lane % count, pair = lane / count;
    const uint r = pick_route(routes, j);
    const float value = swiglu_epilogue(pick_dot(dots, 2 * pair, j), pick_dot(dots, 2 * pair + 1, j),
                                        xmax[r / XmaxStride], maxima[expert], denominator[0], float(MaxProduct),
                                        scores[r], as_type<float>(GateCapBits), as_type<float>(UpCapBits));
    y[ulong(r) * (channels / 2) + first / 2 + pair] = bfloat(value);
}
`

// GatherQMM's NVFP4 vector kernel gives each lane 8 consecutive values of
// every 256. A lane sums each half of its 8 products, scales their sum by the
// block's E4M3 scale and adds it to the row total; simd_sum then reduces the
// lanes.
var shortGatherNVFP4 = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_gather_nvfp4",
	Inputs:  []string{"x", "weight", "scales", "indices"},
	Outputs: []string{"y"},
	Metal:   mlx.KernelSource{Source: shortGatherSource, Header: shortGatherHeader + shortGatherNVFP4Header},
})

var shortGatherNVFP4SwiGLUKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_gather_nvfp4_swiglu",
	Inputs:  []string{"x", "weight", "scales", "indices", "xmax", "maxima", "denominator", "scores"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Source: shortGatherSwiGLUSource, Header: shortGatherHeader + shortGatherNVFP4Header + expertSwiGLUMetal + `
// nvfp4SwiGLUQuantize's arithmetic before it quantizes.
inline float swiglu_epilogue(float gate, float up, float xmax, float wmax, float denominator, float max_product,
                             float score, float gate_cap, float up_cap) {
#pragma clang fp contract(off) reassociate(off)
    return expert_swiglu(gate, up, (xmax * wmax) / (denominator * max_product), score, gate_cap, up_cap);
}
`},
})

const shortGatherNVFP4Header = e2m1Half2Decode + `
template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint E4M3Table>
inline void nvfp4_dots(const device float* x, const device uint* packed, const device uchar* scales,
                       thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    float sums[Outputs][Tokens] = {};
    for (uint col = lane * 8; col < Width; col += 256) {
        float4 left[Tokens], right[Tokens];
        for (uint j = 0; j < Tokens; ++j) {
            const device float4* v = (const device float4*)(x + ulong(routes[j] / RowStep) * Width + col);
            left[j] = v[0];
            right[j] = v[1];
        }
        for (uint out = 0; out < Outputs; ++out) {
            uint word = packed[out * (Width / 8) + col / 8];
            float scale = e4m3<E4M3Table>(scales[out * (Width / 16) + col / 16]);
            float4 low, high;
            for (uint k = 0; k < 4; ++k) {
                const float2 pair = float2(e2m1_half2(word >> (4 * k)));
                low[k] = pair.x;
                high[k] = pair.y;
            }
            for (uint j = 0; j < Tokens; ++j) {
                float4 a = left[j], b = right[j];
                float p = a.x * low.x + a.y * low.y + a.z * low.z + a.w * low.w;
                float q = b.x * high.x + b.y * high.y + b.z * high.z + b.w * high.w;
                sums[out][j] += (p + q) * scale;
            }
        }
    }
    for (uint out = 0; out < Outputs; ++out)
        for (uint j = 0; j < Tokens; ++j) dots[out][j] = simd_sum(sums[out][j]);
}

// Size the register tile to the run.
template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint Lanes, uint E4M3Table>
inline void gather_dots(uint count, const device float* x, const device uint* weight, const device uchar* scales,
                        ulong row, thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    if (count == Tokens) {
        nvfp4_dots<Tokens, Outputs, Chunk, Width, RowStep, E4M3Table>(x, weight + row * (Width / 8),
                                                                      scales + row * (Width / 16), routes, lane, dots);
    } else if constexpr (Tokens > 1) {
        gather_dots<Tokens - 1, Outputs, Chunk, Width, RowStep, Lanes, E4M3Table>(count, x, weight, scales, row, routes,
                                                                                 lane, dots);
    }
}
`

// GatherQMM's MXFP8 vector kernels give each lane Lanes consecutive values
// of every 32*Lanes: 8 when K is a multiple of 256, otherwise 4. A lane sums
// its products in order, scales the sum by the block's E8M0 scale and adds it
// to the row total; simd_sum then reduces the lanes.
var shortGatherMXFP8 = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_short_gather_mxfp8",
	Inputs:  []string{"x", "weight", "scales", "indices"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Source: shortGatherSource, Header: shortGatherHeader + `
// E8M0 as GatherQMM decodes it: 0 is 2^-127 and 255 is NaN.
inline float decode_e8m0(uchar bits) {
    if (bits == 0) return as_type<float>(0x00400000u);
    if (bits == 255) return as_type<float>(0x7fc00000u);
    return as_type<float>(uint(bits) << 23);
}

template <uint Lanes, uint E4M3Table>
inline void mxfp8_weights(const device uchar* row, thread float (&w)[Lanes]) {
    if constexpr (Lanes == 8) {
        uint2 bits = *(const device uint2*)row;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) {
            w[i] = e4m3<E4M3Table>(uchar(bits.x >> (8 * i)));
            w[i + 4] = e4m3<E4M3Table>(uchar(bits.y >> (8 * i)));
        }
    } else {
        uint bits = *(const device uint*)row;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4; ++i) w[i] = e4m3<E4M3Table>(uchar(bits >> (8 * i)));
    }
}

template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint Lanes, uint E4M3Table>
inline void mxfp8_dots(const device float* activation, const device uchar* weights, const device uchar* scales,
                       thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    const device float* x[Tokens];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < Tokens; ++j) x[j] = activation + ulong(routes[j] / RowStep) * Width;
    float sums[Outputs][Tokens] = {};
    for (uint col = lane * Lanes; col < Width; col += 32 * Lanes) {
        float w[Outputs][Lanes];
        float scale[Outputs];
        _Pragma("clang loop unroll(full)")
        for (uint out = 0; out < Outputs; ++out) {
            mxfp8_weights<Lanes, E4M3Table>(weights + out * Width + col, w[out]);
            scale[out] = decode_e8m0(scales[out * (Width / 32) + col / 32]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < Tokens; ++j) {
            float v[Lanes];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < Lanes; i += 4) {
                float4 part = *(const device float4*)(x[j] + col + i);
                v[i] = part.x;
                v[i + 1] = part.y;
                v[i + 2] = part.z;
                v[i + 3] = part.w;
            }
            _Pragma("clang loop unroll(full)")
            for (uint out = 0; out < Outputs; ++out) {
                float accum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint i = 0; i < Lanes; ++i) accum += v[i] * w[out][i];
                float partial = scale[out] * accum;
                sums[out][j] += partial;
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint out = 0; out < Outputs; ++out) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < Tokens; ++j) dots[out][j] = simd_sum(sums[out][j]);
    }
}

// Size the register tile to the run.
template <uint Tokens, uint Outputs, uint Chunk, uint Width, uint RowStep, uint Lanes, uint E4M3Table>
inline void gather_dots(uint count, const device float* x, const device uint* weight, const device uchar* scales,
                        ulong row, thread const uint (&routes)[Chunk], uint lane, thread float (&dots)[Outputs][Chunk]) {
    if (count == Tokens) {
        mxfp8_dots<Tokens, Outputs, Chunk, Width, RowStep, Lanes, E4M3Table>(x, (const device uchar*)weight + row * Width,
                                                                             scales + row * (Width / 32), routes, lane, dots);
    } else if constexpr (Tokens > 1) {
        gather_dots<Tokens - 1, Outputs, Chunk, Width, RowStep, Lanes, E4M3Table>(count, x, weight, scales, row, routes,
                                                                                 lane, dots);
    }
}
`},
})
