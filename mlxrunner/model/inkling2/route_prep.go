package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// routePrepMaxRows bounds the rows of one fused routing launch: every
// threadgroup ranks all rows' experts to build its part of the route table.
const routePrepMaxRows = 16

// routePrep is routeSigmoidTopK, the NVFP4 activation quantizer and
// shortGatherRouteTableFor in one launch for a short forward. logits are FP32
// [rows, experts] and x is BF16 [rows, width]. It returns the same arrays as
// those three: uint32 indices and FP32 weights [rows, topK], FP32 values
// [rows, 1, 1, width] with FP32 row maxima [rows, 1, 1, 1], and the uint32
// route table [rows*topK, chunk+1]. It returns nils where it cannot run.
//
// Each threadgroup ranks every row's experts, so it can write the table rows
// of its own routes without waiting on the other threadgroups, then
// quantizes its own row with the stock quantizer's arithmetic. A SIMD group
// ranks a row by repeated arg-max under the stock kernel's order (higher
// score first, ties to the lower index), so it chooses the same experts in
// the same slots.
func routePrep(logits, bias, x *mlx.Array, topK int, scale float32, chunk, maxProduct int) (indices, weights, values, xmax, table *mlx.Array) {
	if !mlx.MetalIsAvailable() || logits == nil || x == nil || logits.NumDims() != 2 || x.NumDims() != 2 ||
		logits.DType() != mlx.DTypeFloat32 || x.DType() != mlx.DTypeBFloat16 {
		return nil, nil, nil, nil, nil
	}
	rows, experts, width := logits.Dim(0), logits.Dim(1), x.Dim(1)
	if rows < 1 || rows > routePrepMaxRows || x.Dim(0) != rows || experts%32 != 0 || experts > 1024 ||
		topK < 1 || topK > 32 || topK > experts || chunk < 1 || chunk > 32 ||
		width < 16 || width%16 != 0 || width > 16*1024 || maxProduct < 1 || maxProduct > mlx.Nvfp4MaxProduct {
		return nil, nil, nil, nil, nil
	}
	hasBias := 0
	if bias != nil {
		if bias.DType() != mlx.DTypeFloat32 || bias.Size() != experts {
			return nil, nil, nil, nil, nil
		}
		hasBias = 1
	} else {
		bias = logits
	}
	per := mlx.TuneNVFP4Quantize(rows, width, mlx.KernelArchitecture())
	workers := (width/per + 31) / 32 * 32
	if workers > 1024 {
		return nil, nil, nil, nil, nil
	}
	routes := rows * topK
	quantize := 1
	if probeRoutePrepNoQuant { // PROBE
		quantize = 0
		workers = 32 * ((rows*32 + 31) / 32)
		workers = max(workers, 32)
		per = 16
	}
	out, ok := routePrepKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{logits, bias, x},
		Ints: []mlx.KernelIntArg{
			{Name: "Experts", Value: experts},
			{Name: "TopK", Value: topK},
			{Name: "HasBias", Value: hasBias},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
			{Name: "Chunk", Value: chunk},
			{Name: "MaxRows", Value: routePrepMaxRows},
			{Name: "W", Value: width},
			{Name: "G", Value: workers},
			{Name: "Per", Value: per},
			{Name: "MaxProduct", Value: maxProduct},
			{Name: "Quantize", Value: quantize},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "route_indices", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeUint32},
			{Name: "route_weights", Shape: []int32{int32(rows), int32(topK)}, DType: mlx.DTypeFloat32},
			{Name: "NVFP4Values", Shape: []int32{int32(rows), 1, 1, int32(width)}, DType: mlx.DTypeFloat32},
			{Name: "NVFP4Maxima", Shape: []int32{int32(rows), 1, 1, 1}, DType: mlx.DTypeFloat32},
			{Name: "route_table", Shape: []int32{int32(routes), int32(chunk + 1)}, DType: mlx.DTypeUint32},
		},
		Grid:        [3]int{workers, rows, 1},
		ThreadGroup: [3]int{workers, 1, 1},
	})
	if !ok {
		return nil, nil, nil, nil, nil
	}
	return out[0], out[1], out[2], out[3], out[4]
}

var routePrepKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_route_prep",
	Inputs:  []string{"logits", "bias", "x"},
	Outputs: []string{"indices", "weights", "inner", "amax", "table"},
	Metal: mlx.KernelSource{Header: mlx.NVFP4RoundingMetal + mlx.NVFP4SpreadMetal + routerTopKHeader + `
// route_before orders experts as the stock top-k ranks them: higher score
// first, equal scores by lower index.
inline bool route_before(float score, uint expert, float other, uint otherExpert) {
    return score > other || (score == other && expert < otherExpert);
}
`, Source: `
const uint row = threadgroup_position_in_grid.y;
const uint worker = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint rows = logits_shape[0];
constexpr uint groups = G / 32, perLane = Experts / 32;

threadgroup uint chosen[MaxRows * TopK];
threadgroup float chosenGate[TopK];
threadgroup float chosenLogit[TopK];

// Every threadgroup ranks every row; a SIMD group takes rows group, group +
// groups, ... and selects the top k by repeated arg-max.
for (uint r = group; r < rows; r += groups) {
    float score[perLane], gate[perLane], logit[perLane];
    for (uint i = 0; i < perLane; ++i) {
        const uint e = lane + 32 * i;
        logit[i] = logits[r * Experts + e];
        gate[i] = route_gate(logit[i]);
        score[i] = route_score(gate[i], bias[e], HasBias);
    }
    uint taken = 0;
    for (uint k = 0; k < TopK; ++k) {
        float best = 0.0f;
        uint bestExpert = 0xffffffffu;
        for (uint i = 0; i < perLane; ++i) {
            const uint e = lane + 32 * i;
            if ((taken >> i) & 1u) continue;
            if (bestExpert == 0xffffffffu || route_before(score[i], e, best, bestExpert)) {
                best = score[i];
                bestExpert = e;
            }
        }
        for (ushort offset = 16; offset > 0; offset /= 2) {
            const float other = simd_shuffle_xor(best, offset);
            const uint otherExpert = simd_shuffle_xor(bestExpert, offset);
            if (otherExpert != 0xffffffffu &&
                (bestExpert == 0xffffffffu || route_before(other, otherExpert, best, bestExpert))) {
                best = other;
                bestExpert = otherExpert;
            }
        }
        if (lane == bestExpert % 32) {
            const uint i = bestExpert / 32;
            taken |= 1u << i;
            if (r == row) {
                float g = 0.0f, l = 0.0f;
                for (uint j = 0; j < perLane; ++j) {
                    g = j == i ? gate[j] : g;
                    l = j == i ? logit[j] : l;
                }
                chosenGate[k] = g;
                chosenLogit[k] = l;
            }
        }
        if (lane == 0) chosen[r * TopK + k] = bestExpert;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (worker < TopK) {
    const uint route = row * TopK + worker;
    const float weight = route_weight(TopK, chosenGate, chosenLogit, worker);
    indices[route] = chosen[route];
    weights[route] = weight * as_type<float>(ScaleBits);

    // The route's run as expert_run builds it: only every Chunk-th route of an
    // expert, in route order, leads a run of up to Chunk routes.
    const uint total = rows * TopK, expert = chosen[route];
    uint rank = 0;
    for (uint p = 0; p < route; ++p) rank += chosen[p] == expert ? 1u : 0u;
    const uint offset = route * (Chunk + 1);
    uint count = 0;
    if (rank % Chunk == 0) {
        for (uint p = route; p < total && count < Chunk; ++p) {
            if (chosen[p] == expert) table[offset + 1 + count++] = p;
        }
    }
    for (uint j = count; j < Chunk; ++j) table[offset + 1 + j] = 0;
    table[offset] = count;
}

// The row's NVFP4 activation, as nvfp4_activation computes it.
if (Quantize) {
#pragma clang fp contract(off) reassociate(off)
    const uint start = row * W + worker * Per;
    const bool active = worker < W / Per;
    float data[Per];
    float block_max = 0.0f;
    for (uint i = 0; i < Per; ++i) {
        data[i] = active ? float(x[start + i]) : 0.0f;
        block_max = max(block_max, abs(data[i]));
    }
    for (uint offset = 1; offset < 16 / Per; offset *= 2) {
        block_max = max(block_max, simd_shuffle_xor(block_max, ushort(offset)));
    }
    threadgroup float partial[groups];
    const float simd_amax = simd_max(block_max);
    if (lane == 0) partial[group] = simd_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = simd_max(lane < groups ? partial[lane] : 0.0f);
    if (worker == 0) amax[row] = row_max;
    float values[Per];
    nvfp4_4over6_lanes<Per>(data, block_max, row_max, float(MaxProduct), lane, values);
    if (active) {
        for (uint i = 0; i < Per; ++i) inner[start + i] = values[i];
    }
}
`},
})
