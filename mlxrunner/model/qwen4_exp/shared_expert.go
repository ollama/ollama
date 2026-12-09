package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The shared expert kernel's launch geometry: a SIMD group serves Pairs
// gate/up channel pairs, a threadgroup of Simdgroups serving eight of them.
// Pairs stays at 2 so each lane's gate and up accumulators (gacc/uacc
// [Rows][Pairs] in the kernel) hold 8x2 floats each, and Simdgroups at 4 so a
// threadgroup is the 128 threads of four SIMD groups.
const (
	sharedExpertPairs      = 2
	sharedExpertSimdgroups = 4
)

// mxfp8SharedExpert computes the shared expert's gate and up projections of
// x [..., hidden] in BF16, rows at most mxfp8RowsMaxRows and hidden a multiple
// of 512, finishing each channel with the SwiGLU the graph path computes for
// BF16 — silu(gate) * up, every op rounded to BF16 as MLX rounds it — and
// folds the shared expert gate's [1, hidden] projection in as a second output
// when sharedGate is MXFP8 or an unquantized BF16 linear. It returns the
// SwiGLU output [..., mid] and the gate logit [..., 1], or nils when the
// launch cannot take the inputs; a nil logit with a non-nil mid means the
// gate was not folded and needs its own projection.
func mxfp8SharedExpert(x *mlx.Array, gate, up, sharedGate nn.LinearLayer) (mid, gateLogit *mlx.Array) {
	gq, uq := mxfp8Linear(gate), mxfp8Linear(up)
	if gq == nil || uq == nil || !mlx.MetalIsAvailable() || x.DType() != mlx.DTypeBFloat16 {
		return nil, nil
	}
	dims := x.Dims()
	if len(dims) < 1 || len(dims) > 3 {
		return nil, nil
	}
	hidden, midDim := dims[len(dims)-1], gq.Weight.Dim(0)
	rows := x.Size() / hidden
	if rows < 1 || rows > mxfp8RowsMaxRows || hidden%512 != 0 || midDim != uq.Weight.Dim(0) ||
		gq.Weight.Dim(1) != hidden/4 || uq.Weight.Dim(1) != hidden/4 ||
		gq.Scales.Dim(0) != midDim || gq.Scales.Dim(1) != hidden/32 ||
		uq.Scales.Dim(0) != midDim || uq.Scales.Dim(1) != hidden/32 ||
		midDim < sharedExpertPairs*sharedExpertSimdgroups || midDim%(sharedExpertPairs*sharedExpertSimdgroups) != 0 {
		return nil, nil
	}
	// The gate folds in as an MXFP8 projection or an unquantized BF16 linear
	// without bias; GateKind 1 reads codes, 2 reads BF16. An unfolded gate
	// binds the gate weight: the gate threadgroup is not launched, so nothing
	// reads it.
	gateKind := 0
	gw, gs := gq.Weight, gq.Scales
	if sq := mxfp8Linear(sharedGate); sq != nil && sq.Weight.Dim(0) == 1 &&
		sq.Weight.Dim(1) == hidden/4 && sq.Scales.Dim(0) == 1 && sq.Scales.Dim(1) == hidden/32 {
		gw, gs, gateKind = sq.Weight, sq.Scales, 1
	} else if s := rowsSlot(sharedGate, 0, 0); s != nil && s.Scales == nil && s.Weight.Dim(0) == 1 && s.Weight.Dim(1) == hidden {
		gw, gateKind = s.Weight, 2
	}
	out, ok := sharedExpertKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x.Reshape(rows, hidden), gq.Weight, gq.Scales, uq.Weight, uq.Scales, gw, gs},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Inputs", Value: hidden},
			{Name: "Mid", Value: midDim},
			{Name: "Pairs", Value: sharedExpertPairs},
			{Name: "Simdgroups", Value: sharedExpertSimdgroups},
			{Name: "GateKind", Value: gateKind},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "mid", Shape: []int32{int32(rows), int32(midDim)}, DType: mlx.DTypeBFloat16},
			{Name: "logit", Shape: []int32{int32(rows), 1}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{(midDim/sharedExpertPairs/sharedExpertSimdgroups + min(gateKind, 1)) * 32 * sharedExpertSimdgroups, 1, 1},
		ThreadGroup: [3]int{32 * sharedExpertSimdgroups, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	shape := func(width int) []int {
		return append(dims[:len(dims)-1:len(dims)-1], width)
	}
	mid = out[0].Reshape(shape(midDim)...)
	if gateKind != 0 {
		gateLogit = out[1].Reshape(shape(1)...)
	}
	return mid, gateLogit
}

var sharedExpertKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_shared_expert",
	Inputs:  []string{"x", "gate", "gate_scales", "up", "up_scales", "sgate", "sgate_scales"},
	Outputs: []string{"mid", "logit"},
	Metal: mlx.KernelSource{Header: mxfp8DecodeMetal + nvfp4DecodeMetal, Source: `
constexpr uint Words = Inputs / 4;
constexpr uint Blocks = Inputs / 32;
constexpr uint PairGroups = Mid / (Pairs * Simdgroups);
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint tg = threadgroup_position_in_grid.x;
const device uint* xin = (const device uint*)x + lane * 8;
if (GateKind != 0 && tg == PairGroups) {
    // The shared expert gate's single output: one SIMD group streams its row,
    // GateKind 1 reading MXFP8 codes with block scales, 2 reading BF16.
    if (sg != 0) {
        return;
    }
    const device uint* wrow = (const device uint*)sgate + lane * (GateKind == 1 ? 4 : 8);
    const device uchar* srow = sgate_scales + lane / 2;
    float acc[Rows];
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        acc[r] = 0.0f;
    }
    for (uint step = 0; step < Inputs / 512; ++step) {
#pragma unroll
        for (uint sub = 0; sub < 4; ++sub) {
            float4 w4;
            if (GateKind == 1) {
                uint4 wv = *(const device uint4*)(wrow + step * 128);
                float sc = as_type<float>(uint(srow[step * 16]) << 23) * 256.0f;
                w4 = e4m3_word(wv[sub]) * sc;
            } else {
                uint2 wp = *(const device uint2*)(wrow + step * 256 + sub * 2);
                w4 = float4(bf16_low(wp.x), bf16_high(wp.x), bf16_low(wp.y), bf16_high(wp.y));
            }
#pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                uint2 xp = *(const device uint2*)(xin + size_t(r) * (Inputs / 2) + step * 256 + sub * 2);
                float4 xv = float4(bf16_low(xp.x), bf16_high(xp.x), bf16_low(xp.y), bf16_high(xp.y));
                acc[r] += dot(xv, w4);
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0) {
            logit[r] = T(v);
        }
    }
    return;
}
uint first = (tg * Simdgroups + sg) * Pairs;
const device uint* grow[Pairs];
const device uchar* gsrow[Pairs];
const device uint* urow[Pairs];
const device uchar* usrow[Pairs];
#pragma unroll
for (uint p = 0; p < Pairs; ++p) {
    uint n = min(first + p, uint(Mid - 1));
    grow[p] = gate + size_t(n) * Words + lane * 4;
    gsrow[p] = gate_scales + size_t(n) * Blocks + lane / 2;
    urow[p] = up + size_t(n) * Words + lane * 4;
    usrow[p] = up_scales + size_t(n) * Blocks + lane / 2;
}
float gacc[Rows][Pairs];
float uacc[Rows][Pairs];
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint p = 0; p < Pairs; ++p) {
        gacc[r][p] = 0.0f;
        uacc[r][p] = 0.0f;
    }
}
for (uint step = 0; step < Inputs / 512; ++step) {
    uint4 gw[Pairs], uw[Pairs];
    float gsc[Pairs], usc[Pairs];
#pragma unroll
    for (uint p = 0; p < Pairs; ++p) {
        gw[p] = *(const device uint4*)(grow[p] + step * 128);
        gsc[p] = as_type<float>(uint(gsrow[p][step * 16]) << 23) * 256.0f;
        uw[p] = *(const device uint4*)(urow[p] + step * 128);
        usc[p] = as_type<float>(uint(usrow[p][step * 16]) << 23) * 256.0f;
    }
#pragma unroll
    for (uint sub = 0; sub < 4; ++sub) {
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint2 xp = *(const device uint2*)(xin + size_t(r) * (Inputs / 2) + step * 256 + sub * 2);
            float4 xv = float4(bf16_low(xp.x), bf16_high(xp.x), bf16_low(xp.y), bf16_high(xp.y));
#pragma unroll
            for (uint p = 0; p < Pairs; ++p) {
                gacc[r][p] += dot(xv, e4m3_word(gw[p][sub]) * gsc[p]);
                uacc[r][p] += dot(xv, e4m3_word(uw[p][sub]) * usc[p]);
            }
        }
    }
}
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint p = 0; p < Pairs; ++p) {
        float g = simd_sum(gacc[r][p]);
        float u = simd_sum(uacc[r][p]);
        if (lane == 0 && first + p < Mid) {
            // MLX's BF16 elementwise ops round every operation: the
            // projections, the Sigmoid's exp, add, divide and subtract, SiLU's
            // multiply and SwiGLU's multiply.
            bfloat16_t xb = T(g), ub = T(u);
            bfloat16_t eb = T(metal::precise::exp(float(metal::abs(xb))));
            bfloat16_t y = bfloat16_t(1) / (bfloat16_t(1) + eb);
            bfloat16_t s = (xb < bfloat16_t(0)) ? y : bfloat16_t(1) - y;
            bfloat16_t silu = xb * s;
            mid[size_t(r) * Mid + first + p] = silu * ub;
        }
    }
}
`},
})
