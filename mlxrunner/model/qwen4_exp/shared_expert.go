package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// A SIMD group produces two gate/up pairs. For multiple rows each half
// of the SIMD group computes one pair, keeping the same number of groups
// in flight and at most 16 running sums per lane.
const (
	sharedExpertPairsPerSIMD = 2
	sharedExpertSimdgroups   = 4
)

// mxfp8SharedExpert computes the shared expert's gate and up projections of
// x [..., hidden] in BF16, rows at most mxfp8RowsMaxRows and hidden a multiple
// of 512, finishing each channel with the SwiGLU the graph path computes for
// BF16 — silu(gate) * up, every op rounded to BF16 as MLX rounds it — and
// folds the shared expert gate's [1, hidden] projection in as a second output
// when sharedGate is also MXFP8. It returns the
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
	const groupSize = sharedExpertPairsPerSIMD * sharedExpertSimdgroups
	if hidden < 1 || hidden%512 != 0 || midDim != uq.Weight.Dim(0) || midDim < groupSize || midDim%groupSize != 0 {
		return nil, nil
	}
	rows := x.Size() / hidden
	if rows < 1 || rows > mxfp8RowsMaxRows || !mxfp8VectorScale(rows, hidden, midDim) ||
		!matchesMXFP8Weight(gq.Weight, gq.Scales, hidden) || !matchesMXFP8Weight(uq.Weight, uq.Scales, hidden) {
		return nil, nil
	}
	// An extra group computes the optional MXFP8 logit. With no extra
	// group, bind the gate projection's own buffers as unused inputs.
	extra := 0
	gw, gs := gq.Weight, gq.Scales
	if q := mxfp8Linear(sharedGate); q != nil && q.Weight.Dim(0) == 1 && matchesMXFP8Weight(q.Weight, q.Scales, hidden) {
		gw, gs = q.Weight, q.Scales
		extra = 1
	}
	out, ok := sharedExpertKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x.Reshape(rows, hidden), gq.Weight, gq.Scales, uq.Weight, uq.Scales, gw, gs},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: rows},
			{Name: "Inputs", Value: hidden},
			{Name: "Mid", Value: midDim},
			{Name: "PairsPerSIMD", Value: sharedExpertPairsPerSIMD},
			{Name: "Simdgroups", Value: sharedExpertSimdgroups},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "mid", Shape: []int32{int32(rows), int32(midDim)}, DType: mlx.DTypeBFloat16},
			{Name: "logit", Shape: []int32{int32(rows), 1}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{(midDim/groupSize + extra) * 32 * sharedExpertSimdgroups, 1, 1},
		ThreadGroup: [3]int{32 * sharedExpertSimdgroups, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	shape := func(width int) []int {
		return append(dims[:len(dims)-1:len(dims)-1], width)
	}
	mid = out[0].Reshape(shape(midDim)...)
	if extra != 0 {
		gateLogit = out[1].Reshape(shape(1)...)
	}
	return mid, gateLogit
}

var sharedExpertKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_shared_expert",
	Inputs:  []string{"x", "gate", "gate_scales", "up", "up_scales", "sgate", "sgate_scales"},
	Outputs: []string{"mid", "logit"},
	Metal: mlx.KernelSource{Header: mxfp8RowsCore, Source: `
constexpr uint Words = Inputs / 4;
constexpr uint Blocks = Inputs / 32;
constexpr uint Lanes = Rows == 1 ? 32 : 16;
constexpr uint Pairs = PairsPerSIMD / (32 / Lanes);
constexpr uint PairGroups = Mid / (PairsPerSIMD * Simdgroups);
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint tg = threadgroup_position_in_grid.x;
if (tg == PairGroups) {
    // One SIMD group computes the shared gate's single output.
    if (sg != 0) {
        return;
    }
    projection_row gateRow[1] = {{sgate, sgate_scales}};
    float acc[Rows][1] = {};
    project_rows<Rows, Inputs, 1>(x, lane, gateRow, acc);
#pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        if (lane == 0) {
            logit[r] = T(acc[r][0]);
        }
    }
    return;
}
uint first = (tg * Simdgroups + sg) * PairsPerSIMD + (lane / Lanes) * Pairs;
projection_row weights[2 * Pairs];
#pragma unroll
for (uint p = 0; p < Pairs; ++p) {
    size_t n = min(first + p, uint(Mid - 1));
    weights[2 * p] = {gate + n * Words, gate_scales + n * Blocks};
    weights[2 * p + 1] = {up + n * Words, up_scales + n * Blocks};
}
float acc[Rows][2 * Pairs] = {};
project_rows<Rows, Inputs, 2 * Pairs>(x, lane, weights, acc);
#pragma unroll
for (uint r = 0; r < Rows; ++r) {
#pragma unroll
    for (uint p = 0; p < Pairs; ++p) {
        float g = acc[r][2 * p];
        float u = acc[r][2 * p + 1];
        if (lane % Lanes == 0 && first + p < Mid) {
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
