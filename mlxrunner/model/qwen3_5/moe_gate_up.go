package qwen3_5

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/mlx"
)

const (
	// moeGateUpPairs is the number of gate/up channel pairs a SIMD group of
	// the gate/up kernel serves.
	moeGateUpPairs = 1
	// moeGateUpSimdgroups is the number of SIMD groups, each serving its own
	// channel pairs, in a threadgroup of the gate/up kernel: two groups share
	// one 64-thread threadgroup, halving the launch's threadgroup count
	// while each lane keeps its own group's per-pair accumulators.
	moeGateUpSimdgroups = 2
)

// MoEGateUpSwiGLU multiplies the x rows in BF16 by the gate and up rows of
// the experts that indices select from an NVFP4 bank (packed [experts, 2*mid,
// hidden/8], E4M3 block scales [experts, 2*mid, hidden/16] and a global scale
// per expert), finishing each channel with silu(gate) * up. Both kernels read
// their rows flat — every dimension but the last of x is the row count, and
// indices' is the row count over topK — so the activations arrive as the
// caller holds them. The result is [rows*topK, mid] in BF16, or nil when the
// Metal kernel cannot take the inputs.
func MoEGateUpSwiGLU(x, weight, scales, global, indices *mlx.Array, topK int) *mlx.Array {
	if !mlx.MetalIsAvailable() || topK < 1 || x.NumDims() < 2 || x.DType() != mlx.DTypeBFloat16 || indices.NumDims() < 2 ||
		indices.DType() != mlx.DTypeUint32 || global == nil || global.DType() != mlx.DTypeFloat32 ||
		indices.Dim(indices.NumDims()-1) != topK || weight.NumDims() != 3 || scales.NumDims() != 3 ||
		weight.DType() != mlx.DTypeUint32 || scales.DType() != mlx.DTypeUint8 || weight.Dim(0) != scales.Dim(0) ||
		global.Size() != weight.Dim(0) {
		return nil
	}
	rows := x.Size() / x.Dim(x.NumDims()-1)
	hidden := x.Dim(x.NumDims() - 1)
	if rows != indices.Size()/topK || hidden%512 != 0 || hidden > 8192 || weight.Dim(1)%2 != 0 || scales.Dim(1) != weight.Dim(1) ||
		weight.Dim(2) != hidden/8 || scales.Dim(2) != hidden/16 || rows*topK > 1<<20 {
		return nil
	}
	mid := weight.Dim(1) / 2
	// The down kernel is this output's only consumer; a width it declines
	// would launch this one for nothing.
	if mid%512 != 0 || mid > 8192 {
		return nil
	}
	if mid%(moeGateUpPairs*moeGateUpSimdgroups) != 0 {
		return nil
	}
	routes := rows * topK
	out, ok := moeGateUpKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, global, indices},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Hidden", Value: hidden},
			{Name: "Mid", Value: mid},
			{Name: "TopK", Value: topK},
			{Name: "Simdgroups", Value: moeGateUpSimdgroups},
		},
		Outputs:     []mlx.KernelOutput{{Name: "hidden", Shape: []int32{int32(routes), int32(mid)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{mid / moeGateUpPairs * 32, routes, 1},
		ThreadGroup: [3]int{32 * moeGateUpSimdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var moeGateUpKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_moe_gate_up",
	Inputs:  []string{"x", "weight", "scales", "global", "indices"},
	Outputs: []string{"hidden"},
	Metal:   mlx.KernelSource{Header: nvfp4DecodeMetal, Source: moeGateUpSource(moeGateUpPairs)},
})

// moeGateUpSource writes the gate/up kernel's body for pairs channel pairs
// per SIMD group. Lane l covers the hidden values [16 l, 16 l + 16) of every
// 512-wide step, one scale block per channel and step, so the body loads two
// code words and a scale byte per channel row. It stays a small loop on
// purpose: a long straight line of inlined products outruns the compiler's
// register allocation and runs orders of magnitude slower.
func moeGateUpSource(pairs int) string {
	var b strings.Builder
	fmt.Fprintf(&b, `
uint lane = thread_index_in_simdgroup;
uint route = threadgroup_position_in_grid.y;
uint first = (threadgroup_position_in_grid.x * Simdgroups + simdgroup_index_in_threadgroup) * %d;
uint expert = uint(indices[route]);
const device uint* w = weight + size_t(expert) * (2 * Mid) * (Hidden / 8);
const device uchar* s = scales + size_t(expert) * (2 * Mid) * (Hidden / 16);
const device uint* xin = (const device uint*)x + size_t(route / TopK) * (Hidden / 2);
float outer = global[expert] * nvfp4_global_unit;
float scale;
`, pairs)
	for c := range pairs {
		fmt.Fprintf(&b, "float gate%d = 0.0f, up%d = 0.0f;\n", c, c)
	}
	b.WriteString(`
for (uint step = 0; step < Hidden / 512; ++step) {
    uint4 low = *(const device uint4*)(xin + step * 256 + lane * 8);
    uint4 high = *(const device uint4*)(xin + step * 256 + lane * 8 + 4);
    float4 xa = float4(bf16_low(low.x), bf16_high(low.x), bf16_low(low.y), bf16_high(low.y));
    float4 xb = float4(bf16_low(low.z), bf16_high(low.z), bf16_low(low.w), bf16_high(low.w));
    float4 xc = float4(bf16_low(high.x), bf16_high(high.x), bf16_low(high.y), bf16_high(high.y));
    float4 xd = float4(bf16_low(high.z), bf16_high(high.z), bf16_low(high.w), bf16_high(high.w));
`)
	for _, part := range []struct{ sum, offset string }{{"gate", "first"}, {"up", "Mid + first"}} {
		for c := range pairs {
			fmt.Fprintf(&b, `    {
        uint2 wv = *(const device uint2*)(w + (%s + %d) * (Hidden / 8) + step * 64 + lane * 2);
        scale = e4m3(s[(%s + %d) * (Hidden / 16) + step * 32 + lane]);
        %s%d += scale * (dot8(xa, xb, wv.x) + dot8(xc, xd, wv.y));
    }
`, part.offset, c, part.offset, c, part.sum, c)
		}
	}
	b.WriteString("}\n")
	for c := range pairs {
		fmt.Fprintf(&b, "{ float g = outer * simd_sum(gate%d), u = outer * simd_sum(up%d); if (lane == %d) hidden[size_t(route) * Mid + first + %d] = T(g / (1.0f + metal::precise::exp(-g)) * u); }\n", c, c, c, c)
	}
	return b.String()
}
