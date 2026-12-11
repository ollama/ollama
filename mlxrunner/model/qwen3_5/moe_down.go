package qwen3_5

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// moeDownChannels is the number of output channels a threadgroup of the down
// kernel produces: the threadgroup's route groups load their row's activations
// once and share them across all eight channels, and the route sum takes
// topK x channels floats of threadgroup memory.
const moeDownChannels = 8

// MoEDownCombine finishes the routed experts: hidden [rows*topK, width] in
// BF16 (the gate/up kernel's output) times the down rows of each route's
// expert from an NVFP4 bank (packed [experts, out, width/8], E4M3 block
// scales [experts, out, width/16] and a global scale per expert), weighted by
// scores [rows, topK], summed over the routes of each row and added to
// shared [rows, out] gated by sigmoid(gate [rows, 1]). The result is
// [rows, out] in BF16, or nil when the Metal kernel cannot take the inputs.
//
// A threadgroup of one SIMD group per route serves a row and a block of
// channels: every group reduces its own route, then the first group sums the
// routes through threadgroup memory.
func MoEDownCombine(hidden, weight, scales, global, indices, scores, shared, gate *mlx.Array, topK int) *mlx.Array {
	bf16 := func(a *mlx.Array) bool { return a != nil && a.DType() == mlx.DTypeBFloat16 }
	if !mlx.MetalIsAvailable() || !bf16(hidden) || !bf16(scores) || !bf16(shared) || !bf16(gate) || topK < 1 || topK > 16 ||
		hidden.NumDims() != 2 || indices.NumDims() < 2 || indices.DType() != mlx.DTypeUint32 || global == nil ||
		global.DType() != mlx.DTypeFloat32 || weight.NumDims() != 3 || scales.NumDims() != 3 ||
		weight.DType() != mlx.DTypeUint32 || scales.DType() != mlx.DTypeUint8 || weight.Dim(0) != scales.Dim(0) ||
		weight.Dim(1) != scales.Dim(1) || global.Size() != weight.Dim(0) {
		return nil
	}
	routes, width, out := hidden.Dim(0), hidden.Dim(1), weight.Dim(1)
	rows := indices.Size() / topK
	if routes != rows*topK || width%512 != 0 || width > 8192 ||
		weight.Dim(2) != width/8 || scales.Dim(2) != width/16 || scores.Size() != rows*topK ||
		shared.Size() != rows*out || gate.Size() != rows || out%moeDownChannels != 0 {
		return nil
	}
	outs, ok := moeDownKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{hidden, weight, scales, global, indices, scores, shared, gate},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Out", Value: out},
			{Name: "TopK", Value: topK},
			{Name: "Channels", Value: moeDownChannels},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: kernelTailShape(shared, out), DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{out / moeDownChannels * topK * 32, rows, 1},
		ThreadGroup: [3]int{topK * 32, 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}

var moeDownKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen3_5_moe_down",
	Inputs:  []string{"hidden", "weight", "scales", "global", "indices", "scores", "shared", "gate"},
	Outputs: []string{"out"},
	Metal:   mlx.KernelSource{Header: nvfp4DecodeMetal, Source: moeDownSource(moeDownChannels)},
})

// moeDownSource writes the down kernel's body for channels output channels
// per threadgroup. Lane l covers the hidden values [16 l, 16 l + 16) of each
// 512-wide block of the SIMD group's route, one scale block per channel.
func moeDownSource(channels int) string {
	var b strings.Builder
	fmt.Fprintf(&b, `
uint lane = thread_index_in_simdgroup, route = simdgroup_index_in_threadgroup;
uint row = threadgroup_position_in_grid.y;
uint first = threadgroup_position_in_grid.x * %d;
threadgroup float routed[TopK][%d];
uint expert = uint(indices[row * TopK + route]);
const device uint* h = (const device uint*)hidden + size_t(row * TopK + route) * (Width / 2);
const device uint* w = weight + size_t(expert) * Out * (Width / 8);
const device uchar* s = scales + size_t(expert) * Out * (Width / 16);
float score = float(scores[row * TopK + route]) * global[expert] * nvfp4_global_unit;
float partial[%d] = {};
for (uint base = 0; base < Width; base += 512) {
    uint4 low = *(const device uint4*)(h + base / 2 + lane * 8);
    uint4 high = *(const device uint4*)(h + base / 2 + lane * 8 + 4);
    float4 xa = float4(bf16_low(low.x), bf16_high(low.x), bf16_low(low.y), bf16_high(low.y));
    float4 xb = float4(bf16_low(low.z), bf16_high(low.z), bf16_low(low.w), bf16_high(low.w));
    float4 xc = float4(bf16_low(high.x), bf16_high(high.x), bf16_low(high.y), bf16_high(high.y));
    float4 xd = float4(bf16_low(high.z), bf16_high(high.z), bf16_low(high.w), bf16_high(high.w));
`, channels, channels, channels)
	for c := range channels {
		fmt.Fprintf(&b, `    {
        uint2 wv = *(const device uint2*)(w + (first + %d) * (Width / 8) + base / 8 + lane * 2);
        partial[%d] += e4m3(s[(first + %d) * (Width / 16) + base / 16 + lane]) * (dot8(xa, xb, wv.x) + dot8(xc, xd, wv.y));
    }
`, c, c, c)
	}
	b.WriteString("}\n")
	for c := range channels {
		fmt.Fprintf(&b, `{
    float total = simd_sum(partial[%d]);
    if (lane == %d) {
        routed[route][%d] = score * total;
    }
}
`, c, c, c)
	}
	b.WriteString(`
threadgroup_barrier(mem_flags::mem_threadgroup);
if (route == 0 && lane < Channels) {
    float v = 0.0f;
    for (uint k = 0; k < TopK; ++k) {
        v += routed[k][lane];
    }
    v += float(shared[size_t(row) * Out + first + lane]) / (1.0f + metal::precise::exp(-float(gate[row])));
    out[size_t(row) * Out + first + lane] = T(v);
}
`)
	return b.String()
}
