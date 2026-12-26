package dflash

// Exact fusions of the DFlash2 draft forward's small dispatches.
// normRope folds the per-head RMSNorm, the transpose and the RoPE
// rotation of a query or key projection into one launch (the stock path spends
// one rms dispatch, one rope dispatch, and on the key slice a contiguous copy
// besides); convAddNorm folds the dynamic convolution's second
// half, the residual add and the next sublayer's RMSNorm into one launch that
// emits both the summed residual and the normalized input. Both replicate
// MLX's fast::rms_norm, binary add and fast::rope arithmetic op for op,
// including each BF16 rounding boundary, so the draft's outputs stay
// bit-identical.

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// normRopeSource indexes x [B, T, H, D] through its strides, so
// a key slice of the fused K/V projection binds without a copy. One
// threadgroup of D/4 threads handles one (batch, row, head) triple: each
// thread sums four squares in order, the simd group reduces, and the normed
// value is rounded to BF16 exactly where the stock kernel's output would be,
// before the rotation.
const normRopeSource = `
const int64_t row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_threadgroup;
const uint b = uint(row / int64_t(H * T));
const int64_t rem = row % int64_t(H * T);
const uint t = uint(rem / H), h = uint(rem % H);
const int64_t base = int64_t(b) * x_strides[0] + int64_t(t) * x_strides[1] + int64_t(h) * x_strides[2];
const float eps = as_type<float>(EpsBits);
float v[PerThread], acc = 0.0f;
for (uint j = 0; j < PerThread; ++j) {
    v[j] = float(x[base + int64_t(lane * PerThread + j) * x_strides[3]]);
    acc += v[j] * v[j];
}
acc = simd_sum(acc);
const float inv = metal::precise::rsqrt(acc / float(D) + eps);
float n[PerThread], partner[PerThread];
for (uint j = 0; j < PerThread; ++j) {
    const uint i = lane * PerThread + j;
    const uint p = i < D / 2 ? i + D / 2 : i - D / 2;
    n[j] = float(weight[i] * bfloat16_t(v[j] * inv));
    partner[j] = float(weight[p] * bfloat16_t(float(x[base + int64_t(p) * x_strides[3]]) * inv));
}
const float log2base = as_type<float>(Log2BaseBits);
const uint pos = uint(positions[b]) + t;
const int64_t out = (int64_t(b * H + h) * T + t) * D;
for (uint j = 0; j < PerThread; ++j) {
    const uint i = lane * PerThread + j;
    const uint p = i < D / 2 ? i : i - D / 2;
    const float d = float(p) / float(D / 2);
    const float theta = float(pos) * metal::precise::exp2(-d * log2base);
    const float cos = metal::fast::cos(theta), sin = metal::fast::sin(theta);
    const float r = i < D / 2 ? n[j] * cos - partner[j] * sin : partner[j] * sin + n[j] * cos;
    y[out + i] = bfloat16_t(r);
}
`

var normRopeKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "dflash_norm_rope",
	Inputs:  []string{"x", "weight", "positions"},
	Outputs: []string{"y"},
	Strided: true,
	Metal:   mlx.KernelSource{Source: normRopeSource},
})

// normRope fuses the per-head RMSNorm (over headDim, MLX's fast
// rms_norm arithmetic) and the split-half RoPE of a [B, T, H, D] BF16
// projection into the transposed [B, H, T, D] layout the attention path
// consumes. positions is int32 [B], each row's starting position. It returns
// nil when the pattern does not match or Metal declines the launch.
func normRope(x, weight, positions *mlx.Array, heads, seqLen, headDim int, theta float32, interleaved bool, eps float32) *mlx.Array {
	const perThread = 4
	if !mlx.MetalIsAvailable() || x == nil || x.NumDims() != 4 || x.DType() != mlx.DTypeBFloat16 ||
		weight == nil || weight.NumDims() != 1 || weight.Size() != headDim || weight.DType() != mlx.DTypeBFloat16 ||
		positions == nil || positions.NumDims() != 1 || positions.DType() != mlx.DTypeInt32 || positions.Size() != x.Dim(0) ||
		interleaved || headDim != 128 {
		return nil
	}
	b, t, h := x.Dim(0), x.Dim(1), x.Dim(2)
	if t != seqLen || h != heads {
		return nil
	}
	out, ok := normRopeKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, positions},
		Ints: []mlx.KernelIntArg{
			{Name: "D", Value: headDim},
			{Name: "H", Value: heads},
			{Name: "T", Value: seqLen},
			{Name: "PerThread", Value: perThread},
			{Name: "EpsBits", Value: int(math.Float32bits(eps))},
			{Name: "Log2BaseBits", Value: int(math.Float32bits(float32(math.Log2(float64(theta)))))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "y", Shape: []int32{int32(b), int32(heads), int32(seqLen), int32(headDim)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{headDim / perThread, b * seqLen * heads, 1},
		ThreadGroup: [3]int{headDim / perThread, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

func equalDims(a, b *mlx.Array) bool {
	if a.NumDims() != b.NumDims() {
		return false
	}
	for i := range a.NumDims() {
		if a.Dim(i) != b.Dim(i) {
			return false
		}
	}
	return true
}

// convAddNormSource fuses a DFlash2 dynamic convolution's second
// half, the residual add and the next sublayer's RMSNorm. The convolution
// replicates the compiled convolve graph op for op: per output element the
// static and dynamic tap products of each offset are rounded to BF16 and
// added in the graph's order, with left padding of zero for the shifted
// offsets. Taps index the raw projection output [B, T, 2, Kernel, Width/Group]
// and base kernel [2, Kernel, Width] through their strides, with Half
// selecting the projection half.
const convAddNormSource = `
const int64_t row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup, sgl = thread_index_in_simdgroup;
const uint idx = lane * PerThread;
const int64_t t = row % T, b = row / T;
const float eps = as_type<float>(EpsBits);
threadgroup float local_sums[32];
threadgroup float local_inv[1];
float s[PerThread], acc = 0.0f;
for (uint j = 0; j < PerThread; ++j) {
    const uint ch = idx + j;
    const uint g = ch / Group, i = ch % Group;
    const int64_t in = (b * T + t) * Width + ch;
    const float v0 = float(h[in]);
    const float v1 = t >= 1 ? float(h[in - Width]) : 0.0f;
    bfloat16_t out = bfloat16_t(0.0f);
    for (uint o = 0; o < Kernel; ++o) {
        const float value = o == 0 ? v0 : v1;
        out = out + bfloat16_t(float(base[(Half * Kernel + o) * Width + ch]) * value);
        out = out + bfloat16_t(float(d[(b * T + t) * d_strides[1] + int64_t(Half) * d_strides[2] + int64_t(o) * d_strides[3] + int64_t(g) * d_strides[4]]) * value);
    }
    const bfloat16_t sum = x[in] + out;
    s[j] = float(sum);
    acc += s[j] * s[j];
}
acc = simd_sum(acc);
if (sg == 0) local_sums[sgl] = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgl == 0) local_sums[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const float total = simd_sum(local_sums[sgl]);
    if (sgl == 0) local_inv[0] = metal::precise::rsqrt(total / float(Width) + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = local_inv[0];
for (uint j = 0; j < PerThread; ++j) {
    const int64_t in = row * Width + idx + j;
    sum_out[in] = bfloat16_t(s[j]);
    normed[in] = weight[idx + j] * bfloat16_t(s[j] * inv);
}
`

var convAddNormKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "dflash_conv_add_norm",
	Inputs:  []string{"x", "h", "d", "base", "weight"},
	Outputs: []string{"sum_out", "normed"},
	Strided: true,
	Metal:   mlx.KernelSource{Source: convAddNormSource},
})

// convAddNorm fuses the dynamic convolution's second-half finish
// of hidden h (taps d, the base kernel and group from conv) with the residual add x + conv
// and the RMSNorm of the sum. h and x are contiguous [B, T, Width] BF16; d is
// the projection output [B, T, 2, Kernel, Width/Group]; base is [2, Kernel,
// Width]. It returns the summed residual and the normalized values, or nils
// when the pattern does not match or Metal declines the launch.
func convAddNorm(x, h, d *mlx.Array, conv *convolution, norm *nn.RMSNorm, eps float32) (sum, normed *mlx.Array) {
	const perThread = 4
	// One threadgroup of width/4 threads (up to 32 SIMD groups, the
	// local_sums[32] staging) must stay within Metal's 1024-thread limit.
	// Above 4096 MLX's rms_norm itself switches to a looped kernel whose
	// thread count is a per-device pipeline property the fusion cannot
	// mirror bit for bit, so wider drafts take the stock sequence.
	if !mlx.MetalIsAvailable() || x == nil || h == nil || x.NumDims() != 3 || !equalDims(x, h) ||
		x.DType() != mlx.DTypeBFloat16 || h.DType() != mlx.DTypeBFloat16 ||
		d == nil || d.NumDims() != 5 || d.Dim(0) != x.Dim(0) || d.Dim(1) != x.Dim(1) ||
		conv == nil || conv.Base == nil || conv.Base.NumDims() != 3 || conv.Base.DType() != mlx.DTypeBFloat16 ||
		conv.Kernel != 2 || conv.Group < 1 ||
		norm == nil || norm.Weight == nil || norm.Weight.NumDims() != 1 || norm.Weight.DType() != mlx.DTypeBFloat16 {
		return nil, nil
	}
	width, group, base, weight := x.Dim(2), conv.Group, conv.Base, norm.Weight
	if d.Dim(4) != width/group || base.Dim(2) != width || weight.Size() != width ||
		width%perThread != 0 || width/perThread%32 != 0 || width/perThread > 1024 {
		return nil, nil
	}
	rows := x.Dim(0) * x.Dim(1)
	out, ok := convAddNormKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, h, d, base, weight},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Group", Value: group},
			{Name: "Kernel", Value: conv.Kernel},
			{Name: "Half", Value: 1},
			{Name: "T", Value: x.Dim(1)},
			{Name: "PerThread", Value: perThread},
			{Name: "EpsBits", Value: int(math.Float32bits(eps))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "sum_out", Shape: []int32{int32(x.Dim(0)), int32(x.Dim(1)), int32(width)}, DType: mlx.DTypeBFloat16},
			{Name: "normed", Shape: []int32{int32(x.Dim(0)), int32(x.Dim(1)), int32(width)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{width / perThread, rows, 1},
		ThreadGroup: [3]int{width / perThread, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}
