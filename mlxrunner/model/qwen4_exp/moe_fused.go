package qwen4_exp

import (
	"os"

	"github.com/ollama/ollama/mlx"
)

// Fused routed-expert kernels for decode-sized batches with NVFP4 experts
// (e2m1 values, e4m3 scales per 16, a float global scale per expert):
//
//	moeGateUp:   hidden[m,k] = SwiGLU(gate_e(x_m), up_e(x_m)), e = ids[m,k]
//	moeDownComb: out[m] = residual + 2*sigmoid(inj/count) *
//	             (sum_k score*down_e(hidden[m,k]) + shared*sigmoid(gate))
//
// replace GatherQMM, SwiGLU, GatherQMM and the combine kernel: four dependent
// launches become two. The arithmetic follows MLX's: each projection row is
// accumulated in float, scaled by global/(448*6), and rounded to the
// activation dtype where MLX materializes it.

func moeFuseOff() bool {
	return fuseNoCombine || os.Getenv("QWEN_NOMOEFUSE") != ""
}

const fp4Decode = e4m3Decode + `
// 8 e2m1 values of one word, each at 2^-14 of its size (half's exponent bias
// less e2m1's), into wv.
inline void e2m1x8(uint a, thread float* wv) {
  for (uint h = 0; h < 4; h++) {
    uint b = (a >> (8 * h)) & 0xFFu;
    uint t = (b & 0xFu) | ((b & 0xF0u) << 12);
    half2 v = as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9));
    wv[2 * h] = float(v.x);
    wv[2 * h + 1] = float(v.y);
  }
}
// e4m3 scale byte, at 2^-8 of its size.
inline float e4m3s(uchar b) {
  return float(as_type<half>(ushort(((uint(b) & 0x80u) << 8) | ((uint(b) & 0x7Fu) << 7))));
}
`

var moeGateUpKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_moe_gate_up",
	Inputs:  []string{"x", "ids", "w", "s", "gs", "sw", "ss"},
	Outputs: []string{"hid"},
	Metal: mlx.KernelSource{Header: fp4Decode, Source: `
// x [M, H], ids [M, K], w [E, 2I, H/8], s [E, 2I, H/16], gs [E].
// hid [M, K, I] = SwiGLU(gate row j, up row I+j).
constexpr uint HW = H / 8;
constexpr uint HG = H / 16;
uint lane = thread_index_in_simdgroup;
constexpr uint KP = K + SH;
uint pair = threadgroup_position_in_grid.z;
uint m = pair / KP, k = pair % KP;
uint j0 = (threadgroup_position_in_grid.y * SGS + simdgroup_index_in_threadgroup) * RPS;
if (SH && k == K) {
  // The shared expert: MXFP8 [2I, H], gate rows then up rows.
  constexpr uint HB = H / 4, SG32 = H / 32;
  const device bfloat16_t* xp = x + m * H;
  float g[RPS], u[RPS];
  for (uint r = 0; r < RPS; r++) { g[r] = 0; u[r] = 0; }
  for (uint c = lane * 2; c < HB; c += 64) {
    float xv[8];
    for (uint i = 0; i < 8; i++) xv[i] = float(xp[c * 4 + i]);
    for (uint r = 0; r < RPS; r++) {
      uint jg = j0 + r, ju = I + j0 + r;
      float wv[8];
      e4m3x8(*(const device uint2*)(sw + jg * HB + c), wv);
      float d = 0;
      for (uint i = 0; i < 8; i++) d += xv[i] * wv[i];
      g[r] += e8m0x256(ss[jg * SG32 + c / 8]) * d;
      e4m3x8(*(const device uint2*)(sw + ju * HB + c), wv);
      d = 0;
      for (uint i = 0; i < 8; i++) d += xv[i] * wv[i];
      u[r] += e8m0x256(ss[ju * SG32 + c / 8]) * d;
    }
  }
  for (uint r = 0; r < RPS; r++) {
    float gv = float(bfloat16_t(simd_sum(g[r])));
    float uv = float(bfloat16_t(simd_sum(u[r])));
    if (lane == 0) hid[pair * I + j0 + r] = bfloat16_t(float(silu_bf16(gv)) * uv);
  }
  return;
}
uint e = ids[m * K + k];
const device uint* we = w + size_t(e) * (2 * I) * HW;
const device uchar* se = s + size_t(e) * (2 * I) * HG;
const device bfloat16_t* xp = x + m * H;
float g[RPS], u[RPS];
for (uint r = 0; r < RPS; r++) { g[r] = 0; u[r] = 0; }
for (uint c = lane; c < HW; c += 32) {
  float xv[8];
  for (uint i = 0; i < 8; i++) xv[i] = float(xp[c * 8 + i]);
  for (uint r = 0; r < RPS; r++) {
    uint jg = j0 + r, ju = I + j0 + r;
    float wv[8];
    e2m1x8(we[jg * HW + c], wv);
    float d = 0;
    for (uint i = 0; i < 8; i++) d += xv[i] * wv[i];
    g[r] += e4m3s(se[jg * HG + c / 2]) * d;
    e2m1x8(we[ju * HW + c], wv);
    d = 0;
    for (uint i = 0; i < 8; i++) d += xv[i] * wv[i];
    u[r] += e4m3s(se[ju * HG + c / 2]) * d;
  }
}
float sc = gs[e] * (16384.0f * 256.0f / (448.0f * 6.0f));
for (uint r = 0; r < RPS; r++) {
  float gv = float(bfloat16_t(simd_sum(g[r]) * sc));
  float uv = float(bfloat16_t(simd_sum(u[r]) * sc));
  if (lane == 0) {
    hid[pair * I + j0 + r] = bfloat16_t(float(silu_bf16(gv)) * uv);
  }
}
`},
})

var moeDownCombKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_moe_down_combine",
	Inputs:  []string{"hid", "ids", "w", "s", "gs", "scores", "residual", "shared", "glog", "inj", "count", "dw", "ds"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: fp4Decode, Source: `
// hid [M, K, I], w [E, H, I/8], s [E, H, I/16]; out [M, S*H].
constexpr uint IW = I / 8;
constexpr uint IG = I / 16;
constexpr uint KP = K + SH;
uint lane = thread_index_in_simdgroup;
uint m = threadgroup_position_in_grid.z;
uint d0 = (threadgroup_position_in_grid.y * SGS + simdgroup_index_in_threadgroup) * RPS;
float moe[RPS], shv[RPS];
for (uint r = 0; r < RPS; r++) { moe[r] = 0; shv[r] = 0; }
if (SH) {
  // The shared expert's MXFP8 down projection [H, I].
  constexpr uint IB = I / 4, IS = I / 32;
  const device bfloat16_t* hp = hid + (m * KP + K) * I;
  float acc[RPS];
  for (uint r = 0; r < RPS; r++) acc[r] = 0;
  for (uint c = lane * 2; c < IB; c += 64) {
    float hv[8];
    for (uint i = 0; i < 8; i++) hv[i] = float(hp[c * 4 + i]);
    for (uint r = 0; r < RPS; r++) {
      float wv[8];
      e4m3x8(*(const device uint2*)(dw + (d0 + r) * IB + c), wv);
      float dd = 0;
      for (uint i = 0; i < 8; i++) dd += hv[i] * wv[i];
      acc[r] += e8m0x256(ds[(d0 + r) * IS + c / 8]) * dd;
    }
  }
  for (uint r = 0; r < RPS; r++) shv[r] = float(bfloat16_t(simd_sum(acc[r])));
}
for (uint k = 0; k < K; k++) {
  uint e = ids[m * K + k];
  const device uint* we = w + size_t(e) * H * IW;
  const device uchar* se = s + size_t(e) * H * IG;
  const device bfloat16_t* hp = hid + (m * KP + k) * I;
  float acc[RPS];
  for (uint r = 0; r < RPS; r++) acc[r] = 0;
  for (uint c = lane; c < IW; c += 32) {
    float hv[8];
    for (uint i = 0; i < 8; i++) hv[i] = float(hp[c * 8 + i]);
    for (uint r = 0; r < RPS; r++) {
      float wv[8];
      e2m1x8(we[(d0 + r) * IW + c], wv);
      float dd = 0;
      for (uint i = 0; i < 8; i++) dd += hv[i] * wv[i];
      acc[r] += e4m3s(se[(d0 + r) * IG + c / 2]) * dd;
    }
  }
  float sc = gs[e] * (16384.0f * 256.0f / (448.0f * 6.0f));
  float score = float(scores[m * K + k]);
  for (uint r = 0; r < RPS; r++) {
    float dn = float(bfloat16_t(simd_sum(acc[r]) * sc));
    moe[r] += float(bfloat16_t(dn * score));
  }
}
if (lane != 0) return;
float c = float(count[0]);
bfloat16_t gt = sigmoid_bf16(float(glog[m * GStride + GOff]));
for (uint r = 0; r < RPS; r++) {
  uint d = d0 + r;
  float shd = SH ? shv[r] : float(shared[m * H + d]);
  float branch = float(bfloat16_t(float(bfloat16_t(moe[r])) + float(bfloat16_t(shd * float(gt)))));
  for (uint st = 0; st < S; st++) {
    bfloat16_t q = bfloat16_t(float(inj[m * IStride + IOff + st]) / c);
    bfloat16_t wgt = bfloat16_t(float(sigmoid_bf16(float(q))) * 2.0f);
    uint o = (m * S + st) * H + d;
    out[o] = bfloat16_t(float(residual[o]) + float(bfloat16_t(float(wgt) * branch)));
  }
}
`},
})

// fusedExperts returns the MLP branch output with its inject applied, or nil
// when the experts are not NVFP4 with per-expert global scales.
// sharedMXFP8 returns the shared expert's packed gate/up and down MXFP8
// weights when both run the fast kernel's format, for the fused kernels to
// compute it as one more expert.
func (m *sparseMoE) sharedMXFP8(inter, h int) (gu, dn *fastMXFP8) {
	if os.Getenv("QWEN_NOSHAREDFUSE") != "" {
		return nil, nil
	}
	g, ok1 := m.SharedPacked.(*fastMXFP8)
	d, ok2 := m.Shared.DownProj.(*fastMXFP8)
	if !ok1 || !ok2 || g.Weight.Dim(0) != 2*inter || g.Weight.Dim(1)*4 != h || d.Weight.Dim(0) != h || d.Weight.Dim(1)*4 != inter {
		return nil, nil
	}
	return g, d
}

func (m *sparseMoE) fusedExperts(x, ids, scores, shared, logits *mlx.Array, gOff int, residual, inj *mlx.Array, iOff int, count *mlx.Array, n, k, h, streams int) *mlx.Array {
	gu, dn := m.GateUp, m.Down
	if moeFuseOff() || gu.Mode != "nvfp4" || dn.Mode != "nvfp4" || gu.Bits != 4 || dn.Bits != 4 ||
		gu.GroupSize != 16 || dn.GroupSize != 16 || gu.GlobalScale == nil || dn.GlobalScale == nil ||
		gu.Biases != nil || dn.Biases != nil || gu.Weight.NumDims() != 3 || dn.Weight.NumDims() != 3 ||
		gu.GlobalScale.Size() != gu.Weight.Dim(0) || dn.GlobalScale.Size() != dn.Weight.Dim(0) ||
		gu.GlobalScale.DType() != mlx.DTypeFloat32 || dn.GlobalScale.DType() != mlx.DTypeFloat32 {
		return nil
	}
	inter := gu.Weight.Dim(1) / 2
	if gu.Weight.Dim(2)*8 != h || dn.Weight.Dim(1) != h || dn.Weight.Dim(2)*8 != inter || h%256 != 0 || inter%64 != 0 {
		return nil
	}
	const sgs, rps = 4, 2
	sgu, sdn := m.sharedMXFP8(inter, h)
	sh := 0
	sw, ss, dw, ds := gu.Scales, gu.Scales, gu.Scales, gu.Scales // unused placeholders
	if sgu != nil && shared == nil {
		sh = 1
		sw, ss, dw, ds = sgu.Weight, sgu.Scales, sdn.Weight, sdn.Scales
		shared = scores
	}
	if shared == nil {
		return nil
	}
	hid, ok := moeGateUpKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, ids, gu.Weight, gu.Scales, gu.GlobalScale, sw, ss},
		Ints: []mlx.KernelIntArg{
			{Name: "H", Value: h}, {Name: "I", Value: inter}, {Name: "K", Value: k},
			{Name: "SGS", Value: sgs}, {Name: "RPS", Value: rps}, {Name: "SH", Value: sh},
		},
		Outputs:     []mlx.KernelOutput{{Name: "hid", Shape: []int32{int32(n), int32(k + sh), int32(inter)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{32 * sgs, inter / (sgs * rps), n * (k + sh)},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		return nil
	}
	out, ok := moeDownCombKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{hid[0], ids, dn.Weight, dn.Scales, dn.GlobalScale, scores, residual, shared, logits, inj, as1(count), dw, ds},
		Ints: []mlx.KernelIntArg{
			{Name: "H", Value: h}, {Name: "I", Value: inter}, {Name: "K", Value: k}, {Name: "S", Value: streams},
			{Name: "SGS", Value: sgs}, {Name: "RPS", Value: rps}, {Name: "SH", Value: sh},
			{Name: "GStride", Value: logits.Dim(logits.NumDims() - 1)}, {Name: "GOff", Value: gOff},
			{Name: "IStride", Value: inj.Dim(inj.NumDims() - 1)}, {Name: "IOff", Value: iOff},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: dims32(residual), DType: residual.DType()}},
		Grid:        [3]int{32 * sgs, h / (sgs * rps), n},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}
