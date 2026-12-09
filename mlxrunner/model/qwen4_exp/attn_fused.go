package qwen4_exp

import (
	"os"

	"github.com/ollama/ollama/mlx"
)

// Fused full-attention pointwise stages for decode-sized forwards. The graph
// runs the q and k RMSNorms and partial RoPEs as about a dozen launches each
// (norm, transposes, slices, negate, concatenates, multiplies, add) and the
// sigmoid output gate as a copy, a sigmoid and a multiply. qwen4_qk_norm_rope
// produces the rotated q and k in their attention layout in one launch, and
// qwen4_attn_gate the gated attention output in another, both in the graph's
// bf16 arithmetic.

func attnFuseOff() bool { return os.Getenv("QWEN_NOATTNFUSE") != "" || mxfp8NoFast() }

const attnFusedMaxRows = 8

var qkNormRopeKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_qk_norm_rope",
	Inputs:  []string{"qg", "kp", "qnw", "knw", "cos", "sin", "eps"},
	Outputs: []string{"q", "k"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: `
// One SIMD group per (head, token) row of q then k; lane l holds dims
// 8l..8l+7 of the HD = 256 head.
uint lane = thread_index_in_simdgroup;
uint g = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
if (g >= uint((NH + NKV) * L)) return;
bool isq = g < uint(NH * L);
uint gg = isq ? g : g - NH * L;
uint h = gg / L, t = gg % L;
const device bfloat16_t* src = isq ? qg + (t * NH + h) * 2 * HD : kp + (t * NKV + h) * HD;
const device bfloat16_t* w = isq ? qnw : knw;
device bfloat16_t* dst = (isq ? q : k) + (h * L + t) * HD;
float x[8];
float ss = 0;
for (uint i = 0; i < 8; i++) {
  x[i] = float(src[lane * 8 + i]);
  ss += x[i] * x[i];
}
ss = simd_sum(ss);
float inv = metal::precise::rsqrt(ss / float(HD) + eps[0]);
float n[8];
for (uint i = 0; i < 8; i++) {
  n[i] = float(bfloat16_t(float(bfloat16_t(x[i] * inv)) * float(w[lane * 8 + i])));
}
constexpr uint HALF = RD / 2;
constexpr uint SH = HALF / 8;
bool low = lane * 8 < HALF;
ushort src_lane = low ? ushort(min(lane + SH, 31u)) : ushort(lane >= SH ? lane - SH : 0);
for (uint i = 0; i < 8; i++) {
  float p = simd_shuffle(n[i], src_lane);
  uint d = lane * 8 + i;
  float o = n[i];
  if (d < RD) {
    float rot = low ? -p : p;
    float c = float(cos[t * RD + d]), s = float(sin[t * RD + d]);
    o = float(bfloat16_t(float(bfloat16_t(n[i] * c)) + float(bfloat16_t(rot * s))));
  }
  dst[d] = bfloat16_t(o);
}
`},
})

var attnGateKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_attn_gate",
	Inputs:  []string{"attn", "qg"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: `
uint i = thread_position_in_grid.x;
if (i >= uint(L * NH * HD)) return;
uint d = i % HD, h = (i / HD) % NH, t = i / (HD * NH);
float a = float(attn[(h * L + t) * HD + d]);
float gt = float(sigmoid_bf16(float(qg[(t * NH + h) * 2 * HD + HD + d])));
out[i] = bfloat16_t(a * gt);
`},
})

// qkNormRope returns q [1, NH, L, HD] and k [1, NKV, L, HD], normed and
// rotated, from the q/gate projection qg [1, L, NH*2*HD] and the k
// projection kp [1, L, NKV*HD]; nils when the shapes do not apply.
func (a *fullAttention) qkNormRope(qg, kp, cos, sin *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	nh, nkv, hd, rd := int(cfg.NumAttentionHeads), int(cfg.NumKeyValueHeads), int(cfg.HeadDim), int(cfg.RopeDim)
	L := qg.Dim(1)
	if attnFuseOff() || qg.Dim(0) != 1 || L > attnFusedMaxRows || hd != 256 || rd%16 != 0 || rd > hd ||
		qg.DType() != mlx.DTypeBFloat16 || kp.DType() != mlx.DTypeBFloat16 || cos.DType() != mlx.DTypeBFloat16 ||
		sin.DType() != mlx.DTypeBFloat16 || cos.Size() != L*rd || sin.Size() != L*rd || a.AttnEps == nil ||
		a.QNorm.Weight.DType() != mlx.DTypeBFloat16 || a.KNorm.Weight.DType() != mlx.DTypeBFloat16 ||
		qg.Size() != L*nh*2*hd || kp.Size() != L*nkv*hd {
		return nil, nil
	}
	rows := (nh + nkv) * L
	const sgs = 4
	outs, ok := qkNormRopeKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{qg, kp, a.QNorm.Weight, a.KNorm.Weight, cos, sin, a.AttnEps},
		Ints: []mlx.KernelIntArg{
			{Name: "NH", Value: nh}, {Name: "NKV", Value: nkv}, {Name: "HD", Value: hd}, {Name: "RD", Value: rd}, {Name: "L", Value: L},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "q", Shape: []int32{1, int32(nh), int32(L), int32(hd)}, DType: mlx.DTypeBFloat16},
			{Name: "k", Shape: []int32{1, int32(nkv), int32(L), int32(hd)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{(rows + sgs - 1) / sgs * 32 * sgs, 1, 1},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return outs[0], outs[1]
}

// attnGate returns attention output attn [1, NH, L, HD] gated by
// sigmoid(gate) from qg, as [1, L, NH*HD]; nil when it does not apply.
func attnGate(attn, qg *mlx.Array, cfg *Config) *mlx.Array {
	nh, hd := int(cfg.NumAttentionHeads), int(cfg.HeadDim)
	L := qg.Dim(1)
	if attn.DType() != mlx.DTypeBFloat16 || attn.Size() != L*nh*hd || attn.Dim(1) != nh {
		return nil
	}
	n := L * nh * hd
	outs, ok := attnGateKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{attn, qg},
		Ints:        []mlx.KernelIntArg{{Name: "NH", Value: nh}, {Name: "HD", Value: hd}, {Name: "L", Value: L}},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: []int32{1, int32(L), int32(nh * hd)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{(n + 255) / 256 * 256, 1, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}
