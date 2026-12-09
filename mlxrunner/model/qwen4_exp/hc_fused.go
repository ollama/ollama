package qwen4_exp

import (
	"os"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Fused hyper-connection prepare for decode-sized batches. The graph is
//
//	normed = streamRMSNorm(residual)            [M, S*H]
//	packed = normed @ [mixDown; inject]^T       [M, D+S]
//	hidden = SiLU(packed[:, :D] / count)        [M, D]
//	mix    = hidden @ mixUp^T                   [M, S*H]
//	branch = sum_s normed[s]*sigmoid(mix[s]) / count
//
// five dependent launches. hcPrepA does the norm and the packed matvec in one
// pass: it accumulates each stream's raw dot product and sum of squares, and
// applies the stream's inverse RMS at the end. hcPrepB applies the SiLU as it
// loads its input, and each simdgroup computes the S mix rows of one hidden
// index, so the stream mix is its epilogue. Both read mxfp8 weights with the
// e4m3 decode of mxfp8_qmv.go.

// hcPrepMaxRows is where the fused prepare stops winning: past it the
// graph's MLX matmuls reuse weights across rows better.
const hcPrepMaxRows = 3

func hcFuseOff() bool {
	return fuseNoMix || os.Getenv("QWEN_NOHCPREP") != "" || mxfp8NoFast()
}

const e4m3Decode = `
// MLX's Sigmoid on bf16, where every step rounds to bf16.
inline bfloat16_t sigmoid_bf16(float q) {
  float e = float(bfloat16_t(metal::exp(metal::abs(float(bfloat16_t(q))))));
  float s = float(bfloat16_t(1.0f + e));
  float y = float(bfloat16_t(1.0f / s));
  return q < 0 ? bfloat16_t(y) : bfloat16_t(1.0f - y);
}
// MLX's SiLU on bf16: x * sigmoid(x), each rounded.
inline bfloat16_t silu_bf16(float q) {
  return bfloat16_t(q * float(sigmoid_bf16(q)));
}
inline void e4m3x8(uint2 q, thread float* wv) {
  for (uint h = 0; h < 2; h++) {
    uint a = h == 0 ? q.x : q.y;
    uint t0 = (a & 0xFFu) | ((a & 0xFF00u) << 8);
    uint t1 = ((a >> 16) & 0xFFu) | ((a >> 8) & 0xFF0000u);
    half2 v0 = as_type<half2>(((t0 & 0x00800080u) << 8) | ((t0 & 0x007F007Fu) << 7));
    half2 v1 = as_type<half2>(((t1 & 0x00800080u) << 8) | ((t1 & 0x007F007Fu) << 7));
    wv[h * 4 + 0] = float(v0.x);
    wv[h * 4 + 1] = float(v0.y);
    wv[h * 4 + 2] = float(v1.x);
    wv[h * 4 + 3] = float(v1.y);
  }
}
// e8m0 scale times 2^8 (the e4m3 decode's offset).
inline float e8m0x256(uchar s) { return as_type<float>((uint(s) + 8u) << 23); }
`

var hcPrepAKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_hc_prep_a",
	Inputs:  []string{"x", "nw", "w", "s", "eps", "count"},
	Outputs: []string{"y", "inv", "hid"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: `
// x [M, S*H] residual, nw [S, H] norm weight, w/s mxfp8 [N, S*H].
// y [M, N] = (normed x) @ w^T, inv [M, S] inverse RMS per stream.
constexpr uint K = S * H;
constexpr uint KS = K / SG;          // each simdgroup's slice lies in one stream
constexpr uint KG = K / 32;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint r0 = threadgroup_position_in_grid.y * ROWS;
const device uchar* wb = (const device uchar*)w;
float acc[M][ROWS];
float ss[M];
for (uint m = 0; m < M; m++) {
  ss[m] = 0;
  for (uint r = 0; r < ROWS; r++) acc[m][r] = 0;
}
for (uint k = sg * KS + lane * 8; k < (sg + 1) * KS; k += 256) {
  float wv[ROWS][8];
  float sc[ROWS];
  for (uint r = 0; r < ROWS; r++) {
    uint row = min(r0 + r, uint(N - 1));
    e4m3x8(*(const device uint2*)(wb + size_t(row) * K + k), wv[r]);
    sc[r] = e8m0x256(s[row * KG + k / 32]);
  }
  float g[8];
  for (uint i = 0; i < 8; i++) g[i] = float(nw[k + i]);
  for (uint m = 0; m < M; m++) {
    const device bfloat16_t* xp = x + m * K + k;
    float xv[8];
    for (uint i = 0; i < 8; i++) {
      xv[i] = float(xp[i]);
      ss[m] += xv[i] * xv[i];
      xv[i] *= g[i];
    }
    for (uint r = 0; r < ROWS; r++) {
      float d = 0;
      for (uint i = 0; i < 8; i++) d += xv[i] * wv[r][i];
      acc[m][r] += sc[r] * d;
    }
  }
}
threadgroup float redA[SG][M][ROWS];
threadgroup float redS[SG][M];
for (uint m = 0; m < M; m++) {
  float v = simd_sum(ss[m]);
  if (lane == 0) redS[sg][m] = v;
  for (uint r = 0; r < ROWS; r++) {
    float a = simd_sum(acc[m][r]);
    if (lane == 0) redA[sg][m][r] = a;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint t = thread_position_in_threadgroup.x;
constexpr uint PER = H / KS;  // simdgroups per stream
if (t < M * ROWS) {
  uint m = t / ROWS, r = t % ROWS;
  float v = 0;
  for (uint st = 0; st < S; st++) {
    float q = 0, a = 0;
    for (uint g2 = 0; g2 < PER; g2++) {
      q += redS[st * PER + g2][m];
      a += redA[st * PER + g2][m][r];
    }
    v += a * metal::precise::rsqrt(q / float(H) + eps[0]);
  }
  if (r0 + r < N) {
    bfloat16_t yb = bfloat16_t(v);
    y[m * N + r0 + r] = yb;
    if (r0 + r < D) {
      float q = float(bfloat16_t(float(yb) / float(count[0])));
      hid[m * D + r0 + r] = silu_bf16(q);
    }
  }
}
if (threadgroup_position_in_grid.y == 0 && t < M * S) {
  uint m = t / S, st = t % S;
  float q = 0;
  for (uint g2 = 0; g2 < PER; g2++) q += redS[st * PER + g2][m];
  inv[m * S + st] = metal::precise::rsqrt(q / float(H) + eps[0]);
}
`},
})

var hcPrepBKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_hc_prep_b",
	Inputs:  []string{"hid", "count", "w", "s", "x", "nw", "inv"},
	Outputs: []string{"branch"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: `
// packed [M, PSTRIDE] (first D columns are the mix-down logits), w/s mxfp8
// [S*H, D] mix-up, x [M, S*H] residual, nw [S, H], inv [M, S].
// branch [M, H] = sum_s normed[s,d] * sigmoid(mixup row s*H+d) / count.
constexpr uint DG = D / 32;
uint lane = thread_index_in_simdgroup;
uint d = threadgroup_position_in_grid.y * SGS + simdgroup_index_in_threadgroup;
if (d >= H) return;
const device uchar* wb = (const device uchar*)w;
float c = float(count[0]);
float acc[M][S];
for (uint m = 0; m < M; m++)
  for (uint st = 0; st < S; st++) acc[m][st] = 0;
for (uint k = lane * 8; k < D; k += 256) {
  float wv[S][8];
  float sc[S];
  for (uint st = 0; st < S; st++) {
    uint row = st * H + d;
    e4m3x8(*(const device uint2*)(wb + size_t(row) * D + k), wv[st]);
    sc[st] = e8m0x256(s[row * DG + k / 32]);
  }
  for (uint m = 0; m < M; m++) {
    float hv[8];
    for (uint i = 0; i < 8; i++) hv[i] = float(hid[m * D + k + i]);
    for (uint st = 0; st < S; st++) {
      float dd = 0;
      for (uint i = 0; i < 8; i++) dd += hv[i] * wv[st][i];
      acc[m][st] += sc[st] * dd;
    }
  }
}
for (uint m = 0; m < M; m++) {
  float b = 0;
  for (uint st = 0; st < S; st++) {
    float mixv = float(bfloat16_t(simd_sum(acc[m][st])));
    if (lane == 0) {
      uint o = st * H + d;
      float nrm = float(bfloat16_t(float(x[m * S * H + o]) * inv[m * S + st] * float(nw[o])));
      float sg = float(sigmoid_bf16(mixv));
      b += float(bfloat16_t(nrm * sg));
    }
  }
  if (lane == 0) branch[m * H + d] = bfloat16_t(float(bfloat16_t(b)) / c);
}
`},
})

// prepareFused is the two-launch Prepare, or ok=false when it does not apply.
func (h *hyperConnection) prepareFused(residual *mlx.Array, cfg *Config) (*mlx.Array, hyperConnectionState, bool) {
	if hcFuseOff() || residual.DType() != mlx.DTypeBFloat16 || h.Norm.Weight.DType() != mlx.DTypeBFloat16 {
		return nil, hyperConnectionState{}, false
	}
	packedIn := h.PackedInput
	if packedIn == nil {
		packedIn = h.InputMixDown
	}
	packedW, ok1 := packedIn.(*fastMXFP8)
	upW, ok2 := h.InputMixUp.(*fastMXFP8)
	if !ok1 || !ok2 {
		return nil, hyperConnectionState{}, false
	}
	dims := residual.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	m := int(B * L)
	S, H, D := int(cfg.HCCount), int(cfg.HiddenSize), int(h.MixDownDim)
	n := packedW.Weight.Dim(0)
	if m > hcPrepMaxRows || dims[2] != S*H || packedW.Weight.Dim(1)*4 != S*H ||
		upW.Weight.Dim(0) != S*H || upW.Weight.Dim(1)*4 != D || D%256 != 0 || H%1024 != 0 || h.Norm.EpsArr == nil {
		return nil, hyperConnectionState{}, false
	}
	x := residual
	sg := 8
	for sg > 1 && H%(S*H/sg) != 0 {
		sg /= 2
	}
	rows := 2
	if m > 2 {
		rows = 4
	}
	outA, ok := hcPrepAKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, h.Norm.Weight, packedW.Weight, packedW.Scales, h.Norm.eps1Arr(), h.count1Arr()},
		Ints: []mlx.KernelIntArg{
			{Name: "M", Value: m}, {Name: "N", Value: n}, {Name: "S", Value: S}, {Name: "H", Value: H},
			{Name: "SG", Value: sg}, {Name: "ROWS", Value: rows}, {Name: "D", Value: D},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "y", Shape: []int32{B, L, int32(n)}, DType: mlx.DTypeBFloat16},
			{Name: "inv", Shape: []int32{int32(m), int32(S)}, DType: mlx.DTypeFloat32},
			{Name: "hid", Shape: []int32{int32(m), int32(D)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{32 * sg, (n + rows - 1) / rows, 1},
		ThreadGroup: [3]int{32 * sg, 1, 1},
	})
	if !ok {
		return nil, hyperConnectionState{}, false
	}
	packed, inv, hid := outA[0], outA[1], outA[2]
	const sgs = 4
	outB, ok := hcPrepBKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{hid, h.count1Arr(), upW.Weight, upW.Scales, x, h.Norm.Weight, inv},
		Ints: []mlx.KernelIntArg{
			{Name: "M", Value: m}, {Name: "S", Value: S}, {Name: "H", Value: H}, {Name: "D", Value: D},
			{Name: "SGS", Value: sgs},
		},
		Outputs:     []mlx.KernelOutput{{Name: "branch", Shape: []int32{B, L, int32(H)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{32 * sgs, (H + sgs - 1) / sgs, 1},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		return nil, hyperConnectionState{}, false
	}
	// The inject logits are packed's tail columns; Inject slices them only
	// when it runs the graph.
	return outB[0], hyperConnectionState{residual: residual, packed: packed}, true
}

// count1Arr is the stream count as the [1] array the kernels take.
func (h *hyperConnection) count1Arr() *mlx.Array {
	if h.Count1 != nil {
		return h.Count1
	}
	return h.countFor(mlx.DTypeBFloat16).Reshape(1)
}

func (n *streamRMSNorm) eps1Arr() *mlx.Array {
	if n.Eps1 != nil {
		return n.Eps1
	}
	return n.EpsArr.Reshape(1)
}

// prepareScalars builds the load-time [1] scalars the fused kernels take, so
// a forward does not reshape them per call.
func (h *hyperConnection) prepareScalars() []*mlx.Array {
	if h == nil {
		return nil
	}
	h.Count1 = h.countFor(mlx.DTypeBFloat16).Reshape(1)
	keep := []*mlx.Array{h.Count1}
	if h.Norm != nil && h.Norm.EpsArr != nil {
		h.Norm.Eps1 = h.Norm.EpsArr.Reshape(1)
		keep = append(keep, h.Norm.Eps1)
	}
	return keep
}

// as1 returns a scalar as the [1] array the kernels take.
func as1(a *mlx.Array) *mlx.Array {
	if a.NumDims() == 1 {
		return a
	}
	return a.Reshape(1)
}

// injectProjection injects proj(x) into the residual streams, running the
// projection and the inject as one kernel for decode-sized fast mxfp8
// projections.
func (h *hyperConnection) injectProjection(state hyperConnectionState, proj nn.LinearLayer, x *mlx.Array, cfg *Config) *mlx.Array {
	if f, ok := proj.(*fastMXFP8); ok && state.packed != nil && !hcFuseOff() && os.Getenv("QWEN_NOINJFUSE") == "" {
		if out := f.forwardInject(x, state.residual, state.packed, int(h.MixDownDim), h.count1Arr(), int(cfg.HCCount)); out != nil {
			return out
		}
	}
	return h.Inject(state, proj.Forward(x), cfg)
}
