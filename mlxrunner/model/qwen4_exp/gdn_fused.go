package qwen4_exp

import (
	"math"
	"os"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Fused linear-attention core for decode-sized forwards. The graph runs
//
//	window = concat(conv history, qkv)    (Concatenate)
//	conv   = SiLU(depthwise conv(window)) (DepthwiseConvSiLU)
//	y      = gated delta(conv, ba, state) (GatedDelta)
//	y      = RMSNorm(y) * sigmoid(z)      (RMSNorm, compiled gate)
//
// as five dependent launches. One threadgroup per value head does all of it:
// it convolves the q/k/v channels it reads straight from the history and the
// projection, runs the gated-delta recurrence with the arithmetic of
// mlx.GatedDelta, and, holding the head's whole output row, applies the norm
// and gate. The conv history the cache keeps is a slice of [history; qkv],
// which the graph builds off the critical path.

func gdnFuseOff() bool { return os.Getenv("QWEN_NOGDNFUSE") != "" }

const gdnFusedMaxRows = 8

const gdnFusedHeader = `
template <typename T>
T gdn_sigmoid(T x) {
  auto y = 1 / (1 + metal::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
template <typename T>
T gdn_logaddexp(T x, T y) {
  if (metal::isnan(x) || metal::isnan(y)) {
    return metal::numeric_limits<T>::quiet_NaN();
  }
  constexpr T inf = metal::numeric_limits<T>::infinity();
  T maxval = metal::max(x, y);
  T minval = metal::min(x, y);
  return (minval == -inf || maxval == inf)
      ? maxval
      : (maxval + log1p(metal::exp(minval - maxval)));
}
// DepthwiseConvSiLU's stable_sigmoid, typed the same way.
template <typename T>
T gdn_conv_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
// SiLU(depthwise conv) of channel c at token t over [prior; qkv], rounded as
// DepthwiseConvSiLU rounds it.
template <int C, int KC, typename P, typename X, typename W>
float gdn_conv(P prior, X qkv, W convw, int t, int c) {
  float acc = 0.0f;
  for (int i = 0; i < KC; ++i) {
    int r = t + i;
    float xv = r < KC - 1 ? float(prior[r * C + c]) : float(qkv[(r - KC + 1) * C + c]);
    acc += xv * float(convw[c * KC + i]);
  }
  bfloat16_t co = static_cast<bfloat16_t>(acc);
  bfloat16_t sg = gdn_conv_sigmoid(co);
  return float(static_cast<bfloat16_t>(co * sg));
}
`

var gdnFusedKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_gdn_fused",
	Inputs:  []string{"qkv", "prior", "convw", "x", "wb", "wa", "dt_bias", "a_exp", "qk_scale", "state_in", "normw", "z", "eps"},
	Outputs: []string{"out", "state_out", "state_seq", "conv_out"},
	Metal: mlx.KernelSource{Header: gdnFusedHeader, Source: `
typedef bfloat16_t InT;
constexpr int SPL = Dk / 32;
constexpr int VPS = Dv / NSG;
constexpr int QDim = Hk * Dk;
uint lane = thread_position_in_threadgroup.x;
uint sidx = thread_position_in_threadgroup.y;
uint hv = threadgroup_position_in_grid.z;
uint hk = hv / (Hv / Hk);

threadgroup InT q_cache[Dk];
threadgroup InT k_cache[Dk];
threadgroup InT decay_cache[1];
threadgroup InT beta_cache[1];
threadgroup float ybuf[Dv];
threadgroup InT ba_cache[2 * T];

// The conv history at each saved boundary: rows [o, o+KC-1) of
// [prior; qkv], for o = 1..T when capturing and o = T otherwise.
{
  constexpr int CS = (KC - 1) * C;
  constexpr int NB = CAPTURE ? T : 1;
  uint gid = (hv * NSG + sidx) * 32 + lane;
  for (uint idx = gid; idx < uint(NB * CS); idx += Hv * NSG * 32) {
    int bi = idx / CS;
    int j = (idx / C) % (KC - 1);
    int c = idx % C;
    int r = (CAPTURE ? bi + 1 : T) + j;
    conv_out[idx] = r < KC - 1 ? prior[r * C + c] : qkv[(r - KC + 1) * C + c];
  }
}

// beta and alpha logits: the b and a projections of x for this head.
for (int p = sidx; p < 2 * T; p += NSG) {
  int t = p / 2;
  const device InT* wr = (p % 2 == 0 ? wb : wa) + hv * H;
  const device InT* xr = x + t * H;
  float acc = 0.0f;
  for (int k = lane * 8; k < H; k += 256) {
    for (int i = 0; i < 8; ++i) acc += float(xr[k + i]) * float(wr[k + i]);
  }
  acc = simd_sum(acc);
  if (lane == 0) ba_cache[p] = InT(acc);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float state[VPS][SPL];
for (int vi = 0; vi < VPS; ++vi) {
  int dv = sidx + vi * NSG;
  for (int i = 0; i < SPL; ++i) {
    state[vi][i] = state_in[(hv * Dv + dv) * Dk + SPL * lane + i];
  }
}

for (int t = 0; t < T; ++t) {
  if (sidx == 0) {
    float qv[SPL], kv[SPL];
    float qs = 0.0f, ks = 0.0f;
    for (int i = 0; i < SPL; ++i) {
      int d = SPL * lane + i;
      qv[i] = gdn_conv<C, KC>(prior, qkv, convw, t, hk * Dk + d);
      kv[i] = gdn_conv<C, KC>(prior, qkv, convw, t, QDim + hk * Dk + d);
      qs += qv[i] * qv[i];
      ks += kv[i] * kv[i];
    }
    qs = simd_sum(qs);
    ks = simd_sum(ks);
    float qi = metal::precise::rsqrt(qs / float(Dk) + 1.0e-6f);
    float ki = metal::precise::rsqrt(ks / float(Dk) + 1.0e-6f);
    InT qsc = InT(qk_scale[0]);
    InT ksc = InT(qk_scale[1]);
    for (int i = 0; i < SPL; ++i) {
      int d = SPL * lane + i;
      InT qn = InT(qv[i] * qi);
      InT kn = InT(kv[i] * ki);
      q_cache[d] = InT(qn * qsc);
      k_cache[d] = InT(kn * ksc);
    }
    if (lane == 0) {
      InT gate_input = InT(ba_cache[2 * t + 1] + dt_bias[hv]);
      InT softplus = gdn_logaddexp(gate_input, InT(0));
      float decay = metal::precise::exp(-float(softplus) * a_exp[hv]);
      decay_cache[0] = InT(decay);
      beta_cache[0] = gdn_sigmoid(ba_cache[2 * t]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int vi = 0; vi < VPS; ++vi) {
    int dv = sidx + vi * NSG;
    float proj = 0.0f;
    for (int i = 0; i < SPL; ++i) {
      int d = SPL * lane + i;
      state[vi][i] *= float(decay_cache[0]);
      proj += state[vi][i] * float(k_cache[d]);
    }
    proj = simd_sum(proj);
    float v = gdn_conv<C, KC>(prior, qkv, convw, t, 2 * QDim + hv * Dv + dv);
    float delta = (v - proj) * float(beta_cache[0]);
    float o = 0.0f;
    for (int i = 0; i < SPL; ++i) {
      int d = SPL * lane + i;
      state[vi][i] += float(k_cache[d]) * delta;
      o += state[vi][i] * float(q_cache[d]);
    }
    o = simd_sum(o);
    if (lane == 0) ybuf[dv] = float(InT(o));
    if (CAPTURE && t + 1 < T) {
      for (int i = 0; i < SPL; ++i) {
        state_seq[((t * Hv + hv) * Dv + dv) * Dk + SPL * lane + i] = state[vi][i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sidx == 0) {
    // RMSNorm over the head's Dv outputs, then the sigmoid output gate.
    constexpr int OPL = Dv / 32;
    float ss = 0.0f;
    for (int i = 0; i < OPL; ++i) {
      float yv = ybuf[lane * OPL + i];
      ss += yv * yv;
    }
    ss = simd_sum(ss);
    float inv = metal::precise::rsqrt(ss / float(Dv) + eps[0]);
    for (int i = 0; i < OPL; ++i) {
      int dv = lane * OPL + i;
      // RMSNorm rounds the normalized value before the weight multiply.
      InT nrm = InT(float(InT(ybuf[dv] * inv)) * float(normw[dv]));
      int o = (t * Hv + hv) * Dv + dv;
      float zv = float(z[o]);
      float e = 1.0f / (1.0f + metal::exp(metal::abs(zv)));
      float g = zv < 0 ? e : 1.0f - e;
      out[o] = InT(float(nrm) * g);
    }
  }
}

for (int vi = 0; vi < VPS; ++vi) {
  int dv = sidx + vi * NSG;
  for (int i = 0; i < SPL; ++i) {
    state_out[(hv * Dv + dv) * Dk + SPL * lane + i] = state[vi][i];
  }
}
`},
})

// prepareGDN builds the load-time constants the fused kernel takes.
func (a *linearAttention) prepareGDN(cfg *Config) []*mlx.Array {
	inv := float32(1.0 / math.Sqrt(float64(cfg.LinearKeyHeadDim)))
	a.GDNScale = mlx.FromValues([]float32{inv * inv, inv}, 2)
	a.GDNEps = mlx.FromValues([]float32{cfg.RMSNormEps}, 1)
	a.ConvW2 = mlx.Reshape(a.Conv.Weight, int32(a.Conv.Weight.Dim(0)), int32(a.Conv.Weight.Dim(1)))
	return []*mlx.Array{a.GDNScale, a.GDNEps, a.ConvW2}
}

// forwardFused is the linear-attention core and output gate for a one-row
// batch of up to gdnFusedMaxRows tokens with a recurrent cache, or nil when
// that does not apply. x is the layer input [1, L, H], qkv its projection
// [1, L, C] and z the gate projection [1, L, Hv, Dv]; the b and a projections
// run in the kernel. It stores the cache states itself.
func (a *linearAttention) forwardFused(b *batch.Batch, c cache.Layer, x, qkv, z *mlx.Array, cfg *Config) *mlx.Array {
	recurrent, ok := c.(cache.Recurrent)
	dims := qkv.Dims()
	wb, okb := a.B.(*nn.Linear)
	wa, oka := a.A.(*nn.Linear)
	if gdnFuseOff() || !ok || !okb || !oka || a.GDNScale == nil || len(dims) != 3 || dims[0] != 1 || dims[1] > gdnFusedMaxRows ||
		qkv.DType() != mlx.DTypeBFloat16 || x.DType() != mlx.DTypeBFloat16 || z.DType() != mlx.DTypeBFloat16 ||
		wb.Bias != nil || wa.Bias != nil || wb.Weight.DType() != mlx.DTypeBFloat16 || wa.Weight.DType() != mlx.DTypeBFloat16 ||
		a.Conv.Bias != nil || a.NormWeight.DType() != mlx.DTypeBFloat16 || a.DtBias.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	H := x.Dim(x.NumDims() - 1)
	L := dims[1]
	for _, q := range b.SeqQueryLens {
		if int(q) != L {
			return nil
		}
	}
	hk, dk, hv, dv := int(cfg.LinearNumKeyHeads), int(cfg.LinearKeyHeadDim), int(cfg.LinearNumValueHeads), int(cfg.LinearValueHeadDim)
	kc := int(cfg.LinearConvKernelDim)
	C := dims[2]
	if C != 2*hk*dk+hv*dv || dk%32 != 0 || dv%32 != 0 || dv%16 != 0 || a.Conv.Weight.Size() != C*kc ||
		H%256 != 0 || wb.Weight.Dim(0) != hv || wa.Weight.Dim(0) != hv || wb.Weight.Dim(1) != H || wa.Weight.Dim(1) != H {
		return nil
	}
	history := recurrent.Get(b, qkv.DType())
	prior, delta := history.ConvState(), history.DeltaState()
	if prior == nil || delta == nil || prior.Dim(1) != kc-1 || delta.DType() != mlx.DTypeFloat32 {
		return nil
	}
	splits := recurrent.SnapshotSplits(L)
	// The kernel captures either no interior state or every one (per-token
	// splits 1..L-1); other split patterns use the graph.
	capture := 0
	switch len(splits) {
	case 0:
	case L - 1:
		capture = 1
	default:
		return nil
	}
	nsg := 32
	seqShape, nb := []int32{1}, 1
	if capture == 1 {
		seqShape, nb = []int32{int32(L - 1), int32(hv), int32(dv), int32(dk)}, L
	}
	outs, ok := gdnFusedKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{qkv, prior, a.ConvW2, x, wb.Weight, wa.Weight, a.DtBias, a.AExp,
			a.GDNScale, delta, a.NormWeight, z, a.GDNEps},
		Ints: []mlx.KernelIntArg{
			{Name: "Hk", Value: hk}, {Name: "Dk", Value: dk}, {Name: "Hv", Value: hv}, {Name: "Dv", Value: dv},
			{Name: "C", Value: C}, {Name: "KC", Value: kc}, {Name: "T", Value: L}, {Name: "NSG", Value: nsg},
			{Name: "CAPTURE", Value: capture}, {Name: "H", Value: H},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: []int32{1, int32(L), int32(hv * dv)}, DType: mlx.DTypeBFloat16},
			{Name: "state_out", Shape: []int32{1, int32(hv), int32(dv), int32(dk)}, DType: mlx.DTypeFloat32},
			{Name: "state_seq", Shape: seqShape, DType: mlx.DTypeFloat32},
			{Name: "conv_out", Shape: []int32{int32(nb), int32(kc - 1), int32(C)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{32, nsg, hv},
		ThreadGroup: [3]int{32, nsg, 1},
	})
	if !ok {
		return nil
	}

	// Cache states at each boundary: the interior splits, then the end.
	convStates := make([]*mlx.Array, 0, nb)
	deltaStates := make([]*mlx.Array, 0, nb)
	for i := range nb - 1 {
		convStates = append(convStates, mlx.SliceStartStop(outs[3], []int32{int32(i), 0, 0}, []int32{int32(i + 1), int32(kc - 1), int32(C)}))
		deltaStates = append(deltaStates, mlx.SliceStartStop(outs[2], []int32{int32(i), 0, 0, 0}, []int32{int32(i + 1), int32(hv), int32(dv), int32(dk)}))
	}
	if nb == 1 {
		convStates = append(convStates, outs[3])
	} else {
		convStates = append(convStates, mlx.SliceStartStop(outs[3], []int32{int32(nb - 1), 0, 0}, []int32{int32(nb), int32(kc - 1), int32(C)}))
	}
	deltaStates = append(deltaStates, outs[1])
	recurrent.Put(b, convStates, deltaStates)
	return outs[0]
}
