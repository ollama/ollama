package qwen4_exp

// Decode-shape launch fusion (prototype). A one-row Qwen4 step is ~2200 GPU
// launches, about 55 per layer, and on Apple GPUs each dependent launch costs
// a few microseconds whatever it computes. These kernels collapse the small
// per-layer chains: router softmax/top-k/renormalize, the MoE weighted sum,
// shared-expert gate and hyper-connection inject, and the hyper-connection
// stream mix.

import (
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// QWEN_NOFUSE disables fused paths for A/B: "all", or a comma list of
// router, combine, mix, shared.
var (
	fuseNoRouter, fuseNoCombine, fuseNoMix, fuseNoShared bool
)

func init() { SetFuseFromEnv(os.Getenv("QWEN_NOFUSE")) }

// SetFuseFromEnv sets the disabled fused paths from a comma list.
func SetFuseFromEnv(v string) {
	all := v == "all" || v == "1"
	fuseNoRouter = all || strings.Contains(v, "router")
	fuseNoCombine = all || strings.Contains(v, "combine")
	fuseNoMix = all || strings.Contains(v, "mix")
	fuseNoShared = all || strings.Contains(v, "shared")
}

const fusedMaxRows = 8

func packLinear(a, b nn.LinearLayer) nn.LinearLayer { return packHyperConnectionInput(a, b) }

// prepareFused builds the load-time state the fused decode paths read.
func (m *Model) prepareFused() {
	var keep []*mlx.Array
	layers := m.Layers
	if m.MTP != nil && m.MTP.Layer != nil {
		layers = append(append([]*Layer(nil), layers...), m.MTP.Layer)
	}
	keep = append(keep, m.OutputMixer.prepareScalars()...)
	if m.MTP != nil {
		keep = append(keep, m.MTP.Mixer.prepareScalars()...)
	}
	for _, l := range layers {
		if l.Linear != nil {
			keep = append(keep, l.Linear.prepareGDN(m.Config)...)
		}
		if l.Attention != nil {
			l.Attention.AttnEps = mlx.FromValues([]float32{m.RMSNormEps}, 1)
			keep = append(keep, l.Attention.AttnEps)
		}
		keep = append(keep, l.AttentionConnection.prepareScalars()...)
		keep = append(keep, l.MLPConnection.prepareScalars()...)
		moe := l.MoE
		if g, ok := moe.Gate.(*nn.Linear); ok && g.Bias == nil {
			if s, ok := moe.SharedGate.(*nn.Linear); ok && s.Bias == nil && s.Weight.Dim(0) == 1 {
				moe.RouterPacked = nn.NewLinear(mlx.Concatenate([]*mlx.Array{g.Weight, s.Weight}, 0), nil)
				keep = append(keep, moe.RouterPacked.(*nn.Linear).Weight)
			}
		}
		if p := packLinear(moe.Shared.GateProj, moe.Shared.UpProj); p != nil {
			moe.SharedPacked = p
			switch q := p.(type) {
			case *nn.QuantizedLinear:
				keep = append(keep, q.Weight, q.Scales)
			case *nn.Linear:
				keep = append(keep, q.Weight)
			}
		}
	}
	mlx.Eval(keep...)
	m.wrapFastMXFP8()
	m.prepareDraftHead()
}

// wrapFastMXFP8 routes every dense mxfp8 projection's decode-shaped matvec
// through the fast kernel (mxfp8_qmv.go).
func (m *Model) wrapFastMXFP8() {
	hc := func(h *hyperConnection) {
		if h == nil {
			return
		}
		if h.PackedInput != nil {
			h.PackedInput = wrapMXFP8(h.PackedInput)
		}
		if h.InputMixDown != nil {
			h.InputMixDown = wrapMXFP8(h.InputMixDown)
		}
		if h.BlockInject != nil {
			h.BlockInject = wrapMXFP8(h.BlockInject)
		}
		h.InputMixUp = wrapMXFP8(h.InputMixUp)
	}
	layers := m.Layers
	if m.MTP != nil && m.MTP.Layer != nil {
		layers = append(append([]*Layer(nil), layers...), m.MTP.Layer)
		hc(m.MTP.Mixer)
		m.MTP.FCEmbedding, m.MTP.FCHidden = wrapMXFP8(m.MTP.FCEmbedding), wrapMXFP8(m.MTP.FCHidden)
	}
	for _, l := range layers {
		hc(l.AttentionConnection)
		hc(l.MLPConnection)
		if a := l.Linear; a != nil {
			a.QKV, a.Z, a.Out = wrapMXFP8(a.QKV), wrapMXFP8(a.Z), wrapMXFP8(a.Out)
		}
		if a := l.Attention; a != nil {
			a.QProj, a.KProj, a.VProj, a.OProj = wrapMXFP8(a.QProj), wrapMXFP8(a.KProj), wrapMXFP8(a.VProj), wrapMXFP8(a.OProj)
		}
		s := l.MoE.Shared
		s.GateProj, s.UpProj, s.DownProj = wrapMXFP8(s.GateProj), wrapMXFP8(s.UpProj), wrapMXFP8(s.DownProj)
		if l.MoE.SharedPacked != nil {
			l.MoE.SharedPacked = wrapMXFP8(l.MoE.SharedPacked)
		}
	}
	hc(m.OutputMixer)
	if os.Getenv("QWEN_NOMXFP8HEAD") == "" {
		m.LMHead = wrapMXFP8(m.LMHead)
	}
}

var qwenRouterKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_router_topk",
	Inputs:  []string{"logits"},
	Outputs: []string{"ids", "scores"},
	Metal: mlx.KernelSource{Source: `
uint row = threadgroup_position_in_grid.x;
uint t = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
constexpr uint G = E / 32;
threadgroup float red[G];
threadgroup uint redi[G];
threadgroup float chosenV[K];
threadgroup uint chosenI[K];
float l = float(logits[row * Stride + t]);
float m = simd_max(l);
if (lane == 0) red[sg] = m;
threadgroup_barrier(mem_flags::mem_threadgroup);
m = red[0];
for (uint i = 1; i < G; i++) m = max(m, red[i]);
threadgroup_barrier(mem_flags::mem_threadgroup);
float e = metal::precise::exp(l - m);
float s = simd_sum(e);
if (lane == 0) red[sg] = s;
threadgroup_barrier(mem_flags::mem_threadgroup);
s = 0;
for (uint i = 0; i < G; i++) s += red[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
float mine = float(bfloat16_t(e / s));
for (uint k = 0; k < K; k++) {
  float mv = simd_max(mine);
  uint cand = (mine == mv) ? t : 0xffffffffu;
  uint mi = simd_min(cand);
  if (lane == 0) { red[sg] = mv; redi[sg] = mi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float bv = red[0]; uint bi = redi[0];
    for (uint i = 1; i < G; i++) {
      if (red[i] > bv || (red[i] == bv && redi[i] < bi)) { bv = red[i]; bi = redi[i]; }
    }
    chosenV[k] = bv; chosenI[k] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == chosenI[k]) mine = -INFINITY;
}
if (t == 0) {
  float sum = 0;
  for (uint k = 0; k < K; k++) sum += chosenV[k];
  float d = float(bfloat16_t(sum));
  for (uint k = 0; k < K; k++) {
    ids[row * K + k] = chosenI[k];
    scores[row * K + k] = bfloat16_t(chosenV[k] / d);
  }
}
`},
})

// routerTopK returns the top-k expert ids [n, k] (uint32) and renormalized
// BF16 scores [n, k] from router logits [n, >=E] (the first E columns).
func routerTopK(logits *mlx.Array, n, experts, k int) (*mlx.Array, *mlx.Array) {
	stride := logits.Dim(logits.NumDims() - 1)
	if experts%32 != 0 || experts > 1024 || k > experts || stride < experts || logits.DType() != mlx.DTypeBFloat16 {
		return nil, nil
	}
	out, ok := qwenRouterKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{logits},
		Ints:   []mlx.KernelIntArg{{Name: "E", Value: experts}, {Name: "K", Value: k}, {Name: "Stride", Value: stride}},
		Outputs: []mlx.KernelOutput{
			{Name: "ids", Shape: []int32{int32(n), int32(k)}, DType: mlx.DTypeUint32},
			{Name: "scores", Shape: []int32{int32(n), int32(k)}, DType: logits.DType()},
		},
		Grid:        [3]int{experts * n, 1, 1},
		ThreadGroup: [3]int{experts, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

// qwenCombineKernel: branch = sum_k down*score + shared*sigmoid(gate), then the
// hyper-connection inject residual + 2*sigmoid(inject/count) * branch.
var qwenCombineKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_moe_combine_inject",
	Inputs:  []string{"residual", "down", "scores", "shared", "glog", "inj", "count"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
uint d = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (d >= H) return;
float acc = 0;
for (uint k = 0; k < K; k++) {
  acc += float(bfloat16_t(float(down[(row * K + k) * H + d]) * float(scores[row * K + k])));
}
bfloat16_t moe = bfloat16_t(acc);
bfloat16_t g = bfloat16_t(1.0f / (1.0f + metal::precise::exp(-float(glog[row * GStride + GOff]))));
bfloat16_t sh = bfloat16_t(float(shared[row * H + d]) * float(g));
float branch = float(bfloat16_t(float(moe) + float(sh)));
float c = float(count[0]);
for (uint s = 0; s < S; s++) {
  bfloat16_t q = bfloat16_t(float(inj[row * IStride + IOff + s]) / c);
  bfloat16_t w = bfloat16_t(1.0f / (1.0f + metal::precise::exp(-float(q))));
  w = bfloat16_t(float(w) * 2.0f);
  bfloat16_t up = bfloat16_t(float(w) * branch);
  uint o = (row * S + s) * H + d;
  out[o] = bfloat16_t(float(residual[o]) + float(up));
}
`},
})

func combineInject(residual, down, scores, shared, glog *mlx.Array, gOff int, inj *mlx.Array, iOff int, count *mlx.Array, n, k, h, streams int) *mlx.Array {
	out, ok := qwenCombineKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{residual, down, scores, shared, glog, inj, as1(count)},
		Ints: []mlx.KernelIntArg{
			{Name: "H", Value: h}, {Name: "K", Value: k}, {Name: "S", Value: streams},
			{Name: "GStride", Value: glog.Dim(glog.NumDims() - 1)}, {Name: "GOff", Value: gOff},
			{Name: "IStride", Value: inj.Dim(inj.NumDims() - 1)}, {Name: "IOff", Value: iOff},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: dims32(residual), DType: residual.DType()}},
		Grid:        [3]int{h, n, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

// qwenMixKernel: branch = sum_s streams[s]*sigmoid(mix[s]) / count.
var qwenMixKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_hc_mix",
	Inputs:  []string{"streams", "mix", "count"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
uint d = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (d >= H) return;
float acc = 0;
for (uint s = 0; s < S; s++) {
  uint o = (row * S + s) * H + d;
  bfloat16_t sg = bfloat16_t(1.0f / (1.0f + metal::precise::exp(-float(mix[o]))));
  acc += float(bfloat16_t(float(streams[o]) * float(sg)));
}
out[row * H + d] = bfloat16_t(float(bfloat16_t(acc)) / float(count[0]));
`},
})

func hcMix(streams, mix, count *mlx.Array, n, streamsN, h int, outShape []int32) *mlx.Array {
	out, ok := qwenMixKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{streams, mix, as1(count)},
		Ints:        []mlx.KernelIntArg{{Name: "H", Value: h}, {Name: "S", Value: streamsN}},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: outShape, DType: streams.DType()}},
		Grid:        [3]int{h, n, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

func dims32(a *mlx.Array) []int32 {
	d := a.Dims()
	out := make([]int32, len(d))
	for i, v := range d {
		out[i] = int32(v)
	}
	return out
}

// forwardInject is the MLP branch and its hyper-connection inject for
// decode-sized batches, in five fewer launches per layer than the graph. It
// returns nil when the fused path does not apply.
func (m *sparseMoE) forwardInject(x *mlx.Array, hc *hyperConnection, state hyperConnectionState, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := dims[0], dims[1]
	n := B * L
	if fuseNoCombine || n > fusedMaxRows || m.RouterPacked == nil || state.packed == nil || x.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	topK, experts, h := int(cfg.NumExpertsPerTok), int(cfg.NumExperts), int(cfg.HiddenSize)
	logits := m.RouterPacked.Forward(x) // [B, L, E+1]
	var ids, scores *mlx.Array
	if !fuseNoRouter {
		ids, scores = routerTopK(logits, n, experts, topK)
	}
	if ids == nil {
		probs := mlx.SoftmaxAxis(logits.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, experts)), -1, true)
		idx := mlx.Argpartition(mlx.Neg(probs), topK-1, -1)
		idx = idx.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, topK))
		sc := mlx.TakeAlongAxis(probs, idx, -1)
		sc = mlx.Div(sc, mlx.Sum(sc, -1, true))
		ids, scores = mlx.Reshape(idx, int32(n), int32(topK)), mlx.Reshape(sc, int32(n), int32(topK))
	}
	var shared *mlx.Array
	if !moeFuseOff() {
		// The fused kernels compute the shared expert themselves when its
		// weights allow; shared stays nil to ask for that.
		if out := m.fusedExperts(x, ids, scores, nil, logits, experts, state.residual, state.packed, int(hc.MixDownDim),
			hc.count1Arr(), n, topK, h, int(cfg.HCCount)); out != nil {
			return out
		}
	}
	if m.SharedPacked != nil && !fuseNoShared {
		gu := m.SharedPacked.Forward(x)
		half := gu.Dim(-1) / 2
		shared = m.Shared.DownProj.Forward(mlx.SwiGLU(gu.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, half)),
			gu.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(half, mlx.End))))
	} else {
		shared = m.Shared.Forward(x)
	}
	if out := m.fusedExperts(x, ids, scores, shared, logits, experts, state.residual, state.packed, int(hc.MixDownDim),
		hc.count1Arr(), n, topK, h, int(cfg.HCCount)); out != nil {
		return out
	}
	xFlat := mlx.Reshape(x, int32(n), 1, 1, int32(h))
	gateUp := m.GateUp.Forward(xFlat, ids, false)
	mid := gateUp.Dim(-1) / 2
	hidden := mlx.SwiGLU(gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid)),
		gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End)))
	down := m.Down.Forward(hidden, ids, false) // [n, K, 1, H]
	return combineInject(state.residual, down, scores, shared, logits, experts, state.packed, int(hc.MixDownDim),
		hc.count1Arr(), n, topK, h, int(cfg.HCCount))
}
