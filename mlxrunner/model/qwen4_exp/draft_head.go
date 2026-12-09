package qwen4_exp

import (
	"log/slog"
	"os"
	"strconv"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The MTP draft proposes tokens; verification samples the target's exact
// head and accepts against the distribution the draft actually drew from,
// so the draft's head only has to rank well, not match the target bit for
// bit. A 4-bit affine copy of the head reads about half the bytes of the
// MXFP8 one, and the head is most of a draft step.

const draftHeadChunk = 16384

func draftHeadBits() int {
	v := os.Getenv("QWEN_DRAFTHEAD_BITS")
	if v == "" {
		return 4
	}
	if b, err := strconv.Atoi(v); err == nil {
		return b
	}
	return 0
}

// prepareDraftHead builds DraftHead from the target head when it is MXFP8.
func (m *Model) prepareDraftHead() {
	bits := draftHeadBits()
	if m.MTP == nil || bits <= 0 {
		return
	}
	head := m.LMHead
	if f, ok := head.(*fastMXFP8); ok {
		head = f.QuantizedLinear
	}
	q, ok := head.(*nn.QuantizedLinear)
	if !ok || q.Mode != "mxfp8" || q.Bias != nil || q.Weight.NumDims() != 2 {
		return
	}
	rows := q.Weight.Dim(0)
	var ws, ss, bs []*mlx.Array
	for r := 0; r < rows; r += draftHeadChunk {
		e := min(r+draftHeadChunk, rows)
		w := mlx.SliceStartStop(q.Weight, []int32{int32(r), 0}, []int32{int32(e), int32(q.Weight.Dim(1))})
		s := mlx.SliceStartStop(q.Scales, []int32{int32(r), 0}, []int32{int32(e), int32(q.Scales.Dim(1))})
		dq := mlx.Dequantize(w, s, nil, q.GroupSize, q.Bits, q.Mode, nil).AsType(mlx.DTypeBFloat16)
		qw, qs, qb := mlx.Quantize(dq, 64, bits, "affine")
		mlx.Eval(qw, qs, qb)
		ws, ss, bs = append(ws, qw), append(ss, qs), append(bs, qb)
	}
	d := &nn.QuantizedLinear{
		Weight:    mlx.Concatenate(ws, 0),
		Scales:    mlx.Concatenate(ss, 0),
		QBiases:   mlx.Concatenate(bs, 0),
		GroupSize: 64,
		Bits:      bits,
		Mode:      "affine",
	}
	mlx.Eval(d.Weight, d.Scales, d.QBiases)
	m.DraftHead = d
	slog.Info("qwen4 draft head", "bits", bits, "rows", rows)
}

// The target's two-stage head for draws that read only each row's k largest
// logits (the runner's short-list gate): DraftHead scores every token, then
// only tokens within headMargin of each row's k-th 4-bit score get the exact
// MXFP8 logit and every other logit is -inf. headMargin is far above the
// 4-bit head's error (see TestHeadMargin), so the k largest exact logits are
// all rescored.
const headMargin = 4

const twoStageMaxRows = 8

var headRescoreKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_head_rescore",
	Inputs:  []string{"scores", "thr", "x", "w", "s"},
	Outputs: []string{"logits"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: `
// One SIMD group per 256 tokens; lane l owns tokens base + 32c + l.
uint lane = thread_index_in_simdgroup;
uint group = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
uint base = group * 256;
const device uchar* wb = (const device uchar*)w;
float t[R];
for (uint r = 0; r < R; r++) t[r] = float(thr[r]);
for (uint c = 0; c < 8; c++) {
  uint tok = base + c * 32 + lane;
  bool valid = tok < V;
  for (uint r = 0; r < R; r++) {
    bool cand = valid && float(scores[r * V + tok]) >= t[r];
    if (valid && !cand) logits[r * V + tok] = bfloat16_t(-INFINITY);
    simd_vote::vote_t bits = static_cast<simd_vote::vote_t>(simd_ballot(cand));
    while (bits) {
      uint j = ctz(bits);
      bits &= bits - 1;
      uint tj = base + c * 32 + j;
      float acc = 0;
      for (uint k = lane * 8; k < K; k += 256) {
        float wv[8];
        e4m3x8(*(const device uint2*)(wb + size_t(tj) * K + k), wv);
        float sc = e8m0x256(s[tj * (K / 32) + k / 32]);
        float d = 0;
        for (uint i = 0; i < 8; i++) d += float(x[r * K + k + i]) * wv[i];
        acc += sc * d;
      }
      acc = simd_sum(acc);
      if (lane == 0) logits[r * V + tj] = bfloat16_t(acc);
    }
  }
}
`},
})

// headKthKernel writes a threshold at most each row's k-th largest score
// less the margin. It histograms every score's distance below the row's
// maximum in half-logit buckets over 32 logits, per thread then summed, and
// takes the floor of the bucket holding the k-th score; a k-th score more
// than 32 below the maximum gives -inf, so every token is rescored.
var headKthKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_head_kth",
	Inputs:  []string{"scores"},
	Outputs: []string{"thr"},
	Metal: mlx.KernelSource{Source: `
constexpr uint NB = 64;
constexpr float BW = 0.5f;
uint row = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
constexpr uint NT = 1024, NSG = NT / 32;
const device bfloat16_t* sc = scores + size_t(row) * V;
threadgroup float red[NSG];
threadgroup uint hist[NSG][NB];
float mx = -INFINITY;
for (uint i = tid; i < V; i += NT) mx = max(mx, float(sc[i]));
mx = simd_max(mx);
if (lane == 0) red[sg] = mx;
threadgroup_barrier(mem_flags::mem_threadgroup);
mx = red[0];
for (uint g = 1; g < NSG; g++) mx = max(mx, red[g]);
if (KTH == 1) {
  if (tid == 0) thr[row] = mx - MARGIN;
  return;
}
ushort cnt[NB];
for (uint b = 0; b < NB; b++) cnt[b] = 0;
for (uint i = tid; i < V; i += NT) {
  float d = (mx - float(sc[i])) * (1.0f / BW);
  if (d < float(NB)) cnt[uint(d)]++;
}
for (uint b = 0; b < NB; b++) {
  uint c = simd_sum(uint(cnt[b]));
  if (lane == 0) hist[sg][b] = c;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  uint cum = 0;
  float t = -INFINITY;
  for (uint b = 0; b < NB; b++) {
    for (uint g = 0; g < NSG; g++) cum += hist[g][b];
    if (cum >= KTH) {
      t = mx - float(b + 1) * BW - MARGIN;
      break;
    }
  }
  thr[row] = t;
}
`},
})

// UnembedTopK implements the runner's short-list gate; nil where the
// two-stage head does not apply.
func (m *Model) UnembedTopK(hidden *mlx.Array, k int) *mlx.Array {
	d, ok := m.DraftHead.(*nn.QuantizedLinear)
	head := m.LMHead
	if f, isFast := head.(*fastMXFP8); isFast {
		head = f.QuantizedLinear
	}
	q, okq := head.(*nn.QuantizedLinear)
	if !ok || !okq || os.Getenv("QWEN_NOTWOSTAGE") != "" || k < 1 || k > 64 || q.Mode != "mxfp8" ||
		hidden.DType() != mlx.DTypeBFloat16 || hidden.NumDims() != 3 {
		return nil
	}
	dims := hidden.Dims()
	rows, width := dims[0]*dims[1], dims[2]
	vocab := q.Weight.Dim(0)
	if rows > twoStageMaxRows || width%256 != 0 || q.Weight.Dim(1)*4 != width {
		return nil
	}
	scores := d.Forward(hidden) // [B, L, V]
	kth, ok := headKthKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{scores},
		Ints:        []mlx.KernelIntArg{{Name: "V", Value: vocab}, {Name: "KTH", Value: k}, {Name: "MARGIN", Value: headMargin}},
		Outputs:     []mlx.KernelOutput{{Name: "thr", Shape: []int32{int32(rows)}, DType: mlx.DTypeFloat32}},
		Grid:        [3]int{1024 * rows, 1, 1},
		ThreadGroup: [3]int{1024, 1, 1},
	})
	if !ok {
		return nil
	}
	thr := kth[0]
	groups := (vocab + 255) / 256
	const sgs = 8
	out, ok := headRescoreKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{scores, thr, hidden, q.Weight, q.Scales},
		Ints:        []mlx.KernelIntArg{{Name: "R", Value: rows}, {Name: "V", Value: vocab}, {Name: "K", Value: width}},
		Outputs:     []mlx.KernelOutput{{Name: "logits", Shape: []int32{int32(dims[0]), int32(dims[1]), int32(vocab)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{(groups + sgs - 1) / sgs * 32 * sgs, 1, 1},
		ThreadGroup: [3]int{32 * sgs, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}
