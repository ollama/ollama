package qwen4_exp

import (
	"os"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// fastMXFP8 is an mxfp8 (e4m3 values, e8m0 scales per 32) projection whose
// decode-shaped matvec (at most mxfp8MaxRows rows) runs a kernel that decodes
// two e4m3 bytes with a handful of integer ops: each byte's sign, exponent and
// mantissa are moved into half-precision position, which represents every
// e4m3 value exactly at 2^-8 of its size, and the 2^8 is folded into the
// group's power-of-two scale. MLX's qmv converts byte by byte, which makes it
// ALU-bound at decode shapes. Larger batches use MLX's own kernels.
type fastMXFP8 struct {
	*nn.QuantizedLinear
}

var mxfp8MaxRows = 8

func mxfp8NoFast() bool {
	return os.Getenv("QWEN_NOFUSE") == "all" || os.Getenv("QWEN_NOMXFP8") != ""
}

// wrapMXFP8 returns l wrapped for the fast kernel when it is a plain mxfp8
// projection, and l itself otherwise.
func wrapMXFP8(l nn.LinearLayer) nn.LinearLayer {
	q, ok := l.(*nn.QuantizedLinear)
	if !ok || mxfp8NoFast() || q.Mode != "mxfp8" || q.Bits != 8 || q.GroupSize != 32 ||
		q.GlobalScale != nil || q.QBiases != nil || q.Weight.NumDims() != 2 ||
		q.Weight.DType() != mlx.DTypeUint32 || q.Scales.DType() != mlx.DTypeUint8 {
		return l
	}
	if k := q.Weight.Dim(1) * 4; k%256 != 0 {
		return l
	}
	return &fastMXFP8{q}
}

const mxfp8QMVBody = `
// K inputs, N outputs, M rows; ROWS outputs per threadgroup; SG simdgroups
// split K; VPL values per lane per step (8 or 16: one or two e4m3x8).
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint r0 = threadgroup_position_in_grid.y * ROWS;
constexpr uint KS = K / SG;
constexpr uint KG = K / 32;
constexpr uint NW = VPL / 8;
const device uchar* wb = (const device uchar*)w;
float acc[M][ROWS];
for (uint m = 0; m < M; m++)
  for (uint r = 0; r < ROWS; r++) acc[m][r] = 0;
for (uint k = sg * KS + lane * VPL; k < (sg + 1) * KS; k += 32 * VPL) {
  // Up to XC rows of x stay in registers; more are re-read per weight row
  // (they are cache hits) to keep registers from spilling.
  constexpr uint XC = M <= 4 ? M : 1;
  float xv[XC][VPL];
  if (M <= 4) {
    for (uint m = 0; m < XC; m++) {
      const device bfloat16_t* xp = x + m * K + k;
      for (uint i = 0; i < VPL; i++) xv[m][i] = float(xp[i]);
    }
  }
  for (uint r = 0; r < ROWS; r++) {
    uint row = min(r0 + r, uint(N - 1));
    float wv[VPL];
    if (NW == 2) {
      uint4 q = *(const device uint4*)(wb + size_t(row) * K + k);
      e4m3x8(q.xy, wv);
      e4m3x8(q.zw, wv + 8);
    } else {
      e4m3x8(*(const device uint2*)(wb + size_t(row) * K + k), wv);
    }
    float sc = e8m0x256(s[row * KG + k / 32]);
    for (uint m = 0; m < M; m++) {
      float d = 0;
      if (M <= 4) {
        for (uint i = 0; i < VPL; i++) d += xv[m % XC][i] * wv[i];
      } else {
        const device bfloat16_t* xp = x + m * K + k;
        for (uint i = 0; i < VPL; i++) d += float(xp[i]) * wv[i];
      }
      acc[m][r] += sc * d;
    }
  }
}
threadgroup float red[SG][M][ROWS];
for (uint m = 0; m < M; m++)
  for (uint r = 0; r < ROWS; r++) {
    float v = simd_sum(acc[m][r]);
    if (lane == 0) red[sg][m][r] = v;
  }
threadgroup_barrier(mem_flags::mem_threadgroup);
`

var mxfp8QMVKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_mxfp8_qmv",
	Inputs:  []string{"x", "w", "s"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: mxfp8QMVBody + `uint t = thread_position_in_threadgroup.x;
if (t < M * ROWS) {
  uint m = t / ROWS, r = t % ROWS;
  if (r0 + r < N) {
    float v = 0;
    for (uint g = 0; g < SG; g++) v += red[g][m][r];
    y[m * N + r0 + r] = bfloat16_t(v);
  }
}
`},
})

// mxfp8QMVInjectKernel is the projection with the hyper-connection inject as
// its epilogue: each output feature d of row m becomes the branch value
// broadcast into the S residual streams,
//
//	out[m, s, d] = residual[m, s, d] + 2*sigmoid(inj[m, IOff+s]/count) * y[m, d]
//
// rounded as the compiled Qwen4HyperConnectionInject rounds it.
var mxfp8QMVInjectKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_mxfp8_qmv_inject",
	Inputs:  []string{"x", "w", "s", "residual", "inj", "count"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: e4m3Decode, Source: mxfp8QMVBody + `
uint t = thread_position_in_threadgroup.x;
if (t < M * ROWS) {
  uint m = t / ROWS, r = t % ROWS;
  uint d = r0 + r;
  if (d < N) {
    float v = 0;
    for (uint g = 0; g < SG; g++) v += red[g][m][r];
    float branch = float(bfloat16_t(v));
    bfloat16_t c = count[0];
    for (uint st = 0; st < S; st++) {
      bfloat16_t q = bfloat16_t(float(inj[m * IStride + IOff + st]) / float(c));
      bfloat16_t wgt = bfloat16_t(float(sigmoid_bf16(float(q))) * 2.0f);
      uint o = (m * S + st) * N + d;
      out[o] = bfloat16_t(float(residual[o]) + float(bfloat16_t(float(wgt) * branch)));
    }
  }
}
`},
})

func mxfp8QMVShape(m, n, k int) (rows, sg, vpl int) {
	rows, sg = 1, 2
	if m <= 2 {
		rows = 2
	}
	switch {
	case n <= 1024:
		sg = 8
	case n <= 4096:
		sg = 4
	}
	for sg > 1 && k%(256*sg) != 0 {
		sg /= 2
	}
	vpl = 8
	return rows, sg, vpl
}

func mxfp8QMV(x, w, s *mlx.Array, m, n, k int) *mlx.Array {
	return mxfp8QMVTo(x, w, s, m, n, k, []int32{int32(m), int32(n)})
}

// mxfp8QMVTo is mxfp8QMV with the output in shape out; x may have any shape
// holding m rows of k.
func mxfp8QMVTo(x, w, s *mlx.Array, m, n, k int, outShape []int32) *mlx.Array {
	rows, sg, vpl := mxfp8QMVShape(m, n, k)
	out, ok := mxfp8QMVKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, w, s},
		Ints: []mlx.KernelIntArg{
			{Name: "K", Value: k}, {Name: "N", Value: n}, {Name: "M", Value: m},
			{Name: "ROWS", Value: rows}, {Name: "SG", Value: sg}, {Name: "VPL", Value: vpl},
		},
		Outputs:     []mlx.KernelOutput{{Name: "y", Shape: outShape, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{32 * sg, (n + rows - 1) / rows, 1},
		ThreadGroup: [3]int{32 * sg, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

func (f *fastMXFP8) Forward(x *mlx.Array) *mlx.Array {
	dims := x.Dims()
	k := dims[len(dims)-1]
	m := 1
	for _, d := range dims[:len(dims)-1] {
		m *= d
	}
	if m <= mxfp8MaxRows && x.DType() == mlx.DTypeBFloat16 && f.Bias == nil && k == f.Weight.Dim(1)*4 {
		n := f.Weight.Dim(0)
		out := append([]int32(nil), dims32(x)...)
		out[len(out)-1] = int32(n)
		if y := mxfp8QMVTo(x, f.Weight, f.Scales, m, n, k, out); y != nil {
			return y
		}
	}
	return f.QuantizedLinear.Forward(x)
}

// forwardInject returns residual with this projection of x injected into its
// streams (see mxfp8QMVInjectKernel), or nil when x is not decode-shaped.
// residual is [..., S*N]; inj holds the stream logits at column iOff.
func (f *fastMXFP8) forwardInject(x, residual, inj *mlx.Array, iOff int, count *mlx.Array, streams int) *mlx.Array {
	dims := x.Dims()
	k := dims[len(dims)-1]
	m := 1
	for _, d := range dims[:len(dims)-1] {
		m *= d
	}
	n := f.Weight.Dim(0)
	if m > mxfp8MaxRows || x.DType() != mlx.DTypeBFloat16 || f.Bias != nil || k != f.Weight.Dim(1)*4 ||
		residual.DType() != mlx.DTypeBFloat16 || inj.DType() != mlx.DTypeBFloat16 || count.DType() != mlx.DTypeBFloat16 ||
		residual.Size() != m*streams*n || inj.Size()%m != 0 {
		return nil
	}
	rows, sg, vpl := mxfp8QMVShape(m, n, k)
	out, ok := mxfp8QMVInjectKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, f.Weight, f.Scales, residual, inj, count},
		Ints: []mlx.KernelIntArg{
			{Name: "K", Value: k}, {Name: "N", Value: n}, {Name: "M", Value: m},
			{Name: "ROWS", Value: rows}, {Name: "SG", Value: sg}, {Name: "VPL", Value: vpl},
			{Name: "S", Value: streams}, {Name: "IStride", Value: inj.Size() / m}, {Name: "IOff", Value: iOff},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: dims32(residual), DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{32 * sg, (n + rows - 1) / rows, 1},
		ThreadGroup: [3]int{32 * sg, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}
