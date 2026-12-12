package qwen4_exp

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// mxfp8DecodeMetal decodes E4M3 codes through binary16: a code's sign,
// exponent and mantissa land in a binary16 number's sign, low exponent bits
// and top mantissa bits, at a bias 8 binades too low that also maps the
// E4M3 subnormals onto binary16 subnormals. The x256 that restores the bias
// folds into the block scale. As in MLX's fp_qmv_mma kernel, the NaN code
// decodes as 480: carrying it would slow every decode, and quantizing finite
// weights never produces it.
const mxfp8DecodeMetal = `
inline half2 e4m3_pair(uint w) {
    return as_type<half2>(((w & 0x80u) << 8) | ((w & 0x7fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7f00u) << 15));
}

// The four codes of a word, low byte first, 2^-8 times their values.
inline float4 e4m3_word(uint w) {
    return float4(float2(e4m3_pair(w)), float2(e4m3_pair(w >> 16)));
}

// mxfp8_scale decodes an E8M0 block scale times the 256 e4m3_word leaves
// out, 2^(s - 119), as two factors: scales past 246 need a larger exponent
// than a float has, and the second factor carries the excess. Code 255 is NaN.
inline float2 mxfp8_scale(uchar s) {
    uint e = min(uint(s) + 8u, 254u);
    return float2(as_type<float>(s == 0xff ? 0x7fc00000u : e << 23), as_type<float>((uint(s) + 135u - e) << 23));
}

// The four codes of a word at their block's scale. Applying the factors in
// turn gives every code its exact value, overflowing only where that value
// does. The second factor, at most 2^9, multiplies the binary16 codes, where
// it is exact (Metal keeps binary16 subnormals) and cheaper than a second
// float multiply.
inline float4 mxfp8_word(uint w, float2 scale) {
    half2 excess = half2(half(scale.y));
    return float4(float2(e4m3_pair(w) * excess), float2(e4m3_pair(w >> 16) * excess)) * scale.x;
}

// The bf16 values in the low and high halves of a word of activations.
inline float bf16_low(uint pair) {
    return as_type<float>(pair << 16);
}

inline float bf16_high(uint pair) {
    return as_type<float>(pair & 0xffff0000u);
}

`

// mxfp8MMACore is the SIMD-group MMA every projection kernel shares: one SIMD
// group's part of an 8-output tile's contraction against every row tile of x,
// with the split parts of a tile reduced through threadgroup memory. The
// caller maps tiles onto threadgroups and writes the epilogue. MLX's
// thread-position shorthands exist only in kernel sources, so the lanes come
// in as arguments here.
const mxfp8MMACore = mxfp8DecodeMetal + `
// mxfp8_mma_tile leaves the tile's sums in c on the lanes of part 0, on every
// lane when Split is 1, with fm and fn set to the lane's output column and x
// rows within its 8x8 SIMD-group matrix. partial holds one float per lane per
// x row for every SIMD group of the threadgroup. Only the row tile count is a
// template argument, so a row count's first launch reuses its tile count's
// pipeline instead of compiling one.
template <typename T, uint RowTiles, uint Inputs, uint Outputs, uint Split>
inline void mxfp8_mma_tile(
    const device T* x,
    uint rows,
    const device uint* weight,
    const device uchar* scales,
    uint tile,
    uint sg,
    uint lane,
    threadgroup float* partial,
    thread float* c,
    thread uint& fm,
    thread uint& fn) {
constexpr uint Blocks = Inputs / 32;
constexpr uint PerPart = Blocks / Split;
uint part = sg % Split;
// The lane's elements of an 8x8 SIMD-group matrix: row fm, columns fn and fn + 1.
uint quad = lane / 4;
fm = (quad & 4) + (lane / 2) % 4;
fn = (quad & 2) * 2 + (lane % 2) * 2;
uint n = min(tile * 8 + fm, uint(Outputs - 1));
const device uchar* wrow = (const device uchar*)weight + size_t(n) * Inputs;
const device uchar* srow = scales + size_t(n) * Blocks;
const device uchar* xrow[RowTiles * 2];
#pragma unroll
for (uint t = 0; t < RowTiles; ++t) {
    xrow[2 * t] = (const device uchar*)x + size_t(min(t * 8 + fn, rows - 1)) * Inputs * 2 + (fm / 2) * 16;
    xrow[2 * t + 1] = (const device uchar*)x + size_t(min(t * 8 + fn + 1, rows - 1)) * Inputs * 2 + (fm / 2) * 16;
}
bool odd = fm % 2 == 1;
simdgroup_float8x8 acc[RowTiles];
#pragma unroll
for (uint t = 0; t < RowTiles; ++t) {
    acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}
for (uint b = part * PerPart; b < (part + 1) * PerPart; ++b) {
    uint2 codes = *(const device uint2*)(wrow + b * 32 + fn * 4);
    float2 scale = mxfp8_scale(srow[b]);
    float4 lo = mxfp8_word(codes.x, scale), hi = mxfp8_word(codes.y, scale);
    uint4 xs[RowTiles * 2];
#pragma unroll
    for (uint i = 0; i < RowTiles * 2; ++i) {
        xs[i] = *(const device uint4*)(xrow[i] + b * 64);
    }
#pragma unroll
    for (uint step = 0; step < 4; ++step) {
        simdgroup_float8x8 a;
        float4 w = step < 2 ? lo : hi;
        a.thread_elements()[0] = (step % 2 == 0) ? w.x : w.z;
        a.thread_elements()[1] = (step % 2 == 0) ? w.y : w.w;
#pragma unroll
        for (uint t = 0; t < RowTiles; ++t) {
            uint p0 = xs[2 * t][step], p1 = xs[2 * t + 1][step];
            simdgroup_float8x8 bm;
            bm.thread_elements()[0] = as_type<float>(odd ? (p0 & 0xffff0000u) : (p0 << 16));
            bm.thread_elements()[1] = as_type<float>(odd ? (p1 & 0xffff0000u) : (p1 << 16));
            simdgroup_multiply_accumulate(acc[t], a, bm, acc[t]);
        }
    }
}
#pragma unroll
for (uint t = 0; t < RowTiles; ++t) {
    c[2 * t] = acc[t].thread_elements()[0];
    c[2 * t + 1] = acc[t].thread_elements()[1];
}
if (Split > 1) {
#pragma unroll
    for (uint i = 0; i < RowTiles * 2; ++i) {
        partial[(sg * (RowTiles * 2) + i) * 32 + lane] = c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        for (uint p = 1; p < Split; ++p) {
#pragma unroll
            for (uint i = 0; i < RowTiles * 2; ++i) {
                c[i] += partial[((sg + p) * (RowTiles * 2) + i) * 32 + lane];
            }
        }
    }
}
}
`

// mxfp8ProjectionShape checks the contract every MXFP8 projection kernel
// shares — BF16 x whose leading dimensions flatten to rows, against an MXFP8
// weight [outputs, inputs/4] with [outputs, inputs/32] E8M0 block scales —
// with the row cap and inputs multiple each entry adds. It returns the flat
// row count, or 0 when the launch must decline.
func mxfp8ProjectionShape(x, weight, scales *mlx.Array, maxRows, inputMultiple int) int {
	if !mlx.MetalIsAvailable() || x.NumDims() != 2 && x.NumDims() != 3 || x.DType() != mlx.DTypeBFloat16 ||
		weight.NumDims() != 2 || weight.DType() != mlx.DTypeUint32 || scales.NumDims() != 2 || scales.DType() != mlx.DTypeUint8 {
		return 0
	}
	inputs, outputs := x.Dim(x.NumDims()-1), weight.Dim(0)
	rows := x.Size() / inputs
	if rows < 1 || rows > maxRows || inputs%inputMultiple != 0 || weight.Dim(1) != inputs/4 ||
		scales.Dim(0) != outputs || scales.Dim(1) != inputs/32 {
		return 0
	}
	return rows
}

// mxfp8MMA multiplies x [rows, inputs] in BF16, rows at most 32, by an MXFP8
// weight [outputs, inputs/4] with E8M0 block scales on SIMD-group matrices:
// each SIMD group accumulates an 8-output tile, against the rows in 8-row
// tiles, over its part of the inputs; split SIMD groups of a tile add their
// parts in threadgroup memory. Within a 32-input scale block the contraction
// runs in a permuted order that gives every lane contiguous weight and
// activation loads. It returns x's shape with the last dimension replaced by
// the outputs, in BF16, or nil when the kernel cannot take the inputs. The
// kernel reads every dimension but the last as one flat row range, which the
// caller's reshape used to materialize before each launch.
func mxfp8MMA(x, weight, scales *mlx.Array, split, tilesPerGroup int) *mlx.Array {
	rows := mxfp8ProjectionShape(x, weight, scales, 32, 32)
	if rows == 0 {
		return nil
	}
	inputs, outputs := x.Dim(x.NumDims()-1), weight.Dim(0)
	blocks := inputs / 32
	simdgroups := split * tilesPerGroup
	if split < 1 || blocks%split != 0 || simdgroups > mxfp8MMAMaxSimdgroups {
		return nil
	}
	tiles := (outputs + 7) / 8
	groups := (tiles + tilesPerGroup - 1) / tilesPerGroup
	out, ok := mxfp8MMAKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rank", Value: x.NumDims()},
			{Name: "RowTiles", Value: (rows + 7) / 8},
			{Name: "Inputs", Value: inputs},
			{Name: "Outputs", Value: outputs},
			{Name: "Split", Value: split},
			{Name: "TilesPerGroup", Value: tilesPerGroup},
		},
		Outputs:     []mlx.KernelOutput{{Name: "out", Shape: kernelTailShape(x, outputs), DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{groups * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var mxfp8MMAKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_mxfp8_mma",
	Inputs:  []string{"x", "weight", "scales"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: mxfp8MMACore, Source: `
uint rows = (Rank == 3) ? uint(x_shape[0]) * uint(x_shape[1]) : uint(x_shape[0]);
threadgroup float partial[TilesPerGroup * Split][RowTiles * 2][32];
uint sg = simdgroup_index_in_threadgroup;
uint tile = threadgroup_position_in_grid.x * TilesPerGroup + sg / Split;
float c[RowTiles * 2];
uint fm, fn;
mxfp8_mma_tile<T, RowTiles, Inputs, Outputs, Split>(x, rows, weight, scales, tile, sg, thread_index_in_simdgroup, partial[0][0], c, fm, fn);
uint col = tile * 8 + fm;
if (sg % Split == 0 && col < Outputs) {
#pragma unroll
    for (uint t = 0; t < RowTiles; ++t) {
        uint m = t * 8 + fn;
        if (m < rows) {
            out[m * Outputs + col] = T(c[2 * t]);
        }
        if (m + 1 < rows) {
            out[(m + 1) * Outputs + col] = T(c[2 * t + 1]);
        }
    }
}
`},
})

// mxfp8MMASiLU is mxfp8MMA with the hyper-connection's silu(x / count) folded
// into the epilogue of the first siluWidth outputs: it returns the raw
// projection, [rows, outputs] in BF16, and its silu'd [rows, siluWidth] head,
// or two nils when the kernel cannot take the inputs.
func mxfp8MMASiLU(x, weight, scales *mlx.Array, split, tilesPerGroup int, count float32, siluWidth int) (raw, silu *mlx.Array) {
	rows := mxfp8ProjectionShape(x, weight, scales, 32, 32)
	inputs, outputs := x.Dim(x.NumDims()-1), weight.Dim(0)
	blocks := inputs / 32
	simdgroups := split * tilesPerGroup
	if rows == 0 || split < 1 || blocks%split != 0 || simdgroups > mxfp8MMAMaxSimdgroups || siluWidth < 0 || siluWidth > outputs {
		return nil, nil
	}
	tiles := (outputs + 7) / 8
	groups := (tiles + tilesPerGroup - 1) / tilesPerGroup
	out, ok := mxfp8MMASiLUKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales},
		DTypes: []mlx.KernelDTypeArg{{Name: "T", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rank", Value: x.NumDims()},
			{Name: "RowTiles", Value: (rows + 7) / 8},
			{Name: "Inputs", Value: inputs},
			{Name: "Outputs", Value: outputs},
			{Name: "Split", Value: split},
			{Name: "TilesPerGroup", Value: tilesPerGroup},
			{Name: "SiluWidth", Value: siluWidth},
			{Name: "CountBits", Value: int(math.Float32bits(count))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: kernelTailShape(x, outputs), DType: mlx.DTypeBFloat16},
			{Name: "silu", Shape: kernelTailShape(x, siluWidth), DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{groups * 32 * simdgroups, 1, 1},
		ThreadGroup: [3]int{32 * simdgroups, 1, 1},
	})
	if !ok {
		return nil, nil
	}
	return out[0], out[1]
}

var mxfp8MMASiLUKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_mxfp8_mma_silu",
	Inputs:  []string{"x", "weight", "scales"},
	Outputs: []string{"out", "silu"},
	Metal: mlx.KernelSource{Header: mxfp8MMACore + hcActivationMetal, Source: `
uint rows = (Rank == 3) ? uint(x_shape[0]) * uint(x_shape[1]) : uint(x_shape[0]);
threadgroup float partial[TilesPerGroup * Split][RowTiles * 2][32];
uint sg = simdgroup_index_in_threadgroup;
uint tile = threadgroup_position_in_grid.x * TilesPerGroup + sg / Split;
float c[RowTiles * 2];
uint fm, fn;
mxfp8_mma_tile<T, RowTiles, Inputs, Outputs, Split>(x, rows, weight, scales, tile, sg, thread_index_in_simdgroup, partial[0][0], c, fm, fn);
uint col = tile * 8 + fm;
if (sg % Split != 0 || col >= Outputs) {
    return;
}
float fcount = as_type<float>(uint(CountBits));
#pragma unroll
for (uint t = 0; t < RowTiles; ++t) {
    uint m = t * 8 + fn;
    if (m < rows) {
        T down = T(c[2 * t]);
        out[m * Outputs + col] = down;
        if (col < SiluWidth) {
            silu[m * SiluWidth + col] = mlx_silu<T>(down, fcount);
        }
    }
    if (m + 1 < rows) {
        T down = T(c[2 * t + 1]);
        out[(m + 1) * Outputs + col] = down;
        if (col < SiluWidth) {
            silu[(m + 1) * SiluWidth + col] = mlx_silu<T>(down, fcount);
        }
    }
}
`},
})

// mxfp8Linear returns l when it is a plain 2-D MXFP8 quantized linear an MMA
// kernel can serve, else nil.
func mxfp8Linear(l nn.LinearLayer) *nn.QuantizedLinear {
	q, ok := l.(*nn.QuantizedLinear)
	if !ok || q.Mode != "mxfp8" || q.Bits != 8 || q.GroupSize != 32 || q.Bias != nil || q.QBiases != nil || q.GlobalScale != nil ||
		q.Weight.NumDims() != 2 {
		return nil
	}
	return q
}

// mxfp8MMAMaxSimdgroups bounds an MMA threadgroup at 512 threads: older GPUs
// cap these pipelines below 1024 (896 on M1).
const mxfp8MMAMaxSimdgroups = 16

// mxfp8MMASplit picks an MMA launch's split-K and tiles per threadgroup: more
// SIMD groups per tile shorten the contraction, until the tiles thin out.
func mxfp8MMASplit(tiles, blocks int) (split, tilesPerGroup int) {
	split = 1
	for split < mxfp8MMAMaxSimdgroups && blocks%(split*2) == 0 && tiles*split < 1024 {
		split *= 2
	}
	return split, max(1, 4/split)
}

// rowsSlot returns l's weight as a slot of a multi-output rows launch writing
// buffer out at column: an MXFP8 projection the kernels take, or an
// unquantized BF16 linear without bias. It returns nil for anything else.
func rowsSlot(l nn.LinearLayer, out, column int) *mxfp8RowsSlot {
	if q := mxfp8Linear(l); q != nil {
		return &mxfp8RowsSlot{Weight: q.Weight, Scales: q.Scales, Out: out, Column: column}
	}
	if lin, ok := l.(*nn.Linear); ok && lin.Bias == nil && lin.Weight.NumDims() == 2 && lin.Weight.DType() == mlx.DTypeBFloat16 {
		return &mxfp8RowsSlot{Weight: lin.Weight, Out: out, Column: column}
	}
	return nil
}

// mxfp8Project is l's forward, through mxfp8MMA for an MXFP8 projection of at
// most 32 rows that the stock matmul would serve with its vector kernel: one
// with fewer than 1024 inputs or outputs.
func mxfp8Project(l nn.LinearLayer, x *mlx.Array) *mlx.Array {
	q := mxfp8Linear(l)
	if q == nil || x.DType() != mlx.DTypeBFloat16 {
		return l.Forward(x)
	}
	dims := x.Dims()
	inputs, outputs := dims[len(dims)-1], q.Weight.Dim(0)
	rows := x.Size() / inputs
	if inputs >= 1024 && outputs >= 1024 {
		// MLX's vector kernel serves each row separately below 6 rows; the row
		// kernel streams the weight once for all of them. The kernels read
		// every dimension but the last as one flat row range and return x's
		// shape, so no reshape brackets the launch.
		if rows >= 2 && rows <= 5 {
			if out := mxfp8Rows(x, q.Weight, q.Scales, mxfp8RowsChannels, mxfp8RowsSimdgroups); out != nil {
				return out
			}
		}
		return l.Forward(x)
	}
	if rows > 32 {
		return l.Forward(x)
	}
	tiles, blocks := (outputs+7)/8, inputs/32
	split, tilesPerGroup := mxfp8MMASplit(tiles, blocks)
	out := mxfp8MMA(x, q.Weight, q.Scales, split, tilesPerGroup)
	if out == nil {
		return l.Forward(x)
	}
	return out
}

// mxfp8ProjectSiLU is mxfp8Project with the hyper-connection's silu(x / count)
// folded into the projection's epilogue: columns below siluWidth also land
// silu'd in a second output, the trailing columns raw only, as the inject
// logits read them. It returns the raw projection and its silu'd head, or two
// nils when the shapes call for another kernel and the caller keeps the graph.
func mxfp8ProjectSiLU(l nn.LinearLayer, x *mlx.Array, count float32, siluWidth int) (raw, silu *mlx.Array) {
	q := mxfp8Linear(l)
	if q == nil || x.DType() != mlx.DTypeBFloat16 {
		return nil, nil
	}
	dims := x.Dims()
	inputs, outputs := dims[len(dims)-1], q.Weight.Dim(0)
	rows := x.Size() / inputs
	if (inputs >= 1024 && outputs >= 1024) || rows > 32 || siluWidth < 0 || siluWidth > outputs {
		return nil, nil
	}
	tiles, blocks := (outputs+7)/8, inputs/32
	split, tilesPerGroup := mxfp8MMASplit(tiles, blocks)
	return mxfp8MMASiLU(x, q.Weight, q.Scales, split, tilesPerGroup, count, siluWidth)
}
