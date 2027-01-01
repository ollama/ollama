package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// mxfp8DotMetal decodes E4M3 codes through binary16: a code's sign,
// exponent and mantissa land in a binary16 number's sign, low exponent bits
// and top mantissa bits, at a bias 8 binades too low that also maps the
// E4M3 subnormals onto binary16 subnormals. Multiplication by 256 restores
// the bias before the dot product. Preserve both NaN codes in imported
// weights as MLX's vector kernels do.
const mxfp8DotMetal = `
inline half2 e4m3_pair(uint w) {
    uint bits = ((w & 0x80u) << 8) | ((w & 0x7fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7f00u) << 15);
    // Only magnitude 0x7f carries into bit 14 on adding one E4M3 step.
    // Set that exponent bit for NaN. Neither half can carry into the other.
    return as_type<half2>(bits | ((bits + 0x00800080u) & 0x40004000u));
}

// The four codes of a word, low byte first, at their values.
inline float4 e4m3_values(uint w) {
    return float4(float2(e4m3_pair(w) * 256.0h), float2(e4m3_pair(w >> 16) * 256.0h));
}

// mxfp8_scale decodes an E8M0 block scale, 2^(s - 127), as MLX does: code 0
// is 2^-127, below float's normal range, and code 255 is NaN.
inline float mxfp8_scale(uchar s) {
    return as_type<float>(s == 0 ? 0x400000u : s == 0xff ? 0x7fc00000u : uint(s) << 23);
}

// A row-contiguous view may begin at an odd BF16 offset. Reading it
// through a uint pointer would require a four-byte aligned base.
inline float4 bf16_values(const device bfloat16_t* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

// qmv_fast accumulates eight fused products in order. Splitting the sum
// loses small terms on cancellation, and rounding an individual product
// can overflow before the addition. qmv_wide accumulates eight dot4s.
template <uint Rows>
inline float add_products(float total, float4 x, float4 w) {
    if (Rows == 1) {
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            total = fma(x[j], w[j], total);
        }
        return total;
    }
    return total + dot(x, w);
}

// Single-row scaled dots round before addition. Multi-row dots contract
// with the preceding sum on the same lane, 16 scale blocks apart.
template <uint Rows>
inline float add_scaled_dot(float total, float value, float scale) {
#pragma clang fp contract(off)
    return Rows == 1 ? total + value * scale : fma(value, scale, total);
}

template <uint Rows>
inline float reduce_projection(float v) {
    if (Rows == 1) {
        return simd_sum(v);
    }
#pragma unroll
    for (uint step = 8; step > 0; step >>= 1) {
        v += simd_shuffle_xor(v, step);
    }
    return v;
}
`

// mxfp8Linear returns l when it is a plain 2-D MXFP8 quantized linear a row
// kernel can serve, else nil.
func mxfp8Linear(l nn.LinearLayer) *nn.QuantizedLinear {
	q, ok := l.(*nn.QuantizedLinear)
	if !ok || q.Mode != "mxfp8" || q.Bits != 8 || q.GroupSize != 32 || q.Bias != nil || q.QBiases != nil || q.GlobalScale != nil ||
		q.Weight.NumDims() != 2 || q.Scales == nil {
		return nil
	}
	return q
}

// rowsSlot binds an MXFP8 projection to a multi-output launch. Leave
// plain BF16 layers on MLX, whose GEMV uses a different reduction order.
func rowsSlot(l nn.LinearLayer, out, column int) *mxfp8RowsSlot {
	if q := mxfp8Linear(l); q != nil {
		return &mxfp8RowsSlot{Weight: q.Weight, Scales: q.Scales, Out: out, Column: column}
	}
	return nil
}

// matchesMXFP8Weight checks the packed words and the scale for each 32 codes.
// Fused kernels read the same layout as the standalone projections.
func matchesMXFP8Weight(weight, scales *mlx.Array, inputs int) bool {
	return inputs > 0 && inputs%32 == 0 &&
		weight.NumDims() == 2 && weight.DType() == mlx.DTypeUint32 && weight.Dim(0) > 0 && weight.Dim(1) == inputs/4 &&
		scales != nil && scales.NumDims() == 2 && scales.DType() == mlx.DTypeUint8 &&
		scales.Dim(0) == weight.Dim(0) && scales.Dim(1) == inputs/32
}

// The row kernels follow MLX's qmv_fast and qmv_wide reduction order.
// Other widths can select qmv_quad or qmv. From six rows, leave shapes
// eligible for matrix kernels to MLX, which may scale before multiplying.
func mxfp8VectorScale(rows, inputs, outputs int) bool {
	if rows < 1 || rows > mxfp8RowsMaxRows || inputs < 256 || inputs%256 != 0 {
		return false
	}
	if rows < 6 {
		return true
	}
	if outputs%16 == 0 {
		mma := inputs >= 512 && outputs >= 512 && int64(inputs)*int64(outputs) >= 1<<22
		nax := inputs >= 1024 && outputs >= 1024 && outputs%32 == 0
		splitK := rows == 8 && outputs%64 == 0 && outputs >= 2048 && outputs <= 8192
		if mma || nax || splitK {
			return false
		}
	}
	// Older GPUs can cross over to matrix multiplication before row nine.
	if max(inputs, outputs) > 4096 {
		gen, size := mlx.AppleGPU(mlx.KernelArchitecture())
		return gen >= 15 || size == 'd'
	}
	return true
}

// Return the flat row count only for layouts the projection can read.
func mxfp8ProjectionShape(x, weight, scales *mlx.Array) int {
	if !mlx.MetalIsAvailable() || x.NumDims() != 2 && x.NumDims() != 3 || x.DType() != mlx.DTypeBFloat16 {
		return 0
	}
	inputs := x.Dim(-1)
	if !matchesMXFP8Weight(weight, scales, inputs) {
		return 0
	}
	rows := x.Size() / inputs
	if !mxfp8VectorScale(rows, inputs, weight.Dim(0)) {
		return 0
	}
	return rows
}

// mxfp8Project reuses weights across a small batch. For large matrices
// keep MLX's single-vector and matrix kernels.
func mxfp8Project(l nn.LinearLayer, x *mlx.Array) *mlx.Array {
	q := mxfp8Linear(l)
	if q == nil || x.NumDims() < 2 || x.NumDims() > 3 || x.Dim(-1) < 1 {
		return l.Forward(x)
	}
	inputs, outputs := x.Dim(-1), q.Weight.Dim(0)
	rows := x.Size() / inputs
	if inputs >= 1024 && outputs >= 1024 && (rows < 2 || rows > 5) {
		return l.Forward(x)
	}
	// Narrow outputs need more independent groups to keep the GPU busy.
	channels := mxfp8RowsChannels
	if outputs <= 512 || rows == 2 || rows == 3 {
		channels = 1
	}
	if y := mxfp8Rows(x, q.Weight, q.Scales, channels, mxfp8RowsSimdgroups); y != nil {
		return y
	}
	return l.Forward(x)
}
