package inkling2

import (
	"math"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// The 8-bit tensor short products run the attention projections' 8-bit
// affine weights (group 64) on the matrix units. MLX packs four codes a word,
// low byte first, so the weight is a row-major [N, K] matrix of uint8 codes
// that the matrix units multiply by BF16 rows exactly: each group's dot
// product of a row with the codes, sum_k x_k q_k, is scaled by the group's
// scale and gains its bias times the row's sum over the group, s*sum(x q) +
// b*sum(x), the affine dequantization applied after the product. Every row
// count runs the same 16-row products over the same groups in the same
// order, so a row's result depends only on that row. The SIMD 8-bit kernels
// sum per weight instead; these run only for batched forwards
// (batchedTensorQ8).

// batchedTensorQ8 reports whether a forward of seqs requests and rows rows
// runs its 8-bit projections on the matrix units: where the routed experts'
// plan already leaves the vector gathers' order (newNVFP4ExpertPlan, four
// requests and 16 rows), whose results a lone request's decode need not
// match. A 16-row verification forward's 8-bit projections take 3 ms less on
// the matrix units than in SIMD groups, but a lone row's take 1.1 ms more,
// so decode and short verification keep the SIMD kernels.
func batchedTensorQ8(seqs, rows int) bool {
	return seqs >= 4 && rows >= 16
}

// tensorQ8Group is the affine group, one matrix product along K.
const tensorQ8Group = 64

// tensorQ8Core is tensorMatmulCore for 8-bit weights: each group's product
// runs alone, and its scale and bias apply before it joins the slice's sums.
// TM_A(k) is the activation tile at k, TM_ROW(m) its row m's BF16 inputs
// and TM_ROWS its rows.
const tensorQ8Core = `
constexpr int kTile = 64, columnsPerBlock = 16;
const uint columns = weight_shape[0];
const uint s = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint block = s % Blocks, part = s / Blocks;
TM_BLOCKS
const uint first = block_first(block);
constexpr matmul2d_descriptor shape(16, columnsPerBlock, kTile, false, true, false,
                                    matmul2d_descriptor::mode::multiply);
matmul2d<shape, execution_simdgroup> mm;
using operand = tensor<device bfloat, dims, tensor_inline>;
using codes = tensor<device uint8_t, dims, tensor_inline>;
auto sums = mm.template get_destination_cooperative_tensor<operand, codes, float>();
for (uint i = 0; i < sums.get_capacity(); ++i) sums[i] = 0.0f;
threadgroup float rowSums[Split * Blocks * 4 * 16];
threadgroup float* mine16 = rowSums + s * 4 * 16;
constexpr uint slice = Width / Split, groups = Width / kTile;
static_assert(slice % (4 * kTile) == 0, "a SIMD group sums whole runs of four groups");
for (uint k0 = part * slice; k0 < (part + 1) * slice; k0 += 4 * kTile) {
const uint g0 = k0 / kTile;
// The four groups' products issue together, then their scales and biases
// apply in group order.
auto d0 = mm.template get_destination_cooperative_tensor<operand, codes, float>();
auto d1 = mm.template get_destination_cooperative_tensor<operand, codes, float>();
auto d2 = mm.template get_destination_cooperative_tensor<operand, codes, float>();
auto d3 = mm.template get_destination_cooperative_tensor<operand, codes, float>();
device uint8_t* wbase = (device uint8_t*)weight + size_t(first) * Width + k0;
operand a0 = TM_A(k0);
codes w0 = codes(wbase, dims(kTile, columnsPerBlock), strides{1, Width});
operand a1 = TM_A(k0 + kTile);
codes w1 = codes(wbase + kTile, dims(kTile, columnsPerBlock), strides{1, Width});
operand a2 = TM_A(k0 + 2 * kTile);
codes w2 = codes(wbase + 2 * kTile, dims(kTile, columnsPerBlock), strides{1, Width});
operand a3 = TM_A(k0 + 3 * kTile);
codes w3 = codes(wbase + 3 * kTile, dims(kTile, columnsPerBlock), strides{1, Width});
mm.run(a0, w0, d0);
mm.run(a1, w1, d1);
mm.run(a2, w2, d2);
mm.run(a3, w3, d3);
// Each row's sum over each group in order: lane 2m+p sums row m's groups
// 2p and 2p+1.
{
    const uint m = lane / 2, piece = lane % 2;
    for (uint h = 0; h < 2; ++h) {
        const uint g = 2 * piece + h;
        float rowSum = 0.0f;
        if (m < uint(TM_ROWS)) {
            const device bfloat* src = TM_ROW(m) + k0 + g * kTile;
            for (uint j = 0; j < kTile; ++j) rowSum += float(src[j]);
        }
        mine16[g * 16 + m] = rowSum;
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = 0; i < sums.get_capacity(); ++i) {
    if (!d0.is_valid_element(i)) continue;
    const auto at = d0.get_multidimensional_index(i);
    const size_t q = size_t(first + at[0]) * groups + g0;
    const uint row = at[1];
    float sum = sums[i];
    sum += float(scales[q]) * d0[i] + float(biases[q]) * mine16[row];
    sum += float(scales[q + 1]) * d1[i] + float(biases[q + 1]) * mine16[16 + row];
    sum += float(scales[q + 2]) * d2[i] + float(biases[q + 2]) * mine16[32 + row];
    sum += float(scales[q + 3]) * d3[i] + float(biases[q + 3]) * mine16[48 + row];
    sums[i] = sum;
}
simdgroup_barrier(mem_flags::mem_threadgroup);
}
threadgroup float partials[Split * Blocks * 16 * columnsPerBlock];
tensor<threadgroup float, dims, tensor_inline> mine(partials + s * 16 * columnsPerBlock, dims(columnsPerBlock, 16),
                                                    strides{1, columnsPerBlock});
sums.store(mine);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (Split > 1) {
    for (uint i = thread_index_in_threadgroup; i < Blocks * 16 * columnsPerBlock; i += Split * Blocks * 32) {
        float sum = partials[i];
        for (uint t = 1; t < Split; ++t) sum += partials[t * Blocks * 16 * columnsPerBlock + i];
        partials[i] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#define FINAL_SUM(at, row, col) partials[((at) * 16 + (row)) * columnsPerBlock + (col)]
`

// tensorQ8Plan plans an 8-bit product of width K: the BF16 plan's split, its
// slices whole groups.
func tensorQ8Plan(columns, width int, weight, scales, biases *mlx.Array) (tensorMatmulPlan, bool) {
	if !tensorMatmulAvailable() || probeNoTensorQ8 || weight == nil || scales == nil || biases == nil || // PROBE
		weight.NumDims() != 2 || weight.DType() != mlx.DTypeUint32 || weight.Dim(1)*4 != width ||
		scales.DType() != mlx.DTypeBFloat16 || biases.DType() != mlx.DTypeBFloat16 ||
		scales.Dim(0) != columns || scales.Dim(1)*tensorQ8Group != width || biases.Dim(0) != columns || biases.Dim(1) != scales.Dim(1) ||
		uint64(weight.Size())*4 > math.MaxUint32 {
		return tensorMatmulPlan{}, false
	}
	plan, ok := planTensorMatmul(columns, width)
	plan.kTile = tensorQ8Group
	if probeTQ8Chunks > 0 && plan.split%probeTQ8Chunks == 0 { // PROBE
		plan.split /= probeTQ8Chunks
	}
	if probeTMBlocks > 0 { // PROBE
		plan.blocks = probeTMBlocks
	}
	return plan, ok
}

// tensorShortMatmulQ8 is tensorShortMatmul for an 8-bit affine weight
// [N, K/4] (uint32) with BF16 scales and biases [N, K/64] and a BF16 x
// [rows, K], with BF16 results. It returns nil when the device or shape is
// unsupported.
func tensorShortMatmulQ8(x, weight, scales, biases *mlx.Array) *mlx.Array {
	if x == nil || x.NumDims() != 2 || x.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	rows, width := x.Dim(0), x.Dim(1)
	if rows < 1 || rows > tensorMatmulRows || weight == nil {
		return nil
	}
	columns := weight.Dim(0)
	plan, ok := tensorQ8Plan(columns, width, weight, scales, biases)
	if !ok {
		return nil
	}
	span := 16 * plan.blocks
	result, ok := tensorShortMatmulQ8Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, biases},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: mlx.DTypeBFloat16}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Split", Value: plan.split},
			{Name: "Blocks", Value: plan.blocks},
			{Name: "CapBits", Value: 0},
		},
		Outputs:     []mlx.KernelOutput{{Name: "tensor_short_matmul_q8", Shape: []int32{int32(rows), int32(columns)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{(columns + span - 1) / span * 32 * plan.split * plan.blocks, 1, 1},
		ThreadGroup: [3]int{32 * plan.split * plan.blocks, 1, 1},
	})
	if !ok {
		return nil
	}
	return result[0]
}

var tensorShortMatmulQ8Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_tensor_short_matmul_q8",
	Inputs:  []string{"x", "weight", "scales", "biases"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: tensorMatmulHeader, Source: strings.NewReplacer(
		"TM_BLOCKS", tensorPlainBlocks,
		"TM_ROWS", "x_shape[0]",
		"TM_ROW(m)", "((device bfloat*)x + (m) * Width)",
	).Replace("#define TM_A(k) operand((device bfloat*)x + (k), dims(kTile, int(x_shape[0])), strides{1, Width})\n"+tensorQ8Core) + tensorShortEpilogue},
})

// tensorGroupedMatmulQ8 is tensorGroupedMatmul for an 8-bit affine weight.
func tensorGroupedMatmulQ8(x *mlx.Array, rows, rowStride, groupStride int, ends [2]int, weight, scales, biases, squares *mlx.Array, scaled, partials int, epsilon float32) *mlx.Array {
	if x.DType() != mlx.DTypeBFloat16 || rows < 1 || rows > tensorMatmulRows {
		return nil
	}
	columns, width := weight.Dim(0), weight.Dim(1)*4
	for _, n := range []int{ends[0], ends[1] - ends[0], columns - ends[1]} {
		if n > 0 && n < 16 {
			return nil
		}
	}
	blocks := (ends[0]+15)/16 + (ends[1]-ends[0]+15)/16 + (columns-ends[1]+15)/16
	plan, ok := tensorQ8Plan(columns, width, weight, scales, biases)
	if !ok {
		return nil
	}
	out, ok := tensorGroupedMatmulQ8Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, squares, weight, scales, biases},
		Ints: []mlx.KernelIntArg{
			{Name: "Total", Value: rows},
			{Name: "Width", Value: width},
			{Name: "Split", Value: plan.split},
			{Name: "Blocks", Value: plan.blocks},
			{Name: "RowStride", Value: rowStride},
			{Name: "GroupStride", Value: groupStride},
			{Name: "End0", Value: ends[0]},
			{Name: "End1", Value: ends[1]},
			{Name: "Scaled", Value: scaled},
			{Name: "Partials", Value: partials},
			{Name: "EpsBits", Value: int(math.Float32bits(epsilon))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "tensor_grouped_matmul_q8", Shape: []int32{int32(rows), int32(columns)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{(blocks + plan.blocks - 1) / plan.blocks * 32 * plan.split * plan.blocks, 1, 1},
		ThreadGroup: [3]int{32 * plan.split * plan.blocks, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var tensorGroupedMatmulQ8Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_tensor_grouped_matmul_q8",
	Inputs:  []string{"x", "squares", "weight", "scales", "biases"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: tensorMatmulHeader, Source: strings.NewReplacer(
		"TM_BLOCKS", tensorGroupBlocks,
		"TM_ROWS", "Total",
		"TM_ROW(m)", "((device bfloat*)x + block_group(block) * GroupStride + (m) * RowStride)",
	).Replace("#define TM_A(k) operand((device bfloat*)x + block_group(block) * GroupStride + (k), dims(kTile, Total), strides{1, RowStride})\n"+tensorQ8Core) + tensorGroupedEpilogue},
})

// tensorProjectConvQ8 is tensorProjectConv for an 8-bit affine weight.
func tensorProjectConvQ8(x, weight, scales, biases, state, conv, residual *mlx.Array, total, tokens, taps, hasResidual int, scale float32, dtype mlx.DType) (out, product, next *mlx.Array) {
	if x.DType() != mlx.DTypeBFloat16 || total > tensorMatmulRows {
		return nil, nil, nil
	}
	columns, width := weight.Dim(0), x.Dim(1)
	plan, ok := tensorQ8Plan(columns, width, weight, scales, biases)
	if !ok {
		return nil, nil, nil
	}
	seqs := total / tokens
	span := 16 * plan.blocks
	result, ok := tensorProjectConvQ8Kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, biases, state, conv, residual},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: total},
			{Name: "Tokens", Value: tokens},
			{Name: "Width", Value: width},
			{Name: "Taps", Value: taps},
			{Name: "HasResidual", Value: hasResidual},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
			{Name: "Split", Value: plan.split},
			{Name: "Blocks", Value: plan.blocks},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "project_conv", Shape: []int32{int32(seqs), int32(tokens), int32(columns)}, DType: dtype},
			{Name: "project_conv_product", Shape: []int32{int32(seqs), int32(tokens), int32(columns)}, DType: mlx.DTypeBFloat16},
			{Name: "project_conv_next", Shape: []int32{int32(seqs), int32(taps - 1), int32(columns)}, DType: mlx.DTypeBFloat16},
		},
		Grid:        [3]int{(columns + span - 1) / span * 32 * plan.split * plan.blocks, 1, 1},
		ThreadGroup: [3]int{32 * plan.split * plan.blocks, 1, 1},
	})
	if !ok {
		return nil, nil, nil
	}
	return result[0], result[1], result[2]
}

var tensorProjectConvQ8Kernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_tensor_project_conv_q8",
	Inputs:  []string{"x", "weight", "scales", "biases", "state", "conv", "residual"},
	Outputs: []string{"out", "product", "next"},
	Metal: mlx.KernelSource{Header: tensorMatmulHeader, Source: strings.NewReplacer(
		"TM_BLOCKS", tensorPlainBlocks,
		"TM_ROWS", "Rows",
		"TM_ROW(m)", "((device bfloat*)x + (m) * Width)",
	).Replace("#define TM_A(k) operand((device bfloat*)x + (k), dims(kTile, Rows), strides{1, Width})\n"+tensorQ8Core) + tensorProjectConvEpilogue},
})
