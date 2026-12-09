package inkling2

import (
	"math"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// tensorMatmulRows is the rows one tensor short product computes: the matrix
// units take a 16-row operand whatever the forward's row count.
const tensorMatmulRows = 16

// tensorMatmulPlan is a tensor short product's split of its columns and of
// its reduction over threadgroups and SIMD groups.
type tensorMatmulPlan struct {
	// split SIMD groups each sum one slice of K; blocks column blocks of 16
	// share a threadgroup.
	split, blocks int
	// kTile is the inputs of one matrix product.
	kTile int
}

// planTensorMatmul splits a product's reduction into slices of 256 inputs,
// one SIMD group each, summed in slice order: a split fixed by the width
// alone gives a column the same sums whatever other columns share its
// launch, so a stacked projection matches its separate products. It returns
// false when the shape does not fit the kernel.
func planTensorMatmul(columns, width int) (tensorMatmulPlan, bool) {
	const slice = 256
	if columns < 16 || width%slice != 0 || width/slice > 16 {
		return tensorMatmulPlan{}, false
	}
	kTile := 64
	if probeTMKTile > 0 { // PROBE
		kTile = probeTMKTile
	}
	return tensorMatmulPlan{split: width / slice, blocks: 1, kTile: kTile}, true
}

// tensorShortMatmul multiplies up to tensorMatmulRows rows of a BF16 x
// [rows, K] by a BF16 weight [N, K] transposed on the matrix units, with FP32
// sums. A row's result depends only on that row: every row count runs the
// same 16-row products over the same K slices, summed in slice order, so a
// verification row matches its decode. Positive cap applies
// cap * tanh(y / cap) in FP32. It returns nil when the device or shape is
// unsupported.
func tensorShortMatmul(x, weight *mlx.Array, out mlx.DType, cap float32) *mlx.Array {
	if !tensorMatmulAvailable() || x == nil || weight == nil || x.NumDims() != 2 || weight.NumDims() != 2 ||
		x.DType() != mlx.DTypeBFloat16 || weight.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	rows, width, columns := x.Dim(0), x.Dim(1), weight.Dim(0)
	if rows < 1 || rows > tensorMatmulRows || weight.Dim(1) != width || uint64(weight.Size()) > math.MaxUint32 ||
		(out != mlx.DTypeBFloat16 && out != mlx.DTypeFloat32) {
		return nil
	}
	plan, ok := planTensorMatmul(columns, width)
	if !ok {
		return nil
	}
	span := 16 * plan.blocks
	result, ok := tensorShortMatmulKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: out}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Split", Value: plan.split},
			{Name: "KTile", Value: plan.kTile},
			{Name: "Blocks", Value: plan.blocks},
			{Name: "CapBits", Value: int(math.Float32bits(max(cap, 0)))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "tensor_short_matmul", Shape: []int32{int32(rows), int32(columns)}, DType: out}},
		Grid:        [3]int{(columns + span - 1) / span * 32 * plan.split * plan.blocks, 1, 1},
		ThreadGroup: [3]int{32 * plan.split * plan.blocks, 1, 1},
	})
	if !ok {
		return nil
	}
	return result[0]
}

// tensorMatmulAvailable reports whether the matrix-unit short products run:
// Metal 4 tensor ops on an M5-class GPU.
func tensorMatmulAvailable() bool {
	if probeNoTensorMatmul { // PROBE
		return false
	}
	if !mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
		return false
	}
	generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
	return generation >= 17
}

const tensorMatmulHeader = `
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using dims = dextents<int, 2>;
using strides = array<int, 2>;
`

// tensorMatmulCore is the shared body of the tensor short products: each
// threadgroup has Blocks column blocks of 16 and Split SIMD groups per block,
// each summing one K slice of 64-wide matrix products into partials, which
// the threadgroup then sums in slice order into FINAL_SUM(at, row, col). The last
// block of a width that is not a multiple of 16 shifts back to end at the
// last column, recomputing columns of the block before it with the same
// result: a partial block would take the matrix units' slow edge path.
// TM_OPERAND names the activation tile for k.
const tensorMatmulCore = `
constexpr int kTile = KTile, columnsPerBlock = 16;
const uint columns = weight_shape[0];
const uint s = simdgroup_index_in_threadgroup;
const uint block = s % Blocks, part = s / Blocks;
TM_BLOCKS
const uint first = block_first(block);
constexpr matmul2d_descriptor shape(16, columnsPerBlock, kTile, false, true, false,
                                    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> mm;
using operand = tensor<device bfloat, dims, tensor_inline>;
auto sums = mm.template get_destination_cooperative_tensor<operand, operand, float>();
for (uint i = 0; i < sums.get_capacity(); ++i) sums[i] = 0.0f;
constexpr uint slice = Width / Split;
for (uint k = part * slice; k < (part + 1) * slice; k += kTile) {
    TM_OPERAND
    operand w((device bfloat*)weight + size_t(first) * Width + k, dims(kTile, columnsPerBlock), strides{1, Width});
    mm.run(a, w, sums);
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

// tensorPlainBlocks tiles the columns into blocks of 16, the last shifted
// back to end at the last column.
const tensorPlainBlocks = `const uint blocks = (columns + columnsPerBlock - 1) / columnsPerBlock;
auto block_first = [&](uint at) {
    const uint b = min(threadgroup_position_in_grid.x * Blocks + at, blocks - 1);
    return min(b * columnsPerBlock, columns - columnsPerBlock);
};`

// tensorGroupBlocks tiles each group's columns separately.
const tensorGroupBlocks = `// Each group's columns tile into blocks of their own, the last shifted back
// within the group, so a block reads one group's rows.
const uint ends[4] = {0u, uint(End0), uint(End1), columns};
uint counts[3];
for (uint g = 0; g < 3; ++g) counts[g] = (ends[g + 1] - ends[g] + columnsPerBlock - 1) / columnsPerBlock;
const uint blocks = counts[0] + counts[1] + counts[2];
auto block_group = [&](uint at) {
    const uint b = min(threadgroup_position_in_grid.x * Blocks + at, blocks - 1);
    return b < counts[0] ? 0u : b < counts[0] + counts[1] ? 1u : 2u;
};
auto block_first = [&](uint at) {
    const uint b = min(threadgroup_position_in_grid.x * Blocks + at, blocks - 1);
    const uint g = block_group(at);
    const uint local = b - (g > 0 ? counts[0] : 0u) - (g > 1 ? counts[1] : 0u);
    return ends[g] + min(local * columnsPerBlock, ends[g + 1] - ends[g] - columnsPerBlock);
};`

// tensorShortMatmulKernel is the plain tensor short product, capped when
// CapBits is nonzero.
var tensorShortMatmulKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_tensor_short_matmul",
	Inputs:  []string{"x", "weight"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: tensorMatmulHeader, Source: strings.NewReplacer("TM_BLOCKS", tensorPlainBlocks, "TM_OPERAND",
		"operand a((device bfloat*)x + k, dims(kTile, int(x_shape[0])), strides{1, Width});").Replace(tensorMatmulCore) + tensorShortEpilogue},
})

// tensorGroupedMatmul is groupedShortMatmul on the matrix units for a BF16
// x and weight: columns below ends[0] read group 0, those below ends[1]
// group 1 and the rest group 2, and with squares the sums are scaled by the
// row's inverse RMS. Each nonempty group needs at least 16 columns. It returns
// nil when the device or shape is unsupported.
func tensorGroupedMatmul(x *mlx.Array, rows, rowStride, groupStride int, ends [2]int, weight, squares *mlx.Array, scaled, partials int, epsilon float32) *mlx.Array {
	if !tensorMatmulAvailable() || x.DType() != mlx.DTypeBFloat16 || weight.DType() != mlx.DTypeBFloat16 ||
		rows < 1 || rows > tensorMatmulRows {
		return nil
	}
	columns, width := weight.Dim(0), weight.Dim(1)
	blocks := 0
	for _, n := range []int{ends[0], ends[1] - ends[0], columns - ends[1]} {
		if n > 0 && n < 16 {
			return nil
		}
		blocks += (n + 15) / 16
	}
	plan, ok := planTensorMatmul(columns, width)
	if !ok {
		return nil
	}
	out, ok := tensorGroupedMatmulKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, squares, weight},
		Ints: []mlx.KernelIntArg{
			{Name: "Total", Value: rows},
			{Name: "Width", Value: width},
			{Name: "Split", Value: plan.split},
			{Name: "KTile", Value: plan.kTile},
			{Name: "Blocks", Value: plan.blocks},
			{Name: "RowStride", Value: rowStride},
			{Name: "GroupStride", Value: groupStride},
			{Name: "End0", Value: ends[0]},
			{Name: "End1", Value: ends[1]},
			{Name: "Scaled", Value: scaled},
			{Name: "Partials", Value: partials},
			{Name: "EpsBits", Value: int(math.Float32bits(epsilon))},
		},
		Outputs:     []mlx.KernelOutput{{Name: "tensor_grouped_matmul", Shape: []int32{int32(rows), int32(columns)}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{(blocks + plan.blocks - 1) / plan.blocks * 32 * plan.split * plan.blocks, 1, 1},
		ThreadGroup: [3]int{32 * plan.split * plan.blocks, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var tensorGroupedMatmulKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_tensor_grouped_matmul",
	Inputs:  []string{"x", "squares", "weight"},
	Outputs: []string{"y"},
	Metal: mlx.KernelSource{Header: tensorMatmulHeader, Source: strings.NewReplacer("TM_BLOCKS", tensorGroupBlocks, "TM_OPERAND",
		"operand a((device bfloat*)x + block_group(block) * GroupStride + k, dims(kTile, Total), strides{1, RowStride});").Replace(tensorMatmulCore) + tensorGroupedEpilogue},
})

// tensorProjectConv is projectConv's product on the matrix units for a BF16
// x and weight, with the same short convolution epilogue. It returns nil when
// the device or shape is unsupported.
func tensorProjectConv(x, weight, state, conv, residual *mlx.Array, total, tokens, taps, hasResidual int, scale float32, dtype mlx.DType) (out, product, next *mlx.Array) {
	if !tensorMatmulAvailable() || x.DType() != mlx.DTypeBFloat16 || weight.DType() != mlx.DTypeBFloat16 ||
		total > tensorMatmulRows {
		return nil, nil, nil
	}
	columns, width := weight.Dim(0), weight.Dim(1)
	plan, ok := planTensorMatmul(columns, width)
	if !ok {
		return nil, nil, nil
	}
	seqs := total / tokens
	span := 16 * plan.blocks
	result, ok := tensorProjectConvKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, state, conv, residual},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "Rows", Value: total},
			{Name: "Tokens", Value: tokens},
			{Name: "Width", Value: width},
			{Name: "Taps", Value: taps},
			{Name: "HasResidual", Value: hasResidual},
			{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
			{Name: "Split", Value: plan.split},
			{Name: "KTile", Value: plan.kTile},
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

var tensorProjectConvKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_tensor_project_conv",
	Inputs:  []string{"x", "weight", "state", "conv", "residual"},
	Outputs: []string{"out", "product", "next"},
	Metal: mlx.KernelSource{Header: tensorMatmulHeader, Source: strings.NewReplacer("TM_BLOCKS", tensorPlainBlocks, "TM_OPERAND",
		"operand a((device bfloat*)x + k, dims(kTile, Rows), strides{1, Width});").Replace(tensorMatmulCore) + tensorProjectConvEpilogue},
})

const tensorShortEpilogue = `
const uint rows = x_shape[0];
const float cap = as_type<float>(CapBits);
for (uint i = thread_index_in_threadgroup; i < Blocks * rows * columnsPerBlock; i += Split * Blocks * 32) {
    const uint at = i / (rows * columnsPerBlock), row = i % (rows * columnsPerBlock) / columnsPerBlock;
    const uint col = i % columnsPerBlock;
    float sum = FINAL_SUM(at, row, col);
    if (CapBits != 0) sum = metal::precise::tanh(sum / cap) * cap;
    y[row * columns + block_first(at) + col] = OutT(sum);
}
`

const tensorGroupedEpilogue = `
for (uint i = thread_index_in_threadgroup; i < Blocks * Total * columnsPerBlock; i += Split * Blocks * 32) {
    const uint at = i / (Total * columnsPerBlock), row = i % (Total * columnsPerBlock) / columnsPerBlock;
    const uint col = i % columnsPerBlock;
    const uint column = block_first(at) + col;
    float sum = FINAL_SUM(at, row, col);
    if (Scaled) {
        const uint g = block_group(at);
        float squaresSum = 0.0f;
        for (uint p = 0; p < Partials; ++p) squaresSum += float(squares[(g * Total + row) * Partials + p]);
        sum *= metal::precise::rsqrt(squaresSum / float(Width) + as_type<float>(EpsBits));
    }
    y[row * columns + column] = bfloat(sum);
}
`

const tensorProjectConvEpilogue = `
constexpr uint Tail = Taps - 1, Seqs = Rows / Tokens, Lanes = Rows + Seqs * Tail;
// ShortConvolution(Add) with fixed taps over each sequence's [state; product],
// on the BF16-rounded products.
for (uint i = thread_index_in_threadgroup; i < Blocks * columnsPerBlock * Lanes; i += Split * Blocks * 32) {
#pragma clang fp contract(off)
    const uint at = i / (columnsPerBlock * Lanes), col = i / Lanes % columnsPerBlock, lane = i % Lanes;
    const uint c = block_first(at) + col;
#define ROUNDED(m) float(bfloat(FINAL_SUM(at, (m), col)))
#define WINDOW(s, j) ((j) < Tail ? float(state[(size_t(s) * Tail + (j)) * columns + c]) : ROUNDED((s) * Tokens + (j) - Tail))
    if (lane < Rows) {
        product[size_t(lane) * columns + c] = bfloat(FINAL_SUM(at, lane, col));
        const uint s = lane / Tokens, t = lane % Tokens;
        float sum = 0.0f;
        for (uint j = 0; j < Taps; ++j) {
            const float p = WINDOW(s, t + j) * float(conv[size_t(j) * columns + c]);
            sum = j == 0 ? p : sum + p;
        }
        sum = sum + ROUNDED(lane);
        const bfloat r = bfloat(sum * as_type<float>(ScaleBits));
        const size_t at2 = size_t(lane) * columns + c;
        out[at2] = HasResidual ? OutT(float(residual[at2]) + float(r)) : OutT(r);
    } else {
        const uint s = (lane - Rows) / Tail, j = (lane - Rows) % Tail;
        next[(size_t(s) * Tail + j) * columns + c] = bfloat(WINDOW(s, Tokens + j));
    }
#undef WINDOW
#undef ROUNDED
}
`
