package mlx

import "math"

// InklingNVFP4ExpertPlan shares route runs between Inkling's quantized gate/up
// and down projections. The matrix tile accepts only the reconstructed values
// from QuantizeNVFP4Activation4Over6, which fit BF16 exactly. Its FP32 reduction
// can differ from the vector gather and is intentionally scoped to Inkling.
// Use the plan within the MLX scope that created it.
type InklingNVFP4ExpertPlan struct {
	indices, table *Array
}

// NewInklingNVFP4ExpertPlan prepares [rows, 8] route IDs for one forward.
// It returns nil when the shape or Metal device is unsupported.
func NewInklingNVFP4ExpertPlan(indices *Array) *InklingNVFP4ExpertPlan {
	if indices == nil || indices.NumDims() != 2 || indices.Dim(1) != 8 ||
		indices.Dim(0) < 16 || indices.Dim(0) > 128 ||
		(indices.DType() != DTypeUint32 && indices.DType() != DTypeInt32) ||
		!MetalIsAvailable() || !hasMetalTensorOps() {
		return nil
	}
	generation, _ := appleGPU(kernelArchitecture())
	if generation < 17 {
		return nil
	}
	// Bind the table and both projections to the same IDs even if the caller
	// later reassigns its array handle.
	indices = indices.Clone()
	table := shortGatherRouteTableFor(indices, 16)
	if table == nil {
		return nil
	}
	return &InklingNVFP4ExpertPlan{indices: indices, table: table}
}

// GateUp applies the original per-route SwiGLU epilogue before the down
// projection's activation quantization. It returns BF16 [rows*8, 1152],
// or nil when the projection cannot run. Out-of-range IDs produce NaN.
func (p *InklingNVFP4ExpertPlan) GateUp(x, weight, scales, xmax, maxima, denominator, scores *Array,
	gateCap, upCap float32, maxProduct int,
) *Array {
	if p == nil || p.indices == nil {
		return nil
	}
	rows, topK := p.indices.Dim(0), p.indices.Dim(1)
	if xmax == nil || maxima == nil || denominator == nil || scores == nil ||
		xmax.DType() != DTypeFloat32 || xmax.Size() != rows ||
		maxima.DType() != DTypeFloat32 || maxima.Size() != 128 ||
		denominator.DType() != DTypeFloat32 || denominator.Size() != 1 ||
		scores.DType() != DTypeFloat32 || scores.Size() != rows*topK {
		return nil
	}
	return p.project(x, weight, scales, inklingNVFP4MatrixGateUp, 1, 2304, topK,
		[]*Array{xmax, maxima, denominator.Reshape(1), scores}, []gpuIntArg{
			{"XmaxStride", topK},
			{"MaxProduct", maxProduct},
			{"GateCapBits", int(math.Float32bits(gateCap))},
			{"UpCapBits", int(math.Float32bits(upCap))},
		}, gpuOutputSpec{"inkling_expert_gated", []int32{int32(rows * topK), 1152}, DTypeBFloat16})
}

// Down returns FP32 [rows, 8, 1, 2304] dot products for Inkling's expert sum,
// or nil when the projection cannot run. Out-of-range IDs produce NaN.
func (p *InklingNVFP4ExpertPlan) Down(x, weight, scales *Array) *Array {
	if p == nil || p.indices == nil {
		return nil
	}
	rows, topK := p.indices.Dim(0), p.indices.Dim(1)
	return p.project(x, weight, scales, inklingNVFP4MatrixDown, topK, 1152, 1, nil, nil,
		gpuOutputSpec{"inkling_expert_down", []int32{int32(rows), int32(topK), 1, 2304}, DTypeFloat32})
}

func (p *InklingNVFP4ExpertPlan) project(x, weight, scales *Array, kernel *gpuKernel,
	activationRows, width, rowStep int, epilogueInputs []*Array, epilogueArgs []gpuIntArg, output gpuOutputSpec,
) *Array {
	const channels = 2304
	if x == nil || weight == nil || scales == nil ||
		x.NumDims() != 4 || x.DType() != DTypeFloat32 ||
		weight.NumDims() != 3 || weight.DType() != DTypeUint32 ||
		scales.NumDims() != 3 || scales.DType() != DTypeUint8 ||
		x.Dim(0) != p.indices.Dim(0) || x.Dim(1) != activationRows || x.Dim(2) != 1 || x.Dim(3) != width ||
		weight.Dim(0) != 128 || weight.Dim(1) != channels || weight.Dim(2) != width/8 ||
		scales.Dim(0) != 128 || scales.Dim(1) != channels || scales.Dim(2) != width/16 {
		return nil
	}
	out, ok := kernel.applyMetal(gpuLaunch{
		inputs: append([]*Array{x, weight, scales, p.indices, p.table}, epilogueInputs...),
		ints: append([]gpuIntArg{
			{"Width", width},
			{"Channels", channels},
			{"RowStep", rowStep},
			{"TileRows", 16},
			{"MatrixRows", 16},
			{"KTile", 64},
			{"VectorOutputs", 4},
			{"DispatchChannels", 32},
		}, epilogueArgs...),
		outputs:     []gpuOutputSpec{output},
		grid:        [3]int{channels / 32 * 128, p.indices.Size(), 1},
		threadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var inklingNVFP4MatrixDown = &gpuKernel{
	name:   "inkling_nvfp4_matrix_down",
	inputs: []string{"x", "weight", "scales", "ids", "route_table"}, outputs: []string{"out"},
	metal: gpuSource{header: inklingNVFP4MatrixMetalHeader, source: inklingNVFP4MatrixMetalSource},
}

var inklingNVFP4MatrixGateUp = &gpuKernel{
	name:   "inkling_nvfp4_matrix_gate_up",
	inputs: []string{"x", "weight", "scales", "ids", "route_table", "xmax", "maxima", "denominator", "scores"}, outputs: []string{"out"},
	metal: gpuSource{header: inklingNVFP4MatrixMetalHeader + expertSwiGLUMetal + "#define FUSED_GATE 1\n", source: inklingNVFP4MatrixMetalSource},
}

const inklingNVFP4MatrixMetalHeader = shortGatherHeader + shortGatherNVFP4Header + `
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
`

const inklingNVFP4MatrixMetalSource = `
using dims = dextents<int, 2>;
using strides = array<int, 2>;
using namespace mpp::tensor_ops;
constexpr int channelsPerGroup = 64, channelsPerSimd = 16, kTile = KTile;
const uint route = threadgroup_position_in_grid.y;
const uint xtile = threadgroup_position_in_grid.x;
const uint channel = xtile * DispatchChannels;
const uint worker = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint first = channel + sg * channelsPerSimd;
const uint expert = uint(ids[route]);
if (expert >= uint(weight_shape[0])) {
#if FUSED_GATE
    if (worker < DispatchChannels / 2) out[route * (Channels / 2) + channel / 2 + worker] = bfloat(NAN);
#else
    if (worker < DispatchChannels) out[route * Channels + channel + worker] = NAN;
#endif
    return;
}
const uint meta = route * (TileRows + 1);
const uint count = route_table[meta];
if (count == 0) return;
constexpr uint sparseSlots = 4;
if (count <= sparseSlots) {
    constexpr uint columnsPerSimd = DispatchChannels / 4;
    const uint vectorStart = channel + sg * columnsPerSimd;
    uint owners[sparseSlots];
    for (uint j = 0; j < sparseSlots; ++j) owners[j] = route_table[meta + 1 + j];
    const uint lane = thread_index_in_simdgroup;
#if FUSED_GATE
    constexpr uint pairs = VectorOutputs / 2;
    const uint j = lane / pairs, pair = lane % pairs;
    const float denom = denominator[0] * float(MaxProduct);
    const float gateCap = as_type<float>(GateCapBits), upCap = as_type<float>(UpCapBits);
#else
    const uint j = lane / VectorOutputs, component = lane % VectorOutputs;
#endif
    for (uint col = vectorStart; col < vectorStart + columnsPerSimd; col += VectorOutputs) {
        float dots[VectorOutputs][sparseSlots] = {};
        gather_dots<sparseSlots, VectorOutputs, sparseSlots, Width, RowStep, 8>(
            count, x, weight, scales, ulong(expert) * Channels + col, owners, lane, dots);
        if (j < count) {
            const uint owner = pick_route(owners, j);
#if FUSED_GATE
            const float scale = (xmax[owner / XmaxStride] * maxima[expert]) / denom;
            const float value = expert_swiglu(pick_dot(dots, 2 * pair, j), pick_dot(dots, 2 * pair + 1, j),
                scale, scores[owner], gateCap, upCap);
            out[owner * (Channels / 2) + col / 2 + pair] = bfloat(value);
#else
            out[owner * Channels + col + component] = pick_dot(dots, component, j);
#endif
        }
    }
    return;
}
// Native matrix work retains one workgroup per 64 output channels.
if (xtile % (channelsPerGroup / DispatchChannels) != 0) return;
threadgroup vec<bfloat, 8> leftStorage[MatrixRows * kTile / 8], rightStorage[channelsPerGroup * kTile / 8];
threadgroup bfloat* left = reinterpret_cast<threadgroup bfloat*>(leftStorage);
threadgroup bfloat* right = reinterpret_cast<threadgroup bfloat*>(rightStorage);
threadgroup float tile[MatrixRows * channelsPerGroup];
using matrixInput = tensor<threadgroup bfloat, dims, tensor_inline>;
constexpr matmul2d_descriptor shape(MatrixRows, channelsPerSimd, kTile, false, true, true,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> dot;
auto accum = dot.template get_destination_cooperative_tensor<matrixInput, matrixInput, float>();
for (uint i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;
for (uint k = 0; k < Width; k += kTile) {
    // A word covers eight codes and two words share a scale. Decode each
    // 16-element block together and keep contiguous vector stores.
    for (uint i = worker; i < MatrixRows * kTile / 8; i += 128) {
        const uint localRow = i / (kTile / 8);
        const uint col = i % (kTile / 8) * 8;
        vec<bfloat, 8> value;
        for (uint j = 0; j < 8; ++j) value[j] = bfloat(0.0f);
        if (localRow < count) {
            const uint owner = route_table[meta + 1 + localRow];
            const device float *src = x + (owner / RowStep) * Width + k + col;
            for (uint j = 0; j < 8; ++j) value[j] = bfloat(src[j]);
        }
        leftStorage[i] = value;
    }
    for (uint i = worker; i < channelsPerGroup * kTile / 16; i += 128) {
        const uint col = k + i % (kTile / 16) * 16;
        const size_t offset = size_t(expert) * Channels + channel + i / (kTile / 16);
        const device uint* words = weight + offset * (Width / 8) + col / 8;
        const float scale = decode_e4m3(scales[offset * (Width / 16) + col / 16]);
        for (uint j = 0; j < 2; ++j) {
            const uint word = words[j];
            vec<bfloat, 8> values;
            for (uint n = 0; n < 8; ++n) values[n] = bfloat(decode_e2m1(word >> (4 * n)) * scale);
            rightStorage[2 * i + j] = values;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    matrixInput a(left, dims(kTile, MatrixRows), strides{1, kTile});
    matrixInput w(right + (first - channel) * kTile, dims(kTile, channelsPerSimd), strides{1, kTile});
    dot.run(a, w, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
tensor<threadgroup float, dims, tensor_inline> result(tile + (first - channel), dims(channelsPerSimd, MatrixRows), strides{1, channelsPerGroup});
accum.store(result);
threadgroup_barrier(mem_flags::mem_threadgroup);
#if FUSED_GATE
constexpr uint activationsPerGroup = channelsPerGroup / 2;
const float denom = denominator[0] * float(MaxProduct);
const float gateCap = as_type<float>(GateCapBits), upCap = as_type<float>(UpCapBits);
for (uint i = worker; i < count * activationsPerGroup; i += 128) {
    const uint owner = route_table[meta + 1 + i / activationsPerGroup];
    const float scale = (xmax[owner / XmaxStride] * maxima[expert]) / denom;
    const float value = expert_swiglu(tile[2 * i], tile[2 * i + 1], scale, scores[owner], gateCap, upCap);
    out[owner * (Channels / 2) + channel / 2 + i % activationsPerGroup] = bfloat(value);
}
#else
for (uint i = worker; i < count * channelsPerGroup; i += 128) {
    uint owner = route_table[meta + 1 + i / channelsPerGroup];
    out[owner * Channels + channel + i % channelsPerGroup] = tile[i];
}
#endif
`
