package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// nvfp4ExpertPlan shares route runs between Inkling's quantized gate/up
// and down projections. The matrix tile accepts only the reconstructed values
// from QuantizeNVFP4Activation4Over6, which fit BF16 exactly. Its FP32 reduction
// can differ from the vector gather and is intentionally scoped to Inkling.
// Use the plan within the MLX scope that created it.
type nvfp4ExpertPlan struct {
	indices, table *mlx.Array
	// tileRows bounds each expert run in the table. Runs of more than
	// sparseSlots routes take the matrix tile; shorter runs keep the vector
	// gather's lane order.
	tileRows, sparseSlots int
	// gateUpChannels and downChannels are each projection's output channels
	// per threadgroup.
	gateUpChannels, downChannels int
	forceMatrix                  int // PROBE
}

// newNVFP4ExpertPlan prepares [rows, 8] route IDs for one forward.
// It returns nil when the shape or Metal device is unsupported.
func newNVFP4ExpertPlan(indices *mlx.Array) *nvfp4ExpertPlan {
	if indices == nil || indices.NumDims() != 2 || indices.Dim(1) != 8 ||
		indices.Dim(0) < 16 || indices.Dim(0) > 128 ||
		(indices.DType() != mlx.DTypeUint32 && indices.DType() != mlx.DTypeInt32) ||
		!mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
		return nil
	}
	generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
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
	if probeMatrixAll { // PROBE
		return &nvfp4ExpertPlan{indices: indices, table: table, tileRows: 16, sparseSlots: 4, gateUpChannels: probeMatrixDispatch, downChannels: probeMatrixDispatch, forceMatrix: 1}
	}
	return &nvfp4ExpertPlan{indices: indices, table: table, tileRows: 16, sparseSlots: 4, gateUpChannels: 32, downChannels: 32}
}

// shortPlanRun is the most routes of one expert a short plan's vector tile
// computes together, reading the expert's weights once for all of them.
const shortPlanRun = 8

// newNVFP4ShortPlan prepares a short forward's [rows, 8] route IDs, 5 to 16
// rows, for the vector tiles of the same kernels. Runs of at most eight
// routes never reach the matrix tile, so every route's sums keep
// shortGatherQMM's lane order and match it bit for bit (the register tile is
// sized to the run, never changing a route's sums), while one route table
// serves both projections. On M5 Max, whole decode steps of 8 and 16 rows took
// 24.9 and 49.4 ms against 25.3 and 50.9 with the vector gathers; at four rows
// or fewer the route table's extra launch cost more than the gathers saved.
// Runs of eight rather than four read a popular expert once for eight of a
// verification tree's rows. It returns nil when the shape or Metal device is
// unsupported.
func newNVFP4ShortPlan(indices *mlx.Array) *nvfp4ExpertPlan {
	return newNVFP4ShortPlanTable(indices, nil)
}

// shortPlanChunk is the route-table chunk newNVFP4ShortPlan builds, for a
// caller that builds the table with routePrep.
func shortPlanChunk() int {
	if probeRun > 0 { // PROBE
		return probeRun
	}
	return shortPlanRun
}

// newNVFP4ShortPlanTable is newNVFP4ShortPlan with the route table of
// chunk shortPlanChunk already built, or nil to build it.
func newNVFP4ShortPlanTable(indices, table *mlx.Array) *nvfp4ExpertPlan {
	if indices == nil || indices.NumDims() != 2 || indices.Dim(1) != 8 ||
		indices.Dim(0) < probeShortMin() || indices.Dim(0) > 16 ||
		(indices.DType() != mlx.DTypeUint32 && indices.DType() != mlx.DTypeInt32) ||
		!mlx.MetalIsAvailable() || !mlx.HasMetalTensorOps() {
		return nil
	}
	generation, _ := mlx.AppleGPU(mlx.KernelArchitecture())
	if generation < 17 {
		return nil
	}
	indices = indices.Clone()
	run := shortPlanRun
	if probeMatrixAll { // PROBE
		indices = indices.Clone()
		table := shortGatherRouteTableFor(indices, 16)
		if table == nil {
			return nil
		}
		return &nvfp4ExpertPlan{indices: indices, table: table, tileRows: 16, sparseSlots: 8, gateUpChannels: probeMatrixDispatch, downChannels: probeMatrixDispatch, forceMatrix: 1}
	}
	if probeRun > 0 { // PROBE
		run = probeRun
	}
	if table == nil {
		table = shortGatherRouteTableFor(indices, run)
	}
	if table == nil || table.Dim(0) != indices.Size() || table.Dim(1) != run+1 {
		return nil
	}
	// Sixteen channels a threadgroup, one vector tile a SIMD group, for both
	// projections: on M5 Ultra 16-row verification steps took 27.6 ms with
	// down's 16 against 28.2 with 32, and 8-row steps 19.6 against 20.0.
	return &nvfp4ExpertPlan{indices: indices, table: table, tileRows: run, sparseSlots: run, gateUpChannels: 16, downChannels: 16}
}

// GateUp applies the original per-route SwiGLU epilogue before the down
// projection's activation quantization. It returns BF16 [rows*8, 1152],
// or nil when the projection cannot run. Out-of-range IDs produce NaN.
func (p *nvfp4ExpertPlan) GateUp(x, weight, scales, xmax, maxima, denominator, scores *mlx.Array, gateCap, upCap float32, maxProduct int,
) *mlx.Array {
	if p == nil || p.indices == nil {
		return nil
	}
	rows, topK := p.indices.Dim(0), p.indices.Dim(1)
	if xmax == nil || maxima == nil || denominator == nil || scores == nil ||
		xmax.DType() != mlx.DTypeFloat32 || xmax.Size() != rows ||
		maxima.DType() != mlx.DTypeFloat32 || maxima.Size() != 128 ||
		denominator.DType() != mlx.DTypeFloat32 || denominator.Size() != 1 ||
		scores.DType() != mlx.DTypeFloat32 || scores.Size() != rows*topK {
		return nil
	}
	return p.project(x, weight, scales, nvfp4MatrixGateUp, 1, 2304, topK, p.gateUpChannels,
		[]*mlx.Array{xmax, maxima, denominator.Reshape(1), scores}, []mlx.KernelIntArg{
			{Name: "XmaxStride", Value: topK},
			{Name: "MaxProduct", Value: maxProduct},
			{Name: "GateCapBits", Value: int(math.Float32bits(gateCap))},
			{Name: "UpCapBits", Value: int(math.Float32bits(upCap))},
		}, mlx.KernelOutput{Name: "inkling_expert_gated", Shape: []int32{int32(rows * topK), 1152}, DType: mlx.DTypeBFloat16})
}

// Down returns FP32 [rows, 8, 1, 2304] dot products for Inkling's expert sum,
// or nil when the projection cannot run. Out-of-range IDs produce NaN.
func (p *nvfp4ExpertPlan) Down(x, weight, scales *mlx.Array) *mlx.Array {
	if p == nil || p.indices == nil {
		return nil
	}
	rows, topK := p.indices.Dim(0), p.indices.Dim(1)
	return p.project(x, weight, scales, nvfp4MatrixDown, topK, 1152, 1, p.downChannels, nil, nil,
		mlx.KernelOutput{Name: "inkling_expert_down", Shape: []int32{int32(rows), int32(topK), 1, 2304}, DType: mlx.DTypeFloat32})
}

func (p *nvfp4ExpertPlan) project(x, weight, scales *mlx.Array, kernel *mlx.Kernel,
	activationRows, width, rowStep, dispatch int, epilogueInputs []*mlx.Array, epilogueArgs []mlx.KernelIntArg, output mlx.KernelOutput,
) *mlx.Array {
	const channels = 2304
	if x == nil || weight == nil || scales == nil ||
		x.NumDims() != 4 || x.DType() != mlx.DTypeFloat32 ||
		weight.NumDims() != 3 || weight.DType() != mlx.DTypeUint32 ||
		scales.NumDims() != 3 || scales.DType() != mlx.DTypeUint8 ||
		x.Dim(0) != p.indices.Dim(0) || x.Dim(1) != activationRows || x.Dim(2) != 1 || x.Dim(3) != width ||
		weight.Dim(0) != 128 || weight.Dim(1) != channels || weight.Dim(2) != width/8 ||
		scales.Dim(0) != 128 || scales.Dim(1) != channels || scales.Dim(2) != width/16 {
		return nil
	}
	vectorOutputs := 4
	if probeVO > 0 { // PROBE
		vectorOutputs = probeVO
	}
	if probeDispatch > 0 && p.sparseSlots == shortPlanRun { // PROBE
		dispatch = probeDispatch
		if activationRows != 1 {
			dispatch = probeDispatchDown
		}
	}
	grid := [3]int{channels / dispatch * 128, p.indices.Size(), 1}
	out, ok := kernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: append([]*mlx.Array{x, weight, scales, p.indices, p.table}, epilogueInputs...),
		Ints: append([]mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Channels", Value: channels},
			{Name: "RowStep", Value: rowStep},
			{Name: "TileRows", Value: p.tileRows},
			{Name: "SparseSlots", Value: p.sparseSlots},
			{Name: "MatrixRows", Value: 16},
			{Name: "KTile", Value: 64},
			{Name: "VectorOutputs", Value: vectorOutputs},
			{Name: "DispatchChannels", Value: dispatch},
			{Name: "ForceMatrix", Value: max(probeExpertMatrix, p.forceMatrix)}, // PROBE
		}, epilogueArgs...),
		Outputs:     []mlx.KernelOutput{output},
		Grid:        grid,
		ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var nvfp4MatrixDown = mlx.NewKernel(mlx.KernelSpec{
	Name:   "inkling2_nvfp4_matrix_down",
	Inputs: []string{"x", "weight", "scales", "ids", "route_table"}, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: nvfp4MatrixMetalHeader, Source: nvfp4MatrixMetalSource},
})

var nvfp4MatrixGateUp = mlx.NewKernel(mlx.KernelSpec{
	Name:   "inkling2_nvfp4_matrix_gate_up",
	Inputs: []string{"x", "weight", "scales", "ids", "route_table", "xmax", "maxima", "denominator", "scores"}, Outputs: []string{"out"},
	Metal: mlx.KernelSource{Header: nvfp4MatrixMetalHeader + expertSwiGLUMetal + "#define FUSED_GATE 1\n", Source: nvfp4MatrixMetalSource},
})

var nvfp4MatrixMetalHeader = shortGatherHeader + shortGatherNVFP4Header + `
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// E2M1 shifted into the low exponent range of binary16, rescaled after the
// conversion handles its zero and subnormal codes.
inline float decode_e2m1(uint bits) {
    return float(as_type<half>(ushort(((bits & 8u) << 12) | ((bits & 7u) << 9)))) * 16384.0f;
}
`

const nvfp4MatrixMetalSource = `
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
constexpr uint sparseSlots = SparseSlots;
if (!ForceMatrix && count <= sparseSlots) {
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
        // M5-class only, so the E4M3 table decodes the scales.
        gather_dots<sparseSlots, VectorOutputs, sparseSlots, Width, RowStep, 8, 1>(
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
// Tiles hold FP16: every NVFP4 code times its E4M3 scale, and every 4-over-6
// activation, is exact in it, and two codes decode in one 32-bit operation.
threadgroup vec<half, 8> leftStorage[MatrixRows * kTile / 8], rightStorage[channelsPerGroup * kTile / 8];
threadgroup half* left = reinterpret_cast<threadgroup half*>(leftStorage);
threadgroup half* right = reinterpret_cast<threadgroup half*>(rightStorage);
threadgroup float tile[MatrixRows * channelsPerGroup];
using matrixInput = tensor<threadgroup half, dims, tensor_inline>;
constexpr matmul2d_descriptor shape(MatrixRows, channelsPerSimd, kTile, false, true, true,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<shape, execution_simdgroup> dot;
auto accum = dot.template get_destination_cooperative_tensor<matrixInput, matrixInput, float>();
for (uint i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;
// Each thread stages one activation vector and two weight blocks a step.
// It loads the next step's before this step's barrier and product, so the
// loads overlap the matrix work instead of waiting on memory each step: a
// 16-row step's expert projections on M5 Ultra took 12 us less a layer.
static_assert(kTile == 64 && MatrixRows * kTile / 8 == 128, "one activation vector and two weight blocks a thread");
const uint xRow = worker / (kTile / 8), xCol = worker % (kTile / 8) * 8;
const bool xLive = xRow < count;
const device float* xsrc = x + (xLive ? (route_table[meta + 1 + xRow] / RowStep) * Width : 0) + xCol;
const device uint* wsrc[2];
const device uchar* ssrc[2];
for (uint b = 0; b < 2; ++b) {
    const uint i = worker + 128 * b;
    const size_t offset = size_t(expert) * Channels + channel + i / (kTile / 16);
    wsrc[b] = weight + offset * (Width / 8) + i % (kTile / 16) * 2;
    ssrc[b] = scales + offset * (Width / 16) + i % (kTile / 16);
}
float4 xa = 0.0f, xb = 0.0f;
uint2 wv[2];
uchar sv[2];
if (xLive) {
    xa = *(const device float4*)(xsrc);
    xb = *(const device float4*)(xsrc + 4);
}
for (uint b = 0; b < 2; ++b) {
    wv[b] = *(const device uint2*)(wsrc[b]);
    sv[b] = ssrc[b][0];
}
for (uint k = 0; k < Width; k += kTile) {
    leftStorage[worker] = vec<half, 8>(half4(xa), half4(xb));
    // A word covers eight codes and two words share a scale. Decode each
    // 16-element block together and keep contiguous vector stores.
    for (uint b = 0; b < 2; ++b) {
        const half scale = half(decode_e4m3(sv[b]));
        for (uint j = 0; j < 2; ++j) {
            const uint word = wv[b][j];
            vec<half, 8> values;
            for (uint n = 0; n < 4; ++n) {
                const half2 pair = e2m1_half2(word >> (4 * n)) * scale;
                values[n] = pair.x;
                values[4 + n] = pair.y;
            }
            rightStorage[2 * (worker + 128 * b) + j] = values;
        }
    }
    const uint next = k + kTile;
    if (next < Width) {
        if (xLive) {
            xa = *(const device float4*)(xsrc + next);
            xb = *(const device float4*)(xsrc + next + 4);
        }
        for (uint b = 0; b < 2; ++b) {
            wv[b] = *(const device uint2*)(wsrc[b] + next / 8);
            sv[b] = ssrc[b][next / 16];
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
