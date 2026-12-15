package inkling2

import (
	"log/slog"
	"slices"
	"sync"

	"github.com/ollama/ollama/mlx"
)

const (
	mxfp8SharedRows, mxfp8SharedTopK, mxfp8SharedWidth = 8, 8, 2304
	mxfp8SharedGroupSize                               = 8
)

var logMXFP8SharedQ1 [mxfp8SharedRows + 1]sync.Once

// combineSharedMXFP8Q1 keeps the decomposed stock MXFP8 arithmetic. The two
// products share a small routing table so each packed weight stripe can serve
// several activations while each route has its own FP32 reduction.
func (e routedExperts) combineSharedMXFP8Q1(flat, ids, scores *mlx.Array, batch int) *mlx.Array {
	if batch < 2 || batch > mxfp8SharedRows || e.topK != mxfp8SharedTopK || e.GateUp.Maxima != nil || e.Down.Maxima != nil ||
		flat.DType() != mlx.DTypeBFloat16 || !slices.Equal(flat.Dims(), []int{batch, mxfp8SharedWidth}) ||
		mlx.KernelArchitecture() != "sm_121" || mlx.MetalIsAvailable() {
		return nil
	}
	if !mxfp8SharedBank(e.GateUp, mxfp8SharedWidth) || !mxfp8SharedBank(e.Down, mxfp8SharedWidth/2) {
		return nil
	}
	table := sharedMXFP8RouteTable(ids, batch)
	if table == nil {
		return nil
	}
	gateUp := sharedMXFP8Product(e.GateUp, mxfp8ExpertInput(flat), table, batch, mxfp8SharedTopK)
	if gateUp == nil {
		return nil
	}
	gate, up := splitGateUp(gateUp.AsType(flat.DType()).AsType(mlx.DTypeFloat32))
	weighted := weightedSwiGLU(gate, up, scores, e.gateCap, e.upCap, flat.DType())
	down := sharedMXFP8Product(e.Down, mxfp8ExpertInput(weighted), table, batch, 1)
	if down == nil {
		return nil
	}
	logMXFP8SharedQ1[batch].Do(func() {
		slog.Info("Inkling CUDA shared exact MXFP8 Q1 selected", "rows", batch, "routes", batch*mxfp8SharedTopK)
	})
	reconstructed := down.AsType(flat.DType()).Squeeze(2).AsType(mlx.DTypeFloat32)
	return mlx.Sum(reconstructed, 1, false).AsType(flat.DType())
}

func mxfp8SharedBank(bank expertBank, width int) bool {
	const experts = 128
	return bank.Weight != nil && bank.BlockScales != nil &&
		bank.Weight.DType() == mlx.DTypeUint32 && bank.BlockScales.DType() == mlx.DTypeUint8 &&
		slices.Equal(bank.Weight.Dims(), []int{experts, mxfp8SharedWidth, width / 4}) &&
		slices.Equal(bank.BlockScales.Dims(), []int{experts, mxfp8SharedWidth, width / 32})
}

func sharedMXFP8RouteTable(ids *mlx.Array, rows int) *mlx.Array {
	if ids.DType() != mlx.DTypeUint32 || !slices.Equal(ids.Dims(), []int{rows, mxfp8SharedTopK}) {
		return nil
	}
	routes := rows * mxfp8SharedTopK
	out, ok := sharedMXFP8Schedule.ApplyCUDA(mlx.KernelLaunch{
		Inputs: []*mlx.Array{ids},
		Ints:   []mlx.KernelIntArg{{Name: "Routes", Value: routes}},
		Outputs: []mlx.KernelOutput{{
			Name: "mxfp8_groups", DType: mlx.DTypeInt32, Shape: []int32{int32(routes), 2 + mxfp8SharedGroupSize},
		}},
		Grid: [3]int{routes, 1, 1}, ThreadGroup: [3]int{routes, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var sharedMXFP8Schedule = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_mxfp8_shared_route_table", Inputs: []string{"ids"}, Outputs: []string{"groups"},
	Strided: true,
	CUDA: mlx.KernelSource{Source: `
constexpr int PerRow = 8;
constexpr int GroupSize = 8;
constexpr int Record = 2 + GroupSize;
const int route = threadIdx.x;
__shared__ uint32_t experts[Routes];
experts[route] = ids[(route / PerRow) * ids_strides[0] + (route % PerRow) * ids_strides[1]];
__syncthreads();
const uint32_t expert = experts[route];
int earlier = 0;
for (int i = 0; i < route; ++i) earlier += (experts[i] == expert);
int* record = groups + route * Record;
int count = 0;
if (earlier % GroupSize == 0) {
    record[1] = int(expert);
    for (int i = route; i < Routes && count < GroupSize; ++i) {
        if (experts[i] == expert) record[2 + count++] = i;
    }
}
record[0] = count;
`},
})

func sharedMXFP8Product(bank expertBank, values, table *mlx.Array, rows, inputStride int) *mlx.Array {
	width := values.Dim(-1)
	routes := rows * mxfp8SharedTopK
	out, ok := sharedMXFP8Dot.ApplyCUDA(mlx.KernelLaunch{
		Inputs: []*mlx.Array{values.Reshape(routes/inputStride, width), bank.Weight, bank.BlockScales, table},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width}, {Name: "Outputs", Value: mxfp8SharedWidth}, {Name: "InputStride", Value: inputStride},
		},
		Outputs: []mlx.KernelOutput{{
			Name: "mxfp8_products", DType: mlx.DTypeFloat32, Shape: []int32{int32(rows), mxfp8SharedTopK, 1, mxfp8SharedWidth},
		}},
		Grid: [3]int{32, mxfp8SharedWidth, routes}, ThreadGroup: [3]int{32, 8, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var sharedMXFP8Dot = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_mxfp8_shared_exact_qmv", Inputs: []string{"x", "packed", "scales", "groups"}, Outputs: []string{"out"},
	CUDA: mlx.KernelSource{Header: `
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

inline __device__ float4 inkling_mxfp8_decode_word(uint32_t bits) {
    __nv_fp8x4_e4m3 word;
    word.__x = bits;
    return float4(word);
}

inline __device__ float inkling_mxfp8_decode_scale(uint8_t bits) {
    __nv_fp8_e8m0 scale;
    scale.__x = bits;
    return float(scale);
}

inline __device__ float2 inkling_mxfp8_accumulate(float4 w, float4 a, float2 running) {
    running.x = __fmaf_rn(w.x, a.x, running.x);
    running.x = __fmaf_rn(w.y, a.y, running.x);
    running.y = __fmaf_rn(w.z, a.z, running.y);
    running.y = __fmaf_rn(w.w, a.w, running.y);
    return running;
}
`, Source: `
constexpr int GroupSize = 8;
constexpr int Record = 2 + GroupSize;
constexpr int LaneValues = 16;
constexpr int WarpValues = 32 * LaneValues;
const int* record = groups + blockIdx.z * Record;
const int size = record[0];
if (size == 0) return;

const int channel = int(blockIdx.y) * 8 + int(threadIdx.y);
const int laneStart = int(threadIdx.x) * LaneValues;
const size_t outputRow = size_t(record[1]) * Outputs + channel;
const uint32_t* weights = packed + outputRow * (Width / 4);
const uint8_t* blockScales = scales + outputRow * (Width / 32);
float sum[GroupSize] = {};

for (int k = laneStart; k < Width; k += WarpValues) {
    const uint4 words = *reinterpret_cast<const uint4*>(weights + k / 4);
    const float4 w0 = inkling_mxfp8_decode_word(words.x);
    const float4 w1 = inkling_mxfp8_decode_word(words.y);
    const float4 w2 = inkling_mxfp8_decode_word(words.z);
    const float4 w3 = inkling_mxfp8_decode_word(words.w);
    const float scale = inkling_mxfp8_decode_scale(blockScales[k / 32]);
#pragma unroll
    for (int i = 0; i < GroupSize; ++i) {
        if (i < size) {
            const int inputRow = record[2+i] / InputStride;
            const float4* input = reinterpret_cast<const float4*>(x + size_t(inputRow) * Width + k);
            float2 local{};
            local = inkling_mxfp8_accumulate(w0, input[0], local);
            local = inkling_mxfp8_accumulate(w1, input[1], local);
            local = inkling_mxfp8_accumulate(w2, input[2], local);
            local = inkling_mxfp8_accumulate(w3, input[3], local);
            sum[i] = __fmaf_rn(__fadd_rn(local.x, local.y), scale, sum[i]);
        }
    }
}

const auto warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
#pragma unroll
for (int i = 0; i < GroupSize; ++i) {
    if (i < size) {
        const float result = cooperative_groups::reduce(warp, sum[i], cooperative_groups::plus<float>{});
        if (threadIdx.x == 0) out[size_t(record[2+i]) * Outputs + channel] = result;
    }
}
`},
})
