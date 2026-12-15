package inkling2

import (
	"log/slog"
	"sync"

	"github.com/ollama/ollama/mlx"
)

var logPackedExpertDecode, logPackedQ1Stripes sync.Once

func (e routedExperts) packedExpertDecode(x, ids, scores *mlx.Array) *mlx.Array {
	rows, width := x.Dim(0), x.Dim(1)
	if rows < 2 || rows > 8 || width != 2304 || e.topK != 8 ||
		e.GateUp.Maxima == nil || e.Down.Maxima == nil ||
		x.DType() != mlx.DTypeBFloat16 || !mlx.CUDAIsAvailable() {
		return nil
	}
	switch mlx.KernelArchitecture() {
	case "sm_120", "sm_121":
	default:
		return nil
	}
	packed, scales, amax := mlx.QuantizeNVFP4Activation4Over6Packed(x, nvfp4ActivationDenominator)
	if packed == nil {
		return nil
	}
	gateUp := packedDecodeGather(e.GateUp, packed, scales, ids, e.topK)
	if gateUp == nil {
		return nil
	}
	down, downScales, downMax := packedSwiGLU(gateUp, amax, e.GateUp, ids, scores, e.topK, e.gateCap, e.upCap)
	if down == nil {
		return nil
	}
	dots := packedDecodeGather(e.Down, down, downScales, ids, 1)
	if dots == nil {
		return nil
	}
	logPackedExpertDecode.Do(func() {
		slog.Info("Inkling native packed FP4 decode selected", "rows", rows, "routes", ids.Size())
	})
	return expertSum(dots, downMax, e.Down.Maxima, e.Down.Denominator, ids, nil, e.topK, nvfp4ActivationDenominator)
}

func packedDecodeGather(bank expertBank, x, scales, ids *mlx.Array, inputStride int) *mlx.Array {
	routes := ids.Size()
	if (routes == 16 || routes == 32 || routes == 64) && mlx.KernelArchitecture() == "sm_121" {
		if out := packedDecodeGatherKernelApply(packedQ1StripeGatherKernel, bank, x, scales, ids, inputStride); out != nil {
			logPackedQ1Stripes.Do(func() {
				slog.Info("Inkling CUDA canonical Q1 FP4 stripe gather selected", "routes", routes)
			})
			return out
		}
	}
	return packedDecodeGatherKernelApply(packedDecodeGatherKernel, bank, x, scales, ids, inputStride)
}

func packedDecodeGatherKernelApply(kernel *mlx.Kernel, bank expertBank, x, scales, ids *mlx.Array, inputStride int) *mlx.Array {
	if bank.Weight == nil || bank.BlockScales == nil || bank.Weight.NumDims() != 3 ||
		x.DType() != mlx.DTypeUint32 || scales.DType() != mlx.DTypeUint8 ||
		bank.Weight.DType() != mlx.DTypeUint32 || bank.BlockScales.DType() != mlx.DTypeUint8 {
		return nil
	}
	routes, columns, width := ids.Size(), bank.Weight.Dim(1), x.Dim(-1)*8
	if routes < 16 || routes > 64 || columns != 2304 || (width != 1152 && width != 2304) ||
		bank.Weight.Dim(2)*8 != width || x.Dim(0)*inputStride != routes {
		return nil
	}
	out, ok := kernel.ApplyCUDA(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, scales, bank.Weight, bank.BlockScales, ids.Reshape(routes).AsType(mlx.DTypeUint32)},
		Ints: []mlx.KernelIntArg{
			{Name: "Routes", Value: routes},
			{Name: "Columns", Value: columns},
			{Name: "Width", Value: width},
			{Name: "InputStride", Value: inputStride},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: []int32{int32(routes), int32(columns)}, DType: mlx.DTypeFloat32},
		},
		Grid: [3]int{routes * 128, columns / 64, 1}, ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

var packedDecodeGatherKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_narrow_packed_expert", Inputs: []string{"x", "xs", "w", "ws", "ids"}, Outputs: []string{"out"},
	CUDA: mlx.KernelSource{Header: packedCUDAHeader, Source: `
// A warp owns 16 output channels (M) and up to eight routed requests (N).
// The first route for an expert builds its run in registers/shared memory.
// Outputs are written in the original route order to avoid a sort and inverse.
const int first = blockIdx.x;
const uint32_t expert = ids[first];
__shared__ int route_indices[8];
__shared__ int count;
if (threadIdx.x == 0) {
    count = 0;
    int prior = 0;
    for (int route = 0; route < first; ++route) prior += ids[route] == expert;
    if (prior % 8 == 0) {
        for (int route = first; route < Routes && count < 8; ++route) {
            if (ids[route] == expert) route_indices[count++] = route;
        }
    }
}
__syncthreads();
if (!count) return;

using Mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t,
    float, cutlass::float_ue4m3_t, 16>;
const int lane = threadIdx.x % 32;
const int row = lane / 4;
const int word = lane % 4;
const int col = int(blockIdx.y) * 64 + (threadIdx.x / 32) * 16 + row;
const size_t a0 = size_t(expert) * Columns + col;
const size_t a1 = a0 + 8;
const bool live = row < count;
const size_t input = live ? route_indices[row] / InputStride : 0;
float accum[4]{};
for (int k = 0; k < Width; k += 64) {
    const int packed = k / 8 + word;
    const int scaled = k / 16;
    uint32_t a00 = w[a0 * (Width / 8) + packed];
    uint32_t a10 = w[a1 * (Width / 8) + packed];
    uint32_t a01 = w[a0 * (Width / 8) + packed + 4];
    uint32_t a11 = w[a1 * (Width / 8) + packed + 4];
    uint32_t asc = *reinterpret_cast<const uint32_t*>(ws + ((lane % 2) ? a1 : a0) * (Width / 16) + scaled);
    uint32_t b0 = live ? x[input * (Width / 8) + packed] : 0;
    uint32_t b1 = live ? x[input * (Width / 8) + packed + 4] : 0;
    uint32_t bsc = live ? *reinterpret_cast<const uint32_t*>(xs + input * (Width / 16) + scaled) : 0;
    Mma::fma(accum[0], accum[1], accum[2], accum[3], a00, a10, a01, a11, b0, b1,
             accum[0], accum[1], accum[2], accum[3], asc, bsc);
}
#pragma unroll
for (int value = 0; value < 4; ++value) {
    const int route = word * 2 + value % 2;
    if (route < count) {
        out[size_t(route_indices[route]) * Columns + col + (value / 2) * 8] = accum[value];
    }
}
`},
})

const packedQ1StripeLoad = `constexpr int packed_q1_weight_pitch = 36, packed_q1_scale_pitch = 6;

// Move a canonical K256 slice for each of the CTA's 64 output columns into
// a padded shared row. Global rows remain contiguous and unmodified.
template <int Width>
__device__ __forceinline__ void packed_q1_stage_stripe(
    uint32_t* stripe_w, uint32_t* stripe_s, const uint32_t* w, const uint8_t* s,
    size_t first_row, int k) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int wave = 0; wave < 4; ++wave) {
        const int v = tid + wave * 128;
        const int row = v / 8;
        const int word = (v % 8) * 4;
        if (k + word * 8 < Width) {
            uint32_t dst = static_cast<uint32_t>(
                __cvta_generic_to_shared(stripe_w + row * packed_q1_weight_pitch + word));
            const uint32_t* src = w + (first_row + row) * (Width / 8) + k / 8 + word;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                         :: "r"(dst), "l"(src) : "memory");
        }
    }
    const int row = tid / 2;
    const int scale_bytes = (tid % 2) * 8;
    if (k + scale_bytes * 16 < Width) {
        uint32_t dst = static_cast<uint32_t>(
            __cvta_generic_to_shared(stripe_s + row * packed_q1_scale_pitch + scale_bytes / 4));
        const uint8_t* src = s + (first_row + row) * (Width / 16) + k / 16 + scale_bytes;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                     :: "r"(dst), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void packed_q1_wait_stripe() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}
`

var packedQ1StripeGatherKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_canonical_q1_stripe_expert", Inputs: []string{"x", "xs", "w", "ws", "ids"}, Outputs: []string{"out"},
	CUDA: mlx.KernelSource{Header: packedCUDAHeader + packedQ1StripeLoad, Source: `
// A warp owns 16 output channels (M) and up to eight routed requests (N).
// The first route for an expert builds its run in registers/shared memory.
// Outputs are written in the original route order to avoid a sort and inverse.
const int first = blockIdx.x;
const uint32_t expert = ids[first];
__shared__ int route_indices[8];
__shared__ int count;
if (threadIdx.x == 0) {
    count = 0;
    int prior = 0;
    for (int route = 0; route < first; ++route) prior += ids[route] == expert;
    if (prior % 8 == 0) {
        for (int route = first; route < Routes && count < 8; ++route) {
            if (ids[route] == expert) route_indices[count++] = route;
        }
    }
}
__syncthreads();
if (!count) return;

using Mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t,
    float, cutlass::float_ue4m3_t, 16>;
const int lane = threadIdx.x % 32;
const int row = lane / 4;
const int word = lane % 4;
const int local_col = (threadIdx.x / 32) * 16 + row;
const int col = int(blockIdx.y) * 64 + local_col;
const size_t first_row = size_t(expert) * Columns + int(blockIdx.y) * 64;
const bool live = row < count;
const size_t input = live ? route_indices[row] / InputStride : 0;
constexpr int weight_pitch = packed_q1_weight_pitch, scale_pitch = packed_q1_scale_pitch;
__shared__ __align__(16) uint32_t staged_w[2][64 * weight_pitch];
__shared__ __align__(8) uint32_t staged_s[2][64 * scale_pitch];
float accum[4]{};
packed_q1_stage_stripe<Width>(staged_w[0], staged_s[0], w, ws, first_row, 0);
packed_q1_wait_stripe();
for (int base = 0; base < Width; base += 256) {
    const int slot = (base / 256) % 2;
    if (base + 256 < Width) {
        packed_q1_stage_stripe<Width>(
            staged_w[1 - slot], staged_s[1 - slot], w, ws, first_row, base + 256);
    }
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int k = base + step * 64;
        if (k >= Width) break;
        const int packed = k / 8 + word;
        const int scaled = k / 16;
        const int packed_local = step * 8 + word;
        const int scaled_local = step;
        uint32_t a00 = staged_w[slot][local_col * weight_pitch + packed_local];
        uint32_t a10 = staged_w[slot][(local_col + 8) * weight_pitch + packed_local];
        uint32_t a01 = staged_w[slot][local_col * weight_pitch + packed_local + 4];
        uint32_t a11 = staged_w[slot][(local_col + 8) * weight_pitch + packed_local + 4];
        const int scale_col = local_col + (lane % 2) * 8;
        uint32_t asc = staged_s[slot][scale_col * scale_pitch + scaled_local];
        uint32_t b0 = live ? x[input * (Width / 8) + packed] : 0;
        uint32_t b1 = live ? x[input * (Width / 8) + packed + 4] : 0;
        uint32_t bsc = live ? *reinterpret_cast<const uint32_t*>(xs + input * (Width / 16) + scaled) : 0;
        Mma::fma(accum[0], accum[1], accum[2], accum[3], a00, a10, a01, a11, b0, b1,
                 accum[0], accum[1], accum[2], accum[3], asc, bsc);
    }
    // Besides waiting for the next stripe, this barrier prevents the next
    // iteration from overwriting a slot another warp is still reading.
    if (base + 256 < Width) packed_q1_wait_stripe();
}
#pragma unroll
for (int value = 0; value < 4; ++value) {
    const int route = word * 2 + value % 2;
    if (route < count) {
        out[size_t(route_indices[route]) * Columns + col + (value / 2) * 8] = accum[value];
    }
}
`},
})
