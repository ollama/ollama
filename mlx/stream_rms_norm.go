package mlx

import "math"

// StreamRMSNorm normalizes each stream of x, laid out as [B, L, streams, width],
// over its own width with a per-stream FP32 weight [streams, width], and rounds
// once to the input dtype. It reproduces the graph chain
//
//	values := x.AsType(float32)
//	inv := Div(1, Sqrt(Mean(Mul(values, values), -1, true) + eps))
//	Mul(Mul(values, inv), weight)
//
// in one GPU launch instead of the four or five kernels that chain becomes
// (two dtype round trips, the square, the row reduction and the scale). The
// result is not required to be bit-identical to the graph: callers that need
// that keep the graph path. Unsupported inputs return nil for the caller's
// graph.
func StreamRMSNorm(x, weight *Array, epsilon float32) *Array {
	if x == nil || weight == nil || !streamRMSNormSupported() {
		return nil
	}
	dtype := x.DType()
	if dtype != DTypeBFloat16 && dtype != DTypeFloat32 {
		return nil
	}
	if wdtype := weight.DType(); (wdtype != DTypeFloat32 && wdtype != DTypeBFloat16) || weight.NumDims() != 2 {
		return nil
	}
	shape := x.Dims()
	if len(shape) != 4 || shape[2] < 1 || shape[3] < 1 {
		return nil
	}
	streams, width := shape[2], shape[3]
	if weight.Dim(0) != streams || weight.Dim(1) != width {
		return nil
	}
	// Four values per lane is the graph row reduce's read width; the reduction
	// order below mirrors row_reduce_looped for a width that divides evenly.
	if width%4 != 0 || width/4 > 1024 {
		return nil
	}
	rows := shape[0] * shape[1] * streams
	if rows < 1 || rows > math.MaxInt32 {
		return nil
	}
	// One row per threadgroup, rows on the grid's x axis. The threadgroup is
	// padded to whole 32-lane SIMD groups, which CUDA's warp sums need; a padded
	// lane starts past the row and contributes nothing.
	threads := (width/4 + 31) / 32 * 32
	if rows > math.MaxInt32/threads {
		return nil
	}
	launch := gpuLaunch{
		inputs: []*Array{x, weight},
		dtypes: []gpuDTypeArg{{"T", dtype}, {"WT", weight.DType()}},
		ints: []gpuIntArg{
			{"W", width},
			{"C", streams},
			{"Threads", threads},
			{"EpsBits", int(math.Float32bits(epsilon))},
			{"RecipW", int(math.Float32bits(1 / float32(width)))},
		},
		outputs:     []gpuOutputSpec{{"out", []int32{int32(shape[0]), int32(shape[1]), int32(streams), int32(width)}, dtype}},
		grid:        [3]int{threads * rows, 1, 1},
		threadGroup: [3]int{threads, 1, 1},
	}
	// The caller keeps its own graph for hosts neither source runs on.
	out, ok := streamRMSNormKernel.applyCUDA(launch)
	if !ok {
		out, ok = streamRMSNormKernel.applyMetal(launch)
	}
	if !ok {
		return nil
	}
	return out[0]
}

// streamRMSNormSupported reports whether this host runs the fused kernel: a
// CUDA device, or Metal on an Apple GPU (not a virtual Metal device).
func streamRMSNormSupported() bool {
	return CUDAIsAvailable() || (MetalIsAvailable() && isAppleGPU())
}

// The CUDA translation of the Metal source. One thread block owns a row: four
// adjacent values per thread, then the same two warp reductions the Metal SIMD
// sums perform. The block is padded to whole warps; a padded thread starts
// past the row and contributes nothing.
const streamRMSNormCUDASource = `
int row = static_cast<int>(blockIdx.x);
int tid = static_cast<int>(threadIdx.x);
int simd_lane = tid & 31;
int warp = tid >> 5;
__shared__ float partial[32];

const float eps = __int_as_float(EpsBits);
const float recip = __int_as_float(RecipW);

size_t base = static_cast<size_t>(row) * W;
float acc = 0.0f;
int i = tid * 4;
for (; i + 3 < W; i += Threads * 4) {
  acc += static_cast<float>(x[base + i]) * static_cast<float>(x[base + i]);
  acc += static_cast<float>(x[base + i + 1]) * static_cast<float>(x[base + i + 1]);
  acc += static_cast<float>(x[base + i + 2]) * static_cast<float>(x[base + i + 2]);
  acc += static_cast<float>(x[base + i + 3]) * static_cast<float>(x[base + i + 3]);
}
for (; i < W; ++i) {
  acc += static_cast<float>(x[base + i]) * static_cast<float>(x[base + i]);
}

acc = stream_rms_norm_warp_sum(acc);
if (warp == 0) {
  partial[simd_lane] = 0.0f;
}
__syncthreads();
if (simd_lane == 0) {
  partial[warp] = acc;
}
__syncthreads();
if (warp == 0) {
  acc = stream_rms_norm_warp_sum(partial[simd_lane]);
  if (simd_lane == 0) {
    partial[0] = 1.0f / sqrtf(acc * recip + eps);
  }
}
__syncthreads();
float inv = partial[0];

size_t wbase = static_cast<size_t>(row % C) * W;
for (int j = tid * 4; j < W; j += Threads * 4) {
  for (int k = 0; k < 4; ++k) {
    float v = static_cast<float>(x[base + j + k]) * inv * static_cast<float>(w[wbase + j + k]);
    out[base + j + k] = static_cast<T>(v);
  }
}
`

// Full-warp sum every lane can read, matching Metal's simd_sum.
const streamRMSNormCUDAHeader = `
__device__ __forceinline__ float stream_rms_norm_warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return __shfl_sync(0xffffffff, value, 0);
}
`

// One threadgroup owns a row of W values: four adjacent values per lane, then
// the same two SIMD sums row_reduce_looped performs. Sum order, the
// sum-times-reciprocal mean, Div(1, Sqrt(..)) and the single final rounding all
// follow the graph chain.
var streamRMSNormKernel = &gpuKernel{
	name:    "stream_rms_norm",
	inputs:  []string{"x", "w"},
	outputs: []string{"out"},
	cuda: gpuSource{
		source: streamRMSNormCUDASource,
		header: streamRMSNormCUDAHeader,
	},
	metal: gpuSource{header: `
#pragma METAL fp contract(off)
`, source: `
uint row = threadgroup_position_in_grid.x;
uint lane = thread_index_in_threadgroup;
uint simd_lane = thread_index_in_simdgroup;
uint simd_group = simdgroup_index_in_threadgroup;
threadgroup float partial[32];

const float eps = as_type<float>(EpsBits);
const float recip = as_type<float>(RecipW);

size_t base = size_t(row) * W;
float acc = 0;
uint i = lane * 4;
for (; i + 3 < uint(W); i += uint(Threads) * 4) {
  acc += float(x[base + i]) * float(x[base + i]);
  acc += float(x[base + i + 1]) * float(x[base + i + 1]);
  acc += float(x[base + i + 2]) * float(x[base + i + 2]);
  acc += float(x[base + i + 3]) * float(x[base + i + 3]);
}
for (; i < uint(W); ++i) {
  acc += float(x[base + i]) * float(x[base + i]);
}

acc = simd_sum(acc);
if (simd_group == 0) {
  partial[simd_lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_lane == 0) {
  partial[simd_group] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group == 0) {
  acc = simd_sum(partial[simd_lane]);
  if (simd_lane == 0) {
    partial[0] = 1.0f / metal::precise::sqrt(acc * recip + eps);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = partial[0];

size_t wbase = size_t(row % uint(C)) * W;
for (uint j = lane * 4; j < uint(W); j += uint(Threads) * 4) {
  for (uint k = 0; k < 4; ++k) {
    float v = float(x[base + j + k]) * inv * float(w[wbase + j + k]);
    out[base + j + k] = static_cast<T>(v);
  }
}
`},
	fallback: func(launch gpuLaunch) []*Array {
		x, weight := launch.inputs[0], launch.inputs[1]
		dtype := x.DType()
		values := x.AsType(DTypeFloat32)
		meanSquare := Mean(Mul(values, values), -1, true)
		epsBits := float32(math.Float32frombits(uint32(launch.ints[3].value)))
		inv := Div(NewScalarArray(float32(1)), Add(meanSquare, NewScalarArray(epsBits)).Sqrt())
		return []*Array{Mul(Mul(values, inv), weight).AsType(dtype)}
	},
}
