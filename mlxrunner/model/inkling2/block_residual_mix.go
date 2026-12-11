package inkling2

import (
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// blockResidualMix normalizes each [batch, tokens, width] source and mixes them
// independently for each query. Keeping the FP32 values and softmax weights in
// one Metal threadgroup avoids storing and rereading them between kernels.
// A vector query [width] returns [batch, tokens, width]. A matrix query
// [queries, width] returns [batch, tokens, queries, width] as a transposed
// view of query-major storage, so each query's mixture stays contiguous.
// Unsupported inputs return nil for the caller's graph.
func blockResidualMix(sources []*mlx.Array, query *mlx.Array, epsilon float32) *mlx.Array {
	return blockResidualMixLaunch(sources, query, nil, epsilon, 0)
}

// blockResidualMixNorm is blockResidualMix followed by an RMS normalization of
// each mixture with FP32 weight [queries, width] (or [width] for a vector
// query) and normEpsilon, rounded once to BF16. It reproduces
// rmsNormRoundBF16 of the FP32 mixture, including its reduction order. The
// result has blockResidualMix's shape and layout.
func blockResidualMixNorm(sources []*mlx.Array, query, weight *mlx.Array, epsilon, normEpsilon float32) *mlx.Array {
	if weight == nil || weight.DType() != mlx.DTypeFloat32 || query == nil || weight.Size() != query.Size() {
		return nil
	}
	return blockResidualMixLaunch(sources, query, weight, epsilon, normEpsilon)
}

func blockResidualMixLaunch(sources []*mlx.Array, query, norm *mlx.Array, epsilon, normEpsilon float32) *mlx.Array {
	const width, maxSources = 2304, 5
	useCUDA := mlx.CUDAIsAvailable()
	if len(sources) < 2 || len(sources) > maxSources || epsilon != 1e-6 ||
		(!useCUDA && !mlx.MetalIsAvailable()) {
		return nil
	}
	supported := func(x *mlx.Array) bool {
		if x == nil {
			return false
		}
		dtype := x.DType()
		return dtype == mlx.DTypeBFloat16 || dtype == mlx.DTypeFloat32
	}
	if !supported(query) || !supported(sources[0]) {
		return nil
	}
	shape := sources[0].Dims()
	if len(shape) != 3 || shape[0] < 1 || shape[1] < 1 || shape[2] != width {
		return nil
	}
	if useCUDA && norm != nil {
		return nil
	}
	if !useCUDA && !blockResidualMixRuns(shape[1], norm != nil, mlx.KernelArchitecture()) {
		return nil
	}
	for _, source := range sources[1:] {
		if !supported(source) || !slices.Equal(shape, source.Dims()) {
			return nil
		}
	}
	qshape := query.Dims()
	queries := 1
	switch len(qshape) {
	case 1:
	case 2:
		queries = qshape[0]
	default:
		return nil
	}
	if queries < 1 || queries > 4 || qshape[len(qshape)-1] != width {
		return nil
	}
	batch, tokens, count := shape[0], shape[1], len(sources)
	if batch > math.MaxUint32/width/max(queries, count)/tokens {
		return nil // Shader element offsets are unsigned 32-bit indices.
	}
	// CUDA caches each generated kernel source by its template arguments, not
	// by its input dtypes. Mixed BF16/FP32 sources would therefore bake the
	// first launch's per-slot element types and read later launches' slots
	// with the wrong width (BF16 data through a float pointer), producing NaN.
	// The kernel and the eager graph both accumulate in FP32, so upcast every
	// source to FP32 once here and keep every source slot float.
	if useCUDA {
		cast := make([]*mlx.Array, count)
		for i, source := range sources {
			if source.DType() == mlx.DTypeFloat32 {
				cast[i] = source
			} else {
				cast[i] = source.AsType(mlx.DTypeFloat32)
			}
		}
		sources = cast
	}
	// The kernel has a fixed signature for mixed BF16/FP32 sources.
	// Extra bindings alias a live source and are never read.
	var inputs [maxSources + 2]*mlx.Array
	for i := range maxSources {
		inputs[i] = sources[min(i, count-1)]
	}
	inputs[maxSources] = query
	// Without a norm, the query fills the norm slot and is not read there.
	hasNorm, dtype := 0, mlx.DTypeFloat32
	inputs[maxSources+1] = query
	if norm != nil {
		hasNorm, dtype = 1, mlx.DTypeBFloat16
		inputs[maxSources+1] = norm
	}
	// Short forwards spread their queries over threadgroups to keep the GPU
	// busy; longer ones normalize each row once for all of its queries.
	perGroup := queries
	if batch*tokens <= 8 {
		perGroup = 1
	}
	// Each query's mixture is stored contiguously so selecting one is a view.
	launch := mlx.KernelLaunch{
		Inputs: inputs[:],
		DTypes: []mlx.KernelDTypeArg{{Name: "QueryT", DType: query.DType()}, {Name: "OutT", DType: dtype}},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Sources", Value: count},
			{Name: "PerGroup", Value: perGroup},
			{Name: "HasNorm", Value: hasNorm},
			{Name: "NormEpsBits", Value: int(math.Float32bits(normEpsilon))},
		},
		Outputs: []mlx.KernelOutput{{Name: "mixed", Shape: []int32{int32(queries), int32(batch), int32(tokens), width}, DType: dtype}},
		Grid:    [3]int{width / 4, queries / perGroup, batch * tokens}, ThreadGroup: [3]int{width / 4, 1, 1},
	}
	var (
		out []*mlx.Array
		ok  bool
	)
	if useCUDA {
		out, ok = blockResidualMixKernel.ApplyCUDA(launch)
	} else {
		out, ok = blockResidualMixKernel.ApplyMetal(launch)
	}
	if !ok {
		return nil
	}
	if len(qshape) == 2 {
		return out[0].Transpose(1, 2, 0, 3)
	}
	return out[0].Reshape(batch, tokens, width)
}

// blockResidualMixRuns reports whether the fused mixer beats the stock graph
// for a forward of tokens rows on a device architecture, normalizing its
// output when norm is set.
func blockResidualMixRuns(tokens int, norm bool, architecture string) bool {
	generation, size := mlx.AppleGPU(architecture)
	if generation == 0 {
		return false // Not an Apple GPU.
	}
	if generation < 15 && size == 'd' && tokens < 16 {
		// M2 Ultra gained 3.8% on cold prefill, but fixed-work decode was 1.6% slower.
		return false
	}
	if generation < 15 && norm {
		// M2 can reject the normalizing variant's 576-thread groups, which hold
		// more registers, when they are evaluated; no fallback catches that.
		return false
	}
	return true
}

// One threadgroup owns a token and PerGroup consecutive queries, normalizing
// the sources once for all of them. The four adjacent values per lane and the
// second SIMD sum preserve the native width-2304 reduction order. With
// HasNorm, each mixture is RMS normalized in rmsNormRoundBF16's order.
var blockResidualMixKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_block_residual_mix",
	Inputs:  []string{"x0", "x1", "x2", "x3", "x4", "query", "norm"},
	Outputs: []string{"mixed"},
	Metal: mlx.KernelSource{Source: `
uint row = threadgroup_position_in_grid.z, rows = threadgroups_per_grid.z;
uint firstQuery = threadgroup_position_in_grid.y * PerGroup;
uint first = thread_index_in_threadgroup * 4, offset = row * Width + first;
uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
constexpr uint Groups = Width / (4 * 32);
// rmsNormRoundBF16 sums squares over eight consecutive values per lane, then
// SIMD sums per 32 lanes, then those sums in order.
constexpr uint NormLanes = Width / 8, NormGroups = (NormLanes + 31) / 32;
threadgroup float squares[Sources][Groups], dots[PerGroup][Sources][Groups];
threadgroup float staged[HasNorm ? Width : 1], normPartial[NormGroups];
float values[Sources][4], weights[Sources];
for (uint s = 0; s < Sources; ++s) {
    float total = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        float v;
        switch (s) {
            case 0: v = float(x0[offset + j]); break;
            case 1: v = float(x1[offset + j]); break;
            case 2: v = float(x2[offset + j]); break;
            case 3: v = float(x3[offset + j]); break;
            default: v = float(x4[offset + j]); break;
        }
        values[s][j] = v;
        total += v * v;
    }
    float partial = simd_sum(total);
    if (lane == 0) squares[s][group] = partial;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = 0; s < Sources; ++s) {
    float total = simd_sum(lane < Groups ? squares[s][lane] : 0.0f);
    float invRMS = metal::precise::rsqrt(total / float(Width) + 1e-6f);
    for (uint j = 0; j < 4; ++j) values[s][j] *= invRMS;
}
for (uint q = 0; q < PerGroup; ++q) {
    float key[4];
    for (uint j = 0; j < 4; ++j) {
        // The graph scales in the query's dtype before multiplying FP32 keys.
        key[j] = float(QueryT(query[(firstQuery + q) * Width + first + j] * QueryT(1.0f / metal::precise::sqrt(float(Width)))));
    }
    for (uint s = 0; s < Sources; ++s) {
        float score = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            volatile float product = values[s][j] * key[j];
            score += product;
        }
        float partial = simd_sum(score);
        if (lane == 0) dots[q][s][group] = partial;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint q = 0; q < PerGroup; ++q) {
    float peak = -INFINITY;
    for (uint s = 0; s < Sources; ++s) {
        weights[s] = simd_sum(lane < Groups ? dots[q][s][lane] : 0.0f);
        peak = max(peak, weights[s]);
    }
    float sum = 0.0f;
    for (uint s = 0; s < Sources; ++s) {
        weights[s] = metal::fast::exp(weights[s] - peak);
        sum += weights[s];
    }
    float inverse = 1.0f / sum;
    for (uint s = 0; s < Sources; ++s) weights[s] *= inverse;
    float mix[4];
    for (uint j = 0; j < 4; ++j) {
        float value = 0.0f;
        for (uint s = 0; s < Sources; ++s) {
            // Match the graph's rounded products before summing across sources.
            volatile float product = values[s][j] * weights[s];
            value += product;
        }
        mix[j] = value;
    }
    uint at = ((firstQuery + q) * rows + row) * Width + first;
    if (!HasNorm) {
        for (uint j = 0; j < 4; ++j) mixed[at + j] = OutT(mix[j]);
        continue;
    }
    // Stage the mixture so one lane holds each run of eight values.
    for (uint j = 0; j < 4; ++j) staged[first + j] = mix[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = thread_index_in_threadgroup;
    if (t < NormGroups * 32) {
        float sum = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            float v = t < NormLanes ? staged[t * 8 + i] : 0.0f;
            sum += v * v;
        }
        sum = simd_sum(sum);
        if (lane == 0) normPartial[group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < NormGroups; ++g) total += normPartial[g];
    float inv = metal::precise::rsqrt(total / float(Width) + as_type<float>(NormEpsBits));
    for (uint j = 0; j < 4; ++j) {
        float y = norm[(firstQuery + q) * Width + first + j] * (mix[j] * inv);
        mixed[at + j] = OutT(y);
    }
}
`},
	CUDA: mlx.KernelSource{Header: `
__device__ float block_residual_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ float block_residual_warp_all_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return __shfl_sync(0xffffffffu, v, 0);
}
`, Source: `
unsigned int row = blockIdx.z;
unsigned int rows = gridDim.z;
unsigned int firstQuery = blockIdx.y * PerGroup;
unsigned int first = threadIdx.x * 4;
unsigned int offset = row * Width + first;
unsigned int lane = threadIdx.x % 32;
unsigned int group = threadIdx.x / 32;
constexpr unsigned int Groups = Width / (4 * 32);

__shared__ float squares[Sources][Groups];
__shared__ float dots[PerGroup][Sources][Groups];

float values[Sources][4];
float weights[Sources];

for (unsigned int s = 0; s < Sources; ++s) {
    float total = 0.0f;
    for (unsigned int j = 0; j < 4; ++j) {
        float v;
        switch (s) {
            case 0: v = static_cast<float>(x0[offset + j]); break;
            case 1: v = static_cast<float>(x1[offset + j]); break;
            case 2: v = static_cast<float>(x2[offset + j]); break;
            case 3: v = static_cast<float>(x3[offset + j]); break;
            default: v = static_cast<float>(x4[offset + j]); break;
        }
        values[s][j] = v;
        total += v * v;
    }
    float partial = block_residual_warp_sum(total);
    if (lane == 0) squares[s][group] = partial;
}
__syncthreads();
for (unsigned int s = 0; s < Sources; ++s) {
    float total = block_residual_warp_all_sum(lane < Groups ? squares[s][lane] : 0.0f);
    float invRMS = rsqrtf(total / float(Width) + 1e-6f);
    for (unsigned int j = 0; j < 4; ++j) values[s][j] *= invRMS;
}
for (unsigned int q = 0; q < PerGroup; ++q) {
    float key[4];
    for (unsigned int j = 0; j < 4; ++j) {
        key[j] = static_cast<float>(static_cast<QueryT>(query[(firstQuery + q) * Width + first + j] * static_cast<QueryT>(1.0f / sqrtf(float(Width)))));
    }
    for (unsigned int s = 0; s < Sources; ++s) {
        float score = 0.0f;
        for (unsigned int j = 0; j < 4; ++j) {
            float product = values[s][j] * key[j];
            score += product;
        }
        float partial = block_residual_warp_sum(score);
        if (lane == 0) dots[q][s][group] = partial;
    }
}
__syncthreads();
for (unsigned int q = 0; q < PerGroup; ++q) {
    float peak = -INFINITY;
    for (unsigned int s = 0; s < Sources; ++s) {
        weights[s] = block_residual_warp_all_sum(lane < Groups ? dots[q][s][lane] : 0.0f);
        peak = fmaxf(peak, weights[s]);
    }
    float sum = 0.0f;
    for (unsigned int s = 0; s < Sources; ++s) {
        weights[s] = expf(weights[s] - peak);
        sum += weights[s];
    }
    float inverse = 1.0f / sum;
    for (unsigned int s = 0; s < Sources; ++s) weights[s] *= inverse;
    float mix[4];
    for (unsigned int j = 0; j < 4; ++j) {
        float value = 0.0f;
        for (unsigned int s = 0; s < Sources; ++s) {
            float product = values[s][j] * weights[s];
            value += product;
        }
        mix[j] = value;
    }
    unsigned int at = ((firstQuery + q) * rows + row) * Width + first;
    for (unsigned int j = 0; j < 4; ++j) mixed[at + j] = static_cast<OutT>(mix[j]);
}
`},
})
