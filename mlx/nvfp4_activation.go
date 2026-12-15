package mlx

import (
	"math"
	"sync"
)

// NVFP4RoundingMetal rounds nonnegative values to E4M3FN and signed values to
// E2M1, each to nearest even.
const NVFP4RoundingMetal = `
#include <metal_stdlib>
using namespace metal;

inline float round_e4m3(float x) {
    // Nonnegative E4M3FN with round-to-nearest-even.
    uint exponent = (as_type<uint>(x) >> 23) & 255u;
    float spacing = as_type<float>((max(exponent, 121u) - 3u) << 23);
    return rint(x / spacing) * spacing;
}

inline float round_e2m1(float x) {
    float m = abs(x);
    float q = m > 0.25f ? 0.5f : 0.0f;
    if (m >= 0.75f) q = 1.0f;
    if (m > 1.25f) q = 1.5f;
    if (m >= 1.75f) q = 2.0f;
    if (m > 2.5f) q = 3.0f;
    if (m >= 3.5f) q = 4.0f;
    if (m > 5.0f) q = 6.0f;
    return x < 0.0f ? -q : q;
}

// Reconstructs 16 values of a row from E2M1 with an E4M3 block scale, using
// the 4 or 6 range with the smaller L1 error. Ties select the 6 range.
inline void nvfp4_4over6(thread const float* data, float block_max, float row_max, float max_product, thread float* out) {
#pragma clang fp contract(off) reassociate(off)
    float normalizer = min(max_product / row_max, FLT_MAX);
    float decoder = 1.0f / normalizer;
    float outer = row_max * (1.0f / max_product);
    float scale_a = round_e4m3(min(block_max * (normalizer * (1.0f / 6.0f)), 448.0f));
    float scale_b = round_e4m3(min(block_max * (normalizer * 0.25f), 448.0f));
    float inv_a = min(1.0f / (scale_a * decoder), FLT_MAX);
    float inv_b = min(1.0f / (scale_b * decoder), FLT_MAX);
    float candidate_a[16], candidate_b[16];
    float error_a = 0.0f, error_b = 0.0f;
    for (uint i = 0; i < 16; ++i) {
        candidate_a[i] = round_e2m1(data[i] * inv_a) * scale_a;
        candidate_b[i] = round_e2m1(data[i] * inv_b) * scale_b;
        error_a += abs(data[i] - candidate_a[i] * outer);
        error_b += abs(data[i] - candidate_b[i] * outer);
    }
    for (uint i = 0; i < 16; ++i) out[i] = error_b < error_a ? candidate_b[i] : candidate_a[i];
}
`

// NVFP4SpreadMetal is nvfp4_4over6 for a block spread over 16 / Per adjacent
// lanes of a SIMD group, each holding Per consecutive values and the block
// maximum. The errors are summed in value order, so the choice matches
// nvfp4_4over6.
const NVFP4SpreadMetal = `
template <uint Per>
inline void nvfp4_4over6_lanes(thread const float (&data)[Per], float block_max, float row_max, float max_product,
                               uint lane, thread float (&out)[Per]) {
#pragma clang fp contract(off) reassociate(off)
    if constexpr (Per == 16) {
        nvfp4_4over6(data, block_max, row_max, max_product, out);
    } else {
        float normalizer = min(max_product / row_max, FLT_MAX);
        float decoder = 1.0f / normalizer;
        float outer = row_max * (1.0f / max_product);
        float scale_a = round_e4m3(min(block_max * (normalizer * (1.0f / 6.0f)), 448.0f));
        float scale_b = round_e4m3(min(block_max * (normalizer * 0.25f), 448.0f));
        float inv_a = min(1.0f / (scale_a * decoder), FLT_MAX);
        float inv_b = min(1.0f / (scale_b * decoder), FLT_MAX);
        float candidate_a[Per], candidate_b[Per], error_a[Per], error_b[Per];
        for (uint i = 0; i < Per; ++i) {
            candidate_a[i] = round_e2m1(data[i] * inv_a) * scale_a;
            candidate_b[i] = round_e2m1(data[i] * inv_b) * scale_b;
            error_a[i] = abs(data[i] - candidate_a[i] * outer);
            error_b[i] = abs(data[i] - candidate_b[i] * outer);
        }
        const ushort first = ushort(lane & ~(16u / Per - 1u));
        float total_a = 0.0f, total_b = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < 16; ++k) {
            total_a += simd_shuffle(error_a[k % Per], ushort(first + k / Per));
            total_b += simd_shuffle(error_b[k % Per], ushort(first + k / Per));
        }
        for (uint i = 0; i < Per; ++i) out[i] = total_b < total_a ? candidate_b[i] : candidate_a[i];
    }
}
`

// TuneNVFP4Quantize returns how many of a row's values each thread of a
// row-per-threadgroup NVFP4 quantizer holds: 16 keeps a block in one thread,
// fewer spread it over 16/per lanes. Architectures other than M3 and later
// Apple GPUs get 16.
func TuneNVFP4Quantize(rows, width int, architecture string) int {
	generation, size := appleGPU(architecture)
	if generation < 15 {
		// Before M3 the threadgroup limit follows a pipeline's registers, and
		// 576 threads exceeded M2's 384.
		return 16
	}
	if rows > 128 {
		// Many rows already fill the GPU with a block per thread.
		return 16
	}
	if generation < 17 && size != 'd' && rows > 32 {
		// Smaller M3/M4 GPUs fill sooner: spreading 128 rows made M4 Pro
		// forwards 0.6% slower, while M3 Ultra gained up to 128.
		return 16
	}
	// A few rows leave most of the GPU idle; spread blocks over lanes, in at
	// most the 576 threads the replays validate on M3 through M5.
	per := 2
	for per < 16 && (width/per+31)/32*32 > 576 {
		per *= 2
	}
	return per
}

// MLX derives its NVFP4 scale from the block maximum divided by 6. The 4-over-6
// variant also tries a divisor of 4 and compares both reconstruction errors in one pass.
var nvfp4Activation = &gpuKernel{
	name:    "nvfp4_activation",
	inputs:  []string{"x"},
	outputs: []string{"inner", "amax"},
	cuda:    nvfp4ActivationCUDA,
	metal: gpuSource{
		header: NVFP4RoundingMetal + NVFP4SpreadMetal,
		source: `
#pragma clang fp contract(off) reassociate(off)
uint row = threadgroup_position_in_grid.y;
uint worker = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint group = simdgroup_index_in_threadgroup;
// Each thread holds Per values; a block of 16 spans 16 / Per lanes.
uint start = row * W + worker * Per;
bool active = worker < W / Per;
float data[Per];
float block_max = 0.0f;
for (uint i = 0; i < Per; ++i) {
    data[i] = active ? float(x[start + i]) : 0.0f;
    block_max = max(block_max, abs(data[i]));
}
for (uint offset = 1; offset < 16 / Per; offset *= 2) {
    block_max = max(block_max, simd_shuffle_xor(block_max, ushort(offset)));
}

threadgroup float partial[G / 32];
float simd_amax = simd_max(block_max);
if (lane == 0) partial[group] = simd_amax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float row_max = simd_max(lane < G / 32 ? partial[lane] : 0.0f);
if (worker == 0) amax[row] = row_max;
float values[Per];
nvfp4_4over6_lanes<Per>(data, block_max, row_max, float(MaxProduct), lane, values);
if (active) {
    for (uint i = 0; i < Per; ++i) inner[start + i] = values[i];
}
`,
	},
}

// QuantizeNVFP4Activation4Over6 returns FP32 reconstructions of the inner E2M1
// values times their E4M3 block scales, and one FP32 absolute maximum per row.
// Multiply the reconstructed values by maxima / maxProduct to restore the
// input scale. For each block of 16, the scale selected from the 4 and 6
// ranges minimizes total absolute error. Ties select the 6 range.
func QuantizeNVFP4Activation4Over6(x *Array, maxProduct int) (values, maxima *Array) {
	if x == nil || x.NumDims() == 0 || x.Dim(-1) == 0 || x.Dim(-1)%16 != 0 {
		panic("mlx: NVFP4 activations require rows of complete 16-value blocks")
	}
	if !validNVFP4ActivationProduct(maxProduct) {
		panic("mlx: NVFP4 activation normalization exceeds the FP4 × FP8 range")
	}
	if values, maxima := fastNVFP4Activation(x, maxProduct); values != nil {
		return values, maxima
	}
	shape := x.Dims()
	width := shape[len(shape)-1]
	blocks := x.Reshape(x.Size()/width, width/16, 16)
	denominator := FromValue(float32(maxProduct))
	inverse := FromValue(1 / float32(maxProduct))
	if MetalIsAvailable() {
		result := compiledNVFP4Blocks(blocks, denominator, inverse)
		values, maxima = result[0], result[1]
	} else {
		values, maxima = quantizeNVFP4Blocks(blocks, denominator, inverse)
	}
	values = values.Reshape(shape...)
	shape[len(shape)-1] = 1
	return values, maxima.Reshape(shape...)
}

// One SIMD lane handles 16 channels, with up to 256 lanes per threadgroup.
func fastNVFP4Activation(x *Array, maxProduct int) (values, maxima *Array) {
	values, maxima, _ = fastNVFP4ActivationLaunch(x, maxProduct, false)
	return values, maxima
}

func validNVFP4ActivationProduct(maxProduct int) bool {
	return maxProduct >= 1 && maxProduct <= Nvfp4MaxProduct
}

// QuantizeNVFP4Activation4Over6Packed returns each input row's E2M1 codes
// packed eight per uint32, its E4M3 scale bytes for each 16-value block,
// and one FP32 absolute maximum. The three trailing dimensions are W/8,
// W/16, and 1 respectively. It takes BF16 rows of complete 16-value blocks
// on SM120 or SM121 CUDA. The returned arrays are lazy and use the caller's
// MLX scope. Unsupported inputs or a declined launch return three nils.
func QuantizeNVFP4Activation4Over6Packed(x *Array, maxProduct int) (values, scales, maxima *Array) {
	if !validNVFP4ActivationProduct(maxProduct) {
		return nil, nil, nil
	}
	values, maxima, scales = fastNVFP4ActivationLaunch(x, maxProduct, true)
	return values, scales, maxima
}

var nvfp4ActivationPacked = &gpuKernel{
	name: "nvfp4_activation_packed", inputs: []string{"x"}, outputs: []string{"inner", "amax", "scales"},
	cuda: gpuSource{
		header: "#define NVFP4_PACKED 1\n#include <cuda_fp4.h>\n#include <cuda_fp8.h>\n" + nvfp4ActivationCUDA.header,
		source: nvfp4ActivationCUDA.source,
	},
}

func fastNVFP4ActivationLaunch(x *Array, maxProduct int, packed bool) (values, maxima, scales *Array) {
	if packed && !nvfp4ActivationCUDAEnabled() {
		return nil, nil, nil
	}
	if x == nil || x.NumDims() == 0 || x.DType() != DTypeBFloat16 {
		return nil, nil, nil
	}
	width, size := x.Dim(-1), x.Size()
	if width < 16 || width%16 != 0 || width > 16*256 || size == 0 || uint64(size) > math.MaxUint32 {
		return nil, nil, nil
	}
	useCUDA := !MetalIsAvailable()
	if useCUDA && !nvfp4ActivationCUDAEnabled() {
		return nil, nil, nil
	}
	per := 16
	if !useCUDA {
		per = TuneNVFP4Quantize(size/width, width, kernelArchitecture())
	}
	workers := (width/per + 31) / 32 * 32
	if useCUDA && size/width > math.MaxInt32/workers {
		return nil, nil, nil
	}
	shape := make([]int32, x.NumDims())
	for i := range shape {
		shape[i] = int32(x.Dim(i))
	}
	maxShape := append([]int32(nil), shape...)
	maxShape[len(maxShape)-1] = 1
	launch := gpuLaunch{
		ints:    []gpuIntArg{{"W", width}, {"G", workers}, {"MaxProduct", maxProduct}},
		outputs: []gpuOutputSpec{{"NVFP4Values", shape, DTypeFloat32}, {"NVFP4Maxima", maxShape, DTypeFloat32}},
		grid:    [3]int{workers, size / width, 1}, threadGroup: [3]int{workers, 1, 1},
		inputs: []*Array{x},
	}
	apply := nvfp4Activation.applyMetal
	if useCUDA {
		launch.grid = [3]int{workers * (size / width), 1, 1}
		apply = nvfp4Activation.applyCUDA
	} else {
		launch.ints = append(launch.ints, gpuIntArg{"Per", per})
	}
	if packed {
		apply = nvfp4ActivationPacked.applyCUDA
		launch.outputs[0].Shape[len(shape)-1] /= 8
		launch.outputs[0].DType = DTypeUint32
		scaleShape := append([]int32(nil), shape...)
		scaleShape[len(scaleShape)-1] = int32(width / 16)
		launch.outputs = append(launch.outputs, gpuOutputSpec{"NVFP4Scales", scaleShape, DTypeUint8})
	}
	output, ok := apply(launch)
	if !ok {
		return nil, nil, nil
	}
	if packed {
		return output[0], output[1], output[2]
	}
	return output[0], output[1], nil
}

// The MLX graph materializes both 4-over-6 candidates. Compare their errors in
// registers using MLX's SM120 sum order so close decisions choose the same scale.
var nvfp4ActivationCUDA = gpuSource{
	header: `
__device__ float nvfp4_round_e4m3(float input) {
    unsigned exponent = __float_as_uint(input) >> 23;
    int spacing_exponent = int(exponent > 121 ? exponent : 121) - 130;
    float spacing = ldexpf(1.0f, spacing_exponent);
    return nearbyintf(__fdiv_rn(input, spacing)) * spacing;
}

__device__ float nvfp4_round_e2m1(float input) {
    float magnitude = fabsf(input);
    float value = magnitude > 0.25f ? 0.5f : 0.0f;
    if (magnitude >= 0.75f) value = 1.0f;
    if (magnitude > 1.25f) value = 1.5f;
    if (magnitude >= 1.75f) value = 2.0f;
    if (magnitude > 2.5f) value = 3.0f;
    if (magnitude >= 3.5f) value = 4.0f;
    if (magnitude > 5.0f) value = 6.0f;
    return input < 0.0f ? -value : value;
}
`,
	source: `
unsigned token = blockIdx.x;
unsigned worker = threadIdx.x;
unsigned lane = worker % 32;
unsigned start = token * W + worker * 16;
bool active = worker < W / 16;
float data[16];
float block_max = 0.0f;
for (int i = 0; i < 16; ++i) {
    data[i] = active ? float(x[start + i]) : 0.0f;
    block_max = fmaxf(block_max, fabsf(data[i]));
}

__shared__ float warp_maxima[G / 32];
float token_max = block_max;
for (int stride = 16; stride; stride >>= 1) {
    token_max = fmaxf(token_max, __shfl_down_sync(0xffffffff, token_max, stride));
}
if (lane == 0) warp_maxima[worker / 32] = token_max;
__syncthreads();
token_max = lane < G / 32 ? warp_maxima[lane] : 0.0f;
for (int stride = 16; stride; stride >>= 1) {
    token_max = fmaxf(token_max, __shfl_down_sync(0xffffffff, token_max, stride));
}
token_max = __shfl_sync(0xffffffff, token_max, 0);
if (worker == 0) amax[token] = token_max;
if (!active) return;

float float_max = __uint_as_float(0x7f7fffff);
float normalizer = fminf(__fdiv_rn(float(MaxProduct), token_max), float_max);
float decoder = __fdiv_rn(1.0f, normalizer);
float outer = __fmul_rn(token_max, 1.0f / float(MaxProduct));
float values[2][16], errors[2], block_scales[2];
for (int candidate = 0; candidate < 2; ++candidate) {
    float reciprocal = candidate == 0 ? 1.0f / 6.0f : 0.25f;
    float limit = __fmul_rn(block_max, __fmul_rn(normalizer, reciprocal));
    float scale = nvfp4_round_e4m3(fminf(limit, 448.0f));
    block_scales[candidate] = scale;
    float inverse = fminf(__fdiv_rn(1.0f, __fmul_rn(scale, decoder)), float_max);

    // The CUDA reduction sums adjacent sets of four, then the warp
    // combines its partials. Preserve separate multiplies and subtraction.
    float partial[4] = {};
    for (int i = 0; i < 16; ++i) {
        float quantized = nvfp4_round_e2m1(__fmul_rn(data[i], inverse));
        values[candidate][i] = __fmul_rn(quantized, scale);
        float restored = __fmul_rn(values[candidate][i], outer);
        partial[i / 4] += fabsf(__fsub_rn(data[i], restored));
    }
    errors[candidate] = (partial[0] + partial[2]) + (partial[1] + partial[3]);
}
int selected = errors[1] < errors[0];
#if NVFP4_PACKED
float block_scale = block_scales[selected];
scales[start / 16] = __nv_cvt_float_to_fp8(block_scale, __NV_SATFINITE, __NV_E4M3);
for (int word = 0; word < 2; ++word) {
    unsigned packed = 0;
    for (int i = 0; i < 8; ++i) {
        float value = block_scale == 0.0f ? 0.0f : __fdiv_rn(values[selected][word * 8 + i], block_scale);
        packed |= unsigned(__nv_cvt_float_to_fp4(value, __NV_E2M1, cudaRoundNearest)) << (4 * i);
    }
    inner[start / 8 + word] = packed;
}
#else
for (int i = 0; i < 16; ++i) inner[start + i] = values[selected][i];
#endif
`,
}

// The CUDA error reduction matches MLX's SM120 order.
var nvfp4ActivationCUDAEnabled = sync.OnceValue(func() bool {
	if !CUDAIsAvailable() {
		return false
	}
	arch := kernelArchitecture()
	return supportsNVFP4ActivationCUDA(arch)
})

func supportsNVFP4ActivationCUDA(arch string) bool {
	return arch == "sm_120" || arch == "sm_121"
}

var compiledNVFP4Blocks = Compile("NVFP4ActivationBlocks", func(inputs ...*Array) []*Array {
	values, maxima := quantizeNVFP4Blocks(inputs[0], inputs[1], inputs[2])
	return []*Array{values, maxima}
}, Shapeless())

func quantizeNVFP4Blocks(blocks, maxProduct, inverseMaxProduct *Array) (values, maxima *Array) {
	blocks = blocks.AsType(DTypeFloat32)
	blockMax := blocks.Abs().MaxAxis(-1, true)
	maxima = blockMax.MaxAxis(-2, true)
	one := FromValue(float32(1))
	limit := FromValue(float32(math.MaxFloat32))
	normalizer := Minimum(Div(maxProduct, maxima), limit)
	decoder := Div(one, normalizer)
	outer := Mul(maxima, inverseMaxProduct)
	candidate := func(limitValue float32) (values, errorSum *Array) {
		scale := Mul(blockMax, MulScalar(normalizer, 1/limitValue))
		scale = Minimum(scale, FromValue(float32(448)))
		scale = FromFP8(ToFP8(scale), DTypeFloat32)
		inverse := Minimum(Div(one, Mul(scale, decoder)), limit)
		values = Mul(roundE2M1(Mul(blocks, inverse)), scale)
		errorSum = Sum(Sub(blocks, Mul(values, outer)).Abs(), -1, true)
		return values, errorSum
	}
	full, fullError := candidate(6)
	alternate, alternateError := candidate(4)
	return Where(alternateError.Less(fullError), alternate, full), maxima
}

func roundE2M1(x *Array) *Array {
	zero := FromValue(float32(0))
	magnitude := x.Abs()
	result := zero
	levels := [...]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}
	for index := 1; index < len(levels); index++ {
		midpoint := FromValue((levels[index-1] + levels[index]) / 2)
		selectLevel := magnitude.Greater(midpoint)
		if index%2 == 0 {
			selectLevel = midpoint.LessEqual(magnitude)
		}
		result = Where(selectLevel, FromValue(levels[index]), result)
	}
	return Where(x.Less(zero), Neg(result), result)
}
