package inkling2

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// rmsNormRoundBF16 normalizes the last axis of x in FP32, applies an optional
// FP32 weight and rounds once to BF16. It matches RMSNormFn on an FP32 copy
// of x followed by a cast, without materializing either intermediate.
// It returns nil if the custom kernel cannot run.
func rmsNormRoundBF16(x, weight *mlx.Array, eps float32) *mlx.Array {
	return rmsNormRound(x, nil, weight, eps)
}

// rmsNormPairRoundBF16 normalizes a and b without weights and returns them
// side by side, [..., 2*width] in BF16.
func rmsNormPairRoundBF16(a, b *mlx.Array, eps float32) *mlx.Array {
	if b == nil {
		return nil
	}
	return rmsNormRound(a, b, nil, eps)
}

func rmsNormRound(a, b, weight *mlx.Array, eps float32) *mlx.Array {
	useCUDA := mlx.CUDAIsAvailable()
	if (!mlx.MetalIsAvailable() && !useCUDA) || a == nil || a.NumDims() == 0 {
		return nil
	}
	width := a.Dim(-1)
	if width < 8 || width%8 != 0 || width > 8*1024 || a.Size() == 0 || uint64(a.Size()) > math.MaxInt32/2 {
		return nil
	}
	supported := func(x *mlx.Array) bool {
		return x.DType() == mlx.DTypeFloat32 || x.DType() == mlx.DTypeBFloat16 || x.DType() == mlx.DTypeFloat16
	}
	if !supported(a) {
		return nil
	}
	sources := 1
	second := a
	if b != nil {
		if !supported(b) || b.Size() != a.Size() || b.Dim(-1) != width {
			return nil
		}
		sources, second = 2, b
	}
	hasWeight := 0
	w := a
	if weight != nil {
		if weight.DType() != mlx.DTypeFloat32 || weight.Size() != width {
			return nil
		}
		hasWeight, w = 1, weight
	}
	rows := a.Size() / width
	shape := make([]int32, a.NumDims())
	for i := range shape {
		shape[i] = int32(a.Dim(i))
	}
	shape[len(shape)-1] = int32(sources * width)
	threads := (width/8 + 31) / 32 * 32
	launch := mlx.KernelLaunch{
		Inputs:  []*mlx.Array{a, second, w},
		Ints:    []mlx.KernelIntArg{{Name: "Width", Value: width}, {Name: "Sources", Value: sources}, {Name: "HasWeight", Value: hasWeight}, {Name: "EpsBits", Value: int(math.Float32bits(eps))}},
		Outputs: []mlx.KernelOutput{{Name: "rms_norm_round", Shape: shape, DType: mlx.DTypeBFloat16}},
		Grid:    [3]int{threads, rows, sources}, ThreadGroup: [3]int{threads, 1, 1},
	}
	var (
		out []*mlx.Array
		ok  bool
	)
	if useCUDA {
		// Include the input dtypes in the CUDA kernel's compilation key.
		launch.DTypes = []mlx.KernelDTypeArg{
			{Name: "T", DType: mlx.DTypeBFloat16},
			{Name: "In0", DType: a.DType()},
			{Name: "In1", DType: second.DType()},
		}
		out, ok = rmsNormRoundKernel.ApplyCUDA(launch)
	} else {
		out, ok = rmsNormRoundKernel.ApplyMetal(launch)
	}
	if !ok {
		return nil
	}
	return out[0]
}

var rmsNormRoundKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_rms_norm_round_bf16",
	Inputs:  []string{"x0", "x1", "weight"},
	Outputs: []string{"out"},
	Metal: mlx.KernelSource{Source: `
constexpr uint Groups = (Width / 8 + 31) / 32;
uint row = threadgroup_position_in_grid.y, source = threadgroup_position_in_grid.z;
uint t = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
bool active = t * 8 < Width;
size_t at = size_t(row) * Width + t * 8;
float v[8];
float sum = 0.0f;
for (uint i = 0; i < 8; ++i) {
    v[i] = !active ? 0.0f : source == 0 ? float(x0[at + i]) : float(x1[at + i]);
    sum += v[i] * v[i];
}
threadgroup float partial[Groups];
sum = simd_sum(sum);
if (lane == 0) partial[group] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (uint g = 0; g < Groups; ++g) total += partial[g];
float inv = metal::precise::rsqrt(total / float(Width) + as_type<float>(EpsBits));
if (!active) return;
size_t dst = (size_t(row) * Sources + source) * Width + t * 8;
for (uint i = 0; i < 8; ++i) {
    float y = v[i] * inv;
    if (HasWeight) y = float(weight[t * 8 + i]) * y;
    out[dst + i] = bfloat(y);
}
`},
	CUDA: mlx.KernelSource{Source: `
const int groups = (Width / 8 + 31) / 32;
const int t = threadIdx.x;
const int row = blockIdx.y;
const int source = blockIdx.z;
const int lane = threadIdx.x % 32;
const int warp = threadIdx.x / 32;
bool active = t * 8 < Width;
size_t at = (size_t)row * Width + t * 8;
float v[8];
float sum = 0.0f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
    v[i] = !active ? 0.0f : (source == 0 ? (float)x0[at + i] : (float)x1[at + i]);
    sum += v[i] * v[i];
}
__shared__ float partial[groups];
#pragma unroll
for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
if (lane == 0) partial[warp] = sum;
__syncthreads();
float total = 0.0f;
for (int g = 0; g < groups; ++g) total += partial[g];
float inv = rsqrtf(total / (float)Width + __uint_as_float(EpsBits));
if (!active) return;
size_t dst = ((size_t)row * Sources + source) * Width + t * 8;
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float y = v[i] * inv;
    if (HasWeight) y = (float)weight[t * 8 + i] * y;
    out[dst + i] = static_cast<T>(y);
}
`},
})
