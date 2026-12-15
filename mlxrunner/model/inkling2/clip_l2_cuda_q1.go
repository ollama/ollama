package inkling2

import (
	"log/slog"
	"math"
	"slices"
	"sync"

	"github.com/ollama/ollama/mlx"
)

const (
	clipQ1Rows          = 8
	clipQ1Heads         = 24
	clipQ1KeyHeads      = 8
	clipQ1HeadWidth     = 128
	clipQ1RelativeWidth = 16
)

var loggedCUDAQ1ClipPack [clipQ1Rows + 1]sync.Once

func clipQ1SupportsRows(rows int) bool {
	return rows == 2 || rows == 4 || rows == clipQ1Rows
}

// clipPackCUDAQ1 applies the existing clipping math to projected Q, K and
// relative profiles. V normalization, cache updates and the bias product use
// their ordinary paths.
func clipPackCUDAQ1(projected, key, queryScale, relativeScale, tau *mlx.Array, qkClip, relativeClip float32) (q, k, profile *mlx.Array) {
	if projected == nil || key == nil || queryScale == nil || relativeScale == nil ||
		projected.DType() != mlx.DTypeBFloat16 || key.DType() != mlx.DTypeBFloat16 {
		return nil, nil, nil
	}
	const queryCols = clipQ1Heads * clipQ1HeadWidth
	const relativeCols = clipQ1Heads * clipQ1RelativeWidth
	dimensions := projected.Dims()
	if len(dimensions) != 3 || !clipQ1SupportsRows(dimensions[0]) || dimensions[1] != 1 || dimensions[2] < queryCols+relativeCols ||
		!slices.Equal(key.Dims(), []int{dimensions[0], 1, clipQ1KeyHeads * clipQ1HeadWidth}) ||
		!slices.Equal(queryScale.Dims(), []int{clipQ1Heads, clipQ1HeadWidth}) ||
		!slices.Equal(relativeScale.Dims(), []int{clipQ1Heads, clipQ1RelativeWidth}) {
		return nil, nil, nil
	}
	rows := dimensions[0]
	queryType, relativeType := queryScale.DType(), relativeScale.DType()
	if (queryType != mlx.DTypeBFloat16 && queryType != mlx.DTypeFloat32) ||
		(relativeType != mlx.DTypeBFloat16 && relativeType != mlx.DTypeFloat32) {
		return nil, nil, nil
	}
	hasTau := 0
	if tau == nil {
		// Bind an existing array to the unused argument in this specialization.
		tau = queryScale
	} else {
		if tau.DType() != mlx.DTypeFloat32 || !slices.Equal(tau.Dims(), []int{rows, 1, 1, 1}) {
			return nil, nil, nil
		}
		hasTau = 1
	}
	const threads, warps = 128, 4
	const headsPerRow = clipQ1Heads*2 + clipQ1KeyHeads
	out, ok := clipPackQ1CUDA.ApplyCUDA(mlx.KernelLaunch{
		Inputs: []*mlx.Array{projected, key, queryScale, relativeScale, tau},
		// MLX keys the compiled parameter types by template arguments.
		// HasTau distinguishes FP32 tau from the unused queryScale alias.
		DTypes: []mlx.KernelDTypeArg{
			{Name: "QueryScaleT", DType: queryType},
			{Name: "RelativeScaleT", DType: relativeType},
		},
		Ints: []mlx.KernelIntArg{
			{Name: "HasTau", Value: hasTau},
			{Name: "QKClip", Value: int(math.Float32bits(qkClip))},
			{Name: "RClip", Value: int(math.Float32bits(relativeClip))},
		},
		Outputs: []mlx.KernelOutput{
			{DType: mlx.DTypeBFloat16, Shape: []int32{int32(rows), clipQ1Heads, 1, clipQ1HeadWidth}},
			{DType: mlx.DTypeBFloat16, Shape: []int32{int32(rows), clipQ1KeyHeads, 1, clipQ1HeadWidth}},
			{DType: mlx.DTypeBFloat16, Shape: []int32{int32(rows), 1, clipQ1Heads, clipQ1RelativeWidth}},
		},
		Grid: [3]int{threads, (headsPerRow + warps - 1) / warps, rows}, ThreadGroup: [3]int{threads, 1, 1},
	})
	if !ok {
		return nil, nil, nil
	}
	loggedCUDAQ1ClipPack[rows].Do(func() { slog.Info("Inkling CUDA Q1 clip pack selected", "rows", rows) })
	return out[0], out[1], out[2]
}

var clipPackQ1CUDA = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_clip_pack_q1",
	Inputs:  []string{"projected", "key_projected", "query_scale", "relative_scale", "tau"},
	Outputs: []string{"query", "key", "profile"},
	Strided: true,
	CUDA: mlx.KernelSource{Source: `
constexpr int Heads = 24, KeyHeads = 8, Width = 128, RelWidth = 16;
const int lane = threadIdx.x % 32;
const int work = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
const int row = blockIdx.z;
const bool is_query = work < Heads;
const bool is_profile = work >= Heads && work < 2 * Heads;
const bool is_key = work >= 2 * Heads;
const int head = is_query ? work : is_profile ? work - Heads : work - 2 * Heads;
const int width = is_profile ? RelWidth : Width;
const int64_t proj_base = row * projected_strides[0];
const int64_t key_base = row * key_projected_strides[0];
float values[4];
float sum = 0.0f;
// The stock FP32 reduction assigns four adjacent entries to each lane.
for (int i = 0; i < 4; ++i) {
    const int j = lane * 4 + i;
    float value = 0.0f;
    if (j < width) {
        if (is_query) {
            float x = float(projected[proj_base + (head * Width + j) * projected_strides[2]]);
            float w = float(query_scale[head * query_scale_strides[0] + j * query_scale_strides[1]]);
            value = __fmul_rn(x, w);
        } else if (is_profile) {
            float x = float(projected[proj_base + (Heads * Width + head * RelWidth + j) * projected_strides[2]]);
            float w = float(relative_scale[head * relative_scale_strides[0] + j * relative_scale_strides[1]]);
            value = __fmul_rn(x, w);
        } else {
            value = float(key_projected[key_base + (head * Width + j) * key_projected_strides[2]]);
        }
    }
    values[i] = value;
    sum = __fadd_rn(sum, __fmul_rn(value, value));
}
for (int distance = 16; distance > 0; distance /= 2) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, distance));
}
sum = __shfl_sync(0xffffffffu, sum, 0);
const float threshold = __uint_as_float(is_profile ? RClip : QKClip);
const float ratio = __fdiv_rn(threshold, __fadd_rn(__fsqrt_rn(sum), 1e-6f));
const float scale = isnan(ratio) || ratio < 1.0f ? ratio : 1.0f;
for (int i = 0; i < 4; ++i) {
    const int j = lane * 4 + i;
    if (j < width) {
        float value = __fmul_rn(values[i], scale);
        if constexpr (HasTau) {
            if (!is_key) value = __fmul_rn(value, float(tau[row * tau_strides[0]]));
        }
        if (is_query) query[(row * Heads + head) * Width + j] = value;
        else if (is_profile) profile[(row * Heads + head) * RelWidth + j] = value;
        else key[(row * KeyHeads + head) * Width + j] = value;
    }
}
`},
})
