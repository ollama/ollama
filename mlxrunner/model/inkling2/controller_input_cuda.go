package inkling2

import (
	"log/slog"
	"slices"
	"sync"

	"github.com/ollama/ollama/mlx"
)

const controllerInputMaxRows = 8

var logCUDAControllerInputPrepare [controllerInputMaxRows + 1]sync.Once

// cudaControllerInputPrepare packs two independently normalized [rows,1,2304]
// FP32 inputs into the BF16 activation for the existing controller projection.
func cudaControllerInputPrepare(input, message *mlx.Array) *mlx.Array {
	if input == nil || message == nil || input.DType() != mlx.DTypeFloat32 || message.DType() != mlx.DTypeFloat32 {
		return nil
	}
	shape := input.Dims()
	if len(shape) != 3 || shape[1] != 1 || shape[2] != 2304 || !slices.Equal(message.Dims(), shape) {
		return nil
	}
	rows := shape[0]
	if rows != 2 && rows != 4 && rows != controllerInputMaxRows {
		return nil
	}
	out, ok := controllerInputKernel.ApplyCUDA(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{input, message},
		Outputs:     []mlx.KernelOutput{{Name: "packed", Shape: []int32{int32(rows), 1, 4608}, DType: mlx.DTypeBFloat16}},
		Grid:        [3]int{128, rows, 2},
		ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	logCUDAControllerInputPrepare[rows].Do(func() {
		slog.Info("Inkling CUDA controller input prepare selected", "rows", rows)
	})
	return out[0]
}

var controllerInputKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_controller_input_prepare",
	Inputs:  []string{"input", "message"},
	Outputs: []string{"packed"},
	Strided: true,
	CUDA: mlx.KernelSource{
		Header: "#include <cooperative_groups/reduce.h>\n",
		Source: `
constexpr int width = 2304;
constexpr int chunk = 128 * 4;
const int row = blockIdx.y;
const bool second = blockIdx.z != 0;
const float* values = second ? message + row * message_strides[0] : input + row * input_strides[0];
const int64_t stride = second ? message_strides[2] : input_strides[2];
const int first = 4 * threadIdx.x;
float sample[5][4];
float squares = 0.0f;
// The FP32 width-2304 CUDA RMS product assigns each lane four adjacent
// values followed by the corresponding four in each 512-wide chunk.
#pragma unroll
for (int part = 0; part < 5; ++part) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = first + part * chunk + j;
        const float x = col < width ? values[col * stride] : 0.0f;
        sample[part][j] = x;
        squares = fmaf(x, x, squares);
    }
}
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const float warpSquares = cg::reduce(warp, squares, cg::plus<float>{});
__shared__ float partial[4];
if (warp.thread_rank() == 0) partial[warp.meta_group_rank()] = warpSquares;
__syncthreads();
const float laneSquares = warp.thread_rank() < 4 ? partial[warp.thread_rank()] : 0.0f;
const float total = cg::reduce(warp, laneSquares, cg::plus<float>{});
const float scale = rsqrtf(__fadd_rn(__fdiv_rn(total, 2304.0f), 1.0e-6f));
const int destination = (2 * row + second) * width;
#pragma unroll
for (int part = 0; part < 5; ++part) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = first + part * chunk + j;
        if (col < width) packed[destination + col] = __float2bfloat16_rn(sample[part][j] * scale);
    }
}
`,
	},
})
