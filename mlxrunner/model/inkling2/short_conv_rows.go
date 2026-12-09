package inkling2

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func shortConvolutionRows(layer cache.Layer, b *batch.Batch, x, weight, dynamic, residual *mlx.Array, heads int, scale float32, out mlx.DType) *mlx.Array {
	if b == nil || len(b.SeqOffsets) < 2 || mlx.KernelArchitecture() != "sm_121" || x == nil || weight == nil ||
		x.NumDims() != 3 || x.Dim(1) != 1 || weight.NumDims() != 2 {
		return nil
	}
	rows, channels, taps := x.Dim(0), x.Dim(2), weight.Dim(0)
	if rows < 2 || rows > shortTargetRows || channels < 1 || weight.Dim(1) != channels || taps < 2 ||
		uint64(x.Size()) > math.MaxInt32 {
		return nil
	}
	inputType := x.DType()
	if inputType != mlx.DTypeBFloat16 && inputType != mlx.DTypeFloat32 {
		return nil
	}
	tail := taps - 1
	isDynamic, hasResidual := 0, 0
	if dynamic == nil {
		dynamic, heads = weight, 1
	} else {
		if heads < 1 || channels%heads != 0 || !slices.Equal(dynamic.Dims(), []int{rows, 1, heads * taps}) {
			return nil
		}
		isDynamic = 1
	}
	if residual == nil {
		residual, out = x, inputType
	} else {
		if !slices.Equal(residual.Dims(), []int{rows, 1, channels}) || (isDynamic != 0) ||
			(residual.DType() != mlx.DTypeBFloat16 && residual.DType() != mlx.DTypeFloat32) ||
			(out != mlx.DTypeBFloat16 && out != mlx.DTypeFloat32) {
			return nil
		}
		hasResidual = 1
	}
	kernel := shortConvolutionRowKernels()[rows]
	if kernel == nil {
		return nil
	}
	return cache.TryConvolutionRows(layer, b, inputType, out, func(history []*mlx.Array) (*mlx.Array, []*mlx.Array) {
		if len(history) != rows || !slices.Equal(history[0].Dims(), []int{1, tail, channels}) {
			return nil, nil
		}
		outputs := make([]mlx.KernelOutput, rows+1)
		outputs[0] = mlx.KernelOutput{Name: "y", Shape: []int32{int32(rows), 1, int32(channels)}, DType: out}
		nextShape := []int32{1, int32(tail), int32(channels)}
		for i, name := range kernel.Spec().Outputs[1:] {
			outputs[i+1] = mlx.KernelOutput{Name: name, Shape: nextShape, DType: inputType}
		}
		result, ok := kernel.ApplyCUDA(mlx.KernelLaunch{
			Inputs: append([]*mlx.Array{x, weight, dynamic, residual}, history...),
			DTypes: []mlx.KernelDTypeArg{
				{Name: "T", DType: inputType},
				{Name: "OutT", DType: out},
				{Name: "ResT", DType: residual.DType()},
				{Name: "WeightT", DType: weight.DType()},
				{Name: "DynamicT", DType: dynamic.DType()},
			},
			Ints: []mlx.KernelIntArg{
				{Name: "Tokens", Value: 1},
				{Name: "Channels", Value: channels},
				{Name: "Taps", Value: taps},
				{Name: "Heads", Value: heads},
				{Name: "Dynamic", Value: isDynamic},
				{Name: "ScaleBits", Value: int(math.Float32bits(scale))},
				{Name: "HasResidual", Value: hasResidual},
			},
			Outputs: outputs,
			Grid:    [3]int{channels, tail, rows}, ThreadGroup: [3]int{min(channels, 256), 1, 1},
		})
		if !ok || len(result) != rows+1 {
			return nil, nil
		}
		return result[0], result[1:]
	})
}

var shortConvolutionRowKernels = sync.OnceValue(func() [shortTargetRows + 1]*mlx.Kernel {
	var kernels [shortTargetRows + 1]*mlx.Kernel
	for rows := 2; rows <= shortTargetRows; rows++ {
		kernels[rows] = newShortConvolutionRows(rows)
	}
	return kernels
})

// Derive only the state bindings from the ordinary strided CUDA shader. All
// tap indexing, arithmetic, activation rounding and residual handling stay
// in that source. Each row pointer and its strides are selected once per CTA.
func newShortConvolutionRows(rows int) *mlx.Kernel {
	spec := shortConvolutionStrided.Spec()
	spec.Name = "inkling2_short_convolution_rows_" + strconv.Itoa(rows)
	spec.Inputs = []string{"x", "weight", "dynamic", "residual"}
	spec.Outputs = []string{"y"}
	spec.Metal = mlx.KernelSource{}
	var binding strings.Builder
	binding.WriteString("const T* state;\nT* next;\nint64_t stateTapStride, stateChannelStride;\nswitch (r) {\n")
	for row := range rows {
		state, next := "state"+strconv.Itoa(row), "next"+strconv.Itoa(row)
		spec.Inputs = append(spec.Inputs, state)
		spec.Outputs = append(spec.Outputs, next)
		fmt.Fprintf(&binding, "case %d: state = %s; next = %s; stateTapStride = %s_strides[1]; stateChannelStride = %s_strides[2]; break;\n", row, state, next, state, state)
	}
	binding.WriteString("default: return;\n}\n")
	const flatState = "#define STATE_AT(i, j, k) (int64_t(i) * state_strides[0] + int64_t(j) * state_strides[1] + int64_t(k) * state_strides[2])"
	const rowState = "#define STATE_AT(i, j, k) (int64_t(j) * stateTapStride + int64_t(k) * stateChannelStride)"
	const flatTail = "next[((size_t)r * Tail + t) * Channels + c]"
	const rowTail = "next[(size_t)t * Channels + c]"
	if strings.Count(spec.CUDA.Source, flatState) != 1 || strings.Count(spec.CUDA.Source, flatTail) != 1 {
		return nil
	}
	spec.CUDA.Source = strings.NewReplacer(flatState, binding.String()+rowState, flatTail, rowTail).Replace(spec.CUDA.Source)
	return mlx.NewKernel(spec)
}
