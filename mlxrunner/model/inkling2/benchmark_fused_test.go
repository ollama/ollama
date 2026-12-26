package inkling2

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// benchmarkFusedPair times one fused decode launch and the stock eager
// sequence it replaces, over inputs both arms build identically from the
// same seed. Kernels without a committed eager equivalent are not listed:
// the attention-input and relative prologues and the inline-bias core have
// no in-tree graph prologue (their stock path is the fallback inside
// attend), the SwiGLU quantizer pair is BenchmarkInklingNVFP4Down, the
// gather decode variants are BenchmarkWideShortGather, the relative core is
// BenchmarkRelativePositionAttention, and the lane and rescore kernels are
// stages of the head4 pair below.
func benchmarkFusedPair(b *testing.B, setup func(rng *rand.Rand) (eager, fused func() *mlx.Array)) {
	b.Helper()
	for _, label := range []string{"eager", "kernel"} {
		b.Run(label, func(b *testing.B) {
			benchmarkInklingMetalKernel(b, false, func() func() *mlx.Array {
				eager, fused := setup(rand.New(rand.NewPCG(83, 89)))
				if label == "eager" {
					return eager
				}
				return fused
			})
		})
	}
}

// projectConvBench pairs the fused output projection and convolution with
// the eager MLX product plus the graph convolution, over a BF16 or 8-bit
// weight.
func projectConvBench(q8weight bool) func(rng *rand.Rand) (eager, fused func() *mlx.Array) {
	return func(rng *rand.Rand) (func() *mlx.Array, func() *mlx.Array) {
		const tokens, width, columns, taps = 1, 2048, 2304, 4
		x := patternArray(mlx.DTypeBFloat16, []int{tokens, width}, 0.1, 0.03, 11, 89)
		weight := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
		var q8 *q8Linear
		if q8weight {
			q8 = newQ8Linear(weight)
		}
		state := draftTestValues(rng, 0.2, 1, taps-1, columns)
		conv := patternArray(mlx.DTypeBFloat16, []int{taps, columns}, 0.1, 0.01, 3, 107)
		scale := float32(1 / math.Sqrt(float64(taps+1)))
		product := func() *mlx.Array {
			if q8weight {
				return q8.product(x)
			}
			return x.Matmul(weight.Transpose(1, 0))
		}
		eager := func() *mlx.Array {
			y, _ := shortConvolutionGraph(state, product().Reshape(1, tokens, columns), conv, scale)
			return y
		}
		fused := func() *mlx.Array {
			if q8weight {
				out, _, _ := projectConv(x, q8.Weight, q8.Scales, q8.Biases, state, conv, nil, scale, mlx.DTypeBFloat16)
				return out
			}
			out, _, _ := projectConv(x, weight, nil, nil, state, conv, nil, scale, mlx.DTypeBFloat16)
			return out
		}
		return eager, fused
	}
}

// expertSumConvBench pairs the fused expert tail with the eager graph
// expert sum plus the graph convolution and residual add.
func expertSumConvBench() func(rng *rand.Rand) (eager, fused func() *mlx.Array) {
	return func(rng *rand.Rand) (func() *mlx.Array, func() *mlx.Array) {
		const tokens, topK, width, taps, maxProduct = 8, 8, 2304, 4, 1536
		routes := tokens * topK
		inner := patternArray(mlx.DTypeFloat32, []int{routes, width}, 0, 1.0/19, 397, 15011)
		amax := patternArray(mlx.DTypeFloat32, []int{routes}, 4, 0.5, 3, 13)
		maxima := patternArray(mlx.DTypeFloat32, []int{16}, 9, 0.5, 5, 13)
		ids := make([]uint32, routes)
		for i := range ids {
			ids[i] = uint32(i * 7 % 16)
		}
		idArray := mlx.FromValues(ids, tokens, topK)
		denominator := mlx.FromValue(float32(2688))
		state := draftTestValues(rng, 0.2, 1, taps-1, width)
		conv := patternArray(mlx.DTypeBFloat16, []int{taps, width}, 0.1, 0.01, 3, 107)
		residual := patternArray(mlx.DTypeFloat32, []int{1, tokens, width}, -0.2, 0.05, 13, 109)
		scale := float32(1 / math.Sqrt(float64(taps+1)))
		flat := idArray.Reshape(routes)
		eager := func() *mlx.Array {
			per := mlx.Take(maxima, flat, 0).Reshape(routes, 1)
			s := mlx.Div(mlx.Mul(amax.Reshape(routes, 1), per), mlx.MulScalar(denominator, maxProduct))
			scaled := mlx.Mul(inner, s).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32)
			sum := scaled.Reshape(tokens, topK, width).SumAxis(1, false).AsType(mlx.DTypeBFloat16)
			y, _ := shortConvolutionGraph(state, sum.Reshape(1, tokens, width), conv, scale)
			return mlx.Add(residual, y.AsType(mlx.DTypeFloat32))
		}
		fused := func() *mlx.Array {
			out, _, _ := expertSumConv(inner, amax, maxima, denominator, idArray, state, conv, residual, topK, maxProduct, scale, mlx.DTypeFloat32)
			return out
		}
		return eager, fused
	}
}

// shortMatmulQ8Bench pairs the 8-bit short matmul with the BF16 short
// matmul over the dequantized 8-bit weight's original.
func shortMatmulQ8Bench() func(rng *rand.Rand) (eager, fused func() *mlx.Array) {
	return func(rng *rand.Rand) (func() *mlx.Array, func() *mlx.Array) {
		const rows, width, columns = 8, 2304, 8664
		_ = rng
		x := patternArray(mlx.DTypeBFloat16, []int{rows, width}, 0.1, 0.03, 11, 89)
		weight := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
		q8 := newQ8Linear(weight)
		eager := func() *mlx.Array { return shortMatmul(x, weight) }
		fused := func() *mlx.Array { return shortMatmulQ8(x, q8.Weight, q8.Scales, q8.Biases) }
		return eager, fused
	}
}

// head4Bench pairs the two-stage head with the full BF16 head for one decode
// row, which every GPU's head plan serves, over a vocabulary small enough for
// CI's smoke run.
func head4Bench() func(rng *rand.Rand) (eager, fused func() *mlx.Array) {
	return func(rng *rand.Rand) (func() *mlx.Array, func() *mlx.Array) {
		const vocab, width, rows, k, logitCap = 16384, 2304, 1, 40, 30
		weight := patternArray(mlx.DTypeBFloat16, []int{vocab, width}, 0, 0.00001, 7919, 10007)
		hidden := draftTestValues(rng, 1, 1, rows, width)
		m := &targetModel{config: textConfig{LogitCap: logitCap}, ShortOutput: nn.NewLinear(weight, nil)}
		m.Head4 = newDraftProjection(draftVocabularyBits, weight)
		eager := func() *mlx.Array { return shortMatmulSoftcap(hidden.Reshape(rows, width), weight, logitCap) }
		fused := func() *mlx.Array { return m.UnembedTopK(hidden, k) }
		return eager, fused
	}
}

// groupedGEMMBench pairs the grouped NVFP4 GEMM with MLX's sorted gather
// at prefill shape.
func groupedGEMMBench() func(rng *rand.Rand) (eager, fused func() *mlx.Array) {
	return func(rng *rand.Rand) (func() *mlx.Array, func() *mlx.Array) {
		const experts, channels, width, routes = 128, 1152, 2304, 2048
		var ids []int32
		for e := range experts {
			for range routes/experts + min(1, e%2) {
				ids = append(ids, int32(e))
			}
		}
		idArray := mlx.FromValues(ids, routes)
		weight, scales := shortGatherBank(rng, "nvfp4", experts, channels, width)
		x := patternArray(mlx.DTypeBFloat16, []int{routes, width}, 0.1, 0.03, 11, 89)
		tiles := groupedTiles(idArray, experts)
		eager := func() *mlx.Array {
			return mlx.GatherQMM(x.Reshape(routes, 1, 1, width), weight, scales, nil, nil, idArray.Reshape(routes, 1), true, 16, 4, "nvfp4", nil, true).Reshape(routes, channels)
		}
		fused := func() *mlx.Array { return groupedGEMM(x, weight, scales, tiles, mlx.DTypeBFloat16) }
		return eager, fused
	}
}

func BenchmarkProjectConv(b *testing.B)   { benchmarkFusedPair(b, projectConvBench(false)) }
func BenchmarkProjectConvQ8(b *testing.B) { benchmarkFusedPair(b, projectConvBench(true)) }
func BenchmarkExpertSumConv(b *testing.B) { benchmarkFusedPair(b, expertSumConvBench()) }
func BenchmarkShortMatmulQ8(b *testing.B) { benchmarkFusedPair(b, shortMatmulQ8Bench()) }
func BenchmarkHead4(b *testing.B)         { benchmarkFusedPair(b, head4Bench()) }
func BenchmarkGroupedGEMM(b *testing.B)   { benchmarkFusedPair(b, groupedGEMMBench()) }
