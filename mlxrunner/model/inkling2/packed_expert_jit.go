package inkling2

import (
	"math"
	"os"
	"path/filepath"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// packedExpertCUDAAvailable checks the architecture-specific instructions
// and the JIT headers from the selected Ollama MLX CUDA package.
var packedExpertCUDAAvailable = sync.OnceValue(func() bool {
	if !mlx.CUDAIsAvailable() {
		return false
	}
	switch mlx.KernelArchitecture() {
	case "sm_120", "sm_121":
	default:
		return false
	}
	library, err := mlx.LoadedLibraryPath()
	if err != nil {
		return false
	}
	toolkit, ok := mlx.CUDAToolkitDirForLoadedLibrary(library)
	if !ok {
		return false
	}
	for _, header := range []string{"cuda_fp4.h", "cute/arch/mma_sm120.hpp"} {
		info, err := os.Stat(filepath.Join(toolkit, "include", header))
		if err != nil || !info.Mode().IsRegular() {
			return false
		}
	}
	return true
})

// packedExpertPrefill's gate/up and down projections consume the same 4-over-6
// features and expert weights as the stock BF16 gather. Keep compact NVFP4
// values through each projection and emit BF16 before the same epilogues.
func (e routedExperts) packedExpertPrefill(x, ids, scores *mlx.Array) *mlx.Array {
	return e.packedExpertSorted(x, ids, scores, mlx.DTypeBFloat16)
}

// packedExpertSorted shares packed weight tiles across routes to the same
// expert. The caller selects the product dtype of its ordinary gather path.
func (e routedExperts) packedExpertSorted(x, ids, scores *mlx.Array, productType mlx.DType) *mlx.Array {
	rows, width := x.Dim(0), x.Dim(1)
	routes := rows * e.topK
	packed, scales, amax := mlx.QuantizeNVFP4Activation4Over6Packed(x, nvfp4ActivationDenominator)
	if packed == nil {
		return nil
	}
	flatIDs := ids.Reshape(routes)
	order := mlx.Argsort(flatIDs, 0)
	inverse := mlx.Argsort(order, 0)
	lhs := mlx.FloorDivideScalar(order, int32(e.topK))
	ids = mlx.Take(flatIDs, order, 0)
	scores = mlx.Take(scores.Reshape(routes), order, 0)
	amax = mlx.Take(amax, lhs, 0)
	gateUp := packedSortedGather(e.GateUp, packed, scales, lhs, ids, false, productType)
	if gateUp == nil {
		return nil
	}
	down, downScales, downMax := packedSwiGLU(gateUp, amax, e.GateUp, ids, scores, 1, e.gateCap, e.upCap)
	if down == nil {
		return nil
	}
	dots := packedSortedGather(e.Down, down, downScales, ids, ids, true, productType)
	if dots == nil {
		return nil
	}
	return expertSum(dots.Reshape(routes, width), downMax, e.Down.Maxima, e.Down.Denominator,
		ids.Reshape(routes, 1), inverse, e.topK, nvfp4ActivationDenominator)
}

func packedSortedGather(bank expertBank, x, xs, lhs, ids *mlx.Array, identity bool, productType mlx.DType) *mlx.Array {
	if ids.NumDims() != 1 || bank.Weight == nil || bank.BlockScales == nil || bank.Weight.NumDims() != 3 ||
		x.DType() != mlx.DTypeUint32 || xs.DType() != mlx.DTypeUint8 ||
		bank.Weight.DType() != mlx.DTypeUint32 || bank.BlockScales.DType() != mlx.DTypeUint8 {
		return nil
	}
	routes, n, k := ids.Size(), bank.Weight.Dim(1), x.Dim(-1)*8
	minRoutes := 64 * 8
	if productType == mlx.DTypeFloat32 {
		minRoutes = 16 * 8
	}
	if routes < minRoutes || routes > 2048*8 || routes%8 != 0 || n != 2304 || (k != 1152 && k != 2304) || bank.Weight.Dim(2)*8 != k {
		return nil
	}
	lhsIsRoute := 0
	if identity {
		lhsIsRoute = 1
	}
	out, ok := packedPrefillGatherKernel.ApplyCUDA(mlx.KernelLaunch{
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: productType}},
		Inputs: []*mlx.Array{x, xs, bank.Weight, bank.BlockScales, lhs.AsType(mlx.DTypeUint32), ids.AsType(mlx.DTypeUint32)},
		Ints: []mlx.KernelIntArg{
			{Name: "Columns", Value: n},
			{Name: "Width", Value: k},
			{Name: "LhsIsRoute", Value: lhsIsRoute},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "out", Shape: []int32{int32(routes), int32(n)}, DType: productType},
		},
		Grid: [3]int{(routes + 63) / 64 * 128, (n + 63) / 64, 1}, ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

const packedCUDAHeader = `#pragma push_macro("FP_NAN")
#undef FP_NAN
#pragma push_macro("FP_INFINITE")
#undef FP_INFINITE
#pragma push_macro("FP_ZERO")
#undef FP_ZERO
#pragma push_macro("FP_SUBNORMAL")
#undef FP_SUBNORMAL
#pragma push_macro("FP_NORMAL")
#undef FP_NORMAL
#include <cute/arch/mma_sm120.hpp>
#pragma pop_macro("FP_NORMAL")
#pragma pop_macro("FP_SUBNORMAL")
#pragma pop_macro("FP_ZERO")
#pragma pop_macro("FP_INFINITE")
#pragma pop_macro("FP_NAN")
`

var packedPrefillGatherKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_wide_packed_expert", Inputs: []string{"x", "xs", "w", "ws", "lhs", "ids"}, Outputs: []string{"out"},
	CUDA: mlx.KernelSource{
		Header: packedCUDAHeader + `
namespace mlx::core::cu {

// One warp owns ColFragments adjacent groups of eight outputs. Keep its
// weight operands live for all row fragments of the same expert; keep each
// activation operand live across those columns. Expert boundaries split the
// tile in place, using the original route indexes for output.
template <int RowFragments, int ColFragments, bool IdentityLhs, typename Out>
__device__ __forceinline__ void packed_gather_wide_sorted(
    const uint32_t* x,
    const uint8_t* xs,
    const uint32_t* w,
    const uint8_t* ws,
    const uint32_t* lhs,
    const uint32_t* rhs,
    Out* out,
    int routes,
    int n,
    int k) {
  constexpr int rows_per_tile = 16 * RowFragments;
  constexpr int cols_per_warp = 8 * ColFragments;
  constexpr int cols_per_tile = 4 * cols_per_warp;
  int lane = threadIdx.x % 32;
  int row_in_fragment = lane / 4;
  int word_in_fragment = lane % 4;
  int warp_col = int(blockIdx.y) * cols_per_tile +
      (threadIdx.x / 32) * cols_per_warp;
  int packed_k = k / 8;
  int scale_k = k / 16;
  int begin = int(blockIdx.x) * rows_per_tile;
  int limit = min(begin + rows_per_tile, routes);

  using Mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
      cutlass::float_e2m1_t,
      cutlass::float_e2m1_t,
      float,
      cutlass::float_ue4m3_t,
      16>;
  while (begin < limit) {
    uint32_t expert = rhs[begin];
    int end = begin + 1;
    while (end < limit && rhs[end] == expert) {
      ++end;
    }

    int first_row[RowFragments], second_row[RowFragments];
    int first_input[RowFragments], second_input[RowFragments];
    bool live_fragment[RowFragments];
    float accum[RowFragments][ColFragments][4]{};
#pragma unroll
    for (int m = 0; m < RowFragments; ++m) {
      int fragment_start = begin + 16 * m;
      live_fragment[m] = fragment_start < end;
      first_row[m] = fragment_start + row_in_fragment;
      second_row[m] = first_row[m] + 8;
      first_input[m] = first_row[m] < end ? (IdentityLhs ? first_row[m] : lhs[first_row[m]]) : 0;
      second_input[m] = second_row[m] < end ? (IdentityLhs ? second_row[m] : lhs[second_row[m]]) : 0;
    }

    for (int pos = 0; pos < k; pos += 64) {
      int word = pos / 8 + word_in_fragment;
      int scale_at = pos / 16;
      uint32_t b0[ColFragments], b1[ColFragments], bscale[ColFragments];
#pragma unroll
      for (int c = 0; c < ColFragments; ++c) {
        int col = warp_col + 8 * c + row_in_fragment;
        size_t weight_row = size_t(expert) * n + col;
        b0[c] = col < n ? w[weight_row * packed_k + word] : 0;
        b1[c] = col < n ? w[weight_row * packed_k + word + 4] : 0;
        bscale[c] = col < n ? *reinterpret_cast<const uint32_t*>(
                                 ws + weight_row * scale_k + scale_at)
                           : 0;
      }
#pragma unroll
      for (int m = 0; m < RowFragments; ++m) {
        // The same predicate holds for the entire warp.
        if (!live_fragment[m]) {
          continue;
        }
        size_t a0 = size_t(first_input[m]) * packed_k + word;
        size_t a1 = size_t(second_input[m]) * packed_k + word;
        uint32_t a00 = first_row[m] < end ? x[a0] : 0;
        uint32_t a10 = second_row[m] < end ? x[a1] : 0;
        uint32_t a01 = first_row[m] < end ? x[a0 + 4] : 0;
        uint32_t a11 = second_row[m] < end ? x[a1 + 4] : 0;
        int scale_row = lane % 2 == 0 ? first_row[m] : second_row[m];
        int scale_input = lane % 2 == 0 ? first_input[m] : second_input[m];
        uint32_t ascale = scale_row < end ? *reinterpret_cast<const uint32_t*>(
                                               xs + size_t(scale_input) * scale_k + scale_at)
                                         : 0;
#pragma unroll
        for (int c = 0; c < ColFragments; ++c) {
          auto& d = accum[m][c];
          Mma::fma(
              d[0], d[1], d[2], d[3],
              a00, a10, a01, a11, b0[c], b1[c],
              d[0], d[1], d[2], d[3], ascale, bscale[c]);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < RowFragments; ++m) {
#pragma unroll
      for (int c = 0; c < ColFragments; ++c) {
        int column = warp_col + 8 * c + (lane % 4) * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int row = i < 2 ? first_row[m] : second_row[m];
          int col = column + i % 2;
          if (row < end && col < n) {
            out[size_t(row) * n + col] = static_cast<Out>(accum[m][c][i]);
          }
        }
      }
    }
    begin = end;
  }
}

} // namespace mlx::core::cu
`,
		Source: `mlx::core::cu::packed_gather_wide_sorted<4, 2, LhsIsRoute != 0, OutT>(x, xs, w, ws, lhs, ids, out, ids_shape[0], Columns, Width);`,
	},
})

func packedSwiGLU(inner, amax *mlx.Array, bank expertBank, ids, scores *mlx.Array,
	xmaxStride int, gateCap, upCap float32,
) (values, scales, maxima *mlx.Array) {
	const per = 16
	routes, width := inner.Dim(0), inner.Dim(1)/2
	workers := (width/per + 31) / 32 * 32
	out, ok := packedPrefillSwiGLUKernel.ApplyCUDA(mlx.KernelLaunch{
		DTypes: []mlx.KernelDTypeArg{{Name: "InT", DType: inner.DType()}},
		Inputs: []*mlx.Array{inner, amax, bank.Maxima, bank.Denominator.Reshape(1), ids, scores},
		Ints: []mlx.KernelIntArg{
			{Name: "Width", Value: width},
			{Name: "Per", Value: per},
			{Name: "Workers", Value: workers},
			{Name: "XmaxStride", Value: xmaxStride},
			{Name: "MaxProduct", Value: nvfp4ActivationDenominator},
			{Name: "GateCapBits", Value: int(math.Float32bits(gateCap))},
			{Name: "UpCapBits", Value: int(math.Float32bits(upCap))},
		},
		Outputs: []mlx.KernelOutput{
			{Name: "values", Shape: []int32{int32(routes), int32(width / 8)}, DType: mlx.DTypeUint32},
			{Name: "amax", Shape: []int32{int32(routes)}, DType: mlx.DTypeFloat32},
			{Name: "scales", Shape: []int32{int32(routes), int32(width / per)}, DType: mlx.DTypeUint8},
		},
		Grid: [3]int{workers, routes, 1}, ThreadGroup: [3]int{workers, 1, 1},
	})
	if !ok {
		return nil, nil, nil
	}
	return out[0], out[2], out[1]
}

var packedPrefillSwiGLUKernel = mlx.NewKernel(mlx.KernelSpec{
	Name: "inkling2_wide_packed_swiglu", Inputs: []string{"inner", "xmax", "maxima", "denominator", "ids", "scores"},
	Outputs: []string{"values", "amax", "scales"},
	CUDA: mlx.KernelSource{Header: `#include <cuda_fp4.h>
#include <cuda_fp8.h>
` + expertSwiGLUCUDAHeader, Source: expertSwiGLUCUDAInputs + `float cand[2][Per], errors[2], qscales[2];
for (int candidate = 0; candidate < 2; ++candidate) {
    float reciprocal = candidate == 0 ? 1.0f / 6.0f : 0.25f;
    float limit = __fmul_rn(block_max, __fmul_rn(normalizer, reciprocal));
    float qscale = nvfp4_round_e4m3(fminf(limit, 448.0f));
    qscales[candidate] = qscale;
    float inverse = fminf(__fdiv_rn(1.0f, __fmul_rn(qscale, decoder)), float_max);
    float partial4[4] = {};
    for (int i = 0; i < Per; ++i) {
        float quantized = nvfp4_round_e2m1(__fmul_rn(data[i], inverse));
        cand[candidate][i] = __fmul_rn(quantized, qscale);
        float restored = __fmul_rn(cand[candidate][i], outer);
        partial4[i / 4] += fabsf(__fsub_rn(data[i], restored));
    }
    errors[candidate] = (partial4[0] + partial4[2]) + (partial4[1] + partial4[3]);
}
int selected = errors[1] < errors[0];
size_t start = (size_t)route * Width + worker * Per;
float chosen_scale = qscales[selected];
scales[start / Per] = __nv_cvt_float_to_fp8(chosen_scale, __NV_SATFINITE, __NV_E4M3);
for (int block = 0; block < Per / 8; ++block) {
    uint32_t codes = 0;
    for (int i = 0; i < 8; ++i) {
        float value = chosen_scale == 0.0f ? 0.0f : __fdiv_rn(cand[selected][block * 8 + i], chosen_scale);
        codes |= uint32_t(__nv_cvt_float_to_fp4(value, __NV_E2M1, cudaRoundNearest)) << (4 * i);
    }
    values[start / 8 + block] = codes;
}
`},
})
