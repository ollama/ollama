package inkling2

// Local probe (not for upstream): a Splash-style 8-bit matrix-unit product.
//   Q8MMA=1 go test ./mlxrunner/model/inkling2 -run TestQ8MMA -v -count=1

import (
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// q8mmaSource: a threadgroup of 8 SIMD groups owns 32 output columns of one
// K partition (grid.y); SIMD group s sums the 32-input groups s, s+8, ... of
// the partition with matmul2d(16, 32, 16), the weights dequantized to half in
// registers. The SIMD groups' sums fold in SIMD-group order, then the
// partitions' in partition order, so a row's result depends only on that row.
const q8mmaSource = `
constexpr ushort kSteps = 16, kCols = 32, kSG = 8;
const uint K = Width;
const uint N = weight_shape[0];
const uint rows = Live;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.x;
const uint part = threadgroup_position_in_grid.y;
const uint column0 = tile * kCols;
const uint groups = K / 32;
const uint begin = part * groups / Parts, end = (part + 1) * groups / Parts;

constexpr auto desc = matmul2d_descriptor(16, kCols, kSteps, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
using left_t = tensor<device bfloat, extents<int, 16, 16>, tensor_inline>;
auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
left_t probe((device bfloat*)x, extents<int, 16, 16>(), array<int, 2>{1, int(K)});
auto sums = op.template get_destination_cooperative_tensor<left_t, metal::remove_addrspace_t<decltype(first)>, float>();
for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

const ushort cx = ((lane >> 3) & 1) * 8 + (lane & 1) * 4;
const ushort cy = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
const uint words = K / 4, sgroups = K / 64;
uint col[4];
for (ushort j = 0; j < 4; ++j) col[j] = min(column0 + cy + 8 * j, N - 1);

for (uint g = begin + sg; g < end; g += kSG) {
  for (ushort j = 0; j < 4; ++j) {
    const device uint* w = weight + size_t(col[j]) * words + g * 8 + cx / 4;
    const uint lo = w[0], hi = w[4];
    const float s = float(scales[size_t(col[j]) * sgroups + g / 2]);
    const float b = float(biases[size_t(col[j]) * sgroups + g / 2]);
    for (ushort i = 0; i < 4; ++i) {
      first[4 * j + i] = half(s * float((lo >> (8 * i)) & 0xff) + b);
      second[4 * j + i] = half(s * float((hi >> (8 * i)) & 0xff) + b);
    }
  }
  left_t a((device bfloat*)x + g * 32, extents<int, 16, 16>(), array<int, 2>{1, int(K)});
  op.run(a, first, sums);
  left_t bb((device bfloat*)x + g * 32 + kSteps, extents<int, 16, 16>(), array<int, 2>{1, int(K)});
  op.run(bb, second, sums);
}

threadgroup float parts[kSG][16][kCols];
for (ushort e = 0; e < 16; ++e) {
  parts[sg][cy + 8 * ((e >> 2) & 1)][cx + 16 * (e >> 3) + (e & 3)] = sums[e];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint tid = sg * 32 + lane;
for (uint o = tid; o < 16 * kCols; o += kSG * 32) {
  const uint r = o / kCols, c = o % kCols;
  if (r >= rows || column0 + c >= N) continue;
  float total = 0.0f;
  for (uint t = 0; t < kSG; ++t) total += parts[t][r][c];
  if (Parts == 1) {
    y[size_t(r) * N + column0 + c] = OutT(total);
  } else {
    partials[(size_t(part) * rows + r) * N + column0 + c] = total;
  }
}
`

var q8mmaKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "zz_q8mma",
	Inputs:  []string{"x", "weight", "scales", "biases"},
	Outputs: []string{"y", "partials"},
	Metal:   mlx.KernelSource{Header: tensorMatmulHeader, Source: "#pragma clang fp reassociate(off)\n" + q8mmaSource},
})

func q8mma(x, weight, scales, biases *mlx.Array, parts int) *mlx.Array {
	rows, k := x.Dim(0), x.Dim(1)
	if rows < 16 {
		x = mlx.Concatenate([]*mlx.Array{x, mlx.Zeros(mlx.DTypeBFloat16, 16-rows, k)}, 0)
	}
	n := weight.Dim(0)
	out, ok := q8mmaKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, biases},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: mlx.DTypeBFloat16}},
		Ints:   []mlx.KernelIntArg{{Name: "Width", Value: k}, {Name: "Parts", Value: parts}, {Name: "Live", Value: rows}},
		Outputs: []mlx.KernelOutput{
			{Name: "y", Shape: []int32{int32(rows), int32(n)}, DType: mlx.DTypeBFloat16},
			{Name: "partials", Shape: []int32{int32(max(parts, 1)), int32(rows), int32(n)}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{(n + 31) / 32 * 256, parts, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		return nil
	}
	if parts == 1 {
		return out[0]
	}
	return out[1].SumAxis(0, false).AsType(mlx.DTypeBFloat16)
}

func TestQ8MMA(t *testing.T) {
	if os.Getenv("Q8MMA") == "" {
		t.Skip("Q8MMA not set")
	}
	withMLXThread(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		mk := func(n, k int) (w, s, b *mlx.Array) {
			codes := make([]uint32, n*k/4)
			for i := range codes {
				codes[i] = r.Uint32()
			}
			sv := make([]float32, n*k/64)
			bv := make([]float32, n*k/64)
			for i := range sv {
				sv[i] = 0.001 + 0.002*r.Float32()
				bv[i] = -0.128 * sv[i] * (1 + 0.1*r.Float32())
			}
			w = mlx.FromValues(codes, n, k/4)
			s = mlx.FromValues(sv, n, k/64).AsType(mlx.DTypeBFloat16)
			b = mlx.FromValues(bv, n, k/64).AsType(mlx.DTypeBFloat16)
			mlx.Eval(w, s, b)
			return
		}
		randx := func(rows, k int) *mlx.Array {
			v := make([]float32, rows*k)
			for i := range v {
				v[i] = float32(r.NormFloat64())
			}
			x := mlx.FromValues(v, rows, k).AsType(mlx.DTypeBFloat16)
			mlx.Eval(x)
			return x
		}
		// Correctness: against the SIMD kernel, and row independence.
		{
			const n, k = 1024, 2304
			w, s, b := mk(n, k)
			x := randx(16, k)
			ref := shortMatmulQ8(x, w, s, b).AsType(mlx.DTypeFloat32)
			for _, parts := range []int{1, 3} {
				got := q8mma(x, w, s, b, parts).AsType(mlx.DTypeFloat32)
				diff := got.Subtract(ref).Abs().MaxAxis(0, false).MaxAxis(0, false)
				scale := ref.Abs().MaxAxis(0, false).MaxAxis(0, false)
				mlx.Eval(diff, scale)
				t.Logf("parts=%d max|mma-simd| %.4g (max|ref| %.4g)", parts, diff.Float(), scale.Float())
				for _, rows := range []int{1, 3, 4, 9} {
					sub := q8mma(x.Slice(mlx.Slice(0, rows), mlx.Slice()), w, s, b, parts).AsType(mlx.DTypeFloat32)
					d := sub.Subtract(got.Slice(mlx.Slice(0, rows), mlx.Slice())).Abs().MaxAxis(0, false).MaxAxis(0, false)
					mlx.Eval(d)
					if d.Float() != 0 {
						t.Errorf("parts=%d rows=%d differs from 16-row result by %g", parts, rows, d.Float())
					}
				}
			}
		}
		// chain runs 48 dependent launches; each next input is the previous
		// output's first rows*K elements, a contiguous view (no copy).
		chain := func(x0 *mlx.Array, step func(x *mlx.Array) *mlx.Array) time.Duration {
			var best time.Duration
			rows, k := x0.Dim(0), x0.Dim(1)
			for rep := range 7 {
				func() {
					scope := mlx.NewScope()
					defer scope.Close()
					x := x0
					const n = 48
					start := time.Now()
					for range n {
						y := step(x)
						flat := y.Reshape(y.Size())
						for flat.Size() < rows*k {
							flat = mlx.Concatenate([]*mlx.Array{flat, flat}, 0)
						}
						x = flat.Slice(mlx.Slice(0, rows*k)).Reshape(rows, k)
						scope.Attach(y, x)
					}
					mlx.Eval(x)
					if d := time.Since(start) / n; rep == 0 || d < best {
						best = d
					}
				}()
			}
			return best
		}
		for _, shape := range [][2]int{{8576, 2304}, {8576, 2304}, {3072, 2304}, {2304, 3072}} {
			n, k := shape[0], shape[1]
			w, s, b := mk(n, k)
			for _, rows := range []int{1, 4, 8, 16} {
				x := randx(rows, k)
				x16 := randx(16, k)
				simd := chain(x, func(x *mlx.Array) *mlx.Array { return shortMatmulQ8(x, w, s, b) })
				tens := chain(x, func(x *mlx.Array) *mlx.Array {
					if y := tensorShortMatmulQ8(x, w, s, b); y != nil {
						return y
					}
					return shortMatmulQ8(x, w, s, b)
				})
				line := ""
				for _, parts := range []int{1} {
					d := chain(x16, func(x *mlx.Array) *mlx.Array { return q8mmaRaw(x, rows, w, s, b) })
					line += " mma/" + string(rune('0'+parts)) + "=" + us(d)
				}
				t.Logf("N=%d K=%d rows=%2d simd=%s tensor=%s%s (floor %.1f us at 1.3TB/s)", n, k, rows, us(simd), us(tens), line, float64(n*k)/1.3e6)
			}
		}
	})
}

// q8mmaRaw runs the product on a 16-row x of which live rows count; the
// output has 16 rows, the live ones written.
func q8mmaRaw(x *mlx.Array, live int, weight, scales, biases *mlx.Array) *mlx.Array {
	k, n := x.Dim(1), weight.Dim(0)
	out, ok := q8mmaKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs: []*mlx.Array{x, weight, scales, biases},
		DTypes: []mlx.KernelDTypeArg{{Name: "OutT", DType: mlx.DTypeBFloat16}},
		Ints:   []mlx.KernelIntArg{{Name: "Width", Value: k}, {Name: "Parts", Value: 1}, {Name: "Live", Value: live}},
		Outputs: []mlx.KernelOutput{
			{Name: "y", Shape: []int32{16, int32(n)}, DType: mlx.DTypeBFloat16},
			{Name: "partials", Shape: []int32{1, 1, 1}, DType: mlx.DTypeFloat32},
		},
		Grid:        [3]int{(n + 31) / 32 * 256, 1, 1},
		ThreadGroup: [3]int{256, 1, 1},
	})
	if !ok {
		panic("q8mma launch")
	}
	return out[0]
}

func us(d time.Duration) string {
	return time.Duration(d.Nanoseconds()/100*100).String()
}
