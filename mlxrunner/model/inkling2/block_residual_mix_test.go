package inkling2

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// Each case runs the mixer alone and with its normalization. Forwards of at
// most 8 rows give each query its own threadgroup; longer ones share one
// threadgroup among a row's queries.
func TestBlockResidualMixMatchesGraph(t *testing.T) {
	const width = 2304
	for _, tc := range []struct {
		name                            string
		batch, tokens, sources, queries int
		vector, strided                 bool
		queryType                       mlx.DType
	}{
		{"decode", 1, 1, 2, 1, true, false, mlx.DTypeFloat32},
		{"decode_query_matrix", 1, 1, 3, 3, false, false, mlx.DTypeBFloat16},
		{"batched_single_query_matrix", 4, 1, 3, 1, false, false, mlx.DTypeBFloat16},
		{"strided_verification", 2, 8, 4, 4, false, true, mlx.DTypeBFloat16},
		{"verification_query_matrix", 2, 8, 3, 3, false, false, mlx.DTypeBFloat16},
		{"short_prompt_tail", 1, 15, 5, 3, false, false, mlx.DTypeFloat32},
		{"prefill_boundary", 1, 16, 5, 3, false, false, mlx.DTypeFloat32},
		{"prefill", 1, 65, 5, 3, false, false, mlx.DTypeFloat32},
	} {
		for _, norm := range []bool{false, true} {
			name := tc.name
			if norm {
				name += "_norm"
			}
			t.Run(name, func(t *testing.T) {
				withMLXThread(t, func(t *mlxtest.T) {
					shape := []int{tc.batch, tc.tokens, width}
					sources := make([]*mlx.Array, tc.sources)
					for i := range sources {
						dtype := mlx.DTypeBFloat16
						if i%2 == 1 {
							dtype = mlx.DTypeFloat32
						}
						if tc.strided {
							sources[i] = patternArray(dtype, []int{tc.batch, width, tc.tokens}, 0.05, 0.004, 13+2*i, 263).Transpose(0, 2, 1)
						} else {
							sources[i] = patternArray(dtype, shape, 0.05, 0.004, 13+2*i, 263)
						}
					}
					query := patternArray(tc.queryType, []int{width, tc.queries}, -0.07, 0.013, 37, 271).Transpose(1, 0)
					weight := patternArray(mlx.DTypeFloat32, []int{tc.queries, width}, 1, 0.01, 17, 61)
					if tc.vector {
						query, weight = query.Squeeze(0), weight.Squeeze(0)
					}
					var got *mlx.Array
					if norm {
						got = blockResidualMixNorm(sources, query, weight, 1e-6, 1e-6)
					} else {
						got = blockResidualMix(sources, query, 1e-6)
					}
					cuda := mlx.CUDAIsAvailable()
					arch := mlx.KernelArchitecture()
					wantFused := !norm
					if !cuda {
						wantFused = blockResidualMixRuns(tc.tokens, norm, arch)
					}
					if !wantFused {
						if got != nil {
							t.Fatalf("selected the residual mixer on %s for %d tokens", arch, tc.tokens)
						}
						return
					}
					if got == nil {
						t.Fatalf("eligible inputs did not select the residual mixer on %s", arch)
					}

					// Reproduce the release graph, including scaling the query in its original
					// dtype before FP32 multiplication and both native reduction orders.
					keys := mlx.RMSNormFn(mlx.Stack(sources, -2).AsType(mlx.DTypeFloat32), nil, 1e-6)
					scaled := mlx.MulScalar(query.Reshape(tc.queries, width), float32(1/math.Sqrt(width)))
					scores := mlx.Sum(mlx.Mul(keys.ExpandDims(-3), scaled.ExpandDims(-2)), -1, false)
					weights := mlx.SoftmaxAxis(scores, -1, true).ExpandDims(-1)
					want := mlx.Sum(mlx.Mul(keys.ExpandDims(-3), weights), -2, false)
					wantType := mlx.DTypeFloat32
					if norm {
						// The fused normalization reproduces rmsNormRoundBF16 of the
						// graph's mixture with each query's weights, bit for bit.
						weight = weight.Reshape(tc.queries, width)
						parts := make([]*mlx.Array, tc.queries)
						for q := range tc.queries {
							mixture := want.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(q, q+1), mlx.Slice()).Squeeze(2)
							if parts[q] = rmsNormRoundBF16(mixture, weight.Slice(mlx.Slice(q, q+1), mlx.Slice()).Squeeze(0), 1e-6); parts[q] == nil {
								t.Fatal("reference normalization did not run")
							}
						}
						want, wantType = mlx.Stack(parts, 2), mlx.DTypeBFloat16
					}
					if tc.vector {
						want = want.Squeeze(-2)
					}
					if got.DType() != wantType || !slices.Equal(got.Dims(), want.Dims()) {
						t.Fatalf("got %v %v, want %v %v", got.DType(), got.Dims(), wantType, want.Dims())
					}
					// Query matrices return a view of query-major storage.
					// The Metal mixer reproduces the reference bit for bit;
					// CUDA reduces in its own warp order, so its sums stay
					// within the BF16 rounding of the reference values.
					if cuda {
						if err := requireRelative(name, mlx.Contiguous(got, false), want, 1e-5); err != nil {
							t.Fatal(err)
						}
					} else if err := requireExact(name, mlx.Contiguous(got, false), want); err != nil {
						t.Fatal(err)
					}
				})
			})
		}
	}
}

func TestBlockResidualMixFallback(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		const width, tokens = 2304, 16
		x := mlx.Zeros(mlx.DTypeBFloat16, 1, tokens, width)
		q := mlx.Zeros(mlx.DTypeFloat32, width)
		valid := []*mlx.Array{x, x}
		for _, tc := range []struct {
			name    string
			sources []*mlx.Array
			query   *mlx.Array
			epsilon float32
		}{
			{"one_source", []*mlx.Array{x}, q, 1e-6},
			{"too_many_sources", []*mlx.Array{x, x, x, x, x, x}, q, 1e-6},
			{"missing_source", []*mlx.Array{x, nil}, q, 1e-6},
			{"source_dimensions", []*mlx.Array{x, x.Reshape(tokens, width)}, q, 1e-6},
			{"different_rows", []*mlx.Array{x, x.Reshape(tokens, 1, width)}, q, 1e-6},
			{"source_dtype", []*mlx.Array{x, x.AsType(mlx.DTypeFloat16)}, q, 1e-6},
			{"source_width", []*mlx.Array{x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 64)), x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 64))}, mlx.Zeros(mlx.DTypeFloat32, 64), 1e-6},
			{"missing_query", valid, nil, 1e-6},
			{"query_rank", valid, q.Reshape(1, 1, width), 1e-6},
			{"query_width", valid, q.Reshape(2, width/2), 1e-6},
			{"too_many_queries", valid, mlx.Zeros(mlx.DTypeFloat32, 5, width), 1e-6},
			{"query_dtype", valid, q.AsType(mlx.DTypeFloat16), 1e-6},
			{"zero_epsilon", valid, q, 0},
			{"other_epsilon", valid, q, 1e-3},
			{"nonfinite_epsilon", valid, q, float32(math.NaN())},
		} {
			if got := blockResidualMix(tc.sources, tc.query, tc.epsilon); got != nil {
				t.Errorf("%s selected the residual mixer", tc.name)
			}
		}
	})
}
