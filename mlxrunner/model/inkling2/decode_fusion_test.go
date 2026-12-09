package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// checkExact fails unless every output of a fused launch equals its stock
// sequence bit for bit.
func checkExact(t *mlxtest.T, name string, got, want []*mlx.Array) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d outputs, want %d", name, len(got), len(want))
	}
	for i := range got {
		if err := requireExact(fmt.Sprintf("%s output %d", name, i), got[i], want[i]); err != nil {
			t.Fatal(err)
		}
	}
}

// convState builds one BF16 convolution state [1, taps-1, width].
func convState(rng *rand.Rand, taps, width int) *mlx.Array {
	return draftTestValues(rng, 0.2, 1, taps-1, width)
}

// TestProjectConvMatchesSeparate covers the fused output projection and
// convolution at decode shapes: the product, the convolution result and the
// next state must match the stock short matmul plus short convolution bit
// for bit, with and without a residual, in both output dtypes.
func TestProjectConvMatchesSeparate(t *testing.T) {
	const width, columns, taps = 2048, 2304, 4
	scale := float32(1 / math.Sqrt(float64(taps+1)))
	for _, tc := range []struct {
		tokens   int
		residual bool
		dtype    mlx.DType
	}{
		{1, false, mlx.DTypeBFloat16},
		{3, true, mlx.DTypeBFloat16},
		{8, true, mlx.DTypeFloat32},
		{16, true, mlx.DTypeFloat32},
	} {
		t.Run(fmt.Sprintf("%dtokensres%v%v", tc.tokens, tc.residual, tc.dtype), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				rng := rand.New(rand.NewPCG(7, 11))
				mlx.Scoped(func() {
					x := patternArray(mlx.DTypeBFloat16, []int{tc.tokens, width}, 0.1, 0.03, 11, 89)
					weight := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
					state := convState(rng, taps, columns)
					conv := patternArray(mlx.DTypeBFloat16, []int{taps, columns}, 0.1, 0.01, 3, 107)
					var residual *mlx.Array
					if tc.residual {
						residual = patternArray(tc.dtype, []int{1, tc.tokens, columns}, -0.2, 0.05, 13, 109)
					}
					out, product, next := projectConv(x, weight, nil, nil, state, conv, residual, scale, tc.dtype)
					if out == nil {
						t.Fatal("the fused launch declined")
					}
					stockProduct := shortMatmul(x, weight)
					stock := stockProduct.Reshape(1, tc.tokens, columns)
					var wantY, wantNext *mlx.Array
					if residual == nil {
						wantY, wantNext = shortConvolution(state, stock, conv, nil, 0, scale)
					} else {
						wantY, wantNext = shortConvolutionAdd(state, stock, conv, residual, scale, tc.dtype)
					}
					if wantY == nil {
						t.Fatal("the stock convolution declined")
					}
					checkExact(t, "project_conv", []*mlx.Array{out, product, next}, []*mlx.Array{wantY, stockProduct, wantNext})
				})
			})
		})
	}
	// Seventeen tokens are past the fused launch; the stock path must take over.
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		mlx.Scoped(func() {
			x := patternArray(mlx.DTypeBFloat16, []int{shortMatmulRows + 1, width}, 0, 0.01, 3, 7)
			weight := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
			if out, _, _ := projectConv(x, weight, nil, nil, convState(rand.New(rand.NewPCG(7, 11)), taps, columns), patternArray(mlx.DTypeBFloat16, []int{taps, columns}, 0.1, 0.01, 3, 107), nil, scale, mlx.DTypeBFloat16); out != nil {
				t.Fatal("the fused launch ran past shortMatmulRows tokens")
			}
		})
	})
}

// TestProjectConvQ8MatchesSeparate is TestProjectConvMatchesSeparate on
// the 8-bit output copy: the fused launch must match the plain 8-bit short
// matmul plus the stock convolution bit for bit.
func TestProjectConvQ8MatchesSeparate(t *testing.T) {
	const width, columns, taps = 2048, 2304, 4
	scale := float32(1 / math.Sqrt(float64(taps+1)))
	for _, tc := range []struct {
		tokens   int
		residual bool
		dtype    mlx.DType
	}{
		{1, false, mlx.DTypeBFloat16},
		{8, true, mlx.DTypeFloat32},
	} {
		t.Run(fmt.Sprintf("%dtokensres%v%v", tc.tokens, tc.residual, tc.dtype), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				rng := rand.New(rand.NewPCG(13, 17))
				mlx.Scoped(func() {
					x := patternArray(mlx.DTypeBFloat16, []int{tc.tokens, width}, 0.1, 0.03, 11, 89)
					q8 := newQ8Linear(patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97))
					state := convState(rng, taps, columns)
					conv := patternArray(mlx.DTypeBFloat16, []int{taps, columns}, 0.1, 0.01, 3, 107)
					var residual *mlx.Array
					if tc.residual {
						residual = patternArray(tc.dtype, []int{1, tc.tokens, columns}, -0.2, 0.05, 13, 109)
					}
					out, product, next := projectConv(x, q8.Weight, q8.Scales, q8.Biases, state, conv, residual, scale, tc.dtype)
					if out == nil {
						t.Fatal("the fused launch declined")
					}
					stockProduct := shortMatmulQ8(x, q8.Weight, q8.Scales, q8.Biases)
					stock := stockProduct.Reshape(1, tc.tokens, columns)
					var wantY, wantNext *mlx.Array
					if residual == nil {
						wantY, wantNext = shortConvolution(state, stock, conv, nil, 0, scale)
					} else {
						wantY, wantNext = shortConvolutionAdd(state, stock, conv, residual, scale, tc.dtype)
					}
					if wantY == nil {
						t.Fatal("the stock convolution declined")
					}
					checkExact(t, "project_conv_q8", []*mlx.Array{out, product, next}, []*mlx.Array{wantY, stockProduct, wantNext})
				})
			})
		})
	}
}

// TestExpertSumConvMatchesSeparate covers the fused expert tail: the
// routed expert sum followed by the feed-forward convolution must match
// expertSum plus the stock convolution bit for bit, at one token and a
// partial threadgroup of tokens.
func TestExpertSumConvMatchesSeparate(t *testing.T) {
	const topK, width, taps = 4, 1024, 4
	const maxProduct = 1536
	scale := float32(1 / math.Sqrt(float64(taps+1)))
	for _, tokens := range []int{1, 3, 8} {
		t.Run(fmt.Sprintf("%dtokens", tokens), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				rng := rand.New(rand.NewPCG(19, 23))
				mlx.Scoped(func() {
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
					state := convState(rng, taps, width)
					conv := patternArray(mlx.DTypeBFloat16, []int{taps, width}, 0.1, 0.01, 3, 107)
					residual := patternArray(mlx.DTypeFloat32, []int{1, tokens, width}, -0.2, 0.05, 13, 109)
					out, sum, next := expertSumConv(inner, amax, maxima, denominator, idArray, state, conv, residual, topK, maxProduct, scale, mlx.DTypeFloat32)
					if out == nil {
						t.Fatal("the fused launch declined")
					}
					stockSum := expertSum(inner, amax, maxima, denominator, idArray, nil, topK, maxProduct)
					if stockSum == nil {
						t.Fatal("the stock sum declined")
					}
					wantY, wantNext := shortConvolutionAdd(state, stockSum.Reshape(1, tokens, width), conv, residual, scale, mlx.DTypeFloat32)
					if wantY == nil {
						t.Fatal("the stock convolution declined")
					}
					checkExact(t, "expert_sum_conv", []*mlx.Array{out, sum, next}, []*mlx.Array{wantY, stockSum, wantNext})
				})
			})
		})
	}
}

// TestInputsConvMatchesSeparate covers the attention-input prologue with
// the key and value convolutions fused in: on a decode visit it must match
// the stock convolutions plus relativeAttentionInputs bit for bit, next
// states included.
func TestInputsConvMatchesSeparate(t *testing.T) {
	const heads, kvHeads, relDim, distances, taps = 2, 1, 16, 128, 4
	const width = 128
	kvWidth := kvHeads * width
	extra := kvHeads * taps
	qRows := heads * (2*width + relDim + 1)
	kRows, vRows := kvWidth+extra, kvWidth+extra
	stride := qRows + kRows + vRows
	scale := float32(1 / math.Sqrt(float64(2*taps+1)))
	for _, tokens := range []int{1, 2, 16} {
		t.Run(fmt.Sprintf("%dtokens", tokens), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				rng := rand.New(rand.NewPCG(29, 31))
				mlx.Scoped(func() {
					all := draftTestValues(rng, 1, 1, tokens, stride)
					keys := all.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(qRows, qRows+kvWidth))
					keyTaps := all.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(qRows+kvWidth, qRows+kRows))
					values := all.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(qRows+kRows, qRows+kRows+kvWidth))
					valueTaps := all.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(qRows+kRows+kvWidth, stride))
					kState, vState := convState(rng, taps, kvWidth), convState(rng, taps, kvWidth)
					kWeight := patternArray(mlx.DTypeBFloat16, []int{taps, kvWidth}, 0.5, 0.1, 3, 107)
					vWeight := patternArray(mlx.DTypeBFloat16, []int{taps, kvWidth}, 0.4, 0.1, 5, 101)
					qScale := patternArray(mlx.DTypeFloat32, []int{heads, width}, 1, 0.1, 3, 13)
					rScale := patternArray(mlx.DTypeFloat32, []int{heads, relDim}, 1, 0.1, 7, 23)
					projection := patternArray(mlx.DTypeBFloat16, []int{relDim, distances}, 0.1, 0.01, 11, 29)
					q, k, v, table, sink, kNext, vNext := relativeAttentionInputsConv(all, qRows, qRows+kRows, true,
						kState, vState, kWeight, vWeight, qScale, rScale, projection, nil, heads, kvHeads, 22.6, 8, 1e-6, scale)
					if q == nil {
						t.Fatal("the fused launch declined")
					}
					wantK, kNextStock := shortConvolution(kState, keys, kWeight, keyTaps, kvHeads, scale)
					wantV, vNextStock := shortConvolution(vState, values, vWeight, valueTaps, kvHeads, scale)
					if wantK == nil || wantV == nil {
						t.Fatal("a stock convolution declined")
					}
					wantQ, wantKeys, wantValues, wantTable, wantSink := relativeAttentionInputs(all, wantK, wantV,
						qScale, rScale, projection, nil, heads, kvHeads, 22.6, 8, 1e-6)
					if wantQ == nil {
						t.Fatal("the stock prologue declined")
					}
					checkExact(t, "inputs_conv", []*mlx.Array{q, k, v, table, sink, kNext, vNext},
						[]*mlx.Array{wantQ, wantKeys, wantValues, wantTable, wantSink, kNextStock, vNextStock})
				})
			})
		})
	}
}

// TestInputsConvBatchedMatchesRows covers the fused attention-input
// prologue over several sequences in one launch: each row must match that
// row's own launch bit for bit, so a batched verify row computes what a lone
// one does.
func TestInputsConvBatchedMatchesRows(t *testing.T) {
	const heads, kvHeads, relDim, distances, taps = 2, 1, 16, 128, 4
	const width, rows = 128, 3
	kvWidth := kvHeads * width
	extra := kvHeads * taps
	qRows := heads * (2*width + relDim + 1)
	kRows, vRows := kvWidth+extra, kvWidth+extra
	stride := qRows + kRows + vRows
	scale := float32(1 / math.Sqrt(float64(2*taps+1)))
	for _, tokens := range []int{1, 4} {
		for _, withTau := range []bool{false, true} {
			t.Run(fmt.Sprintf("%dtokens/tau=%v", tokens, withTau), func(t *testing.T) {
				withMLXThread(t, func(t *mlxtest.T) {
					requireMetal(t)
					rng := rand.New(rand.NewPCG(37, 41))
					mlx.Scoped(func() {
						all := draftTestValues(rng, 1, rows, tokens, stride)
						kState := draftTestValues(rng, 0.2, rows, taps-1, kvWidth)
						vState := draftTestValues(rng, 0.2, rows, taps-1, kvWidth)
						kWeight := patternArray(mlx.DTypeBFloat16, []int{taps, kvWidth}, 0.5, 0.1, 3, 107)
						vWeight := patternArray(mlx.DTypeBFloat16, []int{taps, kvWidth}, 0.4, 0.1, 5, 101)
						qScale := patternArray(mlx.DTypeFloat32, []int{heads, width}, 1, 0.1, 3, 13)
						rScale := patternArray(mlx.DTypeFloat32, []int{heads, relDim}, 1, 0.1, 7, 23)
						projection := patternArray(mlx.DTypeBFloat16, []int{relDim, distances}, 0.1, 0.01, 11, 29)
						var tau *mlx.Array
						if withTau {
							tau = patternArray(mlx.DTypeFloat32, []int{rows, tokens}, 1, 0.05, 3, 17)
						}
						got := make([]*mlx.Array, 7)
						got[0], got[1], got[2], got[3], got[4], got[5], got[6] = relativeAttentionInputsConv(all, qRows, qRows+kRows, true,
							kState, vState, kWeight, vWeight, qScale, rScale, projection, tau, heads, kvHeads, 22.6, 8, 1e-6, scale)
						if got[0] == nil {
							t.Fatal("the batched launch declined")
						}
						parts := make([][]*mlx.Array, 7)
						for r := range rows {
							row := func(a *mlx.Array) *mlx.Array {
								return mlx.Contiguous(a.Slice(mlx.Slice(r, r+1), mlx.Slice(), mlx.Slice()), false)
							}
							var rowTau *mlx.Array
							if tau != nil {
								rowTau = mlx.Contiguous(tau.Slice(mlx.Slice(r, r+1), mlx.Slice()), false)
							}
							one := make([]*mlx.Array, 7)
							one[0], one[1], one[2], one[3], one[4], one[5], one[6] = relativeAttentionInputsConv(row(all), qRows, qRows+kRows, true,
								row(kState), row(vState), kWeight, vWeight, qScale, rScale, projection, rowTau, heads, kvHeads, 22.6, 8, 1e-6, scale)
							if one[0] == nil {
								t.Fatal("a single-row launch declined")
							}
							for i := range one {
								parts[i] = append(parts[i], one[i])
							}
						}
						want := make([]*mlx.Array, 7)
						for i := range parts {
							want[i] = mlx.Concatenate(parts[i], 0)
						}
						checkExact(t, "batched_inputs_conv", got, want)
					})
				})
			})
		}
	}
}

// TestProjectConvBatchedMatchesRequests covers the fused output projection
// and convolution over several requests in one launch: each request's
// result, product and next state must match its own launch bit for bit.
func TestProjectConvBatchedMatchesRequests(t *testing.T) {
	const width, columns, taps = 2048, 2304, 4
	scale := float32(1 / math.Sqrt(float64(taps+1)))
	for _, tc := range []struct {
		seqs, tokens int
		residual, q8 bool
		dtype        mlx.DType
	}{
		{2, 4, true, false, mlx.DTypeFloat32},
		{4, 2, false, true, mlx.DTypeBFloat16},
		{4, 1, true, true, mlx.DTypeFloat32},
		{8, 1, true, false, mlx.DTypeBFloat16},
	} {
		t.Run(fmt.Sprintf("%dx%dres%vq8%v%v", tc.seqs, tc.tokens, tc.residual, tc.q8, tc.dtype), func(t *testing.T) {
			withMLXThread(t, func(t *mlxtest.T) {
				requireMetal(t)
				rng := rand.New(rand.NewPCG(19, 23))
				mlx.Scoped(func() {
					total := tc.seqs * tc.tokens
					x := patternArray(mlx.DTypeBFloat16, []int{total, width}, 0.1, 0.03, 11, 89)
					weight := patternArray(mlx.DTypeBFloat16, []int{columns, width}, 0, 0.02, 7, 97)
					var scales, biases *mlx.Array
					if tc.q8 {
						q8 := newQ8Linear(weight)
						weight, scales, biases = q8.Weight, q8.Scales, q8.Biases
					}
					state := draftTestValues(rng, 0.2, tc.seqs, taps-1, columns)
					conv := patternArray(mlx.DTypeBFloat16, []int{taps, columns}, 0.1, 0.01, 3, 107)
					var residual *mlx.Array
					if tc.residual {
						residual = patternArray(tc.dtype, []int{tc.seqs, tc.tokens, columns}, -0.2, 0.05, 13, 109)
					}
					out, product, next := projectConv(x, weight, scales, biases, state, conv, residual, scale, tc.dtype)
					if out == nil {
						t.Fatal("the batched launch declined")
					}
					var outs, products, nexts []*mlx.Array
					for s := range tc.seqs {
						rowX := mlx.Contiguous(x.Slice(mlx.Slice(s*tc.tokens, (s+1)*tc.tokens), mlx.Slice()), false)
						rowState := mlx.Contiguous(state.Slice(mlx.Slice(s, s+1), mlx.Slice(), mlx.Slice()), false)
						var rowResidual *mlx.Array
						if residual != nil {
							rowResidual = mlx.Contiguous(residual.Slice(mlx.Slice(s, s+1), mlx.Slice(), mlx.Slice()), false)
						}
						o, p, n := projectConv(rowX, weight, scales, biases, rowState, conv, rowResidual, scale, tc.dtype)
						if o == nil {
							t.Fatal("a single-request launch declined")
						}
						outs, products, nexts = append(outs, o), append(products, p), append(nexts, n)
					}
					checkExact(t, "batched_project_conv", []*mlx.Array{out, product, next},
						[]*mlx.Array{mlx.Concatenate(outs, 0), mlx.Concatenate(products, 0), mlx.Concatenate(nexts, 0)})
				})
			})
		})
	}
}
