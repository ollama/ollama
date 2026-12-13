package nemotron_h

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestMambaIndependentCacheRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := &Config{HiddenSize: 8, MambaNumHeads: 2, MambaHeadDim: 4, SSMStateSize: 2, NGroups: 1, ConvKernel: 3, LayerNormEpsilon: 1e-6}
		weight := func(rows, cols int) *mlx.Array {
			values := make([]float32, rows*cols)
			for i := range values {
				values[i] = float32((i*7)%19-9) * .03
			}
			return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
		}
		m := &Mamba2{InProj: nn.NewLinear(weight(22, 8), nil), OutProj: nn.NewLinear(weight(8, 8), nil), Conv1D: nn.NewConv1d(weight(12, 3).AsType(mlx.DTypeFloat32).ExpandDims(2), nil, 1, 0, 1, 12), A: mlx.FromValues([]float32{-.3, -.4}, 2), D: mlx.FromValues([]float32{1, 1}, 2), DtBias: mlx.Zeros(mlx.DTypeFloat32, 2), NormWeight: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 8), 1)}
		owners, refs := make([]cache.Cache, 2), make([]cache.Cache, 2)
		for i := range owners {
			owners[i] = cache.NewRecurrentCache(2, 12, 2, 4, 2)
			refs[i] = cache.NewRecurrentCache(2, 12, 2, 4, 2)
			defer owners[i].Free()
			defer refs[i].Free()
		}
		run := func(rows []int, caches []cache.Cache) *mlx.Array {
			b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, len(rows), 1)}
			bundles := make([][]cache.Cache, len(rows))
			var values []float32
			for i, row := range rows {
				pos := caches[row].Offset()
				b.SeqOffsets = append(b.SeqOffsets, int32(pos))
				b.SeqQueryLens = append(b.SeqQueryLens, 1)
				bundles[i] = []cache.Cache{caches[row]}
				for j := range 8 {
					values = append(values, float32((row*13+pos*7+j*3)%23-11)*.05)
				}
			}
			layers, err := cache.Batch(bundles)
			if err != nil {
				t.Fatal(err)
			}
			return m.Forward(mlx.FromValues(values, len(rows), 1, 8).AsType(mlx.DTypeBFloat16), b, layers[0], int32(len(rows)), 1, cfg)
		}
		for row, n := range []int{1, 5} {
			for range n {
				mlx.Eval(run([]int{row}, owners), run([]int{row}, refs))
			}
		}
		for _, rows := range [][]int{{0, 1}, {1, 0}, {1}, {0, 1}} {
			got := run(rows, owners).AsType(mlx.DTypeFloat32)
			var expected []*mlx.Array
			for _, row := range rows {
				expected = append(expected, run([]int{row}, refs))
			}
			want := mlx.Concatenate(expected, 0).AsType(mlx.DTypeFloat32)
			actuals, expectations := []*mlx.Array{got}, []*mlx.Array{want}
			for _, row := range rows {
				actuals = append(actuals, owners[row].State()...)
				expectations = append(expectations, refs[row].State()...)
			}
			for i, a := range actuals {
				a = a.AsType(mlx.DTypeFloat32)
				e := expectations[i].AsType(mlx.DTypeFloat32)
				mlx.Eval(a, e)
				av, ev := a.Floats(), e.Floats()
				if len(av) == 0 || len(av) != len(ev) {
					t.Fatalf("rows %v array %d value count = %d, want %d", rows, i, len(av), len(ev))
				}
				for j, v := range ev {
					if d := math.Abs(float64(av[j] - v)); math.IsNaN(d) || d > .004 {
						t.Fatalf("rows %v array %d element %d got %g want %g", rows, i, j, av[j], v)
					}
				}
			}
		}
	})
}

func TestMTPHeadIndependentCacheRows(t *testing.T) {
	for _, cached := range []bool{false, true} {
		t.Run(fmt.Sprintf("cached=%t", cached), func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				weight := func(rows, cols int) *mlx.Array {
					values := make([]float32, rows*cols)
					for i := range values {
						values[i] = float32((i*7)%23-11) * .025
					}
					return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
				}
				linear := func(out, in int) nn.LinearLayer { return nn.NewLinear(weight(out, in), nil) }
				norm := func(width int) *nn.RMSNorm {
					return nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, width), 1), 1e-6)
				}
				embed := nn.NewEmbedding(weight(16, 16))

				cfg := &Config{HiddenSize: 16, NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 8, LayerNormEpsilon: 1e-6, AttnScale: float32(1 / math.Sqrt(8)), NRoutedExperts: 4, NumExpertsPerTok: 2, NormTopKProb: true, RoutedScalingFactor: 1}
				layers := []*Layer{
					{Type: '-', Norm: norm(16), Dense: &DenseMLP{UpProj: linear(24, 16), DownProj: linear(16, 24)}},
					{Type: 'E', Norm: norm(16), MoE: &SparseMoE{RouterWeight: weight(4, 16), UpWeight: weight(4*16, 24).Reshape(4, 16, 24), DownWeight: weight(4*24, 16).Reshape(4, 24, 16), SharedUp: linear(24, 16), SharedDown: linear(16, 24)}},
				}
				if cached {
					layers = append([]*Layer{{Type: 'A', Norm: norm(16), Attention: &Attention{QProj: linear(16, 16), KProj: linear(8, 16), VProj: linear(8, 16), OProj: linear(16, 16)}}}, layers...)
				}
				draft := &mtpDraft{Config: cfg, EmbedTokens: embed, LMHead: embed.AsLinear(), MTP: &MTPHead{Enorm: norm(16), Hnorm: norm(16), FC: linear(16, 32), Norm: norm(16), Layers: layers}}

				owners, refs := make([][]cache.Cache, 3), make([][]cache.Cache, 3)
				for i := range owners {
					owners[i], refs[i] = draft.NewCaches(), draft.NewCaches()
					for _, c := range append(append([]cache.Cache(nil), owners[i]...), refs[i]...) {
						defer c.Free()
					}
				}
				positions, refPositions := make([]int, 3), make([]int, 3)
				run := func(rows []int, width int, caches [][]cache.Cache, offsets []int) []*mlx.Array {
					b := &batch.Batch{}
					var ids []int32
					var hidden []float32
					bundles := make([][]cache.Cache, len(rows))
					for i, row := range rows {
						b.SeqOffsets = append(b.SeqOffsets, int32(offsets[row]))
						b.SeqQueryLens = append(b.SeqQueryLens, int32(width))
						bundles[i] = caches[row]
						for column := range width {
							pos := offsets[row] + column
							ids = append(ids, int32((row*7+pos*3)%16))
							for j := range 16 {
								hidden = append(hidden, float32((row*11+pos*13+j*7)%29-14)*.04)
							}
						}
					}
					b.InputIDs = mlx.FromValues(ids, len(rows), width)
					b.Hidden = mlx.FromValues(hidden, len(rows), width, 16).AsType(mlx.DTypeBFloat16)
					layers, err := cache.Batch(bundles)
					if err != nil {
						t.Fatal(err)
					}
					h, aux := draft.Forward(b, nil, layers)
					for _, row := range rows {
						offsets[row] += width
					}
					return []*mlx.Array{h, aux, draft.Unembed(h)}
				}
				for row, n := range []int{3, 9, 6} {
					mlx.Eval(append(run([]int{row}, n, owners, positions), run([]int{row}, n, refs, refPositions)...)...)
				}
				for step, rows := range [][]int{{0, 1, 2}, {2, 0}, {1}, {1, 2, 0}} {
					width := 1 + step%2
					actual := run(rows, width, owners, positions)
					independent := make([][]*mlx.Array, 3)
					for _, row := range rows {
						for i, a := range run([]int{row}, width, refs, refPositions) {
							independent[i] = append(independent[i], a)
						}
					}
					var expected []*mlx.Array
					for _, rows := range independent {
						expected = append(expected, mlx.Concatenate(rows, 0))
					}
					for _, row := range rows {
						for j, c := range owners[row] {
							if c.Offset() != refs[row][j].Offset() {
								t.Fatalf("row %d cache %d lost position", row, j)
							}
							actual = append(actual, c.State()...)
							expected = append(expected, refs[row][j].State()...)
						}
					}
					for i, a := range actual {
						b := expected[i]
						if !slices.Equal(a.Dims(), b.Dims()) || a.DType() != b.DType() {
							t.Fatalf("rows %v array %d: got %v/%v, want %v/%v", rows, i, a.Dims(), a.DType(), b.Dims(), b.DType())
						}
						a, b = a.AsType(mlx.DTypeFloat32), b.AsType(mlx.DTypeFloat32)
						mlx.Eval(a, b)
						av, bv := a.Floats(), b.Floats()
						if len(av) == 0 || len(av) != len(bv) {
							t.Fatalf("rows %v array %d invalid comparison shape", rows, i)
						}
						for j, want := range bv {
							got := av[j]
							if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || math.IsNaN(float64(want)) || math.IsInf(float64(want), 0) || math.Abs(float64(got-want)) > .02*math.Max(1, math.Abs(float64(want))) {
								t.Fatalf("rows %v array %d value %d = %g, want %g", rows, i, j, got, want)
							}
						}
					}
					// Reject the final tentative position, then continue with a new active row set.
					if step == 1 {
						for _, row := range rows {
							positions[row]--
							refPositions[row]--
							for _, c := range append(append([]cache.Cache(nil), owners[row]...), refs[row]...) {
								if !c.Restore(nil, positions[row]) {
									t.Fatal("draft cache rollback failed")
								}
							}
						}
					}
				}
			})
		})
	}
}
