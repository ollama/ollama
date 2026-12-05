package qwen3_5

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestGatedDeltaIndependentCacheRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := gdnTestConfig()
		cfg.HiddenSize, cfg.LinearConvKernelDim, cfg.RMSNormEps = 8, 3, 1e-6
		const packed, value = 32, 16
		g := &GatedDeltaNet{
			InProjQKVZ: nn.NewLinear(patternArray(packed+value, 8), nil),
			InProjBA:   nn.NewLinear(patternArray(8, 8), nil),
			OutProj:    nn.NewLinear(patternArray(8, value), nil),
			Conv1D:     nn.NewConv1d(patternArray(packed, 3).ExpandDims(2), nil, 1, 0, 1, packed),
			NormWeight: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1),
			DtBias:     mlx.Zeros(mlx.DTypeFloat32, 4),
			AExp:       mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 4), .2),
		}
		owners, refs := make([]cache.Cache, 3), make([]cache.Cache, 3)
		for i := range owners {
			owners[i] = cache.NewRecurrentCache(2, packed, 4, 4, 4)
			refs[i] = cache.NewRecurrentCache(2, packed, 4, 4, 4)
			defer owners[i].Free()
			defer refs[i].Free()
		}
		input := func(row, pos int) *mlx.Array {
			values := make([]float32, 8)
			for j := range values {
				values[j] = float32((row*7+pos*3+j*11)%23-11) * .03
			}
			return mlx.FromValues(values, 1, 1, 8).AsType(mlx.DTypeBFloat16)
		}
		run := func(rows []int, caches []cache.Cache) *mlx.Array {
			b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, len(rows), 1)}
			var xs []*mlx.Array
			bundles := make([][]cache.Cache, len(rows))
			for i, row := range rows {
				b.SeqOffsets = append(b.SeqOffsets, int32(caches[row].Offset()))
				b.SeqQueryLens = append(b.SeqQueryLens, 1)
				xs = append(xs, input(row, caches[row].Offset()))
				bundles[i] = []cache.Cache{caches[row]}
			}
			layers, err := cache.Batch(bundles)
			if err != nil {
				t.Fatal(err)
			}
			return g.Forward(mlx.Concatenate(xs, 0), b, layers[0], int32(len(rows)), 1, cfg)
		}
		// Different prefix lengths followed by changing active row sets.
		for row, n := range []int{1, 4, 2} {
			for range n {
				mlx.Eval(run([]int{row}, owners), run([]int{row}, refs))
			}
		}
		for _, rows := range [][]int{{0, 1}, {1, 0}, {2, 1}, {0}, {2, 0}} {
			got := run(rows, owners).AsType(mlx.DTypeFloat32)
			var single []*mlx.Array
			for _, row := range rows {
				single = append(single, run([]int{row}, refs))
			}
			want := mlx.Concatenate(single, 0).AsType(mlx.DTypeFloat32)
			mlx.Eval(got, want)
			gv, wv := got.Floats(), want.Floats()
			if len(gv) == 0 || len(gv) != len(wv) {
				t.Fatalf("rows %v value count = %d, want %d", rows, len(gv), len(wv))
			}
			for j := range wv {
				if delta := math.Abs(float64(gv[j] - wv[j])); math.IsNaN(delta) || delta > .004 {
					t.Fatalf("rows %v element %d = %g, want %g", rows, j, gv[j], wv[j])
				}
			}
			for _, row := range rows {
				if owners[row].Offset() != refs[row].Offset() {
					t.Fatalf("row %d lost recurrent state", row)
				}
				for j, state := range owners[row].State() {
					a, b := state.AsType(mlx.DTypeFloat32), refs[row].State()[j].AsType(mlx.DTypeFloat32)
					mlx.Eval(a, b)
					av, bv := a.Floats(), b.Floats()
					if len(av) == 0 || len(av) != len(bv) {
						t.Fatalf("row %d state %d value count = %d, want %d", row, j, len(av), len(bv))
					}
					for k := range bv {
						if delta := math.Abs(float64(av[k] - bv[k])); math.IsNaN(delta) || delta > .004 {
							t.Fatalf("row %d state %d element %d = %g, want %g", row, j, k, av[k], bv[k])
						}
					}
				}
			}
		}
	})
}

func TestMTPHeadIndependentCacheRows(t *testing.T) {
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

		cfg := &Config{HiddenSize: 16, IntermediateSize: 24, NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 8, RMSNormEps: 1e-6, RopeDim: 8, RopeTheta: 10000, Scale: float32(1 / math.Sqrt(8))}
		draft := &mtpDraft{Config: cfg, EmbedTokens: embed, LMHead: embed.AsLinear(), MTP: &MTPHead{
			Enorm: norm(16), Hnorm: norm(16), FC: linear(16, 32), Norm: norm(16), Layer: &Layer{
				InputNorm: norm(16), PostAttentionNorm: norm(16), FullAttn: &FullAttention{QProj: linear(32, 16), KProj: linear(8, 16), VProj: linear(8, 16), OProj: linear(16, 16), QNorm: norm(8), KNorm: norm(8)},
				MLP: &DenseMLP{GateProj: linear(24, 16), UpProj: linear(24, 16), DownProj: linear(16, 24)},
			},
		}}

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
}
