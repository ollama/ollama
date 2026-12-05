package gemma4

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

func TestAttentionIndependentCacheRows(t *testing.T) {
	for _, sliding := range []bool{false, true} {
		name := "full-k-equals-v"
		if sliding {
			name = "rotating"
		}
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			cfg := tinyMoEConfig()
			cfg.FullRopeDims, cfg.SlidingRopeDims = 8, 8
			cfg.FullRopeBase, cfg.SlidingRopeBase = 10000, 10000
			cfg.SlidingWindow = 4
			weight := func(rows, cols int) *mlx.Array {
				values := make([]float32, rows*cols)
				for i := range values {
					values[i] = float32((i*13)%31-15) * .02
				}
				return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
			}
			attn := &Attention{
				QProj:       nn.NewLinear(weight(16, 16), nil),
				KProj:       nn.NewLinear(weight(8, 16), nil),
				OProj:       nn.NewLinear(weight(16, 16), nil),
				QNormScaled: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 8), 1),
				KNormScaled: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 8), 1),
			}
			if sliding {
				attn.VProj = nn.NewLinear(weight(8, 16), nil)
			}
			newCache := func() cache.Cache {
				if sliding {
					return cache.NewRotatingKVCache(4)
				}
				return cache.NewKVCache()
			}
			owners, refs := []cache.Cache{newCache(), newCache()}, []cache.Cache{newCache(), newCache()}
			for i := range owners {
				defer owners[i].Free()
				defer refs[i].Free()
			}
			run := func(rows []int, caches []cache.Cache) (*mlx.Array, *mlx.Array) {
				b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, len(rows), 1)}
				bundles := make([][]cache.Cache, len(rows))
				var values []float32
				for i, row := range rows {
					pos := caches[row].Offset()
					b.SeqOffsets = append(b.SeqOffsets, int32(pos))
					b.SeqQueryLens = append(b.SeqQueryLens, 1)
					bundles[i] = []cache.Cache{caches[row]}
					for j := range 16 {
						values = append(values, float32((row*11+pos*3+j*7)%29-14)*.04)
					}
				}
				layers, err := cache.Batch(bundles)
				if err != nil {
					t.Fatal(err)
				}
				x := mlx.FromValues(values, len(rows), 1, 16).AsType(mlx.DTypeBFloat16)
				positions := mlx.FromValues(b.SeqOffsets, len(rows))
				out, donor := attn.Forward(x, b, layers[0], positions, int32(len(rows)), 1, sliding, cfg, nil, nn.CausalMask())
				shared, _ := attn.Forward(mlx.MulScalar(x, .7), b, nil, positions, int32(len(rows)), 1, sliding, cfg, donor, nn.CausalMask())
				return out, shared
			}
			for row, n := range []int{1, 7} {
				for range n {
					a, b := run([]int{row}, owners)
					c, d := run([]int{row}, refs)
					mlx.Eval(a, b, c, d)
				}
			}
			for _, rows := range [][]int{{0, 1}, {1, 0}, {0}, {1, 0}} {
				got, shared := run(rows, owners)
				var want, wantShared []*mlx.Array
				for _, row := range rows {
					a, b := run([]int{row}, refs)
					want, wantShared = append(want, a), append(wantShared, b)
					if owners[row].Offset() != refs[row].Offset() {
						t.Fatalf("shared history advanced row %d twice", row)
					}
				}
				for i, actual := range []*mlx.Array{got, shared} {
					actual = actual.AsType(mlx.DTypeFloat32)
					expected := mlx.Concatenate([][]*mlx.Array{want, wantShared}[i], 0).AsType(mlx.DTypeFloat32)
					mlx.Eval(actual, expected)
					a, b := actual.Floats(), expected.Floats()
					if len(a) == 0 || len(a) != len(b) {
						t.Fatalf("rows %v donor=%v value count=%d want %d", rows, i == 1, len(a), len(b))
					}
					for j := range b {
						// B=1 and B>1 projections select different matrix
						// kernels; compare with BF16 arithmetic tolerance.
						tolerance := .02 * math.Max(math.Abs(float64(b[j])), 1)
						if delta := math.Abs(float64(a[j] - b[j])); math.IsNaN(delta) || math.IsInf(float64(a[j]), 0) || math.IsInf(float64(b[j]), 0) || delta > tolerance {
							t.Fatalf("rows %v donor=%v element %d = %g, want %g", rows, i == 1, j, a[j], b[j])
						}
					}
				}
			}
		})
	}
}

func TestAssistantIndependentCacheRows(t *testing.T) {
	for _, ordered := range []bool{false, true} {
		name := "full-vocabulary"
		if ordered {
			name = "ordered-vocabulary"
		}
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			cfg := *tinyMoEConfig()
			cfg.FullRopeDims, cfg.SlidingRopeDims = 8, 8
			cfg.FullRopeBase, cfg.SlidingRopeBase = 10000, 10000
			cfg.SlidingWindow, cfg.VocabSize = 4, 16
			cfg.EmbedScale = 4
			weight := func(rows, cols int) *mlx.Array {
				v := make([]float32, rows*cols)
				for i := range v {
					v[i] = float32((i*13)%31-15) * .02
				}
				return mlx.FromValues(v, rows, cols).AsType(mlx.DTypeBFloat16)
			}
			ones := func(n int) *mlx.Array { return mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, n), 1) }
			embed := nn.NewEmbedding(weight(16, 16))
			m := &AssistantModel{
				AssistantConfig: &AssistantConfig{TextConfig: cfg, BackboneHiddenSize: 16, UseOrderedEmbeddings: ordered, NumCentroids: 4, CentroidIntermediateTopK: 2},
				target:          &Model{EmbedTokens: embed, TextConfig: &cfg},
				PreProjection:   nn.NewLinear(weight(16, 32), nil), PostProjection: nn.NewLinear(weight(16, 16), nil),
				EmbedTokens: embed, LMHead: embed.AsLinear(), Centroids: nn.NewLinear(weight(4, 16), nil), NormScaled: ones(16),
				TokenOrdering: mlx.FromValues([]int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 16),
			}
			for _, sliding := range []bool{true, false} {
				m.Layers = append(m.Layers, &AssistantLayer{
					IsSliding:       sliding,
					InputNormScaled: ones(16), PostAttnNormScaled: ones(16), PreFFNormScaled: ones(16), PostFFNormScaled: ones(16),
					Attention: &AssistantAttention{QProj: nn.NewLinear(weight(16, 16), nil), OProj: nn.NewLinear(weight(16, 16), nil), QNormScaled: ones(8)},
					MLP:       &MLP{GateProj: nn.NewLinear(weight(24, 16), nil), UpProj: nn.NewLinear(weight(24, 16), nil), DownProj: nn.NewLinear(weight(16, 24), nil)},
				})
			}
			owners := make([][]cache.Cache, 3)
			for row, n := range []int{3, 9, 6} {
				owners[row] = []cache.Cache{cache.NewRotatingKVCache(4), cache.NewKVCache()}
				for _, c := range owners[row] {
					defer c.Free()
					b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, n), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}}
					k := weight(n, 8).Reshape(1, 1, n, 8)
					c.(cache.Attention).Update(b, k, mlx.MulScalar(k, float32(row+1)))
					mlx.Eval(c.State()...)
				}
			}
			run := func(rows []int) []*mlx.Array {
				b := &batch.Batch{}
				var ids []int32
				var hidden []*mlx.Array
				bundles := make([][]cache.Cache, len(rows))
				for i, row := range rows {
					ids = append(ids, int32(row+1))
					hidden = append(hidden, mlx.MulScalar(weight(1, 16).Reshape(1, 1, 16), float32(row+1)))
					// The independent row is the old assistant's authoritative anchor.
					b.SeqOffsets = append(b.SeqOffsets, int32(owners[row][1].Offset()-1))
					b.SeqQueryLens = append(b.SeqQueryLens, 1)
					bundles[i] = owners[row]
				}
				b.InputIDs, b.Hidden = mlx.FromValues(ids, len(rows), 1), mlx.Concatenate(hidden, 0)
				layers, err := cache.Batch(bundles)
				if err != nil {
					t.Fatal(err)
				}
				h, a := m.Forward(b, layers, nil)
				return []*mlx.Array{h, a, m.Unembed(h)}
			}
			for _, rows := range [][]int{{0, 1, 2}, {2, 0}, {1}, {1, 2, 0}} {
				got := run(rows)
				parts := make([][]*mlx.Array, 3)
				for _, row := range rows {
					for i, a := range run([]int{row}) {
						parts[i] = append(parts[i], a)
					}
				}
				for i, a := range got {
					w := mlx.Concatenate(parts[i], 0)
					if !slices.Equal(a.Dims(), w.Dims()) || a.DType() != w.DType() {
						t.Fatalf("rows %v output %d: got %v/%v, want %v/%v", rows, i, a.Dims(), a.DType(), w.Dims(), w.DType())
					}
					a, w = a.AsType(mlx.DTypeFloat32), w.AsType(mlx.DTypeFloat32)
					mlx.Eval(a, w)
					av, wv := a.Floats(), w.Floats()
					if len(av) == 0 || len(av) != len(wv) {
						t.Fatal("invalid comparison shape")
					}
					for j, v := range wv {
						if math.IsNaN(float64(av[j])) || math.IsNaN(float64(v)) || math.IsInf(float64(av[j]), 0) || math.IsInf(float64(v), 0) || math.Abs(float64(av[j]-v)) > .02*math.Max(1, math.Abs(float64(v))) {
							t.Fatalf("rows%v output%d element%d got%g want%g", rows, i, j, av[j], v)
						}
					}
				}
			}
			for row, n := range []int{3, 9, 6} {
				for _, c := range owners[row] {
					if c.Offset() != n {
						t.Fatalf("assistant changed target row%d offset to%d", row, c.Offset())
					}
				}
			}
		})
	}
}
