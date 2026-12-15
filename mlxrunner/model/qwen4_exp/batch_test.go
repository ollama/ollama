package qwen4_exp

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

// TestQSAIndexCacheBatchMatchesRowsAlone shares one forward among several
// requests' index caches. Rows carry different history lengths, one still under
// the indexer budget and two past it, and each must end up with exactly the
// compressed keys and attention output it produces on its own.
func TestQSAIndexCacheBatchMatchesRowsAlone(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := &Config{
			NumKeyValueHeads: 1, Scale: .7, IndexerBudget: 8, IndexerCompressRatio: 4,
			IndexerHeadDim: 2, RopeDim: 2, RMSNormEps: 1e-6,
			RopeParameters: ropeParameters{RopeTheta: 10000, MRoPEInterleaved: true, MRoPESection: []int32{1, 0, 0}},
		}
		indexer := &attentionIndexer{KNorm: nn.NewRMSNorm(mlx.FromValues([]float32{1, .5}, 2), 1e-6)}
		a := &fullAttention{Indexer: indexer}

		keysOf := func(row, from, to int) *mlx.Array {
			values := make([]float32, 2*(to-from))
			for i := range to - from {
				values[2*i] = float32((row*5+(from+i)*3)%7) * .2
				values[2*i+1] = float32((row*11+(from+i)*7)%13) * .1
			}
			return mlx.FromValues(values, 1, 1, to-from, 2)
		}
		valuesOf := func(row, from, to int) *mlx.Array {
			values := make([]float32, 2*(to-from))
			for i := range to - from {
				values[2*i] = float32(row*100+from+i) * .01
				values[2*i+1] = float32((from + i) % 3)
			}
			return mlx.FromValues(values, 1, 1, to-from, 2)
		}
		positionsOf := func(_ int, from, to int) *mlx.Array {
			values := make([]int32, 3*(to-from))
			for i := range to - from {
				values[3*i], values[3*i+1], values[3*i+2] = int32(from+i), int32(from+i), int32(from+i)
			}
			return mlx.FromValues(values, 1, 1, to-from, 3)
		}

		const rows = 3
		lengths := []int{6, 20, 12}
		owners := make([]*qsaIndexCache, rows)
		for r := range rows {
			owners[r] = newQSAIndexCache(indexer, cfg)
			defer owners[r].Free()
			owners[r].Update(&batch.Batch{}, keysOf(r, 0, lengths[r]), positionsOf(r, 0, lengths[r]))
		}

		b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, rows, 1)}
		bundles := make([][]cache.Cache, rows)
		nextKeys, nextPositions := make([]*mlx.Array, rows), make([]*mlx.Array, rows)
		for r := range rows {
			b.SeqOffsets = append(b.SeqOffsets, int32(lengths[r]))
			b.SeqQueryLens = append(b.SeqQueryLens, 1)
			bundles[r] = []cache.Cache{owners[r]}
			nextKeys[r] = keysOf(r, lengths[r], lengths[r]+1)
			nextPositions[r] = positionsOf(r, lengths[r], lengths[r]+1)
		}
		layers, err := cache.Batch(bundles)
		if err != nil {
			t.Fatal(err)
		}
		histories := layers[0].(cache.Attention).Update(b, mlx.Concatenate(nextKeys, 0), mlx.Concatenate(nextPositions, 0))
		if len(histories.Rows()) != rows {
			t.Fatalf("batched update returned %d rows, want %d", len(histories.Rows()), rows)
		}

		keysAll := make([]*mlx.Array, rows)
		var main, index []*nn.KVHistory
		for r := range rows {
			total := lengths[r] + 1
			keysAll[r] = mlx.Concatenate([]*mlx.Array{keysOf(r, 0, lengths[r]), nextKeys[r]}, 2)
			positions := mlx.Concatenate([]*mlx.Array{positionsOf(r, 0, lengths[r]), nextPositions[r]}, 2)
			got := histories.Rows()[r].K()
			if total <= int(cfg.IndexerBudget) {
				if got != nil {
					t.Fatalf("row %d under the indexer budget has compressed keys", r)
				}
			} else {
				want := qsaCompressedKeys(keysAll[r], positions, indexer, cfg)
				mlx.Eval(got, want)
				actual, expected := got.Floats(), want.Floats()
				if len(actual) != len(expected) || len(actual) == 0 {
					t.Fatalf("row %d compressed keys = %d values, want %d", r, len(actual), len(expected))
				}
				for i := range expected {
					if actual[i] != expected[i] {
						t.Fatalf("row %d compressed key %d = %v, want %v", r, i, actual[i], expected[i])
					}
				}
			}
			if owners[r].Offset() != total {
				t.Fatalf("row %d offset = %d, want %d", r, owners[r].Offset(), total)
			}
			main = append(main, nn.NewKVHistory(keysAll[r], valuesOf(r, 0, total), nil))
			index = append(index, histories.Rows()[r])
		}

		q := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, rows, 1, 1, 2), .5)
		out := a.attend(b, q, q, nn.NewRowKVHistory(main), nn.NewRowKVHistory(index), cfg)
		var separate []*mlx.Array
		for r := range rows {
			qi := q.Slice(mlx.Slice(r, r+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
			separate = append(separate, a.attend(b.Row(r), qi, qi, main[r], index[r], cfg))
		}
		want := mlx.Concatenate(separate, 0)
		mlx.Eval(out, want)
		actual, expected := out.Floats(), want.Floats()
		if len(actual) != len(expected) || len(actual) == 0 {
			t.Fatalf("batched attention = %d values, want %d", len(actual), len(expected))
		}
		for i := range expected {
			if math.IsNaN(float64(actual[i])) || math.Abs(float64(actual[i]-expected[i])) > 1e-4 {
				t.Fatalf("batched attention element %d = %v, want %v", i, actual[i], expected[i])
			}
		}
	})
}

func TestLinearAttentionIndependentCacheRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		patternArray := func(rows, cols int) *mlx.Array {
			values := make([]float32, rows*cols)
			for i := range values {
				values[i] = float32((i*37)%113-56) * 0.03
			}
			return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
		}
		cfg := &Config{LinearNumKeyHeads: 2, LinearNumValueHeads: 4, LinearKeyHeadDim: 4, LinearValueHeadDim: 4}
		cfg.HiddenSize, cfg.LinearConvKernelDim, cfg.RMSNormEps = 8, 3, 1e-6
		const packed, value = 32, 16
		g := &linearAttention{
			QKV:        nn.NewLinear(patternArray(packed, 8), nil),
			Z:          nn.NewLinear(patternArray(value, 8), nil),
			B:          nn.NewLinear(patternArray(4, 8), nil),
			A:          nn.NewLinear(patternArray(4, 8), nil),
			Out:        nn.NewLinear(patternArray(8, value), nil),
			Conv:       nn.NewConv1d(patternArray(packed, 3).ExpandDims(2), nil, 1, 0, 1, packed),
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
			return g.Forward(mlx.Concatenate(xs, 0), b, layers[0], cfg)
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
			for j := range wv {
				if math.IsNaN(float64(gv[j])) || math.Abs(float64(gv[j]-wv[j])) > .004 {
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
					for k := range bv {
						if math.IsNaN(float64(av[k])) || math.Abs(float64(av[k]-bv[k])) > .004 {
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
		connection := func() *hyperConnection {
			return &hyperConnection{
				Norm:         &streamRMSNorm{Weight: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4, 16), 1)},
				InputMixDown: linear(8, 64), InputMixUp: linear(64, 8), BlockInject: linear(4, 64),
				Count: mlx.NewScalarArray(float32(4)).AsType(mlx.DTypeBFloat16),
			}
		}
		cfg := &Config{
			HiddenSize: 16, HCCount: 4, HCLowRank: 8, RMSNormEps: 1e-6,
			NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 8, RopeDim: 8,
			RopeParameters: ropeParameters{RopeTheta: 10000}, Scale: float32(1 / math.Sqrt(8)),
			IndexerNumHeads: 2, IndexerKVHeads: 1, IndexerHeadDim: 8, IndexerBudget: 8, IndexerCompressRatio: 2,
			NumExperts: 4, NumExpertsPerTok: 2,
		}
		embed := nn.NewEmbedding(weight(16, 16))
		draft := &mtpDraft{Config: cfg, EmbedTokens: embed, LMHead: embed.AsLinear(), MTP: &MTPHead{
			EmbeddingNorm: norm(16), HiddenNorm: norm(64), FCEmbedding: linear(16, 16), FCHidden: linear(16, 16), Mixer: connection(),
			Layer: &Layer{
				AttentionConnection: connection(), MLPConnection: connection(),
				Attention: &fullAttention{
					QProj: linear(32, 16), KProj: linear(8, 16), VProj: linear(8, 16), OProj: linear(16, 16), QNorm: norm(8), KNorm: norm(8),
					Indexer: &attentionIndexer{QKProj: linear(24, 16), QNorm: norm(8), KNorm: norm(8)},
				},
				MoE: &sparseMoE{
					Gate: linear(4, 16), GateUp: &expertProjection{Weight: weight(4*16, 48).Reshape(4, 16, 48)},
					Down: &expertProjection{Weight: weight(4*24, 16).Reshape(4, 24, 16)}, SharedGate: linear(1, 16),
					Shared: &denseMLP{GateProj: linear(24, 16), UpProj: linear(24, 16), DownProj: linear(16, 24)},
				},
			},
		}}
		owners, refs := make([][]cache.Cache, 3), make([][]cache.Cache, 3)
		for i := range owners {
			owners[i], refs[i] = draft.NewCaches(), draft.NewCaches()
			if len(owners[i]) != 2 {
				t.Fatal("MTP must retain both attention and index caches")
			}
			for _, c := range append(append([]cache.Cache(nil), owners[i]...), refs[i]...) {
				defer c.Free()
			}
		}
		aux, refAux := make([]*mlx.Array, 3), make([]*mlx.Array, 3)
		run := func(rows []int, width int, caches [][]cache.Cache, carried []*mlx.Array) []*mlx.Array {
			b := &batch.Batch{}
			var ids []int32
			var hiddens []*mlx.Array
			bundles := make([][]cache.Cache, len(rows))
			for i, row := range rows {
				position := caches[row][0].Offset()
				b.SeqOffsets = append(b.SeqOffsets, int32(position))
				b.SeqQueryLens = append(b.SeqQueryLens, int32(width))
				bundles[i] = caches[row]
				values := make([]float32, width*64)
				for column := range width {
					ids = append(ids, int32((row*7+(position+column)*3)%16))
					for j := range 64 {
						values[column*64+j] = float32((row*11+(position+column)*13+j*7)%29-14) * .04
					}
				}
				if width == 1 && carried[row] != nil {
					hiddens = append(hiddens, carried[row])
				} else {
					hiddens = append(hiddens, mlx.FromValues(values, 1, width, 64).AsType(mlx.DTypeBFloat16))
				}
			}
			b.InputIDs, b.Hidden = mlx.FromValues(ids, len(rows), width), mlx.Concatenate(hiddens, 0)
			layers, err := cache.Batch(bundles)
			if err != nil {
				t.Fatal(err)
			}
			hidden, next := draft.Forward(b, nil, layers)
			if hidden.Dim(-1) != 16 || next.Dim(-1) != 64 {
				t.Fatalf("MTP collapsed stream state: hidden=%v aux=%v", hidden.Dims(), next.Dims())
			}
			for i, row := range rows {
				carried[row] = next.Slice(mlx.Slice(i, i+1), mlx.Slice(width-1), mlx.Slice())
			}
			return []*mlx.Array{hidden, next, draft.Unembed(hidden)}
		}
		// One row remains dense while another selects sparse history blocks.
		for row, width := range []int{3, 11, 6} {
			mlx.Eval(append(run([]int{row}, width, owners, aux), run([]int{row}, width, refs, refAux)...)...)
		}
		for step, rows := range [][]int{{0, 1, 2}, {2, 0}, {1}, {1, 2, 0}} {
			width := 1
			if step == 1 {
				width = 2 // Equal pending writes at unequal absolute positions.
			}
			beforeAux, beforeRefAux := append([]*mlx.Array(nil), aux...), append([]*mlx.Array(nil), refAux...)
			actual := run(rows, width, owners, aux)
			independent := make([][]*mlx.Array, 3)
			for _, row := range rows {
				for i, a := range run([]int{row}, width, refs, refAux) {
					independent[i] = append(independent[i], a)
				}
			}
			var expected []*mlx.Array
			for _, rows := range independent {
				expected = append(expected, mlx.Concatenate(rows, 0))
			}
			outputs := len(actual)
			for _, row := range rows {
				for j, c := range owners[row] {
					if c.Offset() != refs[row][j].Offset() || c.Offset() != owners[row][0].Offset() {
						t.Fatalf("row %d cache %d lost position", row, j)
					}
					actual = append(actual, c.State()...)
					expected = append(expected, refs[row][j].State()...)
				}
			}
			for i, a := range actual {
				b := expected[i]
				if !slices.Equal(a.Dims(), b.Dims()) || a.DType() != b.DType() {
					t.Fatalf("rows %v array %d dimensions=%v, want %v", rows, i, a.Dims(), b.Dims())
				}
				if a.Size() == 0 {
					// Rollback below the indexer budget can leave empty compressed
					// cache roots, but the model outputs must remain nonempty.
					if i < outputs {
						t.Fatalf("rows %v output %d is empty", rows, i)
					}
					continue
				}
				a, b = a.AsType(mlx.DTypeFloat32), b.AsType(mlx.DTypeFloat32)
				mlx.Eval(a, b)
				av, bv := a.Floats(), b.Floats()
				for j, want := range bv {
					got := av[j]
					if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || math.IsNaN(float64(want)) || math.IsInf(float64(want), 0) || math.Abs(float64(got-want)) > .02*math.Max(1, math.Abs(float64(want))) {
						t.Fatalf("rows %v array %d value %d=%g, want %g", rows, i, j, got, want)
					}
				}
			}
			if step == 1 {
				// Reject this tentative run, restoring both caches and each row's
				// pre-proposal stream state before continuing in a different order.
				for _, row := range rows {
					position := owners[row][0].Offset() - width
					for _, c := range append(append([]cache.Cache(nil), owners[row]...), refs[row]...) {
						if !c.Restore(nil, position) {
							t.Fatal("draft cache rollback failed")
						}
					}
					aux[row], refAux[row] = beforeAux[row], beforeRefAux[row]
				}
			}
		}
	})
}
