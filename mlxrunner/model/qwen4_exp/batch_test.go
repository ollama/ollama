package qwen4_exp

import (
	"math"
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
