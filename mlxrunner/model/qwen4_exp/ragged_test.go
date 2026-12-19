package qwen4_exp

// Real-kernel ragged forwards: a packed batch carries several requests' rows
// with different lengths, and each request's output and cache state must match
// its solo forward — including rollback through the replay and snapshot
// schedules the runner drives.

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

// scheduleVerify mirrors the runner's scheduleSpeculation for one cache: the
// per-draft-token snapshot schedule every round files, whether the forward
// defers its recurrent inputs through a speculative batch or not.
func scheduleVerify(c cache.Cache, before, drafts int) {
	offsets := make([]int, drafts)
	for i := range offsets {
		offsets[i] = before + i
	}
	c.PrepareSnapshots(offsets)
}

// commitVerify mirrors the runner's commitSpeculation for one cache.
func commitVerify(c cache.Cache, accepted, drafts, before int) {
	target := before + accepted
	snaps := c.TakeSnapshots()
	if accepted < drafts {
		for i, s := range snaps {
			if s != nil && i != accepted {
				s.Close()
				snaps[i] = nil
			}
		}
		if !c.Restore(nil, target) && !c.Restore(snaps[accepted], target) {
			panic(fmt.Sprintf("restore to %d failed", target))
		}
	}
	for _, s := range snaps {
		if s != nil {
			s.Close()
		}
	}
}

// sumRows totals a ragged fixture's row counts.
func sumRows(lengths []int) int {
	total := 0
	for _, n := range lengths {
		total += n
	}
	return total
}

// compareFloats asserts two float slices agree within tol.
func compareFloats(t *mlxtest.T, context string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", context, len(got), len(want))
	}
	for i := range want {
		if math.IsNaN(float64(got[i])) || math.Abs(float64(got[i]-want[i])) > tol {
			t.Fatalf("%s element %d = %g, want %g", context, i, got[i], want[i])
		}
	}
}

// TestLinearAttentionRaggedMatchesRowsAlone runs one packed gated-delta
// forward over three requests with different row counts, each starting from
// its own prior recurrent state, and rolls each request back through both a
// deferred speculative batch (whose resolve picks each row's boundary) and
// the per-token snapshot schedule. Every request must land on the output,
// state and offset its solo verify produced.
func TestLinearAttentionRaggedMatchesRowsAlone(t *testing.T) {
	// One case per rollback path: a row commits min(accepted, its own
	// drafts), so the mixed count lands different rows on different
	// boundaries in one forward, and the full count accepts every row.
	for _, replay := range []bool{true, false} {
		for _, accepted := range []int{1, 4} {
			t.Run(fmt.Sprintf("replay=%v/accepted=%d", replay, accepted), func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					const packedDim = 32
					cfg := &Config{LinearNumKeyHeads: 2, LinearNumValueHeads: 4, LinearKeyHeadDim: 4, LinearValueHeadDim: 4}
					cfg.HiddenSize, cfg.LinearConvKernelDim, cfg.RMSNormEps = 8, 3, 1e-6
					newLayer := func() *linearAttention {
						return &linearAttention{
							QKV:        nn.NewLinear(testPattern(packedDim, 8, 0.1), nil),
							Z:          nn.NewLinear(testPattern(16, 8, -0.2), nil),
							B:          nn.NewLinear(testPattern(4, 8, 0.3), nil),
							A:          nn.NewLinear(testPattern(4, 8, -0.4), nil),
							Out:        nn.NewLinear(testPattern(8, 16, 0.5), nil),
							Conv:       nn.NewConv1d(testPattern(packedDim, 3, 0.2).ExpandDims(2), nil, 1, 0, 1, packedDim),
							NormWeight: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1),
							DtBias:     mlx.Zeros(mlx.DTypeFloat32, 4),
							AExp:       mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 4), .2),
						}
					}
					g, refs := newLayer(), newLayer()

					lengths := []int{2, 4, 3}
					const prime = 2
					input := func(row, pos int) *mlx.Array {
						values := make([]float32, 8)
						for j := range values {
							values[j] = float32((row*7+pos*3+j*11)%23-11) * .03
						}
						return mlx.FromValues(values, 1, 1, 8).AsType(mlx.DTypeBFloat16)
					}

					owners, solo := make([]cache.Cache, len(lengths)), make([]cache.Cache, len(lengths))
					for i := range lengths {
						owners[i] = cache.NewRecurrentCache(2, packedDim, 4, 4, 4)
						solo[i] = cache.NewRecurrentCache(2, packedDim, 4, 4, 4)
						t.Cleanup(owners[i].Free)
						t.Cleanup(solo[i].Free)
						// Prime both pipelines identically, one solo row at a
						// time, so the verify forward starts from real prior
						// state.
						for pos := range prime {
							step := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1), SeqOffsets: []int32{int32(pos)}, SeqQueryLens: []int32{1}}
							caches := cache.Layers([]cache.Cache{owners[i]})
							g.Forward(input(i, pos), step, caches[0], cfg)
							caches = cache.Layers([]cache.Cache{solo[i]})
							refs.Forward(input(i, pos), step, caches[0], cfg)
						}
					}

					// The packed verify: one forward over the concatenated rows,
					// per-request schedules, per-request commits. The replay arm
					// wraps the batch in a speculative batch, so each row's
					// recurrent inputs defer and the resolve picks its boundary.
					var ids []*mlx.Array
					var offsets, lens []int32
					var bundles [][]cache.Cache
					for i, n := range lengths {
						x := make([]*mlx.Array, n)
						for j := range n {
							x[j] = input(i, prime+j)
						}
						ids = append(ids, mlx.Concatenate(x, 1))
						offsets = append(offsets, prime)
						lens = append(lens, int32(n))
						bundles = append(bundles, []cache.Cache{owners[i]})
						scheduleVerify(owners[i], prime+1, n-1)
					}
					packedForward := &batch.Batch{
						InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, sumRows(lengths)),
						SeqOffsets:   offsets,
						SeqQueryLens: lens,
					}
					layers, err := cache.Batch(bundles)
					if err != nil {
						t.Fatal(err)
					}
					var spec *cache.SpeculativeBatch
					if replay {
						spec = cache.NewSpeculativeBatch(layers)
						layers = spec.Layers
					}
					packedOut := g.Forward(mlx.Concatenate(ids, 1), packedForward, layers[0], cfg)
					if replay {
						selected := make([]int, len(lengths))
						for i, n := range lengths {
							selected[i] = prime + 1 + min(accepted, n-1)
						}
						spec.Resolve(selected)
					}
					for i, n := range lengths {
						commitVerify(owners[i], min(accepted, n-1), n-1, prime+1)
					}

					// The solo verifies, one request at a time. The replay arm
					// wraps the lone cache too: a single-request round defers
					// through the same wrapper a shared round does.
					var soloOuts []*mlx.Array
					for i, n := range lengths {
						scheduleVerify(solo[i], prime+1, n-1)
						soloForward := &batch.Batch{
							InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, n),
							SeqOffsets:   []int32{prime},
							SeqQueryLens: []int32{int32(n)},
						}
						caches := cache.Layers([]cache.Cache{solo[i]})
						var soloSpec *cache.SpeculativeBatch
						if replay {
							soloSpec = cache.NewSpeculativeBatch(caches)
							caches = soloSpec.Layers
						}
						soloOuts = append(soloOuts, refs.Forward(ids[i], soloForward, caches[0], cfg))
						if replay {
							soloSpec.Resolve([]int{prime + 1 + min(accepted, n-1)})
						}
						commitVerify(solo[i], min(accepted, n-1), n-1, prime+1)
					}

					got := packedOut.AsType(mlx.DTypeFloat32)
					want := mlx.Concatenate(soloOuts, 1).AsType(mlx.DTypeFloat32)
					mlx.Eval(got, want)
					compareFloats(t, "packed output", got.Floats(), want.Floats(), .01)
					for i := range lengths {
						if owners[i].Offset() != solo[i].Offset() {
							t.Fatalf("row %d offset %d, want solo %d", i, owners[i].Offset(), solo[i].Offset())
						}
						for j, state := range []string{"conv", "delta"} {
							a, b := owners[i].State()[j].AsType(mlx.DTypeFloat32), solo[i].State()[j].AsType(mlx.DTypeFloat32)
							mlx.Eval(a, b)
							compareFloats(t, fmt.Sprintf("row %d %s state", i, state), a.Floats(), b.Floats(), .01)
						}
					}
				})
			})
		}
	}
}

// TestLinearAttentionEqualLengthRectangularMatchesRowsAlone is the #20402
// rectangular shape: several requests share one equal-length [B, L] verify.
// Each request's gated-delta output and rolled-back state must match its solo
// forward — the shared window must not mix recurrent history across rows.
func TestLinearAttentionEqualLengthRectangularMatchesRowsAlone(t *testing.T) {
	for _, replay := range []bool{true, false} {
		for _, accepted := range []int{1, 3} {
			t.Run(fmt.Sprintf("replay=%v/accepted=%d", replay, accepted), func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					const packedDim = 32
					cfg := &Config{LinearNumKeyHeads: 2, LinearNumValueHeads: 4, LinearKeyHeadDim: 4, LinearValueHeadDim: 4}
					cfg.HiddenSize, cfg.LinearConvKernelDim, cfg.RMSNormEps = 8, 3, 1e-6
					newLayer := func() *linearAttention {
						return &linearAttention{
							QKV:        nn.NewLinear(testPattern(packedDim, 8, 0.1), nil),
							Z:          nn.NewLinear(testPattern(16, 8, -0.2), nil),
							B:          nn.NewLinear(testPattern(4, 8, 0.3), nil),
							A:          nn.NewLinear(testPattern(4, 8, -0.4), nil),
							Out:        nn.NewLinear(testPattern(8, 16, 0.5), nil),
							Conv:       nn.NewConv1d(testPattern(packedDim, 3, 0.2).ExpandDims(2), nil, 1, 0, 1, packedDim),
							NormWeight: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1),
							DtBias:     mlx.Zeros(mlx.DTypeFloat32, 4),
							AExp:       mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 4), .2),
						}
					}
					g, refs := newLayer(), newLayer()

					const rows, length, prime = 4, 4, 2
					input := func(row, pos int) *mlx.Array {
						values := make([]float32, 8)
						for j := range values {
							values[j] = float32((row*7+pos*3+j*11)%23-11) * .03
						}
						return mlx.FromValues(values, 1, 1, 8).AsType(mlx.DTypeBFloat16)
					}

					owners, solo := make([]cache.Cache, rows), make([]cache.Cache, rows)
					for i := range rows {
						owners[i] = cache.NewRecurrentCache(2, packedDim, 4, 4, 4)
						solo[i] = cache.NewRecurrentCache(2, packedDim, 4, 4, 4)
						t.Cleanup(owners[i].Free)
						t.Cleanup(solo[i].Free)
						for pos := range prime {
							step := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 1), SeqOffsets: []int32{int32(pos)}, SeqQueryLens: []int32{1}}
							caches := cache.Layers([]cache.Cache{owners[i]})
							g.Forward(input(i, pos), step, caches[0], cfg)
							caches = cache.Layers([]cache.Cache{solo[i]})
							refs.Forward(input(i, pos), step, caches[0], cfg)
						}
					}

					ids := make([]*mlx.Array, rows)
					offsets, lens := make([]int32, rows), make([]int32, rows)
					bundles := make([][]cache.Cache, rows)
					for i := range rows {
						x := make([]*mlx.Array, length)
						for j := range length {
							x[j] = input(i, prime+j)
						}
						ids[i] = mlx.Concatenate(x, 1)
						offsets[i], lens[i] = prime, length
						bundles[i] = []cache.Cache{owners[i]}
						scheduleVerify(owners[i], prime+1, length-1)
					}
					rectForward := &batch.Batch{
						InputIDs:     mlx.Zeros(mlx.DTypeInt32, rows, length),
						SeqOffsets:   offsets,
						SeqQueryLens: lens,
					}
					layers, err := cache.Batch(bundles)
					if err != nil {
						t.Fatal(err)
					}
					var spec *cache.SpeculativeBatch
					if replay {
						spec = cache.NewSpeculativeBatch(layers)
						layers = spec.Layers
					}
					rectOut := g.Forward(mlx.Concatenate(ids, 0), rectForward, layers[0], cfg)
					if replay {
						selected := make([]int, rows)
						for i := range rows {
							selected[i] = prime + 1 + min(accepted, length-1)
						}
						spec.Resolve(selected)
					}
					for i := range rows {
						commitVerify(owners[i], min(accepted, length-1), length-1, prime+1)
					}

					var soloOuts []*mlx.Array
					for i := range rows {
						scheduleVerify(solo[i], prime+1, length-1)
						soloForward := &batch.Batch{
							InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, length),
							SeqOffsets:   []int32{prime},
							SeqQueryLens: []int32{length},
						}
						caches := cache.Layers([]cache.Cache{solo[i]})
						var soloSpec *cache.SpeculativeBatch
						if replay {
							soloSpec = cache.NewSpeculativeBatch(caches)
							caches = soloSpec.Layers
						}
						soloOuts = append(soloOuts, refs.Forward(ids[i], soloForward, caches[0], cfg))
						if replay {
							soloSpec.Resolve([]int{prime + 1 + min(accepted, length-1)})
						}
						commitVerify(solo[i], min(accepted, length-1), length-1, prime+1)
					}

					got := rectOut.AsType(mlx.DTypeFloat32)
					want := mlx.Concatenate(soloOuts, 0).AsType(mlx.DTypeFloat32)
					mlx.Eval(got, want)
					compareFloats(t, "rectangular output", got.Floats(), want.Floats(), .01)
					for i := range rows {
						if owners[i].Offset() != solo[i].Offset() {
							t.Fatalf("row %d offset %d, want solo %d", i, owners[i].Offset(), solo[i].Offset())
						}
						for j, state := range []string{"conv", "delta"} {
							a, b := owners[i].State()[j].AsType(mlx.DTypeFloat32), solo[i].State()[j].AsType(mlx.DTypeFloat32)
							mlx.Eval(a, b)
							compareFloats(t, fmt.Sprintf("row %d %s state", i, state), a.Floats(), b.Floats(), .01)
						}
					}
				})
			})
		}
	}
}

// TestFullAttentionRaggedMatchesRowsAlone runs one packed attention forward
// over three requests with different row counts and history lengths — one
// still under the indexer budget, two past it — through their own KV and
// index caches.
func TestFullAttentionRaggedMatchesRowsAlone(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const hidden = 8
		cfg := &Config{
			NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 4, HiddenSize: hidden,
			Scale: .7, RMSNormEps: 1e-6,
			IndexerNumHeads: 1, IndexerKVHeads: 1, IndexerHeadDim: 2,
			IndexerBudget: 8, IndexerCompressRatio: 2, RopeDim: 2,
			RopeParameters: ropeParameters{RopeTheta: 10000, MRoPEInterleaved: true, MRoPESection: []int32{1, 0, 0}},
		}
		newAttention := func() *fullAttention {
			return &fullAttention{
				QProj: nn.NewLinear(testPattern(2*2*4, hidden, 0.15), nil),
				KProj: nn.NewLinear(testPattern(4, hidden, -0.25), nil),
				VProj: nn.NewLinear(testPattern(4, hidden, 0.35), nil),
				OProj: nn.NewLinear(testPattern(hidden, 2*4, -0.45), nil),
				QNorm: nn.NewRMSNorm(mlx.FromValues([]float32{1, .5, .9, .8}, 4), 1e-6),
				KNorm: nn.NewRMSNorm(mlx.FromValues([]float32{.9, 1.1, 1, .7}, 4), 1e-6),
				Indexer: &attentionIndexer{
					QKProj: nn.NewLinear(testPattern(4, hidden, 0.55), nil),
					QNorm:  nn.NewRMSNorm(mlx.FromValues([]float32{1, .7}, 2), 1e-6),
					KNorm:  nn.NewRMSNorm(mlx.FromValues([]float32{.8, 1}, 2), 1e-6),
				},
			}
		}
		a := newAttention()
		refs := newAttention()

		histories := []int{3, 10, 6}
		lengths := []int{2, 4, 3}
		keysOf := func(row, from, to int) *mlx.Array {
			values := make([]float32, 4*(to-from))
			for i := range to - from {
				values[4*i] = float32((row*5+(from+i)*3)%7) * .2
				values[4*i+1] = float32((row*11+(from+i)*7)%13) * .1
				values[4*i+2] = float32((from+i)%3) * .3
				values[4*i+3] = float32((row+from+i)%5) * .15
			}
			return mlx.FromValues(values, 1, 1, to-from, 4).AsType(mlx.DTypeBFloat16)
		}
		// The raw index cache keeps indexer-head-dim keys, one per position.
		indexKeysOf := func(row, from, to int) *mlx.Array {
			values := make([]float32, 2*(to-from))
			for i := range to - from {
				values[2*i] = float32((row*3+(from+i)*5)%9) * .2
				values[2*i+1] = float32((row+from+i)%7) * .1
			}
			return mlx.FromValues(values, 1, 1, to-from, 2).AsType(mlx.DTypeBFloat16)
		}
		valuesOf := func(row, from, to int) *mlx.Array {
			values := make([]float32, 4*(to-from))
			for i := range to - from {
				values[4*i] = float32(row*100+from+i) * .01
				values[4*i+1] = float32((from+i)%3) * .2
				values[4*i+2] = float32((row*3+i)%7) * .1
				values[4*i+3] = float32((from*i+row)%4) * .05
			}
			return mlx.FromValues(values, 1, 1, to-from, 4).AsType(mlx.DTypeBFloat16)
		}
		positionsOf := func(from, to int) *mlx.Array {
			values := make([]int32, 3*(to-from))
			for i := range to - from {
				values[3*i], values[3*i+1], values[3*i+2] = int32(from+i), int32(from+i), int32(from+i)
			}
			return mlx.FromValues(values, 1, 1, to-from, 3)
		}
		input := func(row, pos int) *mlx.Array {
			values := make([]float32, hidden)
			for j := range values {
				values[j] = float32((row*7+pos*3+j*11)%23-11) * .03
			}
			return mlx.FromValues(values, 1, 1, hidden).AsType(mlx.DTypeBFloat16)
		}

		mainPacked, mainSolo := make([]*cache.KVCache, len(histories)), make([]*cache.KVCache, len(histories))
		indexPacked, indexSolo := make([]*qsaIndexCache, len(histories)), make([]*qsaIndexCache, len(histories))
		for r, n := range histories {
			mainPacked[r], mainSolo[r] = cache.NewKVCache(), cache.NewKVCache()
			indexPacked[r], indexSolo[r] = newQSAIndexCache(a.Indexer, cfg), newQSAIndexCache(refs.Indexer, cfg)
			t.Cleanup(indexPacked[r].Free)
			t.Cleanup(indexSolo[r].Free)
			// Prime both pipelines with each request's history: raw keys and
			// positions feed the index caches, keys and values the main ones.
			mainPacked[r].Update(nil, keysOf(r, 0, n), valuesOf(r, 0, n))
			indexPacked[r].Update(&batch.Batch{}, indexKeysOf(r, 0, n), positionsOf(0, n))
			mainSolo[r].Update(nil, keysOf(r, 0, n), valuesOf(r, 0, n))
			indexSolo[r].Update(&batch.Batch{}, indexKeysOf(r, 0, n), positionsOf(0, n))
		}

		var ids []*mlx.Array
		var offsets, lens []int32
		for r, n := range lengths {
			x := make([]*mlx.Array, n)
			for j := range n {
				x[j] = input(r, histories[r]+j)
			}
			ids = append(ids, mlx.Concatenate(x, 1))
			offsets = append(offsets, int32(histories[r]))
			lens = append(lens, int32(n))
		}

		// One packed forward over the concatenated rows.
		packedBundles := make([][]cache.Cache, len(lengths))
		soloBundles := make([][]cache.Cache, len(lengths))
		for r := range lengths {
			packedBundles[r] = []cache.Cache{mainPacked[r], indexPacked[r]}
			soloBundles[r] = []cache.Cache{mainSolo[r], indexSolo[r]}
		}
		packedForward := &batch.Batch{
			InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, sumRows(lengths)),
			SeqOffsets:   offsets,
			SeqQueryLens: lens,
		}
		packedLayers, err := cache.Batch(packedBundles)
		if err != nil {
			t.Fatal(err)
		}
		packedRope := newRopeTables(cfg, canonicalRopePositionRows(packedForward, int32(packedForward.InputIDs.Dim(1)), nil), mlx.DTypeBFloat16)
		got := a.Forward(mlx.Concatenate(ids, 1), packedForward, packedLayers[0], packedLayers[1], packedRope, cfg).AsType(mlx.DTypeFloat32)

		// Solo forwards, one request at a time.
		var soloOuts []*mlx.Array
		for r, n := range lengths {
			soloForward := &batch.Batch{
				InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, n),
				SeqOffsets:   []int32{int32(histories[r])},
				SeqQueryLens: []int32{int32(n)},
			}
			soloLayers, err := cache.Batch([][]cache.Cache{soloBundles[r]})
			if err != nil {
				t.Fatal(err)
			}
			soloRope := newRopeTables(cfg, canonicalRopePositionRows(soloForward, int32(n), nil), mlx.DTypeBFloat16)
			soloOuts = append(soloOuts, refs.Forward(ids[r], soloForward, soloLayers[0], soloLayers[1], soloRope, cfg))
		}
		want := mlx.Concatenate(soloOuts, 1).AsType(mlx.DTypeFloat32)
		mlx.Eval(got, want)
		compareFloats(t, "packed attention output", got.Floats(), want.Floats(), .02)
		for r := range histories {
			end := histories[r] + lengths[r]
			if mainPacked[r].Offset() != end || indexPacked[r].Offset() != end || mainSolo[r].Offset() != end {
				t.Fatalf("row %d offsets main %d/%d index %d/%d, want %d", r,
					mainPacked[r].Offset(), mainSolo[r].Offset(), indexPacked[r].Offset(), indexSolo[r].Offset(), end)
			}
			if indexPacked[r].blocks != indexSolo[r].blocks {
				t.Fatalf("row %d compressed blocks %d, want solo %d", r, indexPacked[r].blocks, indexSolo[r].blocks)
			}
			for j, state := range []string{"keys", "values"} {
				p, s := mainPacked[r].State()[j].AsType(mlx.DTypeFloat32), mainSolo[r].State()[j].AsType(mlx.DTypeFloat32)
				mlx.Eval(p, s)
				compareFloats(t, fmt.Sprintf("row %d main %s", r, state), p.Floats(), s.Floats(), .02)
			}
		}
	})
}

// TestPLERaggedMatchesRowsAlone runs one packed Engram forward over three
// requests with different row counts, each hashing from its own token and
// convolution history, and lands in its own cache.
func TestPLERaggedMatchesRowsAlone(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const hidden = 4
		cfg := &Config{
			HCCount: 2, HiddenSize: hidden, NGramSize: 3, HeadsPerNGram: 2,
			PLEConvKernelSize: 2, EOSTokenID: 9, RMSNormEps: 1e-6,
		}
		// Four n-gram heads over shards summing to 60 distinct rows.
		headVocab := []int64{11, 13, 17, 19}
		headOffsets := []int64{0, 11, 24, 41}
		const rows = 61
		newNorm := func() *streamRMSNorm {
			return &streamRMSNorm{
				Weight: mlx.Reshape(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, int(cfg.HCCount*hidden)), 1), cfg.HCCount, hidden),
				Eps:    cfg.RMSNormEps,
			}
		}
		newPLE := func() *PLE {
			multipliers := make([]int64, cfg.NGramSize)
			for i := range multipliers {
				multipliers[i] = int64(3 + 2*i)
			}
			p := &PLE{
				Conv:             nn.NewConv1d(testPattern(int(cfg.HCCount*hidden), int(cfg.PLEConvKernelSize), 0.2).ExpandDims(2), nil, 1, 0, cfg.NGramSize, cfg.HCCount*hidden),
				KeyProj:          nn.NewLinear(testPattern(int(cfg.HCCount*hidden), hidden, 0.3), nil),
				ValueProj:        nn.NewLinear(testPattern(hidden, hidden, -0.1), nil),
				LayerMultipliers: mlx.FromValues(multipliers, len(multipliers)),
				HeadVocabSizes:   mlx.FromValues(headVocab, len(headVocab)),
				HeadOffsets:      mlx.FromValues(headOffsets, len(headOffsets)),
				EmbeddingShards:  []nn.EmbeddingLayer{nn.NewEmbedding(testPattern(rows, 1, 0.4))},
				ShardRows:        rows,
				NormConv:         newNorm(),
				NormKey:          newNorm(),
				NormQuery:        newNorm(),
			}
			p.initHashConstants(cfg)
			return p
		}
		p := newPLE()
		refs := newPLE()

		lengths := []int{2, 4, 3}
		tokensOf := func(row, from, to int) []int32 {
			ids := make([]int32, to-from)
			for i := range ids {
				ids[i] = int32((row*13+(from+i)*7)%rows + 1)
			}
			return ids
		}
		hiddenOf := func(row, from, to int) *mlx.Array {
			width := int(cfg.HCCount) * hidden
			values := make([]float32, (to-from)*width)
			for i := range to - from {
				for j := range width {
					values[i*width+j] = float32((row*7+(from+i)*3+j*11)%23-11) * .03
				}
			}
			return mlx.FromValues(values, 1, to-from, width).AsType(mlx.DTypeBFloat16)
		}

		owners := make([]*engramCache, len(lengths))
		solo := make([]*engramCache, len(lengths))
		for r := range lengths {
			owners[r] = p.NewCache(cfg)
			solo[r] = refs.NewCache(cfg)
			t.Cleanup(owners[r].Free)
			t.Cleanup(solo[r].Free)
			// Prime both pipelines with one prompt each so the n-gram and
			// conv histories start non-trivial.
			prompt := tokensOf(r, 0, 3)
			pb := &batch.Batch{InputIDs: mlx.FromValues(prompt, 1, len(prompt)), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(prompt))}}
			p.Forward(hiddenOf(r, 0, 3), pb, owners[r], cfg, nil)
			refs.Forward(hiddenOf(r, 0, 3), pb, solo[r], cfg, nil)
		}

		var ids []*mlx.Array
		var hiddens []*mlx.Array
		var offsets, lens []int32
		var bundles [][]cache.Cache
		for r, n := range lengths {
			ids = append(ids, mlx.FromValues(tokensOf(r, 3, 3+n), 1, n))
			hiddens = append(hiddens, hiddenOf(r, 3, 3+n))
			offsets = append(offsets, 3)
			lens = append(lens, int32(n))
			bundles = append(bundles, []cache.Cache{owners[r]})
		}
		packedForward := &batch.Batch{InputIDs: mlx.Concatenate(ids, 1), SeqOffsets: offsets, SeqQueryLens: lens}
		layers, err := cache.Batch(bundles)
		if err != nil {
			t.Fatal(err)
		}
		got := p.Forward(mlx.Concatenate(hiddens, 1), packedForward, layers[0].(engramState), cfg, nil).AsType(mlx.DTypeFloat32)

		var soloOuts []*mlx.Array
		for r, n := range lengths {
			br := &batch.Batch{InputIDs: ids[r], SeqOffsets: []int32{3}, SeqQueryLens: []int32{int32(n)}}
			soloOuts = append(soloOuts, refs.Forward(hiddens[r], br, solo[r], cfg, nil))
		}
		want := mlx.Concatenate(soloOuts, 1).AsType(mlx.DTypeFloat32)
		mlx.Eval(got, want)
		compareFloats(t, "packed PLE output", got.Floats(), want.Floats(), .02)
		for r := range lengths {
			if owners[r].Offset() != solo[r].Offset() {
				t.Fatalf("row %d offset %d, want solo %d", r, owners[r].Offset(), solo[r].Offset())
			}
			gotHistory := owners[r].history.AsType(mlx.DTypeInt32)
			wantHistory := solo[r].history.AsType(mlx.DTypeInt32)
			mlx.Eval(gotHistory, wantHistory)
			if !slices.Equal(gotHistory.Ints(), wantHistory.Ints()) {
				t.Fatalf("row %d token history %v, want solo %v", r, gotHistory.Ints(), wantHistory.Ints())
			}
			convGot, convWant := owners[r].convHistory.AsType(mlx.DTypeFloat32), solo[r].convHistory.AsType(mlx.DTypeFloat32)
			mlx.Eval(convGot, convWant)
			compareFloats(t, fmt.Sprintf("row %d conv history", r), convGot.Floats(), convWant.Floats(), .02)
		}
	})
}
