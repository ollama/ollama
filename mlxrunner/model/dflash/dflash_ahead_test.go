package dflash

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// ForwardAhead sees every verified row and masks those past the device count:
// its block must match a forward that wrote only the accepted rows, and its
// committed rows must leave the caches as that context write does.
// ForwardVerified, given the count on the host, must match it bit for bit.
func TestForwardAheadMatchesAcceptedContext(t *testing.T) {
	const rows = 4
	for _, causal := range []string{"false", "true", "null"} {
		for _, window := range []int{64, 5} {
			for _, history := range []int{3, 9} {
				for count := 1; count <= rows; count++ {
					name := fmt.Sprintf("causal %s window %d history %d count %d", causal, window, history, count)
					mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
						field := fmt.Sprintf(`,"sliding_window": %d, "dflash_config": {"block_size": 4, "mask_token_id": 0, "target_layer_ids": [0], "causal": %s}`, window, causal)
						m := newDraftRotaryTestModel(t, field)
						rng := rand.New(rand.NewPCG(uint64(history), uint64(count)))
						features := func(n int) *mlx.Array {
							v := make([]float32, 2*n)
							for i := range v {
								v[i] = rng.Float32()*4 - 2
							}
							return mlx.FromValues(v, 1, n, 2)
						}
						seed, verified := features(history), features(rows)
						// reference writes the accepted rows and the block, context
						// only the accepted rows, ahead nothing until it commits,
						// later the accepted rows as it drafts.
						sets := make([][]cache.Cache, 4)
						for i := range sets {
							sets[i] = m.NewCaches()
							defer func() {
								for _, c := range sets[i] {
									c.Free()
								}
							}()
							m.Forward(&batch.Batch{SeqOffsets: []int32{0}, Hidden: seed}, nil, cache.Layers(sets[i]))
						}
						reference, context, ahead, later := sets[0], sets[1], sets[2], sets[3]
						accepted := verified.Slice(mlx.Slice(), mlx.Slice(0, count), mlx.Slice())
						block := func(hidden *mlx.Array) *batch.Batch {
							return &batch.Batch{
								InputIDs: mlx.FromValues([]int32{2, 0, 0, 0}, 1, 4), SeqOffsets: []int32{int32(history)},
								SeqQueryLens: []int32{4}, Hidden: hidden,
							}
						}
						want, _ := m.Forward(block(accepted), nil, cache.Layers(reference))
						m.Forward(&batch.Batch{SeqOffsets: []int32{int32(history)}, Hidden: accepted}, nil, cache.Layers(context))

						got, keys, values := m.ForwardAhead(block(verified), mlx.FromValues([]int32{int32(count)}, 1), cache.Layers(ahead))
						if got == nil {
							t.Fatal("ForwardAhead declined")
						}
						mlx.Eval(want)
						wantValues := want.AsType(mlx.DTypeFloat32).Floats()
						wantF64 := make([]float64, len(wantValues))
						for i, v := range wantValues {
							wantF64[i] = float64(v)
						}
						checkDraftRotaryArray(t, "block", got, wantF64)
						for i, c := range ahead {
							if c.Offset() != history {
								t.Fatalf("layer %d: ForwardAhead moved the cache to %d", i, c.Offset())
							}
						}

						m.CommitContext(history, count, keys, values, cache.Layers(ahead))
						for i := range ahead {
							if ahead[i].Offset() != context[i].Offset() {
								t.Fatalf("layer %d offset %d, want %d", i, ahead[i].Offset(), context[i].Offset())
							}
							gotState, wantState := ahead[i].State(), context[i].State()
							for j := range wantState {
								w := mlx.Contiguous(wantState[j], false).AsType(mlx.DTypeFloat32)
								mlx.Eval(w)
								wf := make([]float64, 0, w.Size())
								for _, v := range w.Floats() {
									wf = append(wf, float64(v))
								}
								checkDraftRotaryArray(t, fmt.Sprintf("layer %d state %d", i, j), gotState[j], wf)
							}
						}

						after := m.ForwardVerified(block(verified), count, cache.Layers(later))
						if after == nil {
							t.Fatal("ForwardVerified declined")
						}
						sameBits := func(what string, got, want *mlx.Array) {
							got, want = mlx.Contiguous(got, false).AsType(mlx.DTypeFloat32), mlx.Contiguous(want, false).AsType(mlx.DTypeFloat32)
							mlx.Eval(got, want)
							g, w := got.Floats(), want.Floats()
							if len(g) != len(w) {
								t.Fatalf("%s: %d values, want %d", what, len(g), len(w))
							}
							for k := range w {
								if math.Float32bits(g[k]) != math.Float32bits(w[k]) {
									t.Fatalf("%s[%d] = %v, drafted ahead %v", what, k, g[k], w[k])
								}
							}
						}
						sameBits("block", after, got)
						for i := range later {
							if later[i].Offset() != ahead[i].Offset() {
								t.Fatalf("layer %d offset %d, drafted ahead %d", i, later[i].Offset(), ahead[i].Offset())
							}
							for j, want := range ahead[i].State() {
								sameBits(fmt.Sprintf("layer %d state %d", i, j), later[i].State()[j], want)
							}
						}
					})
				}
			}
		}
	}
}

// A ring-ordered window cache does not keep its rows oldest first, so the
// count mask cannot place them.
func TestForwardAheadDeclinesRingCache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := newDraftRotaryTestModel(t, "")
		caches := []cache.Cache{cache.NewRotatingKVCache(8), cache.NewKVCache()}
		defer func() {
			for _, c := range caches {
				c.Free()
			}
		}()
		m.Forward(&batch.Batch{SeqOffsets: []int32{0}, Hidden: mlx.Zeros(mlx.DTypeFloat32, 1, 3, 2)}, nil, cache.Layers(caches))
		b := &batch.Batch{
			InputIDs: mlx.FromValues([]int32{2, 0, 0, 0}, 1, 4), SeqOffsets: []int32{3},
			SeqQueryLens: []int32{4}, Hidden: mlx.Zeros(mlx.DTypeFloat32, 1, 2, 2),
		}
		if hidden, _, _ := m.ForwardAhead(b, mlx.FromValues([]int32{1}, 1), cache.Layers(caches)); hidden != nil {
			t.Fatal("ForwardAhead took a ring-ordered cache")
		}
	})
}

// aheadMask against its definition in sequence places: context row r sits at
// history+r and shows while r < count, block row j at history+count+j.
func TestAheadMaskPlaces(t *testing.T) {
	const length = 4
	mlxtest.Run(t, func(t *mlxtest.T) {
		for _, causal := range []bool{false, true} {
			for _, window := range []int{0, 1, 2, 3, 7} {
				for history := range 7 {
					for context := 1; context <= 5; context++ {
						for count := 1; count <= context; count++ {
							mask := aheadMask(history, context, length, window, mlx.FromValues([]int32{int32(count)}, 1), causal, mlx.DTypeFloat32)
							mlx.Eval(mask)
							got, queries := mask.Floats(), mask.Dim(2)
							total := history + context + length
							for i := range length {
								q := history + count + i
								for k := range total {
									at, visible := k, true
									if k >= history+context {
										at = history + count + k - history - context
									} else if k >= history {
										visible = k-history < count
									}
									visible = visible && (!causal || at <= q) && (window == 0 || q-at < window)
									row := i
									if queries == 1 {
										row = 0
									}
									if g := got[row*total+k]; (g == 0) != visible {
										t.Fatalf("causal %v window %d history %d context %d count %d query %d key %d: %g, want visible %v", causal, window, history, context, count, i, k, g, visible)
									}
								}
							}
						}
					}
				}
			}
		}
	})
}
