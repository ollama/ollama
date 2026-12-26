package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// TestSpeculationReplayMatchesSnapshots drives one round's speculation
// scheduling and commit helpers across a real recurrent cache both ways —
// per-token snapshot captures, and the deferred inputs a speculative batch
// retains for one request as much as for a shared round — pinning that the
// resolve lands on the same state and offset the snapshot rollback produces,
// whatever the accepted count.
func TestSpeculationReplayMatchesSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const convTail, Hk, Hv, Dv, Dk = 2, 1, 1, 4, 6
		const convDim = 2*Hk*Dk + Hv*Dv
		const L = 4
		const draftCount = L - 1

		pattern := func(rows, dim int, seed float32) *mlx.Array {
			vals := make([]float32, rows*dim)
			for i := range vals {
				vals[i] = seed + 0.021*float32(i)
			}
			return mlx.FromValues(vals, 1, rows, dim).AsType(mlx.DTypeBFloat16)
		}
		convInput := pattern(L, convDim, 0.3)
		ba := pattern(L, 2*Hv, -0.2)
		dtBias := pattern(1, Hv, -2.5).Squeeze(0).Squeeze(0)
		aExp := mlx.FromValues([]float32{0.12}, Hv)
		weightVals := make([]float32, convDim*(convTail+1))
		for i := range weightVals {
			weightVals[i] = 0.05 + 0.007*float32(i)
		}
		conv := nn.NewConv1d(mlx.ExpandDims(mlx.FromValues(weightVals, convDim, convTail+1).AsType(mlx.DTypeBFloat16), 2), nil, 1, 0, 1, convDim)
		b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, L), SeqOffsets: []int32{0}, SeqQueryLens: []int32{L}}

		for _, accepted := range []int{0, 1, draftCount - 1, draftCount} {
			newCache := func() *cache.RecurrentCache {
				return cache.NewRecurrentCache(convTail, convDim, Hv, Dv, Dk)
			}
			// The eager forward segments its scan at every scheduled boundary
			// and captures a snapshot per draft token.
			eagerForward := func(c *cache.RecurrentCache) {
				scheduleSpeculation([]cache.Cache{c}, 1, draftCount)
				h := c.Get(b, mlx.DTypeBFloat16)
				opts := []nn.RecurrentOption{nn.WithConvSiLU(), nn.WithRecurrentHistory(h), nn.WithSnapshotSplits([]int{1, 2, 3})}
				convOut, convStates := nn.CausalConv1D(b, convInput, conv, convTail, opts...)
				_, deltaStates := nn.GatedDelta(b, convOut, ba, dtBias, aExp, opts...)
				c.Put(b, convStates, deltaStates)
			}
			// The deferred forward runs one unsegmented scan, hands the
			// wrapper its conv window and scan inputs, and the resolve
			// installs the accepted boundary's states.
			deferredForward := func(c *cache.RecurrentCache) *cache.SpeculativeBatch {
				scheduleSpeculation([]cache.Cache{c}, 1, draftCount)
				layers := cache.Layers([]cache.Cache{c})
				spec := cache.NewSpeculativeBatch(layers)
				if spec == nil {
					t.Fatal("single-request round missing its speculative wrapper")
				}
				h := c.Get(b, mlx.DTypeBFloat16)
				opts := []nn.RecurrentOption{nn.WithConvSiLU(), nn.WithRecurrentHistory(h)}
				convOut, window := nn.CausalConv1DWindow(b, convInput, conv, convTail, opts...)
				_, end, replay := nn.GatedDeltaForReplay(b, convOut, ba, dtBias, aExp, opts...)
				spec.Layers[0].(cache.RecurrentReplay).PutReplay(b, window, end, replay)
				return spec
			}

			eager, replayCache := newCache(), newCache()
			defer eager.Free()
			defer replayCache.Free()
			eagerForward(eager)
			spec := deferredForward(replayCache)
			spec.Resolve([]int{1 + accepted})
			spec.Close()

			commitSpeculation([]cache.Cache{eager}, accepted, draftCount, 1)
			commitSpeculation([]cache.Cache{replayCache}, accepted, draftCount, 1)

			want, got := eager.Offset(), replayCache.Offset()
			if want != 1+accepted {
				t.Fatalf("accepted %d: eager offset = %d, want %d", accepted, want, 1+accepted)
			}
			if got != want {
				t.Fatalf("accepted %d: deferred offset = %d, want %d", accepted, got, want)
			}
			es, rs := eager.State(), replayCache.State()
			for i, name := range []string{"conv state", "delta state"} {
				if !slices.Equal(es[i].Dims(), rs[i].Dims()) {
					t.Fatalf("accepted %d %s: shapes %v vs %v", accepted, name, es[i].Dims(), rs[i].Dims())
				}
				if !slices.Equal(es[i].AsType(mlx.DTypeFloat32).Floats(), rs[i].AsType(mlx.DTypeFloat32).Floats()) {
					t.Fatalf("accepted %d %s: snapshot and resolved states differ", accepted, name)
				}
			}
		}
	})
}
