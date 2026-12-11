package cache

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestSpeculativeBatchOwnsSelectedRows(t *testing.T) {
	for _, keep := range []int{3, 8} {
		mlxtest.RunSubtest(t, fmt.Sprintf("keep=%d", keep), func(t *mlxtest.T) {
			const B, L, Hk, Hv, D = 8, 8, 16, 48, 128
			const survivor = 3
			const rowBytes = Hv * D * D * 4
			mlx.DefaultStream().Synchronize()
			mlx.ClearCache()
			before := mlx.ActiveMemory()
			var retained *RecurrentCache
			mlx.Scoped(func() {
				owners, bundles := make([]*RecurrentCache, B), make([][]Cache, B)
				var transaction *SpeculativeBatch
				out := mlx.ScopedArrays(func() []*mlx.Array {
					b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, B, L)}
					for row := range B {
						owner := NewRecurrentCache(2, 3, Hv, D, D)
						owners[row], bundles[row] = owner, []Cache{owner}
						h := owner.Get(newKVBatch(0, 1), mlx.DTypeBFloat16)
						owner.Put(newKVBatch(0, 1), []*mlx.Array{h.ConvState()}, []*mlx.Array{mlx.AddScalar(h.DeltaState(), float32(row+1)*.01)})
						b.SeqOffsets = append(b.SeqOffsets, 1)
						b.SeqQueryLens = append(b.SeqQueryLens, L)
						owner.PrepareSnapshots([]int{2, 3, 4, 5, 6, 7, 8})
					}
					layers, err := Batch(bundles)
					if err != nil {
						t.Fatal(err)
					}
					transaction = NewSpeculativeBatch(layers)
					c := transaction.Layers[0].(RecurrentReplay)
					h := c.Get(b, mlx.DTypeBFloat16)
					packed := mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, B, L, (2*Hk+Hv)*D), .125)
					ba := mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, B, L, 2*Hv), .1)
					dt := mlx.Zeros(mlx.DTypeBFloat16, Hv)
					a := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, Hv), .2)
					y, end, inputs := nn.GatedDeltaForReplay(b, packed, ba, dt, a, nn.WithRecurrentHistory(h))
					window := mlx.Concatenate([]*mlx.Array{
						h.ConvState(),
						mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, B, L, 3), .125),
					}, 1)
					c.PutReplay(b, window, end, inputs)
					return []*mlx.Array{y}
				})
				mlx.Eval(out...)
				selected := make([]int, B)
				for i := range selected {
					selected[i] = 1 + 1 + i%L
				}
				selected[survivor] = 1 + keep
				transaction.Resolve(selected)
				var states []*mlx.Array
				for _, owner := range owners {
					for _, snap := range owner.TakeSnapshots() {
						if snap != nil {
							t.Fatal("deferred state escaped as a snapshot")
						}
					}
					states = append(states, owner.State()...)
				}
				transaction.Close()
				mlx.AsyncEval(states...)
				for i, owner := range owners {
					if i == survivor {
						retained = owner
					} else {
						owner.Free()
					}
				}
			})
			defer retained.Free()
			mlx.DefaultStream().Synchronize()
			mlx.ClearCache()
			// Measure before value reads can accidentally detach a backing view.
			held := mlx.ActiveMemory() - before
			t.Logf("keep=%d row_state_bytes=%d retained_active_bytes=%d bound=%d", keep, rowBytes, held, 2*rowBytes+256*1024)
			if held > 2*rowBytes+256*1024 {
				t.Fatalf("one %d-byte state retains %d bytes after all peer/input owners close", rowBytes, held)
			}
			if retained.Offset() != 1+keep || retained.State()[1].NumBytes() != rowBytes || retained.PrepareCompaction() != nil {
				t.Fatal("selected state lost its compact owner or exact offset")
			}
			for _, value := range retained.State()[1].Floats() {
				if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					t.Fatal("selected state is not finite")
				}
			}
		})
	}
}

func TestSpeculativeBatchOrdinaryPut(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		a, b := NewRecurrentCache(1, 1, 1, 1, 1), NewRecurrentCache(1, 1, 1, 1, 1)
		defer a.Free()
		defer b.Free()
		layers, err := Batch([][]Cache{{a}, {b}})
		if err != nil {
			t.Fatal(err)
		}
		transaction := NewSpeculativeBatch(layers)
		defer transaction.Close()
		c := transaction.Layers[0].(Recurrent)
		input := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 2, 1), SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{1, 1}}
		h := c.Get(input, mlx.DTypeFloat32)
		c.Put(input, []*mlx.Array{h.ConvState()}, []*mlx.Array{mlx.AddScalar(h.DeltaState(), 2)})
		transaction.Resolve([]int{1, 1})
		mlx.Eval(c.State()...)
		for _, owner := range []*RecurrentCache{a, b} {
			if owner.Offset() != 1 || owner.State()[1].Floats()[0] != 2 {
				t.Fatal("ordinary recurrent Put was altered")
			}
		}
	})
}

func TestSpeculativeBatchRetainsUnchangedRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			owners := []*RecurrentCache{NewRecurrentCache(1, 3, 1, 1, 1), NewRecurrentCache(1, 3, 1, 1, 1)}
			defer owners[0].Free()
			defer owners[1].Free()
			for _, owner := range owners {
				owner.Get(newKVBatch(0, 1), mlx.DTypeFloat32)
				owner.PrepareSnapshots([]int{1, 2, 3})
				packedStates := mlx.Zeros(mlx.DTypeFloat32, 4, 1, 1, 1, 1)
				conv, delta := make([]*mlx.Array, 4), make([]*mlx.Array, 4)
				for i := range 4 {
					conv[i] = mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3)
					delta[i] = packedStates.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice()).Squeeze(0)
				}
				owner.Put(newKVBatch(0, 4), conv, delta)
				snapshots := owner.TakeSnapshots()
				if !owner.Restore(snapshots[1], 2) {
					t.Fatal("restore failed")
				}
				for _, snapshot := range snapshots {
					if snapshot != nil {
						snapshot.Close()
					}
				}
				if owner.PrepareCompaction() == nil {
					t.Fatal("fixture failed to retain shared state")
				}
				owner.PrepareSnapshots([]int{3, 4, 5})
			}
			layers, err := Batch([][]Cache{{owners[0]}, {owners[1]}})
			if err != nil {
				t.Fatal(err)
			}
			tx := NewSpeculativeBatch(layers)
			defer tx.Close()
			b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 2, 4), SeqOffsets: []int32{2, 2}, SeqQueryLens: []int32{4, 4}}
			layer := tx.Layers[0].(RecurrentReplay)
			history := layer.Get(b, mlx.DTypeFloat32)
			inputs := nn.GatedDeltaReplay{
				Packed: mlx.Zeros(mlx.DTypeFloat32, 2, 4, 3), BA: mlx.Zeros(mlx.DTypeFloat32, 2, 4, 2),
				DtBias: mlx.Zeros(mlx.DTypeFloat32, 1), AExp: mlx.Zeros(mlx.DTypeFloat32, 1),
				Prior: history.DeltaState(), ValidLengths: []int32{4, 4},
			}
			layer.PutReplay(b, mlx.Zeros(mlx.DTypeFloat32, 2, 5, 3), history.DeltaState(), inputs)
			tx.Resolve([]int{2, 2})
			for i, owner := range owners {
				if owner.PrepareCompaction() == nil {
					t.Fatalf("row %d lost compaction requirement without replacing its state", i)
				}
			}
		})
	})
}

// TestSpeculativeBatchPackedRows pins a packed forward's per-request
// deferral: each row's conv states, end state and inputs stay separate, and
// the resolve installs each row's own selection — a row kept at its
// pre-forward state, one rolled back through its replayed scan, and one fully
// accepted — landing each owner on its own offset.
func TestSpeculativeBatchPackedRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const convTail, convDim, Hv, Dv, Dk = 2, 12, 1, 4, 4
		lengths := []int{2, 4, 3}
		owners, bundles := make([]*RecurrentCache, len(lengths)), make([][]Cache, len(lengths))
		prime := make([]*mlx.Array, len(lengths))
		for i, n := range lengths {
			owners[i] = NewRecurrentCache(convTail, convDim, Hv, Dv, Dk)
			bundles[i] = []Cache{owners[i]}
			defer owners[i].Free()
			rb := newKVBatch(0, 1)
			h := owners[i].Get(rb, mlx.DTypeFloat32)
			prime[i] = mlx.AddScalar(h.DeltaState(), float32(i+1))
			owners[i].Put(rb, []*mlx.Array{mlx.AddScalar(h.ConvState(), float32(i+1))}, []*mlx.Array{prime[i]})
			offsets := make([]int, n-1)
			for j := range offsets {
				offsets[j] = 2 + j
			}
			owners[i].PrepareSnapshots(offsets)
		}
		layers, err := Batch(bundles)
		if err != nil {
			t.Fatal(err)
		}
		spec := NewSpeculativeBatch(layers)
		c, ok := spec.Layers[0].(PackedRecurrentReplay)
		if !ok {
			t.Fatal("packed recurrent layer missing its per-row deferral")
		}
		offsets, lens := make([]int32, len(lengths)), make([]int32, len(lengths))
		for i, n := range lengths {
			offsets[i], lens[i] = 1, int32(n)
		}
		b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 9), SeqOffsets: offsets, SeqQueryLens: lens}
		windows, end, inputs := make([]*mlx.Array, len(lengths)), make([]*mlx.Array, len(lengths)), make([]nn.GatedDeltaReplay, len(lengths))
		// Each window column carries its own value, so the tail at boundary n
		// — columns [n, n+convTail) — is distinguishable per boundary.
		windowColumn := func(i, c int) float32 { return float32(100*(i+1) + c) }
		for i, n := range lengths {
			rows := make([]float32, convTail+n)
			for c := range rows {
				rows[c] = windowColumn(i, c)
			}
			window := make([]float32, len(rows)*convDim)
			for c, value := range rows {
				for d := range convDim {
					window[c*convDim+d] = value
				}
			}
			windows[i] = mlx.FromValues(window, 1, convTail+n, convDim)
			end[i] = mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, Hv, Dv, Dk), float32(i+1)*7)
			inputs[i] = nn.GatedDeltaReplay{
				Packed:       mlx.Zeros(mlx.DTypeFloat32, 1, n, convDim),
				BA:           mlx.Zeros(mlx.DTypeFloat32, 1, n, 2*Hv),
				DtBias:       mlx.Zeros(mlx.DTypeFloat32, Hv),
				AExp:         mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, Hv), .2),
				Prior:        prime[i],
				ValidLengths: []int32{int32(n)},
			}
		}
		c.PutReplayRows(b, windows, end, inputs)
		spec.Resolve([]int{1, 4, 4})
		for _, owner := range owners {
			mlx.Eval(owner.State()...)
		}
		// Row 0 kept its pre-forward state; row 1 replayed its scan to its
		// second boundary; row 2 fully accepted its forward-end state.
		if got := owners[0].Offset(); got != 1 {
			t.Fatalf("kept row offset = %d, want 1", got)
		}
		if !slices.Equal(prime[0].Floats(), owners[0].State()[1].Floats()) {
			t.Fatal("kept row's delta state changed")
		}
		if got := owners[1].Offset(); got != 4 {
			t.Fatalf("replayed row offset = %d, want 4", got)
		}
		if got := owners[1].State()[1].Dims(); !slices.Equal(got, prime[1].Dims()) {
			t.Fatalf("replayed row state shape %v, want %v", got, prime[1].Dims())
		}
		if got := owners[2].Offset(); got != 4 {
			t.Fatalf("accepted row offset = %d, want 4", got)
		}
		wantConv := make([]float32, convTail*convDim)
		for k := range convTail {
			for d := range convDim {
				wantConv[k*convDim+d] = windowColumn(2, lengths[2]+k)
			}
		}
		if !slices.Equal(wantConv, owners[2].State()[0].Floats()) {
			t.Fatalf("accepted row's conv state is not its forward-end boundary: %v, want %v", owners[2].State()[0].Floats(), wantConv)
		}
		if !slices.Equal(end[2].Floats(), owners[2].State()[1].Floats()) {
			t.Fatal("accepted row's delta state is not its forward-end state")
		}
	})
}

// TestSpeculativeBatchDefersConv checks that a deferred convolution installs
// each row's state after its accepted inputs, [prior; x][n : n+tail], from
// a strided input view, for batches and a single request's own caches.
func TestSpeculativeBatchDefersConv(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		for _, rows := range []int{1, 4} {
			for _, layers := range []int{1, 2, 7} {
				t.Logf("%d rows, %d layers", rows, layers)
				deferConvLayers(t, rows, layers)
			}
		}
	})
}

func deferConvLayers(t *mlxtest.T, rows, layerCount int) {
	mlx.Scoped(func() {
		const tail, n = 3, 4
		starts := []int{5, 9, 2, 7}[:rows]
		accepted := []int{3, 2, 4, 1}[:rows]
		owners := make([][]*RecurrentCache, rows) // [row][layer]
		priors := make([][]*mlx.Array, rows)
		widths := make([]int, layerCount)
		for l := range widths {
			widths[l] = 8 + 16*(l%2)
		}
		cs := make([][]Cache, rows)
		for i := range rows {
			for l, width := range widths {
				owner := NewRecurrentCache(tail, int32(width), 1, 1, 1)
				defer owner.Free()
				b := newKVBatch(0, starts[i])
				h := owner.Get(b, mlx.DTypeBFloat16)
				prior := mlx.AddScalar(mlx.MulScalar(mlx.Arange(0, float64(tail*width), 1, mlx.DTypeFloat32), float32(i+1)), float32(l)+0.5).AsType(mlx.DTypeBFloat16).Reshape(1, tail, width)
				owner.Put(b, []*mlx.Array{prior}, []*mlx.Array{h.DeltaState()})
				mlx.Eval(owner.State()...)
				offsets := make([]int, n-1)
				for j := range offsets {
					offsets[j] = starts[i] + 1 + j
				}
				owner.PrepareSnapshots(offsets)
				owners[i], priors[i], cs[i] = append(owners[i], owner), append(priors[i], prior), append(cs[i], owner)
			}
		}
		layers, err := Batch(cs)
		if err != nil {
			t.Fatal(err)
		}
		tx := NewSpeculativeBatch(layers)
		defer tx.Close()
		seq := make([]int32, rows)
		lens := make([]int32, rows)
		for i := range seq {
			seq[i], lens[i] = int32(starts[i]), n
		}
		b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, rows, n), SeqOffsets: seq, SeqQueryLens: lens}
		xs := make([]*mlx.Array, layerCount)
		for l, width := range widths {
			layer := tx.Layers[l].(Recurrent)
			h := layer.Get(b, mlx.DTypeBFloat16)
			// x is a column view of a wider product, as attention passes it.
			wide := mlx.AddScalar(mlx.Arange(0, float64(rows*n*2*width), 1, mlx.DTypeFloat32), float32(1000*l)).AsType(mlx.DTypeBFloat16).Reshape(rows, n, 2*width)
			xs[l] = wide.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, width))
			if !layer.(ConvDeferrer).DeferConv(b, h.ConvState(), xs[l]) {
				t.Fatal("conv deferral declined")
			}
		}
		selected := make([]int, rows)
		for i := range selected {
			selected[i] = starts[i] + accepted[i]
		}
		tx.Resolve(selected)
		for i := range rows {
			for l, o := range owners[i] {
				window := mlx.Concatenate([]*mlx.Array{priors[i][l], xs[l].Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())}, 1)
				want := window.Slice(mlx.Slice(), mlx.Slice(accepted[i], accepted[i]+tail), mlx.Slice())
				if err := compareRowArrays(o.State()[0], want); err != nil {
					t.Fatalf("layer %d row %d: %v", l, i, err)
				}
				if o.Offset() != selected[i] {
					t.Fatalf("layer %d row %d offset %d, want %d", l, i, o.Offset(), selected[i])
				}
			}
		}
	})
}

// TestConvStateSlicingMatchesKernel checks sliceConvStates against
// selectConvStates for strided inputs and more layers than one launch serves.
func TestConvStateSlicingMatchesKernel(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		mlx.Scoped(func() {
			const rows, tail, n = 3, 3, 5
			offsets := []int32{0, 2, 5}
			var prior, x []*mlx.Array
			for l := range convSelectSlots + 2 {
				width := 8 + 16*(l%2)
				prior = append(prior, mlx.AddScalar(mlx.Arange(0, float64(rows*tail*width), 1, mlx.DTypeFloat32), float32(l)).AsType(mlx.DTypeBFloat16).Reshape(rows, tail, width))
				wide := mlx.AddScalar(mlx.Arange(0, float64(rows*n*2*width), 1, mlx.DTypeFloat32), float32(1000*l)).AsType(mlx.DTypeBFloat16).Reshape(rows, n, 2*width)
				x = append(x, wide.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(width, 2*width)))
			}
			want := selectConvStates(prior, x, offsets)
			if want == nil {
				t.Fatal("selection kernel did not run on Metal")
			}
			got := sliceConvStates(prior, x, offsets)
			for l := range want {
				if err := compareRowArrays(got[l], want[l]); err != nil {
					t.Fatalf("layer %d: %v", l, err)
				}
			}
		})
	})
}
