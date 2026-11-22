package graph

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

// Synthetic archived arithmetic tests the ordinary model/cache lifecycle, not
// a native architecture's convolution or gated-delta numerical equivalence.
func TestNativeRecurrentModelSnapshotContinuation(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			defer mlx.DefaultStream().Synchronize()
			root, d := nativeRecurrentModelFixture(t, dir)
			loaded, err := model.New(root)
			if err != nil {
				t.Fatalf("ordinary recurrent model.New: %v", err)
			}
			m := loaded.(*Model)
			defer m.Close()
			if err := m.LoadWeights(map[string]*mlx.Array{"w": nativeLifecycleWeight()}); err != nil {
				t.Fatal(err)
			}
			if m.MaxContextLength() != 8 || d.ContextLength != 8 {
				t.Fatal("fixture context differs (this is a test bound, not a serving limit)")
			}
			newOwner := func() *cache.RecurrentCache {
				t.Helper()
				owners := m.NewCaches()
				if len(owners) != 1 {
					t.Fatal("ordinary cache factory did not create one owner")
				}
				owner, ok := owners[0].(*cache.RecurrentCache)
				if !ok {
					t.Fatal("ordinary cache factory did not create a concrete RecurrentCache")
				}
				return owner
			}
			observation := &nativeRecurrentModelObservation{}
			unobserve := observation.install(t, m)
			run := func(name string, owner *cache.RecurrentCache, ref *nativeRecurrentModelReference, tokens []int32, wantEvents []string) []nativeRecurrentModelReference {
				t.Helper()
				position := ref.offset
				splits := owner.SnapshotSplits(len(tokens))
				observation.owner, observation.position, observation.query = owner, position, len(tokens)
				observation.boundaries = len(splits) + 1
				observation.events = nil
				observation.views, observation.copies, observation.joins = 0, 0, 0
				want, logits, boundaries := ref.advance(tokens)
				mlx.Scoped(func() {
					hidden, aux := m.Forward(nativeLifecycleBatch(position, tokens, nil), cache.Layers([]cache.Cache{owner}))
					if owner.Offset() != position+len(tokens) {
						t.Fatalf("%s: Put did not advance exactly once before Forward returned", name)
					}
					if wantEvents != nil {
						if !slices.Equal(observation.events, wantEvents) {
							t.Fatalf("%s calls=%v, want %v", name, observation.events, wantEvents)
						}
						copies := 0
						if len(tokens) > 1 {
							copies = len(splits) + 1
						}
						joins := 0
						if len(splits) > 0 && (len(splits) != len(tokens)-1 || len(tokens) > 3) {
							joins = 1
						}
						if observation.views != len(splits)+1 || observation.copies != copies || observation.joins != joins {
							t.Fatalf("%s structural views/copies/Y joins=%d/%d/%d, want %d/%d/%d", name, observation.views, observation.copies, observation.joins, len(splits)+1, copies, joins)
						}
					}
					nativeLifecycleOutputs(t, name, hidden, aux, m.Unembed(hidden), len(tokens), want, logits)
					ref.check(t, name, owner)
				})
				observation.concat, observation.projection = nil, nil
				return boundaries
			}
			take := func(owner *cache.RecurrentCache, offsets []int, refs []nativeRecurrentModelReference) []cache.Snapshot {
				t.Helper()
				snapshots := owner.TakeSnapshots()
				if len(snapshots) != len(offsets) {
					t.Fatalf("snapshot count=%d, want %d", len(snapshots), len(offsets))
				}
				for i, snapshot := range snapshots {
					if snapshot == nil {
						t.Fatalf("missing snapshot at %d", offsets[i])
					}
					probe := newOwner()
					if !probe.Restore(snapshot, offsets[i]) {
						t.Fatalf("cannot restore snapshot at %d", offsets[i])
					}
					refs[i].check(t, fmt.Sprintf("snapshot %d", offsets[i]), probe)
					probe.Free()
				}
				return snapshots
			}

			source := newOwner()
			defer source.Free()
			var sourceRef nativeRecurrentModelReference
			source.PrepareSnapshots([]int{1, 3})
			if got := m.PrefillChunkSize(0, 3, []cache.Cache{source}); got != 3 {
				t.Fatalf("interior recurrent snapshot split the ordinary Forward: %d", got)
			}
			boundaries := run("sparse Q3", source, &sourceRef, []int32{0, 1, 2}, []string{"before", "conv", "short-1", "short-2", "after", "residual"})
			snapshots := take(source, []int{1, 3}, []nativeRecurrentModelReference{boundaries[0], boundaries[2]})
			for _, snapshot := range snapshots {
				defer snapshot.Close()
			}
			run("source Q1", source, &sourceRef, []int32{1}, []string{"before", "conv", "short-1", "after", "residual"})
			source.Free()

			// Both snapshots outlive the source owner and every Forward scope.
			branch, other := newOwner(), newOwner()
			defer branch.Free()
			defer other.Free()
			for _, owner := range []*cache.RecurrentCache{branch, other} {
				if !owner.Restore(snapshots[0], 1) {
					t.Fatal("retained sparse interior snapshot did not restore into a new owner")
				}
				boundaries[0].check(t, "retained interior", owner)
			}
			branchRef, otherRef := boundaries[0], boundaries[0]
			run("divergent Q1", branch, &branchRef, []int32{2}, []string{"before", "conv", "short-1", "after", "residual"})
			otherRef.check(t, "other owner unchanged", other)
			run("alternate Q1", other, &otherRef, []int32{1}, []string{"before", "conv", "short-1", "after", "residual"})
			branchRef.check(t, "first branch unchanged", branch)
			if branchRef.delta == otherRef.delta || branchRef.conv == otherRef.conv {
				t.Fatal("divergent tokens did not discriminate complete recurrent state")
			}

			if !branch.Restore(snapshots[0], 1) {
				t.Fatal("retained snapshot changed after divergent writes")
			}
			branchRef = boundaries[0]
			branchRef.check(t, "interior reused", branch)
			branch.PrepareSnapshots([]int{2, 3, 4})
			dense := run("dense short Q3", branch, &branchRef, []int32{2, 0, 1}, []string{"before", "conv", "capture-3", "after", "residual"})
			for _, snapshot := range take(branch, []int{2, 3, 4}, dense) {
				snapshot.Close()
			}
			run("unscheduled short Q3", branch, &branchRef, []int32{1, 0, 2}, []string{"before", "conv", "short-3", "after", "residual"})
			if len(branch.TakeSnapshots()) != 0 {
				t.Fatal("drained schedule was reused by the next Forward")
			}

			// Leave the final phase entirely on imported leaves and native array ops.
			unobserve()
			for _, capture := range []bool{true, false} {
				owner := newOwner()
				var ref nativeRecurrentModelReference
				if capture {
					owner.PrepareSnapshots([]int{1, 2, 3, 4, 5})
				}
				rows := run(fmt.Sprintf("long Q5 capture=%t", capture), owner, &ref, []int32{2, 1, 0, 1, 2}, nil)
				if capture {
					for _, snapshot := range take(owner, []int{1, 2, 3, 4, 5}, rows) {
						snapshot.Close()
					}
				}
				owner.Free()
			}
			if !other.Restore(snapshots[1], 3) {
				t.Fatal("retained final snapshot did not survive unrelated new owners")
			}
			boundaries[2].check(t, "retained final", other)
		})
	})
}

type nativeRecurrentModelObservation struct {
	owner                       *cache.RecurrentCache
	position, query, boundaries int
	views, copies, joins        int
	events                      []string
	concat, projection          *mlx.Array
}

func (o *nativeRecurrentModelObservation) install(t *mlxtest.T, m *Model) func() {
	t.Helper()
	program := m.nativeTarget.profiles[0].program
	var undo []func()
	observe := func(f *boundFunction) {
		call := f.call
		name := strings.TrimSuffix(strings.TrimPrefix(f.name, "recurrent-"), ".mlxfn")
		undo = append(undo, func() { f.call = call })
		f.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
			o.events = append(o.events, name)
			wantOffset := o.position
			if name == "residual" {
				wantOffset += o.query
				if in[0] != o.projection {
					t.Fatal("residual did not receive recurrent_write's identity projection")
				}
			}
			if o.owner.Offset() != wantOffset {
				t.Fatalf("%s owner offset=%d, want %d", name, o.owner.Offset(), wantOffset)
			}
			if name == "conv" {
				state := o.owner.State()
				if state[0] == nil || state[1] == nil || in[1] != state[0] || in[0].Dim(1) != o.query {
					t.Fatal("whole convolution did not follow the real Get")
				}
				if in[2].DType() != mlx.DTypeInt32 || !slices.Equal(in[2].Dims(), []int{2}) {
					t.Fatal("convolution did not receive the declared token shape port")
				}
			}
			if strings.HasPrefix(name, "short-") || strings.HasPrefix(name, "capture-") || name == "prepare" {
				if o.views != o.boundaries || (o.query > 1 && o.copies != o.boundaries) {
					t.Fatal("delta work started before every conv boundary was constructed")
				}
			}
			out, err := call(in...)
			if err == nil {
				switch name {
				case "conv":
					o.concat = out[1]
				case "after":
					o.projection = out[0]
					if o.owner.Offset() != o.position {
						t.Fatal("Put preceded completed projection")
					}
				}
			}
			return out, err
		}
	}
	for i := range program.steps {
		s := &program.steps[i]
		if s.leaf.function.call != nil {
			observe(&s.leaf.function)
		}
		if r := s.recurrent; r != nil {
			for i := range r.short {
				observe(&r.short[i])
				observe(&r.capture[i])
			}
			observe(&r.prepare)
			observe(&r.row)
			for i := range r.long {
				observe(&r.long[i].call)
			}
			ops := r.owner.ops
			undo = append(undo, func() { r.owner.ops = ops })
			r.owner.ops.slice = func(a *mlx.Array, first, last int) *mlx.Array {
				if a == o.concat {
					o.views++
				}
				return ops.slice(a, first, last)
			}
			r.owner.ops.contiguous = func(a *mlx.Array) *mlx.Array {
				o.copies++
				return ops.contiguous(a)
			}
			r.owner.ops.concatenate = func(as []*mlx.Array) *mlx.Array {
				o.joins++
				for _, a := range as {
					if a.NumDims() != 4 || a.Dim(2) != 1 || a.Dim(3) != 2 {
						t.Fatal("recurrent compositor packed delta state instead of joining Y")
					}
				}
				return ops.concatenate(as)
			}
		}
	}
	return func() {
		for _, restore := range undo {
			restore()
		}
	}
}

func nativeRecurrentModelFixture(t *mlxtest.T, dir string) (*model.Root, contract.Descriptor) {
	t.Helper()
	root, d := nativeModelFixture(t, dir)
	d.ContextLength = 8
	d.States = []contract.State{
		{Tensor: contract.Tensor{Name: "conv", DType: "BF16", Shape: []int{1, 2, 2}}, Init: "zero"},
		{Tensor: contract.Tensor{Name: "delta", DType: "F32", Shape: []int{1, 1, 2, 1}}, Init: "zero"},
	}
	d.Caches = []contract.Cache{{Name: "recurrent", Kind: "recurrent", Conv: "conv", Recurrent: "delta"}}
	export := func(name string, shapeless bool, outputs int, fn mlx.CompileFunc, args ...*mlx.Array) contract.Function {
		name = "recurrent-" + name + ".mlxfn"
		path := filepath.Join(dir, name)
		write := mlx.Export
		if shapeless {
			write = mlx.ExportShapeless
		}
		if err := write(path, fn, args...); err != nil {
			t.Fatalf("export %s: %v", name, err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		layer := addFixtureLayer(t, root, name, data, "application/vnd.ollama.image.graph")
		return contract.Function{File: name, SHA256: strings.TrimPrefix(layer.Digest, "sha256:"), Shapeless: shapeless, Compile: "raw", InputCount: len(args), OutputCount: outputs}
	}
	seq := func(n int) *mlx.Array { return mlx.Zeros(mlx.DTypeBFloat16, 1, n, 2) }
	delta, gate := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 1), mlx.Zeros(mlx.DTypeFloat32, 1)
	before := export("before", true, 4, func(in ...*mlx.Array) []*mlx.Array {
		x := in[2].TakeAxis(in[0], 0).Add(mlx.MulScalar(in[1].AsType(mlx.DTypeBFloat16), 0.125).Reshape(1, 1, 1))
		return []*mlx.Array{x, x, mlx.FromValues([]float32{0.125}, 1), mlx.FromValues([]float32{0.25}, 1)}
	}, mlx.Zeros(mlx.DTypeInt32, 1, 3), mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeBFloat16, 3, 2))
	conv := export("conv", true, 2, func(in ...*mlx.Array) []*mlx.Array {
		last := in[1].TakeAxis(mlx.FromValues([]int32{-1}, 1), 1)
		length := in[2].TakeAxis(mlx.FromValues([]int32{1}, 1), 0).AsType(mlx.DTypeBFloat16).Reshape(1, 1, 1)
		activated := in[0].Add(last).Add(mlx.MulScalar(length, 0.125))
		return []*mlx.Array{activated, mlx.Concatenate([]*mlx.Array{in[1], in[0]}, 1)}
	}, seq(3), seq(2), mlx.FromValues([]int32{1, 3}, 2))
	whole := func(capture int) mlx.CompileFunc {
		return func(in ...*mlx.Array) []*mlx.Array {
			increments := in[0].AsType(mlx.DTypeFloat32).Add(in[1].AsType(mlx.DTypeFloat32)).Add(in[2]).Add(in[3])
			states := increments.Cumsum(1, false, true).Add(in[4].Reshape(1, 1, 2))
			end := states.TakeAxis(mlx.FromValues([]int32{-1}, 1), 1).Reshape(1, 1, 2, 1)
			out := []*mlx.Array{states.Reshape(1, -1, 1, 2).AsType(mlx.DTypeBFloat16), end}
			for row := range capture - 1 {
				out = append(out, states.Slice(mlx.Slice(), mlx.Slice(row, row+1), mlx.Slice()).Reshape(1, 1, 2, 1))
			}
			return out
		}
	}
	r := &contract.Recurrent{Cache: "recurrent"}
	for q := 1; q <= 3; q++ {
		short := export(fmt.Sprintf("short-%d", q), false, 2, whole(0), seq(q), seq(q), gate, gate, delta)
		r.Short = append(r.Short, short)
		capture := short
		if q > 1 {
			capture = export(fmt.Sprintf("capture-%d", q), false, q+1, whole(q), seq(q), seq(q), gate, gate, delta)
		}
		r.Capture = append(r.Capture, capture)
	}
	r.Prepare = export("prepare", true, 5, func(in ...*mlx.Array) []*mlx.Array {
		q, k := in[0].AsType(mlx.DTypeFloat32), in[1].AsType(mlx.DTypeFloat32)
		zero := mlx.MulScalar(q, 0)
		return []*mlx.Array{q, k, zero.Add(in[2]), zero.Add(in[3]), zero}
	}, seq(4), seq(4), gate, gate, delta)
	lower := func(in ...*mlx.Array) []*mlx.Array {
		increments := in[0].Add(in[1]).Add(in[2]).Add(in[3]).Add(in[4])
		states := increments.Cumsum(1, false, true).Add(in[5].Reshape(1, 1, 2))
		return []*mlx.Array{states.Reshape(1, -1, 1, 2).AsType(mlx.DTypeBFloat16), states.TakeAxis(mlx.FromValues([]int32{-1}, 1), 1).Reshape(1, 1, 2, 1)}
	}
	row, long := seq(1).AsType(mlx.DTypeFloat32), seq(4).AsType(mlx.DTypeFloat32)
	r.Row = export("row", false, 2, lower, row, row, row, row, row, delta)
	r.Long = []contract.RecurrentCase{{Min: 4, Max: 8, Call: export("long", true, 2, lower, long, long, long, long, long, delta)}}
	after := export("after", true, 1, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{mlx.MulScalar(in[0].Squeeze(2), 0.5)}
	}, mlx.Zeros(mlx.DTypeBFloat16, 1, 3, 1, 2))
	residual := export("residual", true, 1, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[0].Add(in[1])}
	}, seq(3), seq(3))
	d.Forward = []contract.Profile{{
		QueryLength: 3, MinQueryLength: 1, MaxQueryLength: 8,
		Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}, {Role: "weight", Name: "w"}, {Role: "shape", Name: "tokens"}},
		Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		Program: &contract.Program{Steps: []contract.Step{
			{Inputs: []int{0, 1, 2}, Call: &before},                                                    // 4: x, 5: BA, 6: bias, 7: decay.
			{Inputs: []int{4}, Effect: &contract.Effect{Kind: "recurrent_read", Cache: "recurrent"}},   // 8: conv, 9: delta.
			{Inputs: []int{4, 8, 3}, Call: &conv},                                                      // 10: activated, 11: concat.
			{Inputs: []int{11, 10, 5, 6, 7, 9}, Recurrent: r},                                          // 12: Y.
			{Inputs: []int{12}, Call: &after},                                                          // 13: projection.
			{Inputs: []int{13}, Effect: &contract.Effect{Kind: "recurrent_write", Cache: "recurrent"}}, // 14: identity.
			{Inputs: []int{14, 4}, Call: &residual},                                                    // 15: hidden.
		}, Outputs: []int{15}},
	}}
	d.Head.MaxQueryLength = d.ContextLength
	data, err := contract.Encode(d)
	if err != nil {
		t.Fatalf("recurrent fixture admission: %v", err)
	}
	root.Manifest.Layers = slices.DeleteFunc(root.Manifest.Layers, func(layer manifest.Layer) bool { return layer.Name == "graph.json" })
	addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
	return root, d
}

type nativeRecurrentModelReference struct {
	offset int
	conv   [4]float32
	delta  [2]float32
}

// Host-only expected values preserve the whole-call convolution's prior tail.
func (r *nativeRecurrentModelReference) advance(tokens []int32) (hidden, logits []float32, boundaries []nativeRecurrentModelReference) {
	prior, position := r.conv, r.offset
	for _, token := range tokens {
		var x, h [2]float32
		for col := range 2 {
			x[col] = nativeLifecycleBF16(float32(2*int(token)+col+1)/8 + float32(position)/8)
			a := nativeLifecycleBF16(nativeLifecycleBF16(x[col]+prior[2+col]) + float32(len(tokens))/8)
			r.delta[col] += a + x[col] + 0.125 + 0.25
			h[col] = nativeLifecycleBF16(nativeLifecycleBF16(nativeLifecycleBF16(r.delta[col])*0.5) + x[col])
		}
		r.conv = [4]float32{r.conv[2], r.conv[3], x[0], x[1]}
		r.offset++
		boundaries = append(boundaries, *r)
		hidden = append(hidden, h[:]...)
		for word := range 3 {
			logits = append(logits, nativeLifecycleBF16(h[0]*float32(2*word+1)/8+h[1]*float32(2*word+2)/8))
		}
	}
	return hidden, logits, boundaries
}

func (r nativeRecurrentModelReference) check(t *mlxtest.T, name string, owner *cache.RecurrentCache) {
	t.Helper()
	if owner.Offset() != r.offset {
		t.Fatalf("%s offset=%d, want %d", name, owner.Offset(), r.offset)
	}
	state := owner.State()
	if len(state) < 2 {
		t.Fatalf("%s missing recurrent state", name)
	}
	nativeLifecycleArray(t, name+" conv", state[0], []int{1, 2, 2}, r.conv[:])
	if state[1] == nil || state[1].DType() != mlx.DTypeFloat32 || !slices.Equal(state[1].Dims(), []int{1, 1, 2, 1}) {
		t.Fatalf("%s delta shape/dtype differs", name)
	}
	if values := mlx.Contiguous(state[1], false).Floats(); !slices.Equal(values, r.delta[:]) {
		t.Fatalf("%s complete delta=%v, want %v", name, values, r.delta)
	}
}
