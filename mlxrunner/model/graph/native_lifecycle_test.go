package graph

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

// These characterize load-bound programs and synchronous failure timing, not
// runner cancellation or deferred device failures.
func TestNativeGraphPreparedInlineDraftLifecycle(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			defer mlx.DefaultStream().Synchronize()
			root, d := nativeLifecycleFixture(t, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			if m.SelfDraft() != nil {
				t.Fatal("draft published before LoadWeights")
			}
			prepareCalls := 0
			prepare := m.calls[d.Preparation.File]
			m.calls[d.Preparation.File] = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				prepareCalls++
				return prepare(in...)
			}
			tensors := map[string]*mlx.Array{"w": nativeLifecycleWeight()}
			if err := m.LoadWeights(tensors); err != nil {
				t.Fatal(err)
			}
			dm := m.SelfDraft()
			if dm == nil || prepareCalls != 1 || m.preparation == nil {
				t.Fatal("successful load did not publish prepared weights and draft exactly once")
			}
			nativeLifecycleArray(t, "prepared", m.prepared["twice_w"], []int{3, 2}, []float32{0.25, 0.5, 0.75, 1, 1.25, 1.5})
			if got := m.functions[d.Preparation.File].CompileTraces(); got != 0 {
				t.Fatalf("raw preparation traces=%d, want 0", got)
			}
			m.functions[d.Preparation.File].Close()
			delete(m.functions, d.Preparation.File)
			m.calls[d.Preparation.File] = func(...*mlx.Array) ([]*mlx.Array, error) {
				return nil, errors.New("preparation must not run after loading")
			}
			// Replace map entries, never mutate the arrays retained by bound plans.
			tensors["w"] = mlx.Zeros(mlx.DTypeBFloat16, 3, 2)
			m.parameters["w"] = tensors["w"]
			m.prepared["twice_w"] = mlx.Zeros(mlx.DTypeBFloat16, 3, 2)

			target, draft := m.NewCaches(), dm.NewCaches()
			defer target[0].Free()
			defer draft[0].Free()
			if target[0] == draft[0] || d.Caches[0].Name != d.Draft.Caches[0].Name {
				t.Fatal("same-name target/draft owners are not independent")
			}
			combined := append(slices.Clone(target), draft...)
			target[0].PrepareSnapshots([]int{1, 3})
			if got := m.PrefillChunkSize(0, 3, combined); got != 3 {
				t.Fatalf("combined prefill split at an interior snapshot: %d", got)
			}
			if got := m.PrefillChunkSize(d.ContextLength-1, 3, combined); got != 1 {
				t.Fatalf("combined prefill ignored model maximum: %d", got)
			}
			var headQueries []int
			head := &m.nativeHead.steps[0].leaf.function
			headCall := head.call
			head.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				if in[0].NumDims() != 3 || in[0].Dim(0) != 1 || in[0].Dim(2) != 2 {
					t.Fatal("head did not receive the whole [1,Q,H] block")
				}
				headQueries = append(headQueries, in[0].Dim(1))
				return headCall(in...)
			}
			var conditioning *mlx.Array
			draftProject := &m.nativeDraft.profiles[0].program.steps[0].leaf.function
			draftCall := draftProject.call
			draftProject.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				if len(in) != 4 || in[3] != conditioning || !slices.Equal(in[3].Dims(), []int{1, in[0].Dim(1), 2}) {
					t.Fatal("draft projection did not receive the supplied [1,Q,H] conditioning")
				}
				return draftCall(in...)
			}
			var targetRef, draftRef nativeLifecycleReference
			targetTokens := []int32{0, 1, 2}
			targetWant, targetHead := targetRef.advance(0, targetTokens, nil)
			hidden, aux := m.Forward(nativeLifecycleBatch(0, targetTokens, nil), cache.Layers(combined))
			nativeLifecycleOutputs(t, "target", hidden, aux, m.Unembed(hidden), 3, targetWant, targetHead)
			targetRef.check(t, "target", target[0])
			if draft[0].Offset() != 0 || len(draft[0].State()) != 0 {
				t.Fatal("target Forward touched the appended draft owner")
			}
			snapshots := target[0].TakeSnapshots()
			if len(snapshots) != 2 || snapshots[0] == nil || snapshots[1] == nil {
				t.Fatal("target did not capture interior/end verification snapshots")
			}
			for _, snapshot := range snapshots {
				defer snapshot.Close()
			}

			draftTokens := []int32{2, 0, 1}
			conditioning = hidden
			draftWant, draftHead := draftRef.advance(0, draftTokens, targetWant)
			dh, da := dm.Forward(nativeLifecycleBatch(0, draftTokens, conditioning), cache.Layers(target), cache.Layers(draft))
			nativeLifecycleOutputs(t, "draft", dh, da, dm.Unembed(dh), 3, draftWant, draftHead)
			draftRef.check(t, "draft", draft[0])
			targetRef.check(t, "target after draft", target[0])

			if !target[0].Restore(snapshots[0], 1) {
				t.Fatal("target interior restore failed")
			}
			targetRef.keys, targetRef.values = slices.Clone(targetRef.keys[:2]), slices.Clone(targetRef.values[:2])
			targetRef.check(t, "restored target", target[0])
			draftRef.check(t, "draft unchanged by target restore", draft[0])
			targetWant, targetHead = targetRef.advance(1, []int32{2}, nil)
			hidden, aux = m.Forward(nativeLifecycleBatch(1, []int32{2}, nil), cache.Layers(target))
			nativeLifecycleOutputs(t, "target retry", hidden, aux, m.Unembed(hidden), 1, targetWant, targetHead)
			targetRef.check(t, "target retry", target[0])
			draftRef.check(t, "draft unchanged by target retry", draft[0])

			conditioning = hidden
			draftWant, draftHead = draftRef.advance(3, []int32{0}, targetWant)
			dh, da = dm.Forward(nativeLifecycleBatch(3, []int32{0}, conditioning), cache.Layers(target), cache.Layers(draft))
			nativeLifecycleOutputs(t, "draft continuation", dh, da, dm.Unembed(dh), 1, draftWant, draftHead)
			draftRef.check(t, "draft continuation", draft[0])
			targetRef.check(t, "target unchanged by draft continuation", target[0])

			// A different conditioning block and owner must change every draft row.
			other := dm.NewCaches()
			defer other[0].Free()
			changed := []float32{0.5, 0.25, 1, 0.75, 1.5, 1.25}
			conditioning = mlx.FromValues(changed, 1, 3, 2).AsType(mlx.DTypeBFloat16)
			var otherRef nativeLifecycleReference
			otherWant, otherHead := otherRef.advance(0, draftTokens, changed)
			dh, da = dm.Forward(nativeLifecycleBatch(0, draftTokens, conditioning), cache.Layers(target), cache.Layers(other))
			nativeLifecycleOutputs(t, "changed conditioning", dh, da, dm.Unembed(dh), 3, otherWant, otherHead)
			otherRef.check(t, "new draft owner", other[0])
			draftRef.check(t, "old draft owner", draft[0])
			if !slices.Equal(headQueries, []int{3, 3, 1, 1, 3}) || prepareCalls != 1 {
				t.Fatalf("head blocks=%v, preparation calls=%d", headQueries, prepareCalls)
			}
			for name, want := range map[string]int{"v6-project.mlxfn": 0, "v6-draft-project.mlxfn": 0, "v6-post.mlxfn": 0, "v6-scale.mlxfn": 1, "v6-head.mlxfn": 2} {
				if got := m.functions[name].CompileTraces(); got != want {
					t.Fatalf("shared %s traces=%d, want %d", name, got, want)
				}
			}
		})
	})
}

func TestNativeGraphLateFailureRestoreRetry(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			defer mlx.DefaultStream().Synchronize()
			root, _ := nativeLifecycleFixture(t, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			if err := m.LoadWeights(map[string]*mlx.Array{"w": nativeLifecycleWeight()}); err != nil {
				t.Fatal(err)
			}
			owners := m.NewCaches()
			defer owners[0].Free()
			var reference nativeLifecycleReference
			want, logits := reference.advance(0, []int32{0, 1, 2}, nil)
			h, a := m.Forward(nativeLifecycleBatch(0, []int32{0, 1, 2}, nil), cache.Layers(owners))
			nativeLifecycleOutputs(t, "warm", h, a, m.Unembed(h), 3, want, logits)
			reference.check(t, "warm", owners[0])
			snapshot := owners[0].Snapshot(0)
			if snapshot == nil {
				t.Fatal("missing pre-failure snapshot")
			}
			defer snapshot.Close()

			program := m.nativeTarget.profiles[0].program
			project, effect := program.steps[0].leaf.function.call, program.steps[1].effect
			projectCalls, effectCalls := 0, 0
			program.steps[0].leaf.function.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				projectCalls++
				return project(in...)
			}
			program.steps[1].effect = func(ctx *boundContext, in []*mlx.Array) ([]*mlx.Array, error) {
				effectCalls++
				return effect(ctx, in)
			}
			for _, control := range []struct {
				name, reason string
				position     int
				queries      []int32
				owners       []cache.Cache
			}{
				{"owner count", "native cache count mismatch", 3, []int32{1}, nil},
				{"owner kind", "native cache owner/offset mismatch", 3, []int32{1}, []cache.Cache{&cache.GraphCache{}}},
				{"nil owner", "native cache owner/offset mismatch", 3, []int32{1}, []cache.Cache{(*cache.KVCache)(nil)}},
				{"offset", "native cache owner/offset mismatch", 2, []int32{1}, owners},
				{"missing query metadata", "native query length mismatch", 3, nil, owners},
				{"wrong query metadata", "native query length mismatch", 3, []int32{2}, owners},
			} {
				b := nativeLifecycleBatch(control.position, []int32{1}, nil)
				b.SeqQueryLens = control.queries
				nativeLifecyclePanic(t, control.reason, func() { m.Forward(b, cache.Layers(control.owners)) })
				if projectCalls != 0 || effectCalls != 0 {
					t.Fatalf("%s reached numerical/effect execution", control.name)
				}
				reference.check(t, control.name, owners[0])
			}

			post := &program.steps[2].leaf.function
			postCall := post.call
			injected := errors.New("injected synchronous post-update failure")
			postCalls := 0
			post.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				postCalls++
				if owners[0].Offset() != 4 || effectCalls != 1 {
					t.Fatal("late failure did not follow the real owner Update")
				}
				if _, err := postCall(in...); err != nil {
					return nil, err
				}
				return nil, injected
			}
			nativeLifecyclePanic(t, injected.Error(), func() {
				m.Forward(nativeLifecycleBatch(3, []int32{1}, nil), cache.Layers(owners))
			})
			failedReference := nativeLifecycleReference{keys: slices.Clone(reference.keys), values: slices.Clone(reference.values)}
			failedReference.advance(3, []int32{1}, nil)
			failedReference.check(t, "advanced after synchronous failure", owners[0])
			if postCalls != 1 || projectCalls != 1 || effectCalls != 1 {
				t.Fatalf("failure calls project/effect/post=%d/%d/%d", projectCalls, effectCalls, postCalls)
			}
			post.call = postCall
			if !owners[0].Restore(snapshot, 3) {
				t.Fatal("explicit restore after late failure failed")
			}
			reference.check(t, "restored after late failure", owners[0])
			want, logits = reference.advance(3, []int32{1}, nil)
			h, a = m.Forward(nativeLifecycleBatch(3, []int32{1}, nil), cache.Layers(owners))
			nativeLifecycleOutputs(t, "retry", h, a, m.Unembed(h), 1, want, logits)
			reference.check(t, "retry", owners[0])
			if projectCalls != 2 || effectCalls != 2 || postCalls != 1 {
				t.Fatal("retry did not execute exactly one new update with the original post callable")
			}
		})
	})
}

func TestNativeGraphLoadBindingFailureCleanup(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			defer mlx.DefaultStream().Synchronize()
			root, d := nativeLifecycleFixture(t, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			prepareCalls := 0
			prepare := m.calls[d.Preparation.File]
			m.calls[d.Preparation.File] = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				prepareCalls++
				return prepare(in...)
			}
			missing := d.Head.Program.Steps[0].Call.File
			head := m.calls[missing]
			delete(m.calls, missing)
			tensors := map[string]*mlx.Array{"w": nativeLifecycleWeight()}
			err := m.LoadWeights(tensors)
			if err == nil || !strings.Contains(err.Error(), "bind head") || !strings.Contains(err.Error(), "missing graph function") {
				t.Fatalf("LoadWeights missing retained callable: %v", err)
			}
			if prepareCalls != 1 || m.loaded || m.nativeTarget != nil || m.nativeDraft != nil || m.nativeHead != nil || m.preparation != nil || m.prepared != nil || len(m.parameters) != 0 || len(m.Weights) != 0 || m.SelfDraft() != nil {
				t.Fatal("failed binding published loaded plans, weights, preparation scope, or draft")
			}
			nativeLifecyclePanic(t, "native graph weights are not loaded", func() { m.Unembed(nil) })
			m.calls[missing] = head
			if err := m.LoadWeights(tensors); err != nil {
				t.Fatalf("LoadWeights retry: %v", err)
			}
			if prepareCalls != 2 || m.SelfDraft() == nil || m.preparation == nil {
				t.Fatal("retry did not rebuild and publish the prepared scope and draft")
			}
			if got := m.functions[d.Preparation.File].CompileTraces(); got != 0 {
				t.Fatalf("raw preparation traces after retry=%d", got)
			}
			owners := m.NewCaches()
			defer owners[0].Free()
			var reference nativeLifecycleReference
			want, logits := reference.advance(0, []int32{2}, nil)
			h, a := m.Forward(nativeLifecycleBatch(0, []int32{2}, nil), cache.Layers(owners))
			nativeLifecycleOutputs(t, "load retry", h, a, m.Unembed(h), 1, want, logits)
			reference.check(t, "load retry", owners[0])
		})
	})
}

func nativeLifecycleFixture(t *mlxtest.T, dir string) (*model.Root, contract.Descriptor) {
	t.Helper()
	root, d := nativeModelFixture(t, dir)
	export := func(name string, outputs int, fn mlx.CompileFunc, args ...*mlx.Array) contract.Function {
		path := filepath.Join(dir, name)
		if err := mlx.ExportShapeless(path, fn, args...); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		layer := addFixtureLayer(t, root, name, data, "application/vnd.ollama.image.graph")
		return contract.Function{File: name, SHA256: strings.TrimPrefix(layer.Digest, "sha256:"), Shapeless: true, Compile: "raw", InputCount: len(args), OutputCount: outputs}
	}
	weight := mlx.Zeros(mlx.DTypeBFloat16, 3, 2)
	prepare := export("v6-prepare.mlxfn", 1, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{mlx.MulScalar(in[0], 2)}
	}, weight)
	d.Preparation = &contract.Preparation{File: prepare.File, SHA256: prepare.SHA256, Inputs: []contract.Port{{Role: "weight", Name: "w"}}, Outputs: []contract.Tensor{{Name: "twice_w", Shape: []int{3, 2}, DType: "BF16"}}}
	d.Forward[0].Inputs[2] = contract.Port{Role: "prepared", Name: "twice_w"}
	d.Head.Inputs[1] = contract.Port{Role: "prepared", Name: "twice_w"}
	clone := func(source contract.Descriptor) contract.Descriptor {
		data, err := json.Marshal(source)
		if err != nil {
			t.Fatal(err)
		}
		var result contract.Descriptor
		if err := json.Unmarshal(data, &result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	// Verification has the same complete program for regular KV owners.
	d.Verify = clone(d).Forward
	dd := clone(d)
	project := export("v6-draft-project.mlxfn", 3, func(in ...*mlx.Array) []*mlx.Array {
		x := in[2].TakeAxis(in[0], 0).Add(in[3])
		k := x.Add(in[1].AsType(mlx.DTypeBFloat16).Reshape(1, 1, 1)).ExpandDims(1)
		return []*mlx.Array{x, k, mlx.MulScalar(k, 2)}
	}, mlx.Zeros(mlx.DTypeInt32, 1, 3), mlx.Zeros(mlx.DTypeInt32, 1), weight, mlx.Zeros(mlx.DTypeBFloat16, 1, 3, 2))
	p := &dd.Forward[0]
	p.Inputs = append(p.Inputs, contract.Port{Role: "conditioning", Name: "hidden"})
	p.Program.Steps[0].Inputs, p.Program.Steps[0].Call = []int{0, 1, 2, 3}, &project
	for i := 1; i < len(p.Program.Steps); i++ {
		for j := range p.Program.Steps[i].Inputs {
			p.Program.Steps[i].Inputs[j]++
		}
	}
	p.Program.Outputs[0]++
	d.Draft = &contract.Draft{Method: "mtp", Conditioning: "normalized_hidden", States: dd.States, Caches: dd.Caches, Forward: dd.Forward}
	data, err := contract.Encode(d)
	if err != nil {
		t.Fatalf("prepared/draft fixture admission: %v", err)
	}
	root.Manifest.Layers = slices.DeleteFunc(root.Manifest.Layers, func(layer manifest.Layer) bool { return layer.Name == "graph.json" })
	addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
	return root, d
}

func nativeLifecycleNew(t *mlxtest.T, root *model.Root) *Model {
	t.Helper()
	loaded, err := model.New(root)
	if err != nil {
		t.Fatalf("ordinary model.New: %v", err)
	}
	m, ok := loaded.(*Model)
	if !ok {
		t.Fatal("ordinary constructor did not return graph model")
	}
	return m
}

func nativeLifecycleWeight() *mlx.Array {
	return mlx.FromValues([]float32{0.125, 0.25, 0.375, 0.5, 0.625, 0.75}, 3, 2).AsType(mlx.DTypeBFloat16)
}

func nativeLifecycleBatch(position int, tokens []int32, hidden *mlx.Array) *batch.Batch {
	return &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, len(tokens)), SeqOffsets: []int32{int32(position)}, SeqQueryLens: []int32{int32(len(tokens))}, Hidden: hidden}
}

// The oracle uses host arithmetic only, independently of the exported functions.
// Round each BF16 point, including the final FP32-accumulated head result.
type nativeLifecycleReference struct {
	keys, values []float32
}

func nativeLifecycleBF16(value float32) float32 {
	bits := math.Float32bits(value)
	return math.Float32frombits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

func (r *nativeLifecycleReference) advance(position int, tokens []int32, conditioning []float32) (hidden, logits []float32) {
	projected := make([]float32, len(tokens)*2)
	for row, token := range tokens {
		for col := range 2 {
			i := row*2 + col
			x := float32(2*int(token)+col+1) / 4
			if conditioning != nil {
				x = nativeLifecycleBF16(x + conditioning[i])
			}
			projected[i] = x
			k := nativeLifecycleBF16(x + nativeLifecycleBF16(float32(position)))
			r.keys = append(r.keys, k)
			r.values = append(r.values, nativeLifecycleBF16(2*k))
		}
	}
	for row := range tokens {
		var h [2]float32
		for col := range 2 {
			x := nativeLifecycleBF16(projected[row*2+col] + r.keys[col])
			h[col] = nativeLifecycleBF16(2 * nativeLifecycleBF16(x+r.values[len(r.values)-2+col]))
		}
		hidden = append(hidden, h[:]...)
		for word := range 3 {
			logits = append(logits, nativeLifecycleBF16(h[0]*float32(2*word+1)/4+h[1]*float32(2*word+2)/4))
		}
	}
	return hidden, logits
}

func nativeLifecycleArray(t *mlxtest.T, name string, got *mlx.Array, shape []int, want []float32) {
	t.Helper()
	count := 1
	for _, size := range shape {
		count *= size
	}
	if count != len(want) {
		t.Fatalf("%s oracle count=%d, shape product=%d", name, len(want), count)
	}
	if got == nil || got.DType() != mlx.DTypeBFloat16 || !slices.Equal(got.Dims(), shape) {
		t.Fatalf("%s shape/dtype differs", name)
	}
	values := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false).Floats()
	if !slices.Equal(values, want) {
		t.Fatalf("%s complete values=%v, want %v", name, values, want)
	}
}

func nativeLifecycleOutputs(t *mlxtest.T, name string, hidden, aux, logits *mlx.Array, query int, wantHidden, wantLogits []float32) {
	t.Helper()
	nativeLifecycleArray(t, name+" hidden", hidden, []int{1, query, 2}, wantHidden)
	nativeLifecycleArray(t, name+" aux", aux, []int{1, query, 2}, wantHidden)
	nativeLifecycleArray(t, name+" head", logits, []int{1, query, 3}, wantLogits)
}

func (r *nativeLifecycleReference) check(t *mlxtest.T, name string, owner cache.Cache) {
	t.Helper()
	if _, ok := owner.(*cache.KVCache); !ok || owner.Offset() != len(r.keys)/2 {
		t.Fatalf("%s owner kind/offset differs", name)
	}
	state := owner.State()
	if len(state) != 2 {
		t.Fatalf("%s missing KV state", name)
	}
	nativeLifecycleArray(t, name+" K", state[0], []int{1, 1, owner.Offset(), 2}, r.keys)
	nativeLifecycleArray(t, name+" V", state[1], []int{1, 1, owner.Offset(), 2}, r.values)
}

func nativeLifecyclePanic(t *mlxtest.T, reason string, fn func()) {
	t.Helper()
	defer func() {
		value := recover()
		if value == nil || !strings.Contains(fmt.Sprint(value), reason) {
			t.Fatalf("panic=%v, want %q", value, reason)
		}
	}()
	fn()
}
