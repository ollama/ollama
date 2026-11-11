package cache

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	contract "github.com/ollama/ollama/model/graph"
)

func TestGraphCacheBindingsNative(t *testing.T) {
	d := graphBindingDescriptor(t)
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("native MLX is required: %v", err)
	}
	library, err := mlx.LoadedLibraryPath()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded MLX library: %s", library)

	for _, mode := range []string{"raw", "compiled"} {
		t.Run(mode, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "update.mlxfn")
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					bindings, err := NewGraphBindings(d)
					if err != nil {
						t.Fatalf("NewGraphBindings: %v", err)
					}
					caches := bindings.NewCaches()
					defer func() {
						for _, c := range caches {
							if c != nil {
								c.Free()
							}
						}
					}()
					if len(caches) != 1 {
						t.Fatalf("cache count = %d, want 1", len(caches))
					}
					c, ok := caches[0].(*KVCache)
					if !ok {
						t.Fatalf("cache type = %T, want *KVCache", caches[0])
					}
					reference := NewKVCache()
					defer reference.Free()
					if c.Offset() != 0 || len(c.State()) != 0 {
						t.Fatal("new cache is not cold")
					}

					if err := mlx.ExportShapeless(path, graphBindingUpdate,
						mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 2),
						mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 3),
						mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 2),
						mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 3),
						mlx.FromValues([]int32{0}, 1),
						mlx.FromValues([]int32{0, 1, 2}, 3)); err != nil {
						t.Fatal(err)
					}
					fn, err := mlx.Import(path)
					if err != nil {
						t.Fatal(err)
					}
					defer fn.Close()
					invoke := fn.Call
					if mode == "compiled" {
						if err := fn.Compile(); err != nil {
							t.Fatal(err)
						}
						invoke = fn.CallCompiled
					}

					for _, query := range []int{3, 1, 1} {
						mlx.Scoped(func() {
							start := reference.Offset()
							end := start + query
							b := newKVBatch(start, query)
							before := graphBindingValues(c.State())
							call, err := bindings.Prepare(b, caches)
							if err != nil {
								t.Fatalf("Prepare at %d: %v", start, err)
							}
							defer call.Close()
							graphBindingAssertCache(t, c, start, before)
							if len(call.States) != len(d.States) || len(call.Writes) != 2 || len(call.Positions) != 2 || len(call.Extents) != 2 {
								t.Fatal("prepared state/control count mismatch")
							}
							positions := make([]int32, end)
							for row := range positions {
								positions[row] = int32(row)
							}
							for i, state := range d.States {
								shape := slices.Clone(state.Shape)
								shape[2] = end
								if call.States[i] == nil || !slices.Equal(call.States[i].Dims(), shape) || call.States[i].DType() != mlx.DTypeFloat32 {
									t.Fatalf("prepared %s geometry mismatch", state.Name)
								}
								if call.Extents[state.Name] != end {
									t.Fatalf("%s extent = %d, want %d", state.Name, call.Extents[state.Name], end)
								}
								graphBindingAssertInts(t, state.Name+" write", call.Writes[state.Name], []int32{int32(start)})
								graphBindingAssertInts(t, state.Name+" positions", call.Positions[state.Name], positions)
							}

							keys, values := graphBindingRows(start, query, 2), graphBindingRows(start, query, 3)
							out, err := invoke(call.States[0], call.States[1],
								mlx.FromValues(keys, 1, 1, query, 2), mlx.FromValues(values, 1, 1, query, 3),
								call.Writes["key"], call.Positions["key"])
							if err != nil {
								t.Fatal(err)
							}
							if len(out) != 3 {
								t.Fatalf("graph output count = %d, want 3", len(out))
							}
							mlx.Eval(out...)
							graphBindingAssertCache(t, c, start, before)

							// Advance an independent concrete owner, never graph-produced state.
							reference.Update(newKVBatch(start, query),
								mlx.FromValues(slices.Clone(keys), 1, 1, query, 2),
								mlx.FromValues(slices.Clone(values), 1, 1, query, 3))
							want := graphBindingValues(reference.State())
							for i, dim := range []int{2, 3} {
								graphBindingAssertArray(t, d.States[i].Name, out[i], []int{1, 1, end, dim}, want[i])
							}
							var observation float32
							for i, dim := range []int{2, 3} {
								for j, value := range want[i] {
									observation += value * float32(j/dim+1)
								}
							}
							graphBindingAssertArray(t, "position-weighted history", out[2], []int{1, 1}, []float32{observation})

							// Historical output rows must not overwrite the concrete owner's prefix.
							published := slices.Clone(out[:2])
							if start > 0 {
								for i, dim := range []int{2, 3} {
									poison := mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, 1, start, dim), -999)
									published[i] = published[i].SliceUpdate(poison, mlx.Slice(), mlx.Slice(), mlx.Slice(0, start), mlx.Slice())
								}
							}
							if err := call.Publish(published); err != nil {
								t.Fatalf("Publish at %d: %v", start, err)
							}
							graphBindingAssertCache(t, c, end, want)
							if err := call.Publish(published); err == nil {
								t.Fatal("second Publish succeeded")
							}
							graphBindingAssertCache(t, c, end, want)

							roots := c.State()
							for _, output := range published {
								output.Set(mlx.Zeros(mlx.DTypeFloat32, output.Dims()...))
							}
							call.Close()
							for i, dim := range []int{2, 3} {
								graphBindingAssertArray(t, "retained state", roots[i], []int{1, 1, end, dim}, want[i])
							}
							graphBindingAssertCache(t, c, end, want)
						})
						graphBindingAssertCache(t, c, reference.Offset(), graphBindingValues(reference.State()))
					}
				})
			})
		})
	}
}

func graphBindingUpdate(in ...*mlx.Array) []*mlx.Array {
	keys := mlx.SliceUpdateDynamic(in[0], in[2], in[4], 2)
	values := mlx.SliceUpdateDynamic(in[1], in[3], in[4], 2)
	positions := mlx.AddScalar(in[5].AsType(mlx.DTypeFloat32), 1).Reshape(1, 1, -1, 1)
	keySum := mlx.Sum(mlx.Sum(mlx.Mul(keys, positions), 3, false), 2, false)
	valueSum := mlx.Sum(mlx.Sum(mlx.Mul(values, positions), 3, false), 2, false)
	return []*mlx.Array{keys, values, mlx.Add(keySum, valueSum)}
}

func TestGraphCacheBindingsRotating(t *testing.T) {
	d := graphBindingDescriptor(t)
	d.Caches[0].Kind, d.Caches[0].Window = "rotating_kv", 4
	for i := range d.States {
		d.States[i].Cursor = "cursor"
	}
	d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: "cursor", Shape: []int{34}, DType: "I32"}, Init: "history_cursor"})
	for i := range d.Forward {
		d.Forward[i].Inputs = append(d.Forward[i].Inputs, contract.Port{Role: "state", Name: "cursor"})
		d.Forward[i].Outputs = append(d.Forward[i].Outputs, contract.Port{Role: "state", Name: "cursor"})
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatal(err)
	}
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"raw", "compiled"} {
		t.Run(mode, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "rotating.mlxfn")
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					bindings, err := NewGraphBindings(d)
					if err != nil {
						t.Fatalf("NewGraphBindings: %v", err)
					}
					caches := bindings.NewCaches()
					c, ok := caches[0].(*RotatingKVCache)
					if !ok {
						t.Fatalf("cache type = %T, want *RotatingKVCache", caches[0])
					}
					defer c.Free()
					reference := NewRotatingKVCache(4)
					defer reference.Free()
					update := func(in ...*mlx.Array) []*mlx.Array {
						return append(graphBindingUpdate(in...), in[6])
					}
					if err := mlx.ExportShapeless(path, update,
						mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 2), mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 3),
						mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 2), mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 3),
						mlx.FromValues([]int32{0}, 1), mlx.FromValues([]int32{0, 1, 2}, 3), mlx.Zeros(mlx.DTypeInt32, 34)); err != nil {
						t.Fatal(err)
					}
					fn, err := mlx.Import(path)
					if err != nil {
						t.Fatal(err)
					}
					defer fn.Close()
					invoke := fn.Call
					if mode == "compiled" {
						if err := fn.Compile(); err != nil {
							t.Fatal(err)
						}
						invoke = fn.CallCompiled
					}
					for _, query := range []int{3, 1, 1, 1, 1, 1, 1, 3, 1} {
						mlx.Scoped(func() {
							start := reference.Offset()
							before := graphBindingValues(c.State())
							cursor := make([]int32, 34)
							for i := 2; i < len(cursor); i++ {
								cursor[i] = -1
							}
							cursor[0] = int32(reference.idx)
							if reference.keys != nil {
								cursor[1] = int32(reference.keys.Dim(2))
								prior := graphBindingValues(reference.State())[0]
								for row := range len(prior) / 2 {
									cursor[row+2] = int32((prior[row*2] - 201) / 10)
								}
							}
							call, err := bindings.Prepare(newKVBatch(start, query), caches)
							if err != nil {
								t.Fatal(err)
							}
							defer call.Close()
							graphBindingAssertInts(t, "owner cursor", call.States[2], cursor)
							keys, values := graphBindingRows(start, query, 2), graphBindingRows(start, query, 3)
							reference.Update(newKVBatch(start, query), mlx.FromValues(keys, 1, 1, query, 2), mlx.FromValues(values, 1, 1, query, 3))
							want := graphBindingValues(reference.State())
							extent := len(want[0]) / 2
							positions := make([]int32, extent)
							for row := range positions {
								positions[row] = int32((want[0][row*2] - 201) / 10)
							}
							for _, name := range []string{"key", "value"} {
								graphBindingAssertInts(t, name+" positions", call.Positions[name], positions)
								graphBindingAssertInts(t, name+" write", call.Writes[name], []int32{int32(reference.idx - query)})
								if call.Extents[name] != extent {
									t.Fatalf("extent %d, want %d", call.Extents[name], extent)
								}
							}
							out, err := invoke(call.States[0], call.States[1], mlx.FromValues(keys, 1, 1, query, 2), mlx.FromValues(values, 1, 1, query, 3), call.Writes["key"], call.Positions["key"], call.States[2])
							if err != nil {
								t.Fatal(err)
							}
							mlx.Eval(out...)
							graphBindingAssertCache(t, c, start, before)
							var observation float32
							for i, dim := range []int{2, 3} {
								graphBindingAssertArray(t, "rotating history", out[i], []int{1, 1, extent, dim}, want[i])
								for j, v := range want[i] {
									observation += v * float32(positions[j/dim]+1)
								}
							}
							graphBindingAssertArray(t, "position-weighted history", out[2], []int{1, 1}, []float32{observation})
							if err := call.Publish([]*mlx.Array{out[0], out[1], out[3]}); err != nil {
								t.Fatal(err)
							}
							call.Close()
							graphBindingAssertCache(t, c, reference.Offset(), want)
							if c.idx != reference.idx || c.keys.Dim(2) != reference.keys.Dim(2) || c.keys.Dim(2) > 4-1+query {
								t.Fatal("rotating storage/cursor differs from concrete reference")
							}
						})
					}
				})
			})
		})
	}
}

func graphBindingRecurrentDescriptor(t *testing.T) contract.Descriptor {
	t.Helper()
	d := graphBindingDescriptor(t)
	d.Caches = []contract.Cache{{Name: "recurrence", Kind: "recurrent", Conv: "conv", Recurrent: "delta"}}
	d.States = []contract.State{
		{Tensor: contract.Tensor{Name: "conv", Shape: []int{1, 2, 3}, DType: "BF16"}, Init: "zero"},
		{Tensor: contract.Tensor{Name: "delta", Shape: []int{1, 2, 3, 4}, DType: "F32"}, Init: "zero"},
	}
	for i := range d.Forward {
		d.Forward[i].Inputs = append(slices.Clone(d.Forward[i].Inputs[:3]), contract.Port{Role: "state", Name: "conv"}, contract.Port{Role: "state", Name: "delta"})
		d.Forward[i].Outputs = []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "state", Name: "conv"}, {Role: "state", Name: "delta"}}
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatal(err)
	}
	return d
}

func TestGraphCacheBindingsRecurrent(t *testing.T) {
	d := graphBindingRecurrentDescriptor(t)
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"raw", "compiled"} {
		t.Run(mode, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "recurrent.mlxfn")
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					bindings, err := NewGraphBindings(d)
					if err != nil {
						t.Fatalf("NewGraphBindings: %v", err)
					}
					caches := bindings.NewCaches()
					c, ok := caches[0].(*RecurrentCache)
					if !ok {
						t.Fatalf("cache type = %T, want *RecurrentCache", caches[0])
					}
					defer c.Free()
					reference := NewRecurrentCache(2, 3, 2, 3, 4)
					defer reference.Free()
					c.PrepareSnapshots([]int{3, 4})
					reference.PrepareSnapshots([]int{3, 4})
					update := func(in ...*mlx.Array) []*mlx.Array {
						return []*mlx.Array{mlx.Add(in[0], in[2].AsType(mlx.DTypeBFloat16)), mlx.Add(in[1], in[2])}
					}
					if err := mlx.ExportShapeless(path, update, mlx.Zeros(mlx.DTypeBFloat16, 1, 2, 3), mlx.Zeros(mlx.DTypeFloat32, 1, 2, 3, 4), mlx.FromValues([]float32{1}, 1)); err != nil {
						t.Fatal(err)
					}
					fn, err := mlx.Import(path)
					if err != nil {
						t.Fatal(err)
					}
					defer fn.Close()
					invoke := fn.Call
					if mode == "compiled" {
						if err := fn.Compile(); err != nil {
							t.Fatal(err)
						}
						invoke = fn.CallCompiled
					}
					for _, query := range []int{3, 1, 1} {
						mlx.Scoped(func() {
							start := reference.Offset()
							b := newKVBatch(start, query)
							reference.Get(b, mlx.DTypeBFloat16)
							prior := graphBindingValues([]*mlx.Array{reference.convState.AsType(mlx.DTypeFloat32), reference.deltaState})
							call, err := bindings.Prepare(b, caches)
							if err != nil {
								t.Fatal(err)
							}
							defer call.Close()
							if len(call.States) != 2 || len(call.Extents) != 0 || len(call.Positions) != 0 || len(call.Writes) != 0 || call.States[0].DType() != mlx.DTypeBFloat16 || call.States[1].DType() != mlx.DTypeFloat32 {
								t.Fatal("recurrent state/controls mismatch")
							}
							out, err := invoke(call.States[0], call.States[1], mlx.FromValues([]float32{float32(query)}, 1))
							if err != nil {
								t.Fatal(err)
							}
							mlx.Eval(out...)
							if c.Offset() != start {
								t.Fatal("Prepare advanced recurrent offset")
							}
							graphBindingAssertArray(t, "prior conv", c.convState.AsType(mlx.DTypeFloat32), d.States[0].Shape, prior[0])
							graphBindingAssertArray(t, "prior delta", c.deltaState, d.States[1].Shape, prior[1])
							want := make([][]float32, 2)
							for i := range want {
								want[i] = slices.Clone(prior[i])
								for j := range want[i] {
									want[i][j] += float32(query)
								}
							}
							reference.Put(b, []*mlx.Array{mlx.FromValues(want[0], d.States[0].Shape...).AsType(mlx.DTypeBFloat16)}, []*mlx.Array{mlx.FromValues(want[1], d.States[1].Shape...)})
							if err := call.Publish(out); err != nil {
								t.Fatal(err)
							}
							call.Close()
							if c.Offset() != reference.Offset() {
								t.Fatal("recurrent publication offset mismatch")
							}
							graphBindingAssertArray(t, "conv", c.convState.AsType(mlx.DTypeFloat32), d.States[0].Shape, want[0])
							graphBindingAssertArray(t, "delta", c.deltaState, d.States[1].Shape, want[1])
						})
					}
					if len(c.State()) != 6 {
						t.Fatal("recurrent snapshot roots missing")
					}
					got, want := c.TakeSnapshots(), reference.TakeSnapshots()
					for i := range got {
						a, b := got[i].(*recurrentSnapshot), want[i].(*recurrentSnapshot)
						graphBindingAssertArray(t, "snapshot conv", a.convState.AsType(mlx.DTypeFloat32), d.States[0].Shape, mlx.Contiguous(b.convState.AsType(mlx.DTypeFloat32), false).Floats())
						graphBindingAssertArray(t, "snapshot delta", a.deltaState, d.States[1].Shape, mlx.Contiguous(b.deltaState, false).Floats())
						a.Close()
						b.Close()
					}
				})
			})
		})
	}
}

func graphBindingMixedDescriptor(t *testing.T) contract.Descriptor {
	t.Helper()
	d, recurrent := graphBindingDescriptor(t), graphBindingRecurrentDescriptor(t)
	d.Caches = append(d.Caches, recurrent.Caches...)
	d.States = append(d.States, recurrent.States...)
	for i := range d.Forward {
		for _, state := range recurrent.States {
			d.Forward[i].Inputs = append(d.Forward[i].Inputs, contract.Port{Role: "state", Name: state.Name})
			d.Forward[i].Outputs = append(d.Forward[i].Outputs, contract.Port{Role: "state", Name: state.Name})
		}
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatal(err)
	}
	return d
}

func TestGraphCacheBindingsSnapshotBoundary(t *testing.T) {
	d := graphBindingMixedDescriptor(t)
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	for _, check := range []string{"next", "interior"} {
		t.Run(check, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					bindings, err := NewGraphBindings(d)
					if err != nil {
						t.Fatal(err)
					}
					caches := bindings.NewCaches()
					defer caches[0].Free()
					defer caches[1].Free()
					caches[0].PrepareSnapshots([]int{2, 4})
					caches[1].PrepareSnapshots([]int{3, 4})
					if check == "next" {
						offset, found, err := bindings.NextSnapshotOffset(caches)
						if err != nil || !found || offset != 2 {
							t.Fatalf("next snapshot boundary = %d/%t/%v, want 2/true/nil", offset, found, err)
						}
					} else {
						call, err := bindings.Prepare(newKVBatch(0, 4), caches)
						if call != nil {
							call.Close()
						}
						if err == nil || !strings.Contains(err.Error(), "snapshot boundary") {
							t.Fatalf("interior snapshot boundary accepted or wrong error: %v", err)
						}
						if caches[0].Offset() != 0 || caches[1].Offset() != 0 || caches[1].(*RecurrentCache).convState != nil {
							t.Fatal("boundary rejection changed an owner")
						}
					}
				})
			})
		})
	}
}

func graphBindingRows(start, count, dim int) []float32 {
	values := make([]float32, count*dim)
	for row := range count {
		for column := range dim {
			values[row*dim+column] = float32(100*dim + 10*(start+row) + column + 1)
		}
	}
	return values
}

func graphBindingValues(state []*mlx.Array) [][]float32 {
	values := make([][]float32, len(state))
	for i, a := range state {
		values[i] = mlx.Contiguous(a, false).Floats()
	}
	return values
}

func graphBindingAssertArray(t *mlxtest.T, name string, a *mlx.Array, shape []int, want []float32) {
	t.Helper()
	if a == nil || a.DType() != mlx.DTypeFloat32 || !slices.Equal(a.Dims(), shape) {
		t.Fatalf("%s geometry mismatch, want F32 %v", name, shape)
	}
	if got := mlx.Contiguous(a, false).Floats(); !slices.Equal(got, want) {
		t.Fatalf("%s = %v, want %v", name, got, want)
	}
}

func graphBindingAssertInts(t *mlxtest.T, name string, a *mlx.Array, want []int32) {
	t.Helper()
	if a == nil || a.DType() != mlx.DTypeInt32 || !slices.Equal(a.Dims(), []int{len(want)}) {
		t.Fatalf("%s geometry mismatch, want I32 [%d]", name, len(want))
	}
	if got := mlx.Contiguous(a, false).Ints(); !slices.Equal(got, want) {
		t.Fatalf("%s = %v, want %v", name, got, want)
	}
}

func graphBindingAssertCache(t *mlxtest.T, c Cache, offset int, want [][]float32) {
	t.Helper()
	if got := c.Offset(); got != offset {
		t.Fatalf("cache offset = %d, want %d", got, offset)
	}
	state := c.State()
	if len(state) != len(want) {
		t.Fatalf("cache state count = %d, want %d", len(state), len(want))
	}
	for i, a := range state {
		graphBindingAssertArray(t, "concrete state", a, []int{1, 1, len(want[i]) / (i + 2), i + 2}, want[i])
	}
}

func graphBindingDescriptor(t *testing.T) contract.Descriptor {
	t.Helper()
	const digest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	axis := 2
	d := contract.Descriptor{
		Version: contract.CacheVersion, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: digest, ContextLength: 32, HiddenSize: 2, VocabSize: 4,
		Weights: []contract.Weight{{Name: "w", Tensor: "w", Shape: []int{4, 2}, DType: "BF16"}},
		Caches:  []contract.Cache{{Name: "attention", Kind: "kv", Key: "key", Value: "value"}},
		Head: contract.Profile{
			File: "head.mlxfn", SHA256: digest, QueryLength: 1,
			Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}},
			Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		},
	}
	for i, name := range []string{"key", "value"} {
		d.States = append(d.States, contract.State{
			Tensor:      contract.Tensor{Name: name, Shape: []int{1, 1, d.ContextLength, i + 2}, DType: "F32"},
			HistoryAxis: &axis, Init: "zero",
		})
	}
	for i, query := range []int{1, 3} {
		p := contract.Profile{
			File: []string{"decode.mlxfn", "chunk.mlxfn"}[i], SHA256: digest, QueryLength: query, Shapeless: true,
			Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}},
			Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		}
		for _, state := range d.States {
			p.Inputs = append(p.Inputs, contract.Port{Role: "state", Name: state.Name}, contract.Port{Role: "history_write", Name: state.Name}, contract.Port{Role: "history_positions", Name: state.Name})
			p.Outputs = append(p.Outputs, contract.Port{Role: "state", Name: state.Name})
		}
		d.Forward = append(d.Forward, p)
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"} {
		d.Assets = append(d.Assets, contract.File{File: name, SHA256: digest})
	}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatalf("invalid cache descriptor fixture: %v", err)
	}
	return d
}
