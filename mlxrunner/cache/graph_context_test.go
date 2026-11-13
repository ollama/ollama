package cache

import (
	"fmt"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	contract "github.com/ollama/ollama/model/graph"
)

func contextBindingDescriptor(t *testing.T, window int) contract.Descriptor {
	t.Helper()
	d := graphBindingDescriptor(t)
	d.Version, d.ContextLength = 4, 4096
	for i := range d.States {
		d.States[i].Shape[2] = d.ContextLength
	}
	if window > 0 {
		d.Caches[0].Kind, d.Caches[0].Window = "rotating_kv", window
	}
	p := d.Forward[0]
	d.Forward = nil
	for _, q := range []int{1, 16, 256} {
		p.QueryLength, p.File = q, fmt.Sprintf("forward-%d.mlxfn", q)
		d.Forward = append(d.Forward, p)
	}
	return d
}

func TestGraphModelContextBindings(t *testing.T) {
	for _, window := range []int{0, 512} {
		d := contextBindingDescriptor(t, window)
		g, err := NewGraphBindings(d)
		if err != nil {
			t.Fatalf("model-context bindings: %v", err)
		}
		if len(g.states) != 2 || len(g.owners) != 1 || len(g.owners[0].cursors) != 0 {
			t.Fatal("model-context binding created cursor state")
		}
	}
}

func TestGraphModelContextHistoryNative(t *testing.T) {
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	for _, window := range []int{0, 512} {
		for _, compiled := range []bool{false, true} {
			t.Run(fmt.Sprintf("window=%d/compiled=%t", window, compiled), func(t *testing.T) {
				d := contextBindingDescriptor(t, window)
				dir := t.TempDir()
				mlxtest.Run(t, func(t *mlxtest.T) {
					mlx.Scoped(func() {
						g, err := NewGraphBindings(d)
						if err != nil {
							t.Fatal(err)
						}
						owners := g.NewCaches()
						owner := owners[0]
						defer owner.Free()
						var reference Cache = NewKVCache()
						if window > 0 {
							reference.Free()
							reference = NewRotatingKVCache(window)
						}
						defer reference.Free()
						if len(owner.State()) != 0 {
							t.Fatal("new owner preallocated model-context history")
						}
						functions := map[int]*mlx.Function{}
						for _, query := range []int{1, 16, 256} {
							path := filepath.Join(dir, fmt.Sprintf("query-%d.mlxfn", query))
							mlx.Scoped(func() {
								if err := mlx.ExportShapeless(path, graphBindingUpdate,
									mlx.Zeros(mlx.DTypeFloat32, 1, 1, query, 2), mlx.Zeros(mlx.DTypeFloat32, 1, 1, query, 3),
									mlx.Zeros(mlx.DTypeFloat32, 1, 1, query, 2), mlx.Zeros(mlx.DTypeFloat32, 1, 1, query, 3),
									mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeInt32, query)); err != nil {
									t.Fatal(err)
								}
							})
							fn, err := mlx.Import(path)
							if err != nil {
								t.Fatal(err)
							}
							defer fn.Close()
							if compiled {
								if err := fn.Compile(); err != nil {
									t.Fatal(err)
								}
							}
							functions[query] = fn
						}
						advance := func(query int, divergent bool) {
							mlx.Scoped(func() {
								start := reference.Offset()
								call, err := g.Prepare(newKVBatch(start, query), owners)
								if err != nil {
									t.Fatal(err)
								}
								defer call.Close()
								if len(call.States) != 2 || len(call.Positions) != 2 || owner.Offset() != start {
									t.Fatal("prepare advanced owner or created extra cursor state")
								}
								rows := []*mlx.Array{}
								for _, dim := range []int{2, 3} {
									values := graphBindingRows(start, query, dim)
									if divergent {
										for i := range values {
											values[i] += 37
										}
									}
									rows = append(rows, mlx.FromValues(values, 1, 1, query, dim))
								}
								invoke := functions[query].Call
								if compiled {
									invoke = functions[query].CallCompiled
								}
								out, err := invoke(call.States[0], call.States[1], rows[0], rows[1], call.Writes["key"], call.Positions["key"])
								if err != nil {
									t.Fatal(err)
								}
								mlx.Eval(out...)
								if owner.Offset() != start {
									t.Fatal("evaluating graph output advanced owner")
								}
								reference.(Attention).Update(newKVBatch(start, query), rows[0].Clone(), rows[1].Clone())
								state := reference.State()
								positions := make([]int32, state[0].Dim(2))
								for slot := range positions {
									position := slot
									if c, ok := reference.(*RotatingKVCache); ok && c.offset > window {
										if c.keys.Dim(2) > window {
											position = c.offset - c.keys.Dim(2) + slot
										} else {
											position = c.offset - window + (slot-c.idx+window)%window
										}
									}
									positions[slot] = int32(position)
								}
								graphBindingAssertInts(t, "absolute positions", call.Positions["key"], positions)
								weighted := mlx.AddScalar(mlx.FromValues(positions, len(positions)).AsType(mlx.DTypeFloat32), 1).Reshape(1, 1, -1, 1)
								observation := mlx.Zeros(mlx.DTypeFloat32, 1, 1)
								for i, a := range state {
									graphBindingAssertArray(t, "complete history", out[i], a.Dims(), graphBindingValues([]*mlx.Array{a})[0])
									observation = mlx.Add(observation, mlx.Sum(mlx.Sum(mlx.Mul(a, weighted), 3, false), 2, false))
								}
								graphBindingAssertArray(t, "history observation", out[2], observation.Dims(), observation.Floats())
								if err := call.Publish(out[:2]); err != nil {
									t.Fatal(err)
								}
								call.Close()
								graphBindingAssertCache(t, owner, reference.Offset(), graphBindingValues(reference.State()))
								if window > 0 && owner.(*RotatingKVCache).keys.Dim(2) > window+256-1 {
									t.Fatal("rotating history grew to model capacity")
								}
							})
						}
						owner.PrepareSnapshots([]int{2048})
						reference.PrepareSnapshots([]int{2048})
						for range 8 {
							advance(256, false)
						}
						gotSnapshots, wantSnapshots := owner.TakeSnapshots(), reference.TakeSnapshots()
						if len(gotSnapshots) != 1 || len(wantSnapshots) != 1 || gotSnapshots[0] == nil || wantSnapshots[0] == nil {
							t.Fatal("missing boundary snapshots")
						}
						defer gotSnapshots[0].Close()
						defer wantSnapshots[0].Close()
						for _, q := range []int{1, 16, 1} {
							advance(q, false)
						}
						owner.Free()
						reference.Free()
						if !owner.Restore(gotSnapshots[0], 2048) || !reference.Restore(wantSnapshots[0], 2048) {
							t.Fatal("restore at former context ceiling failed")
						}
						advance(16, true)
						advance(1, true)
						if !slices.Equal(owner.State()[0].Dims(), reference.State()[0].Dims()) || owner.Offset() <= 2048 {
							t.Fatal("did not execute restored divergence beyond old capacity")
						}
						t.Logf("short-traced archives reached offset %d without cursor ports or re-export", owner.Offset())
					})
				})
			})
		}
	}
}
