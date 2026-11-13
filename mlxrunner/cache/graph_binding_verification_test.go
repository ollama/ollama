package cache

import (
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	contract "github.com/ollama/ollama/model/graph"
)

func graphVerificationDescriptor(t *testing.T) contract.Descriptor {
	t.Helper()
	d := graphBindingMixedDescriptor(t)
	d.Version = contract.ModelContextVersion
	d.Caches = []contract.Cache{d.Caches[1], d.Caches[0], {Name: "other", Kind: "recurrent", Conv: "other_conv", Recurrent: "other_delta"}}
	for _, state := range slices.Clone(d.States[2:]) {
		state.Name = "other_" + state.Name
		d.States = append(d.States, state)
		for i := range d.Forward {
			d.Forward[i].Inputs = append(d.Forward[i].Inputs, contract.Port{Role: "state", Name: state.Name})
			d.Forward[i].Outputs = append(d.Forward[i].Outputs, contract.Port{Role: "state", Name: state.Name})
		}
	}
	return d
}

// The fixture carries a distinct cumulative value in every recurrent element.
func graphVerificationUpdate(in ...*mlx.Array) []*mlx.Array {
	out := make([]*mlx.Array, 10)
	out[0] = mlx.SliceUpdateDynamic(in[0], in[6], in[8], 2)
	out[1] = mlx.SliceUpdateDynamic(in[1], in[7], in[8], 2)
	for i := 2; i < 6; i++ {
		current := in[i]
		rows := []*mlx.Array{current}
		for j := range in[9].Dim(0) {
			increment := mlx.MulScalar(in[9].Slice(mlx.Slice(j, j+1)), float32(i-1)).AsType(current.DType())
			current = mlx.Add(current, increment)
			rows = append(rows, current)
		}
		out[i] = current
		out[i+4] = mlx.Stack(rows, 0)
	}
	return out
}

func graphVerificationSeed(t *mlxtest.T, g *GraphBindings, owners []Cache) {
	t.Helper()
	call, err := g.Prepare(newKVBatch(0, 2), owners)
	if err != nil {
		t.Fatal(err)
	}
	defer call.Close()
	out := slices.Clone(call.States)
	out[0] = mlx.FromValues(graphBindingRows(0, 2, 2), 1, 1, 2, 2)
	out[1] = mlx.FromValues(graphBindingRows(0, 2, 3), 1, 1, 2, 3)
	for i := 2; i < len(out); i++ {
		values := make([]float32, out[i].Size())
		for j := range values {
			values[j] = float32(8*i + j)
		}
		out[i] = mlx.FromValues(values, out[i].Dims()...).AsType(out[i].DType())
	}
	if err := call.Publish(out); err != nil {
		t.Fatal(err)
	}
}

func graphVerificationClose(owners []Cache) {
	for _, owner := range owners {
		for _, snapshot := range owner.TakeSnapshots() {
			if snapshot != nil {
				snapshot.Close()
			}
		}
		owner.Free()
	}
}

func graphVerificationValues(owners []Cache) [][]float32 {
	var values [][]float32
	for _, owner := range owners {
		state := owner.State()
		for _, a := range state[:2] {
			values = append(values, mlx.Contiguous(a.AsType(mlx.DTypeFloat32), false).Floats())
		}
	}
	return values
}

func graphVerificationAssertUnchanged(t *mlxtest.T, owners []Cache, want [][]float32) {
	t.Helper()
	for _, owner := range owners {
		if owner.Offset() != 2 {
			t.Fatalf("rejection advanced owner to %d", owner.Offset())
		}
	}
	if got := graphVerificationValues(owners); !slices.EqualFunc(got, want, slices.Equal[[]float32]) {
		t.Fatal("rejection changed live state")
	}
}

func graphVerificationInputs(call *GraphCall, tokens []float32) []*mlx.Array {
	return append(slices.Clone(call.States),
		mlx.FromValues(graphBindingRows(2, len(tokens), 2), 1, 1, len(tokens), 2),
		mlx.FromValues(graphBindingRows(2, len(tokens), 3), 1, 1, len(tokens), 3),
		call.Writes["key"], mlx.FromValues(tokens, len(tokens)))
}

func graphVerificationOutputs(d contract.Descriptor, out []*mlx.Array) ([]*mlx.Array, map[string]*mlx.Array) {
	boundaries := make(map[string]*mlx.Array)
	for i, state := range d.States[2:] {
		boundaries[state.Name] = out[6+i]
	}
	return out[:6], boundaries
}

func TestGraphVerificationSnapshots(t *testing.T) {
	for _, compiled := range []bool{false, true} {
		for _, schedule := range [][]int{{2, 3, 4, 5, 6, 8}, {3, 5, 6}, {6}, {}} {
			t.Run(fmt.Sprintf("compiled=%t/schedule=%v", compiled, schedule), func(t *testing.T) {
				d := graphVerificationDescriptor(t)
				g := graphBindingLifecycleBindings(t, d)
				path := filepath.Join(t.TempDir(), "verify.mlxfn")
				graphBindingLifecycleRun(t, func(t *mlxtest.T) {
					owners := g.NewCaches()
					defer graphVerificationClose(owners)
					graphVerificationSeed(t, g, owners)
					for _, owner := range owners {
						owner.PrepareSnapshots(schedule)
					}
					before := graphVerificationValues(owners)
					tokens := []float32{1, 3, 2, 4}
					mlx.Scoped(func() {
						call, err := g.PrepareVerification(newKVBatch(2, len(tokens)), owners)
						if err != nil {
							t.Fatalf("PrepareVerification: %v", err)
						}
						defer call.Close()
						inputs := graphVerificationInputs(call, tokens)
						if err := mlx.ExportShapeless(path, graphVerificationUpdate, inputs...); err != nil {
							t.Fatal(err)
						}
						fn, err := mlx.Import(path)
						if err != nil {
							t.Fatal(err)
						}
						defer fn.Close()
						invoke := fn.Call
						if compiled {
							if err := fn.Compile(); err != nil {
								t.Fatal(err)
							}
							invoke = fn.CallCompiled
						}
						out, err := invoke(inputs...)
						if err != nil {
							t.Fatal(err)
						}
						graphVerificationAssertUnchanged(t, owners, before)
						states, boundaries := graphVerificationOutputs(d, out)
						if err := call.PublishVerification(states, boundaries); err != nil {
							t.Fatalf("PublishVerification: %v", err)
						}
						if err := call.PublishVerification(states, boundaries); err == nil {
							t.Fatal("duplicate verification publication accepted")
						}
						call.Close()
					})
					// First readback happens after the call and all graph-output handles close.
					for _, owner := range owners {
						if owner.Offset() != 6 {
							t.Fatalf("owner advanced to %d, want 6", owner.Offset())
						}
						mlx.Eval(owner.State()...)
					}
					graphBindingAssertCache(t, owners[1], 6, [][]float32{graphBindingRows(0, 6, 2), graphBindingRows(0, 6, 3)})
					for _, ownerIndex := range []int{0, 2} {
						r := owners[ownerIndex].(*RecurrentCache)
						stateIndex := 2
						if ownerIndex == 2 {
							stateIndex = 4
						}
						check := func(state []*mlx.Array, count int, extra float32) {
							for component, a := range state {
								want := slices.Clone(before[ownerIndex*2+component])
								for j := range want {
									for _, token := range tokens[:count] {
										want[j] += token * float32(stateIndex+component-1)
									}
									want[j] += extra
								}
								graphBindingAssertArray(t, "recurrent boundary", a.AsType(mlx.DTypeFloat32), d.States[stateIndex+component].Shape, want)
							}
						}
						check([]*mlx.Array{r.convState, r.deltaState}, 4, 0)
						snapshots := r.TakeSnapshots()
						if len(snapshots) != len(schedule) {
							t.Fatalf("snapshot count = %d, want %d", len(snapshots), len(schedule))
						}
						for i, at := range schedule {
							s := snapshots[i]
							if at > 6 {
								if s != nil {
									s.Close()
									t.Fatal("unreached snapshot was published")
								}
								continue
							}
							if s == nil {
								t.Fatalf("missing snapshot at %d", at)
							}
							defer s.Close()
							snap := s.(*recurrentSnapshot)
							if snap.offset != at {
								t.Fatalf("snapshot offset = %d, want %d", snap.offset, at)
							}
							check([]*mlx.Array{snap.convState, snap.deltaState}, at-2, 0)
							if r.Restore(s, at+1) || !r.Restore(s, at) {
								t.Fatal("restore did not require the exact boundary")
							}
							check([]*mlx.Array{r.convState, r.deltaState}, at-2, 0)
							// Continuation consumes the restored state, not the trial endpoint.
							h := r.Get(newKVBatch(at, 1), mlx.DTypeBFloat16)
							r.Put(newKVBatch(at, 1), []*mlx.Array{mlx.AddScalar(h.ConvState(), 17)}, []*mlx.Array{mlx.AddScalar(h.DeltaState(), 17)})
							if r.Offset() != at+1 {
								t.Fatal("continuation advanced by the wrong amount")
							}
							check([]*mlx.Array{r.convState, r.deltaState}, at-2, 17)
							check([]*mlx.Array{snap.convState, snap.deltaState}, at-2, 0)
						}
					}
				})
			})
		}
	}
}

func TestGraphVerificationPublishAdmission(t *testing.T) {
	d := graphVerificationDescriptor(t)
	g := graphBindingLifecycleBindings(t, d)
	graphBindingLifecycleRun(t, func(t *mlxtest.T) {
		owners := g.NewCaches()
		defer graphVerificationClose(owners)
		graphVerificationSeed(t, g, owners)
		call, err := g.PrepareVerification(newKVBatch(2, 4), owners)
		if err != nil {
			t.Fatalf("PrepareVerification: %v", err)
		}
		defer call.Close()
		// Added after Prepare: publication must inspect the current schedule.
		for _, owner := range owners {
			owner.PrepareSnapshots([]int{3, 5, 6})
		}
		before := graphVerificationValues(owners)
		states, boundaries := graphVerificationOutputs(d, graphVerificationUpdate(graphVerificationInputs(call, []float32{1, 3, 2, 4})...))
		for _, invalid := range []string{"final-shape", "final-dtype", "final-nil", "final-count", "boundary-shape", "boundary-dtype", "boundary-nil", "missing", "unknown", "wrong-owner"} {
			badStates, badBoundaries := slices.Clone(states), maps.Clone(boundaries)
			wantError := "other_delta"
			switch invalid {
			case "final-shape":
				badStates[5] = mlx.Zeros(mlx.DTypeFloat32, 1, 2, 3, 5)
			case "final-dtype":
				badStates[5] = states[5].AsType(mlx.DTypeBFloat16)
			case "final-nil":
				badStates[5] = nil
			case "final-count":
				badStates, wantError = badStates[:5], "output count"
			case "boundary-shape":
				badBoundaries["other_delta"] = mlx.Zeros(mlx.DTypeFloat32, 4, 1, 2, 3, 4)
			case "boundary-dtype":
				badBoundaries["other_delta"] = boundaries["other_delta"].AsType(mlx.DTypeBFloat16)
			case "boundary-nil":
				badBoundaries["other_delta"] = nil
			case "missing":
				delete(badBoundaries, "other_delta")
			case "unknown":
				badBoundaries["unexpected"] = boundaries["other_delta"]
				wantError = "unexpected"
			case "wrong-owner":
				call.caches[2], wantError = owners[1], "incompatible owner"
			}
			if err := call.PublishVerification(badStates, badBoundaries); err == nil || !strings.Contains(err.Error(), wantError) {
				t.Fatalf("%s: error = %v, want %q", invalid, err, wantError)
			}
			call.caches[2] = owners[2]
			graphVerificationAssertUnchanged(t, owners, before)
			for _, owner := range owners {
				_, pending, err := g.owners[slices.Index(owners, owner)].snapshots(owner)
				if err != nil {
					t.Fatal(err)
				}
				for _, s := range pending.captured {
					if s != nil {
						t.Fatalf("%s captured a snapshot before all outputs were validated", invalid)
					}
				}
			}
		}
		if err := call.PublishVerification(states, boundaries); err != nil {
			t.Fatal(err)
		}
		for _, owner := range owners {
			if owner.Offset() != 6 {
				t.Fatal("valid retry failed to advance every owner")
			}
			for _, s := range owner.TakeSnapshots() {
				if s == nil {
					t.Fatal("late schedule did not capture all cuts")
				}
				s.Close()
			}
		}
	})
}

func TestGraphVerificationPrepareAdmission(t *testing.T) {
	g := graphBindingLifecycleBindings(t, graphVerificationDescriptor(t))
	for _, invalid := range []string{"type", "count", "offset", "geometry", "duplicate"} {
		t.Run(invalid, func(t *testing.T) {
			graphBindingLifecycleRun(t, func(t *mlxtest.T) {
				owners := g.NewCaches()
				defer graphVerificationClose(owners)
				caches := slices.Clone(owners)
				last := owners[2].(*RecurrentCache)
				wantError := "incompatible owner"
				switch invalid {
				case "type":
					caches[2] = owners[1]
				case "count":
					caches, wantError = caches[:2], "owner count mismatch"
				case "offset":
					last.offset, wantError = 1, "inconsistent position/state"
				case "geometry":
					last.convTail, wantError = 99, "incompatible recurrent geometry"
				case "duplicate":
					caches[2], wantError = owners[0], "duplicate owner"
				}
				b := newKVBatch(0, 4)
				if _, err := g.NeedsVerification(b, caches); err == nil || !strings.Contains(err.Error(), wantError) {
					t.Fatalf("NeedsVerification: %v, want %s", err, wantError)
				}
				call, err := g.PrepareVerification(b, caches)
				if call != nil {
					call.Close()
					t.Fatal("invalid owners produced a call")
				}
				if err == nil || !strings.Contains(err.Error(), wantError) {
					t.Fatalf("PrepareVerification: %v, want %s", err, wantError)
				}
				if owners[0].(*RecurrentCache).convState != nil || owners[1].(*KVCache).keys != nil || last.convState != nil || owners[0].Offset() != 0 || owners[1].Offset() != 0 {
					t.Fatal("late-owner rejection initialized an earlier owner")
				}
			})
		})
	}
}

func TestGraphVerificationInspectionAndOrdinaryRejection(t *testing.T) {
	g := graphBindingLifecycleBindings(t, graphVerificationDescriptor(t))
	graphBindingLifecycleRun(t, func(t *mlxtest.T) {
		owners := g.NewCaches()
		defer graphVerificationClose(owners)
		b := newKVBatch(0, 4)
		for _, schedule := range [][]int{nil, {4}, {1, 4}} {
			owners[2].PrepareSnapshots(schedule)
			want := slices.Contains(schedule, 1)
			if got, err := g.NeedsVerification(b, owners); err != nil || got != want {
				t.Fatalf("NeedsVerification = %t/%v, want %t", got, err, want)
			}
			if owners[0].(*RecurrentCache).convState != nil || owners[2].(*RecurrentCache).convState != nil || owners[1].(*KVCache).keys != nil {
				t.Fatal("inspection initialized owners")
			}
			owners[2].TakeSnapshots()
		}
		owners[2].PrepareSnapshots([]int{1, 4})
		call, err := g.Prepare(b, owners)
		if call != nil {
			call.Close()
		}
		if err == nil || !strings.Contains(err.Error(), "interior snapshot boundary") {
			t.Fatalf("ordinary Prepare accepted interior cuts: %v", err)
		}
		owners[2].TakeSnapshots()
		call, err = g.Prepare(b, owners)
		if err != nil {
			t.Fatal(err)
		}
		defer call.Close()
		owners[2].PrepareSnapshots([]int{1, 4})
		if err := call.Publish(call.States); err == nil || !strings.Contains(err.Error(), "interior snapshot boundary") {
			t.Fatalf("ordinary Publish accepted late interior cuts: %v", err)
		}
		for _, owner := range owners {
			if owner.Offset() != 0 {
				t.Fatal("ordinary rejection advanced an owner")
			}
		}
	})
}
