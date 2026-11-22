package graph

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	contract "github.com/ollama/ollama/model/graph"
)

type boundTestCache struct {
	cache.Cache
	writes int
}

func TestBoundProgramRejectsMissingBindings(t *testing.T) {
	leaf := contract.Function{File: "f.mlxfn", Compile: "raw", InputCount: 3, OutputCount: 1}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}, {Role: "prepared", Name: "p"}},
		Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2}, Call: &leaf}}, Outputs: []int{3}},
	}
	for _, kind := range []string{"weight", "prepared", "function"} {
		for _, absent := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/absent=%t", kind, absent), func(t *testing.T) {
				weights, prepared := map[string]*mlx.Array{"w": {}}, map[string]*mlx.Array{"p": {}}
				functions := map[string]arrayCall{leaf.File: func(...*mlx.Array) ([]*mlx.Array, error) { panic("bind called function") }}
				switch kind {
				case "weight":
					weights["w"] = nil
					if absent {
						delete(weights, "w")
					}
				case "prepared":
					prepared["p"] = nil
					if absent {
						delete(prepared, "p")
					}
				case "function":
					functions[leaf.File] = nil
					if absent {
						delete(functions, leaf.File)
					}
				}
				if _, err := bindProgram(profile, weights, prepared, functions, nil); err == nil || !strings.Contains(err.Error(), "missing graph "+kind) {
					t.Fatalf("missing %s binding: %v", kind, err)
				}
			})
		}
	}
	profile.Inputs = profile.Inputs[:1]
	profile.Program.Steps[0] = contract.Step{Inputs: []int{0, 0}, Effect: &contract.Effect{Kind: "attention_update", Cache: "kv"}}
	profile.Program.Outputs[0] = 1
	for _, effects := range []map[string]effectCall{nil, {"kv": nil}} {
		if _, err := bindProgram(profile, nil, nil, nil, effects); err == nil || !strings.Contains(err.Error(), "missing graph effect") {
			t.Fatalf("missing effect binding: %v", err)
		}
	}
	profile.Program.Steps[0].Effect.Kind = "unknown"
	if _, err := bindProgram(profile, nil, nil, nil, map[string]effectCall{"kv": func(*boundContext, []*mlx.Array) ([]*mlx.Array, error) { panic("unknown effect executed") }}); err == nil || !strings.Contains(err.Error(), "unsupported effect kind") {
		t.Fatalf("unknown effect accepted: %v", err)
	}
}

func TestBoundProgramRejectsInvalidResults(t *testing.T) {
	for _, effect := range []bool{false, true} {
		for _, mode := range []string{"count", "nil", "error"} {
			t.Run(fmt.Sprintf("effect=%t/%s", effect, mode), func(t *testing.T) {
				failure := errors.New("leaf failure")
				bad := true
				call := func(in ...*mlx.Array) ([]*mlx.Array, error) {
					if bad {
						switch mode {
						case "count":
							return in[:1], nil
						case "nil":
							return []*mlx.Array{in[0], nil}, nil
						case "error":
							return nil, failure
						}
					}
					return in, nil
				}
				step := contract.Step{Inputs: []int{0, 0}, Call: &contract.Function{File: "f.mlxfn", Compile: "raw", InputCount: 2, OutputCount: 2}}
				if effect {
					step.Call, step.Effect = nil, &contract.Effect{Kind: "attention_update", Cache: "kv"}
				}
				profile := contract.Profile{Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}}, Outputs: []contract.Port{{Role: "logits", Name: "logits"}}, Program: &contract.Program{Steps: []contract.Step{step}, Outputs: []int{2}}}
				p, err := bindProgram(profile, nil, nil, map[string]arrayCall{"f.mlxfn": call}, map[string]effectCall{"kv": func(_ *boundContext, in []*mlx.Array) ([]*mlx.Array, error) { return call(in...) }})
				if err != nil {
					t.Fatal(err)
				}
				var frames []*boundFrame
				newFrame := p.pool.New
				p.pool.New = func() any { f := newFrame().(*boundFrame); frames = append(frames, f); return f }
				hidden := &mlx.Array{}
				out, err := p.call(&boundContext{}, boundInputs{hidden: hidden})
				want := map[string]string{"count": "output count mismatch", "nil": "nil output", "error": "leaf failure"}[mode]
				if err == nil || out != nil || !strings.Contains(err.Error(), want) || mode == "error" && !errors.Is(err, failure) {
					t.Fatalf("invalid result accepted: %v", err)
				}
				for _, f := range frames {
					for _, refs := range [][]*mlx.Array{f.slots, f.args} {
						for _, a := range refs {
							if a != nil {
								t.Fatal("failed leaf retained a transient reference")
							}
						}
					}
				}
				bad = false
				out, err = p.call(&boundContext{}, boundInputs{hidden: hidden})
				if err != nil || len(out) != 1 || out[0] != hidden {
					t.Fatalf("retry failed: %v", err)
				}
			})
		}
	}
}

func TestBoundProgramConcurrentCalls(t *testing.T) {
	weight := &mlx.Array{}
	leaf := contract.Function{File: "f.mlxfn", Compile: "raw", InputCount: 2, OutputCount: 2}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}},
		Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Call: &leaf}, {Inputs: []int{2, 3}, Effect: &contract.Effect{Kind: "attention_update", Cache: "kv"}}}, Outputs: []int{4}},
	}
	p, err := bindProgram(profile, map[string]*mlx.Array{"w": weight}, nil,
		map[string]arrayCall{leaf.File: func(in ...*mlx.Array) ([]*mlx.Array, error) { runtime.Gosched(); return in, nil }},
		map[string]effectCall{"kv": func(ctx *boundContext, in []*mlx.Array) ([]*mlx.Array, error) {
			runtime.Gosched()
			if len(in) != 2 || in[0] != ctx.batch.InputIDs || in[1] != weight {
				return nil, errors.New("request operands crossed")
			}
			ctx.caches[0].(*boundTestCache).writes++
			return in, nil
		}})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, 32)
	for range 32 {
		wg.Go(func() {
			hidden := &mlx.Array{}
			owner := &boundTestCache{}
			ctx := &boundContext{batch: &batch.Batch{InputIDs: hidden}, caches: []cache.Cache{owner}}
			for range 64 {
				out, err := p.call(ctx, boundInputs{hidden: hidden})
				if err != nil {
					errs <- err
					return
				}
				if len(out) != 1 || out[0] != hidden {
					errs <- errors.New("request outputs crossed")
					return
				}
			}
			if owner.writes != 64 {
				errs <- errors.New("request effects crossed")
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

func TestBoundProgramBindsSelectionAndScan(t *testing.T) {
	short := contract.Function{File: "short.mlxfn", Compile: "raw", InputCount: 2, OutputCount: 3}
	prepare := contract.Function{File: "prepare.mlxfn", Compile: "shapeless", InputCount: 2, OutputCount: 1}
	body := contract.Function{File: "body.mlxfn", Compile: "fixed", InputCount: 2, OutputCount: 2}
	scan := contract.Scan{Prepare: prepare, Body: body, Axis: 0, StateInput: 1, ValueOutput: 0, StateOutput: 1}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "prepared", Name: "state"}},
		Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Select: &contract.Selection{Input: 0, Axis: 0, Cases: []contract.Case{
			{Min: 2, Max: 16, Scan: &scan}, {Min: 1, Max: 1, Call: &short},
		}}}}, Outputs: []int{2}},
	}
	functions := map[string]arrayCall{}
	for _, f := range []contract.Function{short, prepare, body} {
		functions[f.File] = func(...*mlx.Array) ([]*mlx.Array, error) { panic("binding executed numerical code") }
	}
	prepared := map[string]*mlx.Array{"state": {}}
	if _, err := bindProgram(profile, nil, prepared, functions, nil); err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{short.File, prepare.File, body.File} {
		t.Run(file, func(t *testing.T) {
			call := functions[file]
			delete(functions, file)
			defer func() { functions[file] = call }()
			if _, err := bindProgram(profile, nil, prepared, functions, nil); err == nil || !strings.Contains(err.Error(), "missing graph function \""+file+"\"") {
				t.Fatalf("unbound selection/scan leaf: %v", err)
			}
		})
	}
	profile.Program.Steps[0].Select = nil
	profile.Program.Steps[0].Scan = &scan
	if _, err := bindProgram(profile, nil, prepared, functions, nil); err != nil {
		t.Fatalf("direct scan binding: %v", err)
	}
}

func TestBoundProgramNativeSelectionAndScan(t *testing.T) {
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	for _, policy := range []string{"raw", "fixed", "shapeless"} {
		t.Run(policy, func(t *testing.T) {
			if err := mlx.CheckInit(); err != nil {
				t.Fatal(err)
			}
			dir := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					functions := map[string]arrayCall{}
					imports := map[string]*mlx.Function{}
					defer func() {
						for _, f := range imports {
							f.Close()
						}
					}()
					add := func(name string, shapeless bool, outputs int, fn mlx.CompileFunc, in ...*mlx.Array) contract.Function {
						path := filepath.Join(dir, name)
						export := mlx.Export
						if shapeless {
							export = mlx.ExportShapeless
						}
						if err := export(path, fn, in...); err != nil {
							t.Fatal(err)
						}
						data, err := os.ReadFile(path)
						if err != nil {
							t.Fatal(err)
						}
						f, err := mlx.Import(path)
						if err != nil {
							t.Fatal(err)
						}
						imports[name] = f
						switch policy {
						case "raw":
							functions[name] = f.Call
						case "fixed":
							err = f.CompileFixed()
							functions[name] = f.CallCompiled
						case "shapeless":
							err = f.Compile()
							functions[name] = f.CallCompiled
						}
						if err != nil {
							t.Fatal(err)
						}
						return contract.Function{File: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(data)), Shapeless: shapeless, Compile: policy, InputCount: len(in), OutputCount: outputs}
					}
					row, state := mlx.Zeros(mlx.DTypeFloat32, 1, 2), mlx.FromValues([]float32{10, 20}, 1, 2)
					short := add("short.mlxfn", false, 3, func(in ...*mlx.Array) []*mlx.Array {
						next := in[0].Add(in[1])
						return []*mlx.Array{mlx.MulScalar(next, 3), next, mlx.Stack([]*mlx.Array{in[1], next}, 0)}
					}, row, state)
					prepare := add("prepare.mlxfn", true, 1, func(in ...*mlx.Array) []*mlx.Array { return in[:1] }, mlx.Zeros(mlx.DTypeFloat32, 3, 2), state)
					body := add("body.mlxfn", false, 2, func(in ...*mlx.Array) []*mlx.Array {
						next := in[0].Add(in[1])
						return []*mlx.Array{next, mlx.MulScalar(next, 3)}
					}, row, state)
					post := add("post.mlxfn", true, 1, func(in ...*mlx.Array) []*mlx.Array { return []*mlx.Array{mlx.MulScalar(in[0], 2)} }, row)
					scan := contract.Scan{Prepare: prepare, Body: body, Axis: 0, StateInput: 1, ValueOutput: 1, StateOutput: 0}
					profile := contract.Profile{
						QueryLength: 3, MinQueryLength: 1, MaxQueryLength: 16,
						Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "prepared", Name: "state"}},
						Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
						Program: &contract.Program{Steps: []contract.Step{
							{Inputs: []int{0, 1}, Select: &contract.Selection{Input: 0, Axis: 0, Cases: []contract.Case{
								{Min: 2, Max: 16, Scan: &scan}, {Min: 1, Max: 1, Call: &short},
							}}},
							{Inputs: []int{2}, Call: &post},
						}, Outputs: []int{5}},
					}
					// Observe every numerical output in this executor-only fixture.
					profile.Outputs = append(profile.Outputs, contract.Port{Role: "state", Name: "state"}, contract.Port{Role: "boundary", Name: "state"})
					profile.Program.Outputs = append(profile.Program.Outputs, 3, 4)
					prepared := map[string]*mlx.Array{"state": state}
					p, err := bindProgram(profile, nil, prepared, functions, nil)
					if err != nil {
						t.Fatal(err)
					}
					var frames []*boundFrame
					newFrame := p.pool.New
					p.pool.New = func() any {
						f := newFrame().(*boundFrame)
						frames = append(frames, f)
						return f
					}
					clear(functions)
					clear(prepared)
					profile.Program.Steps[0].Select.Cases[0].Min = 99
					profile.Program.Steps[0].Select.Axis = 7
					scan.Prepare.File, scan.Body.File, scan.Axis = "poison", "poison", 7
					short.File, post.File = "poison", "poison"
					var previous []*mlx.Array
					var previousHandles []*mlx.Array
					for _, length := range []int{1, 3, 5, 3} {
						values := make([]float32, length*2)
						for i := range values {
							values[i] = float32(i + 1)
						}
						if len(values) != length*2 {
							t.Fatal("fixture value count differs from shape")
						}
						got, err := p.call(nil, boundInputs{hidden: mlx.FromValues(values, length, 2)})
						if err != nil {
							t.Fatal(err)
						}
						if previous != nil && !slices.Equal(previous, previousHandles) {
							t.Fatal("later call replaced returned handles")
						}
						acc := []float32{10, 20}
						boundaries := slices.Clone(acc)
						var projected []float32
						for i := range length {
							for j := range 2 {
								acc[j] += values[i*2+j]
								projected = append(projected, 6*acc[j])
							}
							boundaries = append(boundaries, acc...)
						}
						want := [][]float32{projected, acc, boundaries}
						shapes := [][]int{{length, 2}, {1, 2}, {length + 1, 1, 2}}
						if len(got) != len(want) {
							t.Fatalf("Q%d output count differs", length)
						}
						for i, a := range got {
							if a.DType() != mlx.DTypeFloat32 || !slices.Equal(a.Dims(), shapes[i]) || !slices.Equal(mlx.Contiguous(a, false).Floats(), want[i]) {
								t.Fatalf("Q%d output %d differs", length, i)
							}
						}
						previous, previousHandles = got, slices.Clone(got)
						for _, frame := range frames {
							if frame.slots[1] != state || frame.slots[0] != nil {
								t.Fatal("scan frame input cleanup differs")
							}
							for _, refs := range [][]*mlx.Array{frame.slots[2:], frame.args, frame.scanArgs, frame.values[:cap(frame.values)], frame.states[:cap(frame.states)]} {
								for _, a := range refs {
									if a != nil {
										t.Fatal("scan frame retained a transient reference")
									}
								}
							}
						}
					}
					for name, f := range imports {
						want := 0
						if policy == "fixed" {
							want = map[string]int{"short.mlxfn": 1, "prepare.mlxfn": 2, "body.mlxfn": 1, "post.mlxfn": 3}[name]
						} else if policy == "shapeless" {
							want = 1
						}
						if f.CompileTraces() != want {
							t.Fatalf("%s traces=%d, want %d", name, f.CompileTraces(), want)
						}
					}
				})
			})
		})
	}
}

func TestBoundProgramScratchCleanup(t *testing.T) {
	weight := &mlx.Array{}
	leaf := contract.Function{File: "scratch.mlxfn", Compile: "raw", InputCount: 2, OutputCount: 1}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}},
		Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Call: &leaf}, {Inputs: []int{2, 1}, Call: &leaf}}, Outputs: []int{3}},
	}
	mode, calls := "", 0
	failure := errors.New("scratch failure")
	p, err := bindProgram(profile, map[string]*mlx.Array{"w": weight}, nil, map[string]arrayCall{
		leaf.File: func(in ...*mlx.Array) ([]*mlx.Array, error) {
			calls++
			if calls%2 == 0 {
				switch mode {
				case "error":
					return nil, failure
				case "panic":
					panic(failure)
				}
			}
			return in[:1], nil
		},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var frames []*boundFrame
	newFrame := p.pool.New
	p.pool.New = func() any {
		f := newFrame().(*boundFrame)
		// Seed high-water scan buffers without entering native operations.
		f.scanArgs = []*mlx.Array{{}}
		f.values = []*mlx.Array{{}, {}, {}}
		f.values = f.values[:1]
		f.states = []*mlx.Array{{}, {}, {}}
		f.states = f.states[:1]
		frames = append(frames, f)
		return f
	}
	var retained []*mlx.Array
	var first *mlx.Array
	for _, next := range []string{"success", "error", "success", "panic", "success", "missing-input"} {
		mode = next
		hidden := &mlx.Array{}
		if mode == "missing-input" {
			hidden = nil
		}
		var out []*mlx.Array
		var callErr error
		var panicked any
		func() {
			defer func() { panicked = recover() }()
			out, callErr = p.call(nil, boundInputs{hidden: hidden})
		}()
		switch mode {
		case "panic":
			if panicked != failure {
				t.Fatal("panic was not propagated")
			}
		case "error":
			if !errors.Is(callErr, failure) || out != nil {
				t.Fatal("numerical failure was not propagated")
			}
		case "missing-input":
			if callErr == nil {
				t.Fatal("missing input was accepted")
			}
		default:
			if callErr != nil || panicked != nil || len(out) != 1 || out[0] != hidden {
				t.Fatalf("scratch call/retry failed: %v", callErr)
			}
			if retained == nil {
				retained, first = out, hidden
			}
		}
		if len(frames) == 0 {
			t.Fatal("call did not use reusable scratch")
		}
		for _, f := range frames {
			for i, a := range f.slots {
				if i == 1 {
					if a != weight {
						t.Fatal("scratch cleared a retained static operand")
					}
				} else if a != nil {
					t.Fatalf("%s retained transient slot %d", mode, i)
				}
			}
			for _, refs := range [][]*mlx.Array{f.args, f.scanArgs, f.values[:cap(f.values)], f.states[:cap(f.states)]} {
				for i, a := range refs {
					if a != nil {
						t.Fatalf("%s retained argument %d", mode, i)
					}
				}
			}
		}
		if retained[0] != first {
			t.Fatal("scratch reuse or cleanup overwrote a returned handle")
		}
	}
}

func TestBoundProgramEffectContextAndLateFailure(t *testing.T) {
	pre := contract.Function{File: "pre.mlxfn", Compile: "fixed", InputCount: 3, OutputCount: 2}
	post := contract.Function{File: "post.mlxfn", Compile: "raw", InputCount: 2, OutputCount: 1}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}, {Role: "conditioning", Name: "hidden"}},
		Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
		Program: &contract.Program{Steps: []contract.Step{
			{Inputs: []int{2, 0, 1}, Call: &pre},
			{Inputs: []int{3, 4}, Effect: &contract.Effect{Kind: "attention_update", Cache: "kv"}},
			{Inputs: []int{5, 6}, Call: &post},
		}, Outputs: []int{7}},
	}
	var current *boundContext
	var input boundInputs
	var events []string
	fail := false
	late := errors.New("late numerical failure")
	functions := map[string]arrayCall{
		"pre.mlxfn": func(in ...*mlx.Array) ([]*mlx.Array, error) {
			events = append(events, "pre")
			if len(in) != 3 || in[0] != input.conditioning || in[1] != input.tokens || in[2] != input.offset {
				t.Fatal("dynamic port binding differs")
			}
			return in[:2], nil
		},
		"post.mlxfn": func(in ...*mlx.Array) ([]*mlx.Array, error) {
			events = append(events, "post")
			if len(in) != 2 || in[0] != input.offset || in[1] != input.conditioning {
				t.Fatal("effect outputs not wired to numerical successor")
			}
			if fail {
				return nil, late
			}
			return in[:1], nil
		},
	}
	effects := map[string]effectCall{"kv": func(ctx *boundContext, in []*mlx.Array) ([]*mlx.Array, error) {
		events = append(events, "effect")
		if ctx != current || ctx.batch.InputIDs != input.tokens || len(ctx.caches) != 1 {
			t.Fatal("effect captured a stale request context")
		}
		if len(in) != 2 || in[0] != input.conditioning || in[1] != input.tokens {
			t.Fatal("effect received wrong SSA operands")
		}
		ctx.caches[0].(*boundTestCache).writes++
		return []*mlx.Array{input.offset, input.conditioning}, nil
	}}
	p, err := bindProgram(profile, nil, nil, functions, effects)
	if err != nil {
		t.Fatal(err)
	}
	delete(effects, "kv")
	clear(functions)
	profile.Program.Steps[1].Effect.Kind = "poison"
	profile.Program.Steps[1].Effect.Cache = "other"
	owners := []*boundTestCache{{}, {}}
	contexts := []*boundContext{
		{batch: &batch.Batch{InputIDs: &mlx.Array{}}, caches: []cache.Cache{owners[0]}},
		{batch: &batch.Batch{InputIDs: &mlx.Array{}}, caches: []cache.Cache{owners[1]}},
	}
	var first []*mlx.Array
	for i, index := range []int{0, 1, 1} {
		current = contexts[index]
		input = boundInputs{tokens: current.batch.InputIDs, offset: &mlx.Array{}, conditioning: &mlx.Array{}}
		events, fail = nil, i == 1
		out, err := p.call(current, input)
		if fail {
			if !errors.Is(err, late) || out != nil {
				t.Fatal("late failure was not propagated")
			}
		} else if err != nil || len(out) != 1 || out[0] != input.offset {
			t.Fatalf("effect call/retry failed: %v", err)
		}
		if !slices.Equal(events, []string{"pre", "effect", "post"}) {
			t.Fatalf("effect order: %v", events)
		}
		if i == 0 {
			first = out
		} else if first[0] == input.offset || first[0] == nil {
			t.Fatal("later call overwrote returned output slice")
		}
	}
	if owners[0].writes != 1 || owners[1].writes != 2 {
		t.Fatal("late error rolled back or repeated an already executed effect")
	}
}

func TestBoundProgramRetainsLoadBindings(t *testing.T) {
	hidden, weight, prepared := &mlx.Array{}, &mlx.Array{}, &mlx.Array{}
	leaf := contract.Function{File: "head.mlxfn", Compile: "raw", InputCount: 3, OutputCount: 1}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}, {Role: "prepared", Name: "p"}},
		Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2}, Call: &leaf}}, Outputs: []int{3}},
	}
	weights := map[string]*mlx.Array{"w": weight}
	preparation := map[string]*mlx.Array{"p": prepared}
	calls := 0
	functions := map[string]arrayCall{"head.mlxfn": func(in ...*mlx.Array) ([]*mlx.Array, error) {
		calls++
		if len(in) != 3 || in[0] != hidden || in[1] != weight || in[2] != prepared {
			t.Fatal("load-bound arguments differ")
		}
		return in[:1], nil
	}}
	p, err := bindProgram(profile, weights, preparation, functions, nil)
	if err != nil {
		t.Fatal(err)
	}
	delete(weights, "w")
	preparation["p"] = nil
	functions["head.mlxfn"] = func(...*mlx.Array) ([]*mlx.Array, error) { panic("late function lookup") }
	profile.Inputs[0].Role = "invalid"
	profile.Inputs[1].Name = "other"
	profile.Program.Steps[0].Inputs[0] = 100
	profile.Program.Outputs[0] = 100
	leaf.File, leaf.InputCount, leaf.OutputCount = "other.mlxfn", 99, 99
	out, err := p.call(nil, boundInputs{hidden: hidden})
	if err != nil {
		t.Fatal(err)
	}
	if calls != 1 || len(out) != 1 || out[0] != hidden {
		t.Fatal("retained call or returned output differs")
	}
}
