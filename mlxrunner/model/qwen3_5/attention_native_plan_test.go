package qwen3_5

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

type attentionNativeStep struct {
	Archive, Mode   string
	Inputs, Outputs []string
}

type attentionNativePlan struct {
	Prepare  attentionNativeStep
	Slots    map[string]string
	Families []struct {
		Query         int
		Before, After []attentionNativeStep
	}
	Cases []attentionImportCase
}

type boundAttentionStep struct {
	fn              *mlx.Function
	compiled        bool
	inputs, outputs []int
	args            []*mlx.Array
}

func (s *boundAttentionStep) run(t *mlxtest.T, frame []*mlx.Array) {
	t.Helper()
	for i, slot := range s.inputs {
		s.args[i] = frame[slot]
		if s.args[i] == nil {
			t.Fatalf("empty bound input slot %d", slot)
		}
	}
	var out []*mlx.Array
	var err error
	if s.compiled {
		out, err = s.fn.CallCompiled(s.args...)
	} else {
		out, err = s.fn.Call(s.args...)
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(s.outputs) {
		t.Fatal("bound step returned incorrect output count")
	}
	for i, slot := range s.outputs {
		frame[slot] = out[i]
	}
}

func TestNativeAttentionPlanBoundary(t *testing.T) {
	root := os.Getenv("OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT")
	if root == "" {
		t.Skip("set OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT to an exported fixture")
	}
	data, err := os.ReadFile(filepath.Join(root, "attention-fixture.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture attentionImportFixture
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if fixture.Version != 1 || len(fixture.Variants) != 3 {
		t.Fatal("incomplete attention fixture")
	}
	for _, v := range fixture.Variants {
		if v.NativePlan == nil {
			t.Fatalf("variant %s missing native plan", v.Mode)
		}
	}
	var cfg Config
	if err := json.Unmarshal(fixture.Config, &cfg); err != nil {
		t.Fatal(err)
	}
	var computed struct {
		Scale   float32
		RopeDim int32 `json:"rope_dim"`
	}
	if err := json.Unmarshal(fixture.Config, &computed); err != nil {
		t.Fatal(err)
	}
	cfg.Scale, cfg.RopeDim = computed.Scale, computed.RopeDim
	for _, v := range fixture.Variants {
		t.Run(v.Mode, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				plan := v.NativePlan
				source := loadAttentionArrays(t, root, v.SourceFile)
				defer source.Free()
				ref := referenceAttention(t, v, &cfg, source, fixture.ShiftNorms)
				slots := make(map[string]int)
				var frame []*mlx.Array
				addSlot := func(name string) int {
					if name == "" {
						t.Fatal("unnamed plan slot")
					}
					if id, ok := slots[name]; ok {
						return id
					}
					id := len(frame)
					slots[name] = id
					frame = append(frame, nil)
					return id
				}
				hiddenSlot, positionSlot := addSlot("hidden"), addSlot("position")
				activeK, activeV := addSlot(plan.Slots["active_k"]), addSlot(plan.Slots["active_v"])
				type functionKey struct{ file, mode string }
				functions := make(map[functionKey]*mlx.Function)
				bind := func(step attentionNativeStep) boundAttentionStep {
					if !filepath.IsLocal(step.Archive) || step.Mode != "raw" && step.Mode != "shapeless" {
						t.Fatalf("invalid native call policy %s/%s", step.Archive, step.Mode)
					}
					key := functionKey{step.Archive, step.Mode}
					fn := functions[key]
					if fn == nil {
						var err error
						fn, err = mlx.Import(filepath.Join(root, step.Archive))
						if err != nil {
							t.Fatal(err)
						}
						functions[key] = fn
						if step.Mode == "shapeless" {
							if err := fn.Compile(); err != nil {
								t.Fatal(err)
							}
						}
					}
					bound := boundAttentionStep{fn: fn, compiled: step.Mode != "raw", args: make([]*mlx.Array, len(step.Inputs))}
					for _, name := range step.Inputs {
						id, exists := slots[name]
						if !exists {
							physical, ok := strings.CutPrefix(name, "weight:")
							if !ok {
								t.Fatalf("unbound native plan input %s", name)
							}
							id = addSlot(name)
							frame[id] = attentionArray(t, source, physical)
							mlx.Eval(frame[id])
						}
						bound.inputs = append(bound.inputs, id)
					}
					for _, name := range step.Outputs {
						bound.outputs = append(bound.outputs, addSlot(name))
					}
					return bound
				}
				defer func() {
					for _, fn := range functions {
						fn.Close()
					}
				}()
				prepare := bind(plan.Prepare)
				type boundFamily struct{ before, after []boundAttentionStep }
				families := make(map[int]boundFamily)
				for _, family := range plan.Families {
					var bound boundFamily
					for _, step := range family.Before {
						bound.before = append(bound.before, bind(step))
					}
					for _, step := range family.After {
						bound.after = append(bound.after, bind(step))
					}
					families[family.Query] = bound
				}
				lookup := func(role string) int {
					id, ok := slots[plan.Slots[role]]
					if !ok {
						t.Fatalf("missing native role %s", role)
					}
					return id
				}
				newK, newV, outputSlot := lookup("new_k"), lookup("new_v"), lookup("output")
				prepare.run(t, frame)
				for _, id := range prepare.outputs {
					mlx.Eval(frame[id])
				}
				if len(plan.Cases) < len(v.Cases) {
					t.Fatal("native plan omitted established cases")
				}
				traces := make(map[functionKey]int)
				for pass := range 2 {
					for _, c := range plan.Cases {
						func() {
							label := fmt.Sprintf("nativeplan-%s-%s-pass%d", v.Mode, c.Name, pass)
							inputs := loadAttentionArrays(t, root, c.ArraysFile)
							defer inputs.Free()
							x, pos := attentionArray(t, inputs, c.Hidden), attentionArray(t, inputs, c.Position)
							k, val := attentionArray(t, inputs, c.KHistory), attentionArray(t, inputs, c.VHistory)
							mlx.Eval(x, pos, k, val)
							owner := &countedAttentionCache{KVCache: cache.NewKVCache()}
							native := &countedAttentionCache{KVCache: cache.NewKVCache()}
							defer owner.Free()
							defer native.Free()
							if c.History > 0 {
								for _, seed := range []*cache.KVCache{owner.KVCache, native.KVCache} {
									h := seed.Update(attentionBatch(0, c.History), k, val)
									mlx.Eval(h.K(), h.V())
								}
							}
							b := attentionBatch(c.History, c.Query)
							want := ref.Forward(x, b, native, pos, 1, int32(c.Query), &cfg, nil, nil)
							family, ok := families[c.FamilyQuery]
							if !ok {
								t.Fatalf("missing family %d", c.FamilyQuery)
							}
							frame[hiddenSlot], frame[positionSlot] = x, pos
							for i := range family.before {
								family.before[i].run(t, frame)
							}
							if owner.Offset() != c.History || owner.writes != 0 {
								t.Fatal("numerical prefix mutated the owner")
							}
							history := owner.Update(b, frame[newK], frame[newV])
							frame[activeK], frame[activeV] = history.K(), history.V()
							for i := range family.after {
								family.after[i].run(t, frame)
							}
							if observeAttentionBoundary != nil {
								for side, roots := range map[string][]*mlx.Array{
									"native": {want, native.history.K(), native.history.V()},
									"import": {frame[outputSlot], history.K(), history.V()},
								} {
									if err := observeAttentionBoundary(label+"-"+side, roots); err != nil {
										t.Fatal(err)
									}
								}
							}
							requireAttentionEqual(t, label+" hidden", frame[outputSlot], want)
							requireAttentionEqual(t, label+" K", history.K(), native.history.K())
							requireAttentionEqual(t, label+" V", history.V(), native.history.V())
							if owner.writes != 1 || native.writes != 1 || owner.Offset() != c.History+c.Query || owner.Offset() != native.Offset() {
								t.Fatal("native-plan owner did not advance once")
							}
							t.Logf("exact native-plan arrays=3 mode=%s case=%s pass=%d", v.Mode, c.Name, pass)
						}()
					}
					for key, fn := range functions {
						if pass == 0 {
							traces[key] = fn.CompileTraces()
						} else if fn.CompileTraces() != traces[key] {
							t.Fatalf("repeated native plan retraced %s", key.file)
						}
						want := 0
						if key.mode == "shapeless" {
							want = 1
						}
						if fn.CompileTraces() != want {
							t.Fatalf("%s: traces=%d want=%d", key.file, fn.CompileTraces(), want)
						}
					}
				}
			})
		})
	}
}
