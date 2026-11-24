package graph

import (
	"encoding/json"
	"errors"
	"fmt"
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

// Native-only: compile on the workstation, execute only on the parent's leased
// host. These tiny archived leaves test adapter contracts, not DFlash2 parity.
func blockNativeFixture(t *mlxtest.T, dir string) (*model.Root, contract.Descriptor) {
	t.Helper()
	root, d := nativeModelFixture(t, dir)
	d.Version = contract.BlockDraftVersion
	d.ContextLength = 512
	for i := range d.States {
		d.States[i].Shape[2] = d.ContextLength
	}
	d.Forward[0].MaxQueryLength = d.ContextLength
	d.Head.MaxQueryLength = d.ContextLength
	root.Manifest.Layers = slices.DeleteFunc(root.Manifest.Layers, func(l manifest.Layer) bool { return l.Name == "graph-source-config.json" })
	source := addFixtureLayer(t, root, "graph-source-config.json", []byte(`{"architectures":["Qwen3_5ForCausalLM"],"eos_token_id":1,"text_config":{"hidden_size":2,"num_hidden_layers":2,"vocab_size":3,"max_position_embeddings":512}}`), manifest.MediaTypeImageJSON)
	for i := range d.Assets {
		if d.Assets[i].File == "config.json" {
			d.Assets[i].SHA256 = strings.TrimPrefix(source.Digest, "sha256:")
		}
	}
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
	hidden := mlx.Zeros(mlx.DTypeBFloat16, 1, 3, 2)
	aux := export("block-target-aux.mlxfn", 1, func(in ...*mlx.Array) []*mlx.Array {
		return []*mlx.Array{in[0].Concatenate(2, mlx.AddScalar(in[0], 1))}
	}, hidden)
	p := &d.Forward[0]
	p.Program.Steps = append(p.Program.Steps, contract.Step{Inputs: []int{9}, Call: &aux})
	p.Program.Outputs = append(p.Program.Outputs, 10)
	p.Outputs = append(p.Outputs, contract.Port{Role: "aux_hidden", Name: "aux_hidden"})
	data, _ := json.Marshal(d.Forward)
	if err := json.Unmarshal(data, &d.Verify); err != nil {
		t.Fatal(err)
	}
	spec := &contract.BlockSpec{Config: "draft-config.json", TargetLayers: 2, Taps: []int{0, 1}, FeatureSize: 4, BlockSize: 3, MaskToken: 0, TopK: 2, HeadSource: "target_raw"}
	data, _ = json.Marshal(d.Head)
	if err := json.Unmarshal(data, &spec.Head); err != nil {
		t.Fatal(err)
	}
	spec.Head.MaxQueryLength = 3
	layer := addFixtureLayer(t, root, spec.Config, []byte(`{"architectures":["DFlash2DraftModel"],"hidden_size":2,"num_hidden_layers":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":2,"vocab_size":3,"rms_norm_eps":0.000001,"rope_theta":10000,"is_causal":false,"layer_types":["sliding_attention","sliding_attention"],"sliding_window":5,"has_own_lm_head":false,"dflash_config":{"block_size":3,"mask_token_id":0,"target_layer_ids":[0,1],"num_target_layers":2,"conv_group_size":1,"conv_kernel_size":2,"selector_rank":2,"selector_top_k":2}}`), manifest.MediaTypeImageJSON)
	d.Assets = append(d.Assets, contract.File{File: spec.Config, SHA256: strings.TrimPrefix(layer.Digest, "sha256:")})
	d.Draft = &contract.Draft{Method: "dflash2", Conditioning: "aux_hidden", Block: spec, Forward: []contract.Profile{}}
	axis := 2
	for _, name := range []string{"dk", "dv", "ek", "ev"} {
		d.Draft.States = append(d.Draft.States, contract.State{Tensor: contract.Tensor{Name: name, DType: "BF16", Shape: []int{1, 1, d.ContextLength, 2}}, HistoryAxis: &axis, Init: "zero"})
	}
	d.Draft.Caches = []contract.Cache{{Name: "draft-a", Kind: "rotating_kv", Window: 5, Key: "dk", Value: "dv"}, {Name: "draft-b", Kind: "rotating_kv", Window: 5, Key: "ek", Value: "ev"}}
	for q := 0; q <= spec.BlockSize; q++ {
		for _, c := range []contract.Span{{Trace: 1, Min: 1, Max: d.ContextLength - q}, {}} {
			if q == 0 && c.Trace == 0 {
				continue
			}
			hasContext := c.Trace > 0
			inputs := []contract.Port{{Role: "offset", Name: "offset"}, {Role: "weight", Name: "w"}}
			args := []*mlx.Array{mlx.Zeros(mlx.DTypeInt32, 1), mlx.Zeros(mlx.DTypeBFloat16, 3, 2)}
			if hasContext {
				inputs = append(inputs, contract.Port{Role: "features", Name: "features"})
				args = append(args, mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 4))
			}
			if q > 0 {
				inputs = append(inputs, contract.Port{Role: "tokens", Name: "tokens"}, contract.Port{Role: "block_offset", Name: "block_offset"})
				args = append(args, mlx.Zeros(mlx.DTypeInt32, 1, q), mlx.Zeros(mlx.DTypeInt32, 1))
			}
			nout := 2
			if q > 0 {
				nout = 3
			}
			name := fmt.Sprintf("block-project-%d-%d.mlxfn", q, c.Trace)
			project := export(name, nout, func(in ...*mlx.Array) []*mlx.Array {
				var ctx, h *mlx.Array
				at := 2
				if hasContext {
					columns := mlx.FromValues([]float32{1, 0, 0, 1, 0, 0, 0, 0}, 4, 2).AsType(mlx.DTypeBFloat16)
					ctx = in[at].Matmul(columns).Add(in[0].AsType(mlx.DTypeBFloat16).Reshape(1, 1, 1))
					at++
				}
				if q > 0 {
					h = in[1].TakeAxis(in[at], 0).Add(in[at+1].AsType(mlx.DTypeBFloat16).Reshape(1, 1, 1))
				}
				k := ctx
				if k == nil {
					k = h
				} else if h != nil {
					k = k.Concatenate(1, h)
				}
				k = k.ExpandDims(1)
				out := []*mlx.Array{k, mlx.MulScalar(k, 2)}
				if h != nil {
					out = append(out, h.ExpandDims(1))
				}
				return out
			}, args...)
			refs := make([]int, len(inputs))
			for i := range refs {
				refs[i] = i
			}
			n := len(inputs)
			program := &contract.Program{Steps: []contract.Step{{Inputs: refs, Call: &project}, {Inputs: []int{n, n + 1}, Effect: &contract.Effect{Kind: "attention_update", Cache: "draft-a"}}, {Inputs: []int{n, n + 1}, Effect: &contract.Effect{Kind: "attention_update", Cache: "draft-b"}}}, Outputs: []int{}}
			outputs := []contract.Port{}
			if q > 0 {
				query := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, q, 2)
				kv := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, q+c.Trace, 2)
				plain := export(fmt.Sprintf("block-attend-%d-%d.mlxfn", q, c.Trace), 1, func(in ...*mlx.Array) []*mlx.Array {
					return []*mlx.Array{mlx.FastScaledDotProductAttention(in[0], in[1], in[2], 1, mlx.FastSDPANoWindow, "", nil)}
				}, query, kv, kv)
				masked := export(fmt.Sprintf("block-mask-%d-%d.mlxfn", q, c.Trace), 1, func(in ...*mlx.Array) []*mlx.Array {
					return []*mlx.Array{mlx.FastScaledDotProductAttention(in[0], in[1], in[2], 1, mlx.FastSDPANoWindow, "array", in[3])}
				}, query, kv, kv, mlx.Zeros(mlx.DTypeBFloat16, 1, 1, q, q+c.Trace))
				attention := &contract.Attention{Cache: "draft-b", Mask: "none", Cases: []contract.AttentionCase{{Call: plain}, {Mode: "array", Call: masked}}}
				// Q-only width one never needs an explicit window mask.
				if q == 1 && !hasContext {
					attention.Cases = attention.Cases[:1]
				}
				program.Steps = append(program.Steps, contract.Step{Inputs: []int{n + 2, n + 5, n + 6}, Attention: attention})
				finish := export(fmt.Sprintf("block-finish-%d-%d.mlxfn", q, c.Trace), 1, func(in ...*mlx.Array) []*mlx.Array { return []*mlx.Array{in[0].Squeeze(1)} }, query)
				program.Steps = append(program.Steps, contract.Step{Inputs: []int{n + 7}, Call: &finish})
				program.Outputs = []int{n + 8}
				outputs = []contract.Port{{Role: "hidden", Name: "hidden"}}
			}
			spec.Forward = append(spec.Forward, contract.BlockProfile{Context: c, QueryLength: q, Inputs: inputs, Outputs: outputs, Program: program})
		}
	}
	for length := 1; length < spec.BlockSize; length++ {
		before := export(fmt.Sprintf("block-before-%d.mlxfn", length), 3, func(in ...*mlx.Array) []*mlx.Array {
			ids := mlx.TopKIndices(in[1], 2)
			scores := in[1].TakeAlongAxis(ids, -1).ExpandDims(2)
			return []*mlx.Array{ids, mlx.BroadcastTo(ids.ExpandDims(2), 1, int32(length), 2, 2).Reshape(length*2, 2), mlx.BroadcastTo(scores, 1, int32(length), 2, 2).Reshape(length*2, 2)}
		}, mlx.Zeros(mlx.DTypeBFloat16, 1, length, 2), mlx.Zeros(mlx.DTypeBFloat16, 1, length, 3), mlx.Zeros(mlx.DTypeInt32, 1))
		after := export(fmt.Sprintf("block-after-%d.mlxfn", length), 2, func(in ...*mlx.Array) []*mlx.Array {
			index := mlx.FromValue(0)
			return []*mlx.Array{in[1].Reshape(1, length, 2).TakeAxis(index, 2), in[2].Reshape(1, length, 2, 2).TakeAxis(index, 2)}
		}, mlx.Zeros(mlx.DTypeInt32, 1, length, 2), mlx.Zeros(mlx.DTypeInt32, length*2), mlx.Zeros(mlx.DTypeFloat32, length*2, 2))
		spec.BeforeChoose = append(spec.BeforeChoose, contract.Profile{QueryLength: length, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "logits", Name: "logits"}, {Role: "anchor", Name: "anchor"}}, Outputs: []contract.Port{{Role: "candidates", Name: "candidates"}, {Role: "choose_ids", Name: "choose_ids"}, {Role: "scores", Name: "scores"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2}, Call: &before}}, Outputs: []int{3, 4, 5}}})
		spec.AfterChoose = append(spec.AfterChoose, contract.Profile{QueryLength: length, Inputs: []contract.Port{{Role: "candidates", Name: "candidates"}, {Role: "chosen", Name: "chosen"}, {Role: "probabilities", Name: "probabilities"}}, Outputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "probabilities", Name: "probabilities"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2}, Call: &after}}, Outputs: []int{3, 4}}})
	}
	data, err := contract.Encode(d)
	if err != nil {
		t.Fatalf("block fixture admission: %v", err)
	}
	root.Manifest.Layers = slices.DeleteFunc(root.Manifest.Layers, func(l manifest.Layer) bool { return l.Name == "graph.json" })
	addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
	return root, d
}

func TestBlockNativeAdapter(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, d := blockNativeFixture(t, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			if m.SelfDraft() != nil {
				t.Fatal("draft published before load")
			}
			if err := m.LoadWeights(map[string]*mlx.Array{"w": nativeLifecycleWeight()}); err != nil {
				t.Fatal(err)
			}
			draft, ok := m.SelfDraft().(model.BlockSelector)
			if !ok {
				t.Fatal("SelfDraft is not block selector")
			}
			owners := draft.NewCaches()
			defer func() {
				for _, c := range owners {
					c.Free()
				}
			}()
			target := m.NewCaches()
			defer target[0].Free()
			h, aux := m.Forward(nativeLifecycleBatch(0, []int32{0, 1}, nil), cache.Layers(append(slices.Clone(target), owners...)))
			if !slices.Equal(h.Dims(), []int{1, 2, 2}) || !slices.Equal(aux.Dims(), []int{1, 2, 4}) || owners[0].Offset() != 0 {
				t.Fatal("target tap output/owner partition")
			}
			for _, geometry := range []struct{ c, q int }{{1, 1}, {0, 3}, {2, 2}, {257, 0}, {0, 1}} {
				offset := owners[0].Offset()
				bb := &batch.Batch{SeqOffsets: []int32{int32(offset)}}
				if geometry.c > 0 {
					bb.Hidden = mlx.Zeros(mlx.DTypeBFloat16, 1, geometry.c, d.Draft.Block.FeatureSize)
				}
				if geometry.q > 0 {
					bb.InputIDs = mlx.Zeros(mlx.DTypeInt32, 1, geometry.q)
					bb.SeqQueryLens = []int32{int32(geometry.q)}
				}
				hidden, aux := draft.Forward(bb, nil, cache.Layers(owners))
				for _, c := range owners {
					if c.Offset() != offset+geometry.c+geometry.q {
						t.Fatal("C+Q write extent")
					}
				}
				if geometry.q == 0 {
					if hidden != nil || aux != nil {
						t.Fatal("context-only fabricated outputs")
					}
					continue
				}
				if hidden != aux || !slices.Equal(hidden.Dims(), []int{1, geometry.q, 2}) {
					t.Fatal("block hidden")
				}
				mlx.Eval(hidden)
				logits := draft.Unembed(hidden.Squeeze(0))
				if !slices.Equal(logits.Dims(), []int{geometry.q, 3}) {
					t.Fatal("whole-block head rank")
				}
				mlx.Eval(logits)
			}
			// Every owner is checked before the first projected/cache write.
			position := owners[0].Offset()
			bad := []cache.Cache{owners[0], cache.NewKVCache()}
			defer bad[1].Free()
			nativeLifecyclePanic(t, "incompatible owner", func() {
				draft.Forward(&batch.Batch{SeqOffsets: []int32{int32(position)}, Hidden: mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 4)}, nil, cache.Layers(bad))
			})
			if owners[0].Offset() != position {
				t.Fatal("bad last owner advanced first owner")
			}
			for length := 1; length < 3; length++ {
				hidden := mlx.Zeros(mlx.DTypeBFloat16, 1, length, 2)
				logits := mlx.BroadcastTo(mlx.FromValues([]float32{1, 3, 2}, 1, 1, 3).AsType(mlx.DTypeBFloat16), 1, int32(length), 3)
				calls := 0
				tokens, ids, probs := draft.Select(hidden, logits, mlx.FromValues([]int32{0}, 1), func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
					calls++
					if !slices.Equal(ids.Dims(), []int{length * 2, 2}) || !slices.Equal(scores.Dims(), ids.Dims()) {
						t.Fatal("choose flatten")
					}
					return ids.TakeAxis(mlx.FromValue(0), 1), mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, length*2, 2), 0.5)
				})
				if calls != 1 || !slices.Equal(tokens.Dims(), []int{1, length}) || !slices.Equal(ids.Dims(), []int{1, length, 2}) || !slices.Equal(probs.Dims(), ids.Dims()) {
					t.Fatal("selector results/callback")
				}
				mlx.Eval(tokens, ids, probs)
			}
		})
	})
}

func TestBlockNativeSelectorValidation(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, _ := blockNativeFixture(t, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			if err := m.LoadWeights(map[string]*mlx.Array{"w": nativeLifecycleWeight()}); err != nil {
				t.Fatal(err)
			}
			b := m.SelfDraft().(*blockDraft)
			before, after, _, err := b.selectorPrograms(2)
			if err != nil {
				t.Fatal(err)
			}
			pre, post := &before.steps[0].leaf.function, &after.steps[0].leaf.function
			originalPre, originalPost := pre.call, post.call
			hidden := mlx.Zeros(mlx.DTypeBFloat16, 1, 2, 2)
			logits := mlx.BroadcastTo(mlx.FromValues([]float32{1, 3, 2}, 1, 1, 3).AsType(mlx.DTypeBFloat16), 1, 2, 3)
			anchor := mlx.FromValues([]int32{0}, 1)
			var candidates *mlx.Array
			pre.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				out, err := originalPre(in...)
				if err == nil {
					candidates = out[0]
				}
				return out, err
			}
			chooseCalls, afterCalls := 0, 0
			post.call = func(in ...*mlx.Array) ([]*mlx.Array, error) { afterCalls++; return originalPost(in...) }
			choose := func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
				chooseCalls++
				return ids.TakeAxis(mlx.FromValue(0), 1), mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 4, 2), 0.5)
			}
			tokens, ids, probs := b.Select(hidden, logits, anchor, choose)
			if ids != candidates || chooseCalls != 1 || afterCalls != 1 {
				t.Fatal("selector replaced candidates or repeated choose")
			}
			if got := mlx.Contiguous(tokens, false).Ints(); !slices.Equal(got, []int32{1, 1}) {
				t.Fatalf("selected tokens %v", got)
			}
			if got := mlx.Contiguous(probs, false).Floats(); !slices.Equal(got, []float32{0.5, 0.5, 0.5, 0.5}) {
				t.Fatalf("conditional probabilities %v", got)
			}
			for _, bad := range []string{"candidates-shape", "choose-ids-dtype", "scores-shape", "chosen-shape", "probabilities-dtype", "tokens-dtype", "final-probabilities-shape"} {
				pre.call = originalPre
				post.call = originalPost
				chooseCalls, afterCalls = 0, 0
				checkedChoose := choose
				want := "invalid before_choose outputs"
				switch bad {
				case "candidates-shape", "choose-ids-dtype", "scores-shape":
					pre.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
						out, err := originalPre(in...)
						if err != nil {
							return out, err
						}
						switch bad {
						case "candidates-shape":
							out[0] = mlx.Zeros(mlx.DTypeInt32, 2, 2)
						case "choose-ids-dtype":
							out[1] = out[1].AsType(mlx.DTypeFloat32)
						case "scores-shape":
							out[2] = mlx.Zeros(mlx.DTypeFloat32, 2, 4)
						}
						return out, nil
					}
				case "chosen-shape", "probabilities-dtype":
					want = "invalid choose outputs"
					checkedChoose = func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
						chosen, probs := choose(ids, scores)
						if bad == "chosen-shape" {
							chosen = chosen.Reshape(1, 4)
						} else {
							probs = probs.AsType(mlx.DTypeBFloat16)
						}
						return chosen, probs
					}
				case "tokens-dtype", "final-probabilities-shape":
					want = "invalid after_choose outputs"
					post.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
						out, err := originalPost(in...)
						if err != nil {
							return out, err
						}
						if bad == "tokens-dtype" {
							out[0] = out[0].AsType(mlx.DTypeFloat32)
						} else {
							out[1] = out[1].Reshape(2, 2)
						}
						return out, nil
					}
				}
				savedPost := post.call
				post.call = func(in ...*mlx.Array) ([]*mlx.Array, error) { afterCalls++; return savedPost(in...) }
				nativeLifecyclePanic(t, want, func() { b.Select(hidden, logits, anchor, checkedChoose) })
				expectedChoose, expectedAfter := 1, 1
				if want == "invalid before_choose outputs" {
					expectedChoose, expectedAfter = 0, 0
				} else if want == "invalid choose outputs" {
					expectedAfter = 0
				}
				if chooseCalls != expectedChoose || afterCalls != expectedAfter {
					t.Fatalf("%s calls choose/after=%d/%d", bad, chooseCalls, afterCalls)
				}
			}
		})
	})
}

func TestBlockNativeLateFailureRestore(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, _ := blockNativeFixture(t, dir)
			m := nativeLifecycleNew(t, root)
			defer m.Close()
			if err := m.LoadWeights(map[string]*mlx.Array{"w": nativeLifecycleWeight()}); err != nil {
				t.Fatal(err)
			}
			b := m.SelfDraft().(*blockDraft)
			owners := b.NewCaches()
			defer func() {
				for _, c := range owners {
					c.Free()
				}
			}()
			b.Forward(&batch.Batch{SeqOffsets: []int32{0}, Hidden: mlx.Zeros(mlx.DTypeBFloat16, 1, 3, 4)}, nil, cache.Layers(owners))
			snapshots := make([]cache.Snapshot, len(owners))
			for i, c := range owners {
				snapshots[i] = c.Snapshot(0)
				if snapshots[i] == nil {
					t.Fatal("missing snapshot")
				}
				defer snapshots[i].Close()
			}
			program, err := b.selectProgram(3, 0, 2)
			if err != nil {
				t.Fatal(err)
			}
			finish := &program.steps[len(program.steps)-1].leaf.function
			saved := finish.call
			injected := errors.New("injected block post-update failure")
			finish.call = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				for _, c := range owners {
					if c.Offset() != 5 {
						t.Fatal("failure occurred before C+Q update")
					}
				}
				return nil, injected
			}
			input := &batch.Batch{SeqOffsets: []int32{3}, SeqQueryLens: []int32{2}, InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, 2)}
			nativeLifecyclePanic(t, injected.Error(), func() { b.Forward(input, nil, cache.Layers(owners)) })
			for i, c := range owners {
				if c.Offset() != 5 {
					t.Fatal("failure rolled back native writes")
				}
				if !c.Restore(snapshots[i], 3) {
					t.Fatal("explicit restore failed")
				}
			}
			finish.call = saved
			hidden, _ := b.Forward(input, nil, cache.Layers(owners))
			mlx.Eval(hidden)
			for _, c := range owners {
				if c.Offset() != 5 {
					t.Fatal("retry write extent differs")
				}
			}
		})
	})
}
