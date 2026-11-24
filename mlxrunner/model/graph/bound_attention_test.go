package graph

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
	contract "github.com/ollama/ollama/model/graph"
)

func TestBlockAttentionDispatchOpaque(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("library state changed")
		}
	}()
	q, k, v, mask := &mlx.Array{}, &mlx.Array{}, &mlx.Array{}, &mlx.Array{}
	inputs := []*mlx.Array{q, k, v}
	a := &contract.Attention{Cache: "kv", Mask: "none"}
	calls := map[string]arrayCall{}
	var received []*mlx.Array
	var branch string
	for _, c := range []contract.AttentionCase{
		{Mode: "", Call: contract.Function{File: "plain", InputCount: 3, OutputCount: 1}},
		{Mode: "causal", Window: 17, Call: contract.Function{File: "causal", InputCount: 3, OutputCount: 1}},
		{Mode: "array", Call: contract.Function{File: "array", InputCount: 4, OutputCount: 1}},
	} {
		a.Cases = append(a.Cases, c)
		calls[c.Call.File] = func(in ...*mlx.Array) ([]*mlx.Array, error) {
			branch = c.Call.File
			received = slices.Clone(in)
			return []*mlx.Array{q}, nil
		}
	}
	bound, err := bindAttention(a, calls)
	if err != nil {
		t.Fatal(err)
	}
	// Runtime must not consult mutable descriptor/call maps.
	a.Cases[0].Call.File = "changed"
	clear(calls)
	for _, tc := range []struct {
		d    nn.AttentionDispatch
		want string
	}{
		{nn.AttentionDispatch{}, "plain"}, {nn.AttentionDispatch{Mode: "causal", Window: 17}, "causal"}, {nn.AttentionDispatch{Mode: "array", Mask: mask}, "array"},
	} {
		out, err := bound.dispatch(tc.d, inputs)
		want := inputs
		if tc.d.Mode == "array" {
			want = append(slices.Clone(inputs), mask)
		}
		if err != nil || len(out) != 1 || out[0] != q || branch != tc.want || !slices.Equal(received, want) {
			t.Fatalf("%s dispatch: branch=%s args=%v err=%v", tc.want, branch, received, err)
		}
	}
	for _, d := range []nn.AttentionDispatch{
		{Mode: "array"}, {Mask: mask}, {QueryValid: mask}, {Mode: "causal", Window: 9}, {Mode: "unknown"},
	} {
		branch = ""
		if _, err := bound.dispatch(d, inputs); err == nil || branch != "" {
			t.Fatalf("invalid dispatch reached a leaf: %+v %v", d, err)
		}
	}
}

func TestBlockAttentionRejectsWrongHistoryLineage(t *testing.T) {
	q, k, v := &mlx.Array{}, &mlx.Array{}, &mlx.Array{}
	a := &boundAttention{owner: "kv"}
	h := nn.NewKVHistory(k, v, nil)
	for _, tc := range []struct {
		ctx  *boundContext
		args []*mlx.Array
	}{
		{nil, []*mlx.Array{q, k, v}},
		{&boundContext{batch: &batch.Batch{}, histories: map[string]*nn.KVHistory{}}, []*mlx.Array{q, k, v}},
		{&boundContext{batch: &batch.Batch{}, histories: map[string]*nn.KVHistory{"kv": h}}, []*mlx.Array{q, v, k}},
	} {
		if _, err := a.invoke(tc.ctx, tc.args); err == nil || !strings.Contains(err.Error(), "history") {
			t.Fatalf("lineage guard: %v", err)
		}
	}
}

func TestBlockBindingClearsInvocationHistory(t *testing.T) {
	for _, mode := range []string{"success", "error", "panic"} {
		t.Run(mode, func(t *testing.T) {
			a := &mlx.Array{}
			profile := contract.Profile{Inputs: []contract.Port{{Role: "features", Name: "features"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 0}, Effect: &contract.Effect{Kind: "attention_update", Cache: "kv"}}}, Outputs: []int{1}}}
			p, err := bindProgram(profile, nil, nil, nil, map[string]effectCall{"kv": func(ctx *boundContext, args []*mlx.Array) ([]*mlx.Array, error) {
				if len(ctx.histories) != 0 {
					t.Fatal("stale history")
				}
				ctx.histories["kv"] = nn.NewKVHistory(args[0], args[1], nil)
				switch mode {
				case "error":
					return nil, errors.New("late error")
				case "panic":
					panic("late panic")
				}
				return args, nil
			}})
			if err != nil {
				t.Fatal(err)
			}
			var frames []*boundFrame
			fresh := p.pool.New
			p.pool.New = func() any { f := fresh().(*boundFrame); frames = append(frames, f); return f }
			ctx := &boundContext{}
			func() {
				defer func() {
					r := recover()
					if mode == "panic" && r == nil {
						t.Fatal("missing panic")
					}
					if mode != "panic" && r != nil {
						panic(r)
					}
				}()
				_, err = p.call(ctx, boundInputs{features: a})
			}()
			if mode == "error" && (err == nil || !strings.Contains(err.Error(), "late error")) {
				t.Fatalf("wrong error: %v", err)
			}
			if ctx.histories != nil {
				t.Fatal("caller retained invocation history")
			}
			for _, f := range frames {
				if len(f.histories) != 0 {
					t.Fatal("pooled frame retained history")
				}
				for _, r := range [][]*mlx.Array{f.slots, f.args, f.scanArgs} {
					for _, v := range r {
						if v != nil {
							t.Fatal("pooled array retained")
						}
					}
				}
			}
		})
	}
}

// Opaque handles are only passed through fake leaves. No array methods run.
func TestBlockBindingTypedPortValuesOpaque(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if got := fmt.Sprint(mlx.CheckInit()); got != before {
			t.Fatalf("library state changed: %s -> %s", before, got)
		}
	}()
	in := boundInputs{features: &mlx.Array{}, blockOffset: &mlx.Array{}, logits: &mlx.Array{}, anchor: &mlx.Array{}, candidates: &mlx.Array{}, chooseIDs: &mlx.Array{}, chosen: &mlx.Array{}, probabilities: &mlx.Array{}, scores: &mlx.Array{}, featureShape: &mlx.Array{}}
	roles := []string{"features", "block_offset", "logits", "anchor", "candidates", "choose_ids", "chosen", "probabilities", "scores", "shape"}
	want := []*mlx.Array{in.features, in.blockOffset, in.logits, in.anchor, in.candidates, in.chooseIDs, in.chosen, in.probabilities, in.scores, in.featureShape}
	p := contract.Profile{Program: &contract.Program{}}
	for i, role := range roles {
		name := role
		if role == "shape" {
			name = "features"
		}
		p.Inputs = append(p.Inputs, contract.Port{Role: role, Name: name})
		p.Program.Outputs = append(p.Program.Outputs, i)
	}
	bound, err := bindProgram(p, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	out, err := bound.call(nil, in)
	if err != nil || !slices.Equal(out, want) {
		t.Fatalf("typed operands: %v", err)
	}
}
