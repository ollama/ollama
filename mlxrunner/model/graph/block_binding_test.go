package graph

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

func TestBlockBindingAllAttentionCases(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if got := fmt.Sprint(mlx.CheckInit()); got != before {
			t.Fatalf("library state changed: %s -> %s", before, got)
		}
	}()
	a := &contract.Attention{Cache: "kv", Mask: "none", Cases: []contract.AttentionCase{
		{Call: contract.Function{File: "plain.mlxfn", InputCount: 3, OutputCount: 1}},
		{Mode: "array", Call: contract.Function{File: "masked.mlxfn", InputCount: 4, OutputCount: 1}},
	}}
	profile := contract.Profile{Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}}, Program: &contract.Program{Steps: []contract.Step{
		{Inputs: []int{0, 0}, Effect: &contract.Effect{Kind: "attention_update", Cache: "kv"}},
		{Inputs: []int{0, 1, 2}, Attention: a},
	}, Outputs: []int{3}}}
	calls := map[string]arrayCall{}
	for _, c := range a.Cases {
		calls[c.Call.File] = func(...*mlx.Array) ([]*mlx.Array, error) { panic("binding executed a leaf") }
	}
	effects := map[string]effectCall{"kv": func(*boundContext, []*mlx.Array) ([]*mlx.Array, error) { panic("binding executed an effect") }}
	if _, err := bindProgram(profile, nil, nil, calls, effects); err != nil {
		t.Fatal(err)
	}
	for _, c := range a.Cases {
		call := calls[c.Call.File]
		delete(calls, c.Call.File)
		if _, err := bindProgram(profile, nil, nil, calls, effects); err == nil || !strings.Contains(err.Error(), "missing graph function") {
			t.Fatalf("missing case %s: %v", c.Call.File, err)
		}
		calls[c.Call.File] = call
	}
}

func TestBlockDraftBindsRotatingOwners(t *testing.T) {
	m := blockBindingModel()
	d := m.descriptor.Draft
	axis := 2
	for _, name := range []string{"k", "v"} {
		d.States = append(d.States, contract.State{Tensor: contract.Tensor{Name: name, DType: "BF16", Shape: []int{1, 1, 16, 2}}, HistoryAxis: &axis})
	}
	d.Caches = []contract.Cache{{Name: "kv", Kind: "rotating_kv", Window: 5, Key: "k", Value: "v"}}
	if _, err := m.bindBlock(nil); err != nil {
		t.Fatal(err)
	}
}

func TestBlockDraftCapabilities(t *testing.T) {
	m := blockBindingModel()
	b, err := m.bindBlock(nil)
	if err != nil {
		t.Fatal(err)
	}
	var draft model.DraftModel = b
	selector, ok := draft.(model.BlockSelector)
	if !ok {
		t.Fatal("block draft lacks selector capability")
	}
	if size, mask := selector.BlockParams(); size != 3 || mask != 7 {
		t.Fatalf("block params %d/%d", size, mask)
	}
	if _, ok := draft.(interface{ AdaptiveDraftDepth() bool }); ok {
		t.Fatal("block draft opted into adaptive depth")
	}
}

func TestBlockSelectorBindingBudgets(t *testing.T) {
	m := blockBindingModel()
	b, err := m.bindBlock(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{1, 2} {
		if _, _, _, err := b.selectorPrograms(n); err != nil {
			t.Fatal(err)
		}
	}
	for _, n := range []int{-1, 0, 3, 100} {
		if _, _, _, err := b.selectorPrograms(n); err == nil {
			t.Fatal("bad width admitted")
		}
	}
	m.descriptor.Draft.Block.TopK = 1 << 24
	m.descriptor.VocabSize = 1 << 24
	if _, _, _, err := b.selectorPrograms(2); err == nil {
		t.Fatal("selector allocation budget ignored")
	}
}

// The binder consumes already-admitted programs. These leaves deliberately panic
// if called: all tests in this file are metadata-only.
func blockBindingModel() *Model {
	pure := func(name string, q int, roles, outputs []string) contract.Profile {
		p := contract.Profile{QueryLength: q, Program: &contract.Program{}}
		refs := make([]int, len(roles))
		for i, r := range roles {
			p.Inputs = append(p.Inputs, contract.Port{Role: r, Name: r})
			refs[i] = i
		}
		for i, r := range outputs {
			p.Outputs = append(p.Outputs, contract.Port{Role: r, Name: r})
			p.Program.Outputs = append(p.Program.Outputs, len(roles)+i)
		}
		p.Program.Steps = []contract.Step{{Inputs: refs, Call: &contract.Function{File: name, InputCount: len(roles), OutputCount: len(outputs)}}}
		return p
	}
	b := &contract.BlockSpec{BlockSize: 3, MaskToken: 7, FeatureSize: 4, TopK: 2, HeadSource: "target_raw"}
	b.Head = pure("head", 1, []string{"hidden"}, []string{"logits"})
	b.Head.MinQueryLength = 1
	b.Head.MaxQueryLength = 3
	for q := range 4 {
		for _, span := range []contract.Span{{Trace: 1, Min: 1, Max: 16 - q}, {}} {
			if q == 0 && span.Trace == 0 {
				continue
			}
			roles := []string{"offset"}
			if span.Trace != 0 {
				roles = append(roles, "features")
			}
			var out []string
			if q > 0 {
				roles = append(roles, "tokens", "block_offset")
				out = []string{"hidden"}
			}
			p := pure(fmt.Sprintf("forward-%d-%d", q, span.Trace), q, roles, out)
			b.Forward = append(b.Forward, contract.BlockProfile{Context: span, QueryLength: q, Inputs: p.Inputs, Outputs: p.Outputs, Program: p.Program})
		}
	}
	for l := 1; l < 3; l++ {
		b.BeforeChoose = append(b.BeforeChoose, pure(fmt.Sprintf("before-%d", l), l, []string{"hidden", "logits", "anchor"}, []string{"candidates", "choose_ids", "scores"}))
		b.AfterChoose = append(b.AfterChoose, pure(fmt.Sprintf("after-%d", l), l, []string{"candidates", "chosen", "probabilities"}, []string{"tokens", "probabilities"}))
	}
	m := &Model{descriptor: contract.Descriptor{Version: contract.BlockDraftVersion, ContextLength: 16, HiddenSize: 2, VocabSize: 8, Draft: &contract.Draft{Method: "dflash2", Conditioning: "aux_hidden", Block: b}}, calls: map[string]arrayCall{}}
	profiles := []contract.Profile{b.Head}
	profiles = append(profiles, b.BeforeChoose...)
	profiles = append(profiles, b.AfterChoose...)
	for _, p := range b.Forward {
		profiles = append(profiles, contract.Profile{Inputs: p.Inputs, Program: p.Program})
	}
	for _, p := range profiles {
		for _, s := range p.Program.Steps {
			m.calls[s.Call.File] = func(...*mlx.Array) ([]*mlx.Array, error) { panic("bind called numerical leaf") }
		}
	}
	return m
}

func TestBlockDraftBindAllPrograms(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("library state changed")
		}
	}()
	m := blockBindingModel()
	if b, err := m.bindBlock(nil); err != nil || b == nil {
		t.Fatalf("complete block bind: %v", err)
	}
	for file, call := range m.calls {
		delete(m.calls, file)
		if _, err := m.bindBlock(nil); err == nil || !strings.Contains(err.Error(), "missing graph function") {
			t.Fatalf("unbound %s: %v", file, err)
		}
		m.calls[file] = call
	}
}

func TestBlockDraftGeometry(t *testing.T) {
	m := blockBindingModel()
	b, err := m.bindBlock(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range []struct{ o, c, q int }{{0, 1, 0}, {2, 9, 0}, {3, 0, 3}, {4, 2, 3}, {0, 1, 1}, {14, 1, 1}} {
		if p, err := b.selectProgram(v.o, v.c, v.q); err != nil || p == nil {
			t.Fatalf("C/Q %+v: %v", v, err)
		}
	}
	for _, v := range []struct{ o, c, q int }{{0, 0, 0}, {0, 1, 4}, {-1, 1, 1}, {0, -1, 1}, {0, 1, -1}, {15, 1, 1}, {8, 8, 1}, {16, 0, 1}, {0, 17, 0}} {
		if _, err := b.selectProgram(v.o, v.c, v.q); err == nil {
			t.Fatalf("invalid C/Q admitted: %+v", v)
		}
	}
}

func TestBlockTargetRotatingHistorySelection(t *testing.T) {
	m := blockBindingModel()
	states := []contract.State{{Tensor: contract.Tensor{Name: "k", Shape: []int{1, 1, 16, 2}, DType: "BF16"}}, {Tensor: contract.Tensor{Name: "v", Shape: []int{1, 1, 16, 2}, DType: "BF16"}}}
	p := contract.Profile{QueryLength: 2, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}}, Program: &contract.Program{Outputs: []int{0}}, Selector: &contract.HistorySelector{State: "k", MinExtent: 2, MaxExtent: 6}}
	r, err := m.bindNativeRegion([]contract.Profile{p}, states, []contract.Cache{{Name: "kv", Kind: "rotating_kv", Key: "k", Value: "v", Window: 5}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Exercise only profile arithmetic here; concrete owner preflight has a
	// separate test and must never be replaced by fabricated array metadata.
	selector := &nativeRegion{profiles: r.profiles}
	got, err := selector.selectProgram(&batch.Batch{SeqQueryLens: []int32{2}}, nil, 9, 2)
	if err != nil || got != r.profiles[0].program {
		t.Fatalf("rotating profile used logical rather than active extent: %v", err)
	}
}

func TestBlockTargetOutputsBindByRole(t *testing.T) {
	m := blockBindingModel()
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "features", Name: "features"}},
		Outputs: []contract.Port{{Role: "aux_hidden", Name: "aux_hidden"}, {Role: "hidden", Name: "hidden"}},
		Program: &contract.Program{Outputs: []int{1, 0}},
	}
	region, err := m.bindNativeRegion([]contract.Profile{profile}, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	hidden, aux := &mlx.Array{}, &mlx.Array{}
	out, err := region.profiles[0].program.call(nil, boundInputs{hidden: hidden, features: aux})
	if err != nil || len(out) != 2 || out[0] != hidden || out[1] != aux {
		t.Fatalf("target outputs not role-normalized: %v", err)
	}
}
