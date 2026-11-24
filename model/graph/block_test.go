package graph

import (
	"bytes"
	"fmt"
	"reflect"
	"slices"
	"testing"
)

func TestBlockVersionNativeContract(t *testing.T) {
	d := nativeAttentionFixture(t, true)
	d.Version = 7
	data, err := Encode(d)
	if err != nil {
		t.Fatalf("V7 retains native target/MTP contracts: %v", err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil || !reflect.DeepEqual(d, got) {
		t.Fatalf("V7 native round trip: %v", err)
	}
	if _, err := got.SelectForwardExtents(2, map[string]int{"key": 2, "value": 2}); err != nil {
		t.Fatal(err)
	}
	if _, err := got.SelectVerification(2, map[string]int{"key": 2, "value": 2}); err != nil {
		t.Fatal(err)
	}
	if _, err := got.SelectDraft(2, map[string]int{"draft-key": 2, "draft-value": 2}); err != nil {
		t.Fatal(err)
	}
}

func blockFixture(t *testing.T) Descriptor {
	t.Helper()
	d := nativeAttentionFixture(t, false)
	d.Version = BlockDraftVersion
	p := &d.Forward[0]
	p.Outputs = append(p.Outputs, Port{Role: "aux_hidden", Name: "aux_hidden"})
	p.Program.Steps[2].Call.OutputCount = 2
	p.Program.Outputs = []int{7, 8}
	d.Verify = []Profile{cloneNativeProfile(t, *p)}
	d.Head.MinQueryLength, d.Head.MaxQueryLength = 1, d.ContextLength
	b := &BlockSpec{
		Config: "draft-config.json", TargetLayers: 4, Taps: []int{0, 2}, FeatureSize: 2 * d.HiddenSize,
		BlockSize: 4, MaskToken: 0, TopK: 2, HeadSource: "target_raw", Head: cloneNativeProfile(t, d.Head),
	}
	b.Head.Program.Steps[0].Call.File = "block-head.mlxfn"
	b.Head.MaxQueryLength = b.BlockSize
	d.Assets = append(d.Assets, File{File: b.Config, SHA256: testHash})
	d.Draft = &Draft{Method: "dflash2", Conditioning: "aux_hidden", States: d.States, Caches: d.Caches, Forward: []Profile{}, Block: b}
	for q := 0; q <= b.BlockSize; q++ {
		contexts := []Span{{Trace: 1, Min: 1, Max: d.ContextLength - q}}
		if q > 0 {
			contexts = append(contexts, Span{})
		}
		for _, c := range contexts {
			inputs := []Port{{Role: "offset", Name: "offset"}, {Role: "prepared", Name: "packed"}}
			if c != (Span{}) {
				inputs = append(inputs, Port{Role: "features", Name: "features"})
			}
			outputs := []Port{}
			if q > 0 {
				inputs = append(inputs, Port{Role: "tokens", Name: "tokens"}, Port{Role: "block_offset", Name: "block_offset"})
				outputs = append(outputs, Port{Role: "hidden", Name: "hidden"})
			}
			indices := make([]int, len(inputs))
			for i := range indices {
				indices[i] = i
			}
			n := len(inputs)
			program := &Program{Steps: []Step{
				{Inputs: indices, Call: &Function{File: fmt.Sprintf("block-%d-%d.mlxfn", q, c.Trace), SHA256: testHash, Compile: "raw", Shapeless: true, InputCount: n, OutputCount: 2}},
				{Inputs: []int{n, n + 1}, Effect: &Effect{Kind: "attention_update", Cache: "full"}},
			}, Outputs: []int{}}
			if q > 0 {
				program.Outputs = []int{n}
			}
			b.Forward = append(b.Forward, BlockProfile{Context: c, QueryLength: q, Inputs: inputs, Outputs: outputs, Program: program})
		}
	}
	for l := 1; l < b.BlockSize; l++ {
		b.BeforeChoose = append(b.BeforeChoose, blockPureProfile(fmt.Sprintf("before-%d", l), l,
			[]Port{{Role: "hidden", Name: "hidden"}, {Role: "logits", Name: "logits"}, {Role: "anchor", Name: "anchor"}, {Role: "prepared", Name: "packed"}},
			[]Port{{Role: "candidates", Name: "candidates"}, {Role: "choose_ids", Name: "choose_ids"}, {Role: "scores", Name: "scores"}}))
		b.AfterChoose = append(b.AfterChoose, blockPureProfile(fmt.Sprintf("after-%d", l), l,
			[]Port{{Role: "candidates", Name: "candidates"}, {Role: "chosen", Name: "chosen"}, {Role: "probabilities", Name: "probabilities"}},
			[]Port{{Role: "tokens", Name: "tokens"}, {Role: "probabilities", Name: "probabilities"}}))
	}
	return d
}

func blockPureProfile(name string, q int, inputs, outputs []Port) Profile {
	indices, results := make([]int, len(inputs)), make([]int, len(outputs))
	for i := range indices {
		indices[i] = i
	}
	for i := range results {
		results[i] = len(inputs) + i
	}
	return Profile{QueryLength: q, Inputs: inputs, Outputs: outputs, Program: &Program{Steps: []Step{{Inputs: indices, Call: &Function{
		File: name + ".mlxfn", SHA256: testHash, Compile: "raw", InputCount: len(inputs), OutputCount: len(outputs),
	}}}, Outputs: results}}
}

func TestBlockDescriptor(t *testing.T) {
	d := blockFixture(t)
	data, err := Encode(d)
	if err != nil {
		t.Fatalf("block admission: %v", err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil || !reflect.DeepEqual(d, got) {
		t.Fatalf("block round trip: %v", err)
	}
	files := map[string]bool{}
	for _, f := range got.GraphFiles() {
		files[f.File] = true
	}
	for _, name := range []string{"block-0-1.mlxfn", "block-1-0.mlxfn", "block-4-1.mlxfn", "block-head.mlxfn", "before-3.mlxfn", "after-3.mlxfn"} {
		if !files[name] {
			t.Fatalf("missing executable %s", name)
		}
	}
}

func TestBlockMetadataRejects(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"missing config", "block config", func(d *Descriptor) { d.Draft.Block.Config = "absent.json" }},
		{"target config", "block config", func(d *Descriptor) { d.Draft.Block.Config = "config.json" }},
		{"target layers", "target layers", func(d *Descriptor) { d.Draft.Block.TargetLayers = 0 }},
		{"empty taps", "taps", func(d *Descriptor) { d.Draft.Block.Taps = []int{} }},
		{"negative tap", "taps", func(d *Descriptor) { d.Draft.Block.Taps[0] = -1 }},
		{"past final tap", "taps", func(d *Descriptor) { d.Draft.Block.Taps[1] = 4 }},
		{"duplicate taps", "taps", func(d *Descriptor) { d.Draft.Block.Taps[1] = 0 }},
		{"unordered taps", "taps", func(d *Descriptor) { d.Draft.Block.Taps = []int{2, 0} }},
		{"feature width", "feature size", func(d *Descriptor) { d.Draft.Block.FeatureSize++ }},
		{"block size", "block size", func(d *Descriptor) { d.Draft.Block.BlockSize = 1 }},
		{"mask token", "mask token", func(d *Descriptor) { d.Draft.Block.MaskToken = int32(d.VocabSize) }},
		{"topk", "top-k", func(d *Descriptor) { d.Draft.Block.TopK = d.VocabSize + 1 }},
		{"head owner", "head source", func(d *Descriptor) { d.Draft.Block.HeadSource = "fallback" }},
		{"head width", "head coverage", func(d *Descriptor) { d.Draft.Block.Head.MaxQueryLength-- }},
		{"target head width", "head coverage", func(d *Descriptor) { d.Head.MaxQueryLength-- }},
		{"head input", "block head ports", func(d *Descriptor) { d.Draft.Block.Head.Inputs[0] = Port{Role: "features", Name: "features"} }},
		{"head effect", "block head forbids", func(d *Descriptor) {
			d.Draft.Block.Head.Program.Steps = append(d.Draft.Block.Head.Program.Steps, Step{Inputs: []int{0, 1}, Effect: &Effect{Kind: "attention_update", Cache: "full"}})
		}},
		{"missing Q0", "block coverage", func(d *Descriptor) { d.Draft.Block.Forward = d.Draft.Block.Forward[1:] }},
		{"missing Q1", "block coverage", func(d *Descriptor) { b := d.Draft.Block; b.Forward = append(b.Forward[:1], b.Forward[3:]...) }},
		{"missing Qmax", "block coverage", func(d *Descriptor) { b := d.Draft.Block; b.Forward = b.Forward[:len(b.Forward)-2] }},
		{"negative Q", "block query", func(d *Descriptor) { d.Draft.Block.Forward[0].QueryLength = -1 }},
		{"span crosses absent", "context span", func(d *Descriptor) { d.Draft.Block.Forward[0].Context.Min = 0 }},
		{"span trace outside", "context span", func(d *Descriptor) { d.Draft.Block.Forward[0].Context.Trace = d.ContextLength + 1 }},
		{"span overflow", "context span", func(d *Descriptor) { d.Draft.Block.Forward[1].Context.Max++ }},
		{"span gap", "block coverage", func(d *Descriptor) { d.Draft.Block.Forward[0].Context.Max-- }},
		{"span overlap", "block coverage", func(d *Descriptor) { b := d.Draft.Block; b.Forward = append(b.Forward, b.Forward[0]) }},
		{"absent with features", "block forward ports", func(d *Descriptor) { d.Draft.Block.Forward[2].Inputs[0] = Port{Role: "features", Name: "features"} }},
		{"missing features", "block forward ports", func(d *Descriptor) { d.Draft.Block.Forward[0].Inputs[2] = Port{Role: "tokens", Name: "tokens"} }},
		{"wrong block offset", "block forward ports", func(d *Descriptor) {
			p := &d.Draft.Block.Forward[1]
			p.Inputs[len(p.Inputs)-1] = Port{Role: "offset", Name: "offset"}
		}},
		{"selector missing width", "before_choose coverage", func(d *Descriptor) { d.Draft.Block.BeforeChoose = d.Draft.Block.BeforeChoose[1:] }},
		{"selector range", "exact selector", func(d *Descriptor) { p := &d.Draft.Block.BeforeChoose[0]; p.MinQueryLength = 1; p.MaxQueryLength = 2 }},
		{"selector duplicates", "after_choose coverage", func(d *Descriptor) { b := d.Draft.Block; b.AfterChoose = append(b.AfterChoose, b.AfterChoose[0]) }},
		{"selector input", "before_choose ports", func(d *Descriptor) { d.Draft.Block.BeforeChoose[0].Inputs[0] = Port{Role: "tokens", Name: "tokens"} }},
		{"selector output", "after_choose ports", func(d *Descriptor) { d.Draft.Block.AfterChoose[0].Outputs[0] = Port{Role: "hidden", Name: "hidden"} }},
		{"selector effects", "before_choose forbids", func(d *Descriptor) {
			p := &d.Draft.Block.BeforeChoose[0]
			p.Program.Steps = append(p.Program.Steps, Step{Inputs: []int{0, 1}, Effect: &Effect{Kind: "attention_update", Cache: "full"}})
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := blockFixture(t)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			tc.change(&d)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
}

func selectorContractFixture(t *testing.T) Descriptor {
	d := blockFixture(t)
	for i := range d.Draft.Block.BeforeChoose {
		p := &d.Draft.Block.BeforeChoose[i]
		*p = blockPureProfile(p.Program.Steps[0].Call.File[:len(p.Program.Steps[0].Call.File)-len(".mlxfn")], p.QueryLength, p.Inputs,
			[]Port{{Role: "candidates", Name: "candidates"}, {Role: "choose_ids", Name: "choose_ids"}, {Role: "scores", Name: "scores"}})
	}
	for i := range d.Draft.Block.AfterChoose {
		p := &d.Draft.Block.AfterChoose[i]
		*p = blockPureProfile(p.Program.Steps[0].Call.File[:len(p.Program.Steps[0].Call.File)-len(".mlxfn")], p.QueryLength, p.Inputs,
			[]Port{{Role: "tokens", Name: "tokens"}, {Role: "probabilities", Name: "probabilities"}})
	}
	return d
}

func TestBlockSelectorCutContract(t *testing.T) {
	d := selectorContractFixture(t)
	data, err := Encode(d)
	if err != nil {
		t.Fatalf("archived selector cut contract: %v", err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatal(err)
	}
	before := []Port{{Role: "candidates", Name: "candidates"}, {Role: "choose_ids", Name: "choose_ids"}, {Role: "scores", Name: "scores"}}
	after := []Port{{Role: "tokens", Name: "tokens"}, {Role: "probabilities", Name: "probabilities"}}
	for i := range got.Draft.Block.BeforeChoose {
		if !slices.Equal(got.Draft.Block.BeforeChoose[i].Outputs, before) || !slices.Equal(got.Draft.Block.AfterChoose[i].Outputs, after) {
			t.Fatal("selector output order lost")
		}
	}
}

func TestBlockSelectorCutRejectsWrongOutputs(t *testing.T) {
	for _, tc := range []struct {
		name, role string
		outputs    []Port
	}{
		{"before missing choose IDs", "before_choose", []Port{{Role: "candidates", Name: "candidates"}, {Role: "scores", Name: "scores"}}},
		{"before reordered", "before_choose", []Port{{Role: "choose_ids", Name: "choose_ids"}, {Role: "candidates", Name: "candidates"}, {Role: "scores", Name: "scores"}}},
		{"after redundant candidates", "after_choose", []Port{{Role: "tokens", Name: "tokens"}, {Role: "candidates", Name: "candidates"}, {Role: "probabilities", Name: "probabilities"}}},
		{"after reordered", "after_choose", []Port{{Role: "probabilities", Name: "probabilities"}, {Role: "tokens", Name: "tokens"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := selectorContractFixture(t)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			p := &d.Draft.Block.BeforeChoose[0]
			if tc.role == "after_choose" {
				p = &d.Draft.Block.AfterChoose[0]
			}
			*p = blockPureProfile("wrong-selector", p.QueryLength, p.Inputs, tc.outputs)
			rejectNativeMetadata(t, d, tc.role+" ports")
		})
	}
}
