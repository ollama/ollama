package graph

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func blockAttentionFixture(t *testing.T) Descriptor {
	d := blockFixture(t)
	d.Draft.Caches = []Cache{{Name: "full", Kind: "rotating_kv", Key: "key", Value: "value", Window: 4}}
	for i := range d.Draft.Block.Forward {
		p := &d.Draft.Block.Forward[i]
		if p.QueryLength == 0 {
			continue
		}
		n := len(p.Inputs)
		cases := []AttentionCase{{Mode: "", Call: Function{File: "attention-none.mlxfn", SHA256: testHash, Compile: "raw", Shapeless: true, InputCount: 3, OutputCount: 1}}}
		if p.Context.Max+p.QueryLength > 1 {
			cases = append(cases, AttentionCase{Mode: "array", Call: Function{File: "attention-array.mlxfn", SHA256: testHash, Compile: "raw", Shapeless: true, InputCount: 4, OutputCount: 1}})
		}
		p.Program.Steps = append(p.Program.Steps, Step{Inputs: []int{n, n + 2, n + 3}, Attention: &Attention{Cache: "full", Mask: "none", Cases: cases}})
		p.Program.Outputs = []int{n + 4}
	}
	return d
}

func TestBlockArchivedAttention(t *testing.T) {
	d := blockAttentionFixture(t)
	data, err := Encode(d)
	if err != nil {
		t.Fatalf("rotating archived attention: %v", err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatal(err)
	}
	files := map[string]bool{}
	for _, f := range got.GraphFiles() {
		files[f.File] = true
	}
	for _, name := range []string{"attention-none.mlxfn", "attention-array.mlxfn"} {
		if !files[name] {
			t.Fatalf("missing %s", name)
		}
	}
}

func TestBlockLegacyPresence(t *testing.T) {
	for version := 1; version <= 6; version++ {
		d := fixture(t)
		switch version {
		case 2:
			d.Version = 2
		case 3:
			d = cacheFixture(t)
		case 4:
			d = modelContextFixture(t)
		case 5:
			d = mtpFixture(t)
		case 6:
			d = nativeAttentionFixture(t, true)
		}
		data, err := Encode(d)
		if err != nil {
			t.Fatal(err)
		}
		for _, field := range []string{`"block":{}`, `"BLOCK":{}`, `"block":null`, `"block":{},"Block":{}`} {
			t.Run(fmt.Sprintf("v%d-%s", version, field), func(t *testing.T) {
				var root map[string]json.RawMessage
				if err := json.Unmarshal(data, &root); err != nil {
					t.Fatal(err)
				}
				root["draft"] = json.RawMessage(`{` + field + `}`)
				bad, _ := json.Marshal(root)
				want := "version 7"
				if strings.Contains(field, "null") {
					want = "null"
				} // Existing strict-JSON rejection precedes version guards.
				if _, err := Read(bytes.NewReader(bad), testHash); err == nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("legacy presence: %v", err)
				}
			})
		}
	}
}

func TestBlockContextSelectionCoverage(t *testing.T) {
	d := blockFixture(t)
	p := &d.Draft.Block.Forward[0]
	f := *p.Program.Steps[0].Call
	p.Program.Steps[0].Call = nil
	p.Program.Steps[0].Select = &Selection{Input: 2, Axis: 1, Cases: []Case{{Min: 1, Max: 1, Call: &f}}}
	rejectNativeMetadata(t, d, "selection coverage")
}

func TestBlockAttentionLegacyAndBudgets(t *testing.T) {
	d := nativeAttentionFixture(t, true)
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	bad := bytes.Replace(data, []byte(`"steps":[`), []byte(`"steps":[{"inputs":[],"attention":{}},`), 1)
	if _, err := Read(bytes.NewReader(bad), testHash); err == nil || !strings.Contains(err.Error(), "version 7") {
		t.Fatalf("legacy attention: %v", err)
	}
	d = blockAttentionFixture(t)
	for _, role := range []string{"head", "before", "after", "forward"} {
		t.Run(role, func(t *testing.T) {
			data, _ := json.Marshal(d)
			var bad Descriptor
			if err := json.Unmarshal(data, &bad); err != nil {
				t.Fatal(err)
			}
			b := bad.Draft.Block
			program := b.Head.Program
			switch role {
			case "before":
				program = b.BeforeChoose[0].Program
			case "after":
				program = b.AfterChoose[0].Program
			case "forward":
				program = b.Forward[0].Program
			}
			step := program.Steps[0]
			program.Steps = make([]Step, maxProgramSteps+1)
			for i := range program.Steps {
				program.Steps[i] = step
			}
			rejectNativeMetadata(t, bad, "step count limit")
		})
	}
}

func TestBlockAttentionContextOnlyRejected(t *testing.T) {
	d := blockAttentionFixture(t)
	p := &d.Draft.Block.Forward[0]
	n := len(p.Inputs)
	p.Program.Steps = append(p.Program.Steps, Step{Inputs: []int{n, n + 2, n + 3}, Attention: &Attention{Cache: "full", Mask: "none", Cases: []AttentionCase{{Call: Function{File: "context-attention.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 3, OutputCount: 1}}}}})
	rejectNativeMetadata(t, d, "context-only forward forbids attention")
}

func TestBlockAttentionRejects(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"owner", "unknown attention cache", func(d *Descriptor) { d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cache = "absent" }},
		{"lineage key", "matching attention_update", func(d *Descriptor) { p := &d.Draft.Block.Forward[1]; p.Program.Steps[2].Inputs[1] = len(p.Inputs) }},
		{"lineage swapped", "matching attention_update", func(d *Descriptor) {
			p := &d.Draft.Block.Forward[1]
			p.Program.Steps[2].Inputs[1], p.Program.Steps[2].Inputs[2] = p.Program.Steps[2].Inputs[2], p.Program.Steps[2].Inputs[1]
		}},
		{"no preceding update", "preceding attention_update", func(d *Descriptor) {
			p := &d.Draft.Block.Forward[1]
			s := &p.Program.Steps[1]
			s.Effect = nil
			s.Call = &Function{File: "no-update.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 2, OutputCount: 2}
		}},
		{"duplicate update", "duplicate attention_update", func(d *Descriptor) {
			p := &d.Draft.Block.Forward[1]
			p.Program.Steps = append(p.Program.Steps, p.Program.Steps[1])
		}},
		{"missing array dispatch", "attention coverage", func(d *Descriptor) {
			d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cases = d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cases[:1]
		}},
		{"missing no mask dispatch", "attention coverage", func(d *Descriptor) {
			d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cases = d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cases[1:]
		}},
		{"none causal case", "attention dispatch", func(d *Descriptor) {
			a := d.Draft.Block.Forward[1].Program.Steps[2].Attention
			a.Cases[0].Mode = "causal"
		}},
		{"cursor", "cursor", func(d *Descriptor) {
			d.Draft.States = slices.Clone(d.Draft.States)
			d.Draft.States[0].Cursor = "cursor"
		}},
		{"selector attention", "before_choose forbids", func(d *Descriptor) {
			p := &d.Draft.Block.BeforeChoose[0]
			p.Program.Steps = append(p.Program.Steps, Step{Inputs: []int{0, 1, 2}, Attention: &Attention{Cache: "full", Mask: "none", Cases: []AttentionCase{{Call: Function{File: "selector-attention.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 3, OutputCount: 1}}}}})
		}},
		{"head attention", "head forbids", func(d *Descriptor) {
			d.Head.Program.Steps = append(d.Head.Program.Steps, Step{Inputs: []int{0, 1, 2}, Attention: &Attention{Cache: "full", Mask: "none", Cases: []AttentionCase{{Call: Function{File: "head-attention.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 3, OutputCount: 1}}}}})
		}},
		{"bad mode", "attention dispatch", func(d *Descriptor) { d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cases[0].Mode = "invalid" }},
		{"bad mask", "attention mask", func(d *Descriptor) { d.Draft.Block.Forward[1].Program.Steps[2].Attention.Mask = "array" }},
		{"bad array arity", "input count", func(d *Descriptor) { d.Draft.Block.Forward[1].Program.Steps[2].Attention.Cases[1].Call.InputCount = 3 }},
		{"operation conflict", "exactly one operation", func(d *Descriptor) { d.Draft.Block.Forward[1].Program.Steps[2].Range = &Range{Axis: 1, Width: 1} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := blockAttentionFixture(t)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			tc.change(&d)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
}

func TestBlockCrossOwnerLineage(t *testing.T) {
	d := blockAttentionFixture(t)
	// Reuse the target owner's valid K/V-producing prefix in the target program;
	// another owner with identical geometry is still not the same history.
	d.States = append(d.States, State{Tensor: Tensor{Name: "other-key", Shape: d.States[0].Shape, DType: "BF16"}, HistoryAxis: d.States[0].HistoryAxis, Init: "zero"}, State{Tensor: Tensor{Name: "other-value", Shape: d.States[1].Shape, DType: "BF16"}, HistoryAxis: d.States[1].HistoryAxis, Init: "zero"})
	d.Caches = append(d.Caches, Cache{Name: "other", Kind: "kv", Key: "other-key", Value: "other-value"})
	for _, profiles := range [][]Profile{d.Forward, d.Verify} {
		p := &profiles[0]
		p.Program.Steps = append(p.Program.Steps, Step{Inputs: []int{3, 4}, Effect: &Effect{Kind: "attention_update", Cache: "other"}}, Step{Inputs: []int{3, 9, 10}, Attention: &Attention{Cache: "other", Mask: "none", Cases: []AttentionCase{{Call: Function{File: "other-attention.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 3, OutputCount: 1}}}}})
	}
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	d.Forward[0].Program.Steps[4].Attention.Cache = "full"
	rejectNativeMetadata(t, d, "matching attention_update")
}

func TestBlockGeometrySelection(t *testing.T) {
	d := blockFixture(t)
	for q := 0; q <= d.Draft.Block.BlockSize; q++ {
		for _, c := range []int{0, 1, 300, d.ContextLength - q} {
			if c+q == 0 {
				continue
			}
			t.Run(fmt.Sprintf("C%d-Q%d", c, q), func(t *testing.T) {
				p, err := d.SelectBlock(c, q)
				if err != nil || p.QueryLength != q || !p.Accepts(c, q) {
					t.Fatalf("selection: %+v %v", p, err)
				}
				if p.Accepts(c, q+1) {
					t.Fatal("Q must remain exact")
				}
			})
		}
	}
	for _, g := range [][2]int{{0, 0}, {-1, 1}, {1, -1}, {0, 5}, {512, 1}} {
		if _, err := d.SelectBlock(g[0], g[1]); err == nil {
			t.Fatalf("accepted %v", g)
		}
	}
	b := d.Draft.Block
	b.Forward = append(b.Forward, b.Forward[0])
	if _, err := d.SelectBlock(1, 0); err == nil {
		t.Fatal("ambiguous selection")
	}
}

func TestBlockAttentionCoverageWriteBoundary(t *testing.T) {
	for _, mask := range []string{"none", "causal"} {
		for _, tc := range []struct {
			name       string
			minContext int
			modes      []string
			want       string
		}{
			{"complete-bank", 4, []string{"", "array"}, ""},
			{"array-only-above-window", 4, []string{"array"}, ""},
			{"at-window-requires-no-mask", 3, []string{"array"}, "incomplete attention coverage"},
			{"lower-context-requires-no-mask", 1, []string{"array"}, "incomplete attention coverage"},
			{"above-window-requires-array", 4, []string{""}, "incomplete attention coverage"},
		} {
			t.Run(mask+"/"+tc.name, func(t *testing.T) {
				d := blockAttentionFixture(t)
				p := &d.Draft.Block.Forward[1]
				p.Program.Steps[2].Attention.Mask = mask
				if p.QueryLength != 1 || d.Draft.Caches[0].Window != 4 {
					t.Fatal("fixture must use Q=1 and window=4")
				}
				if err := d.Validate(testHash); err != nil {
					t.Fatalf("complete original bank: %v", err)
				}
				if tc.minContext > 1 {
					hi := *p
					hi.Program = cloneNativeProfile(t, p.profile()).Program
					hi.Context = Span{Trace: tc.minContext, Min: tc.minContext, Max: p.Context.Max}
					p.Context.Max = tc.minContext - 1
					d.Draft.Block.Forward = append(d.Draft.Block.Forward, hi)
					p = &d.Draft.Block.Forward[len(d.Draft.Block.Forward)-1]
				}
				if err := d.Validate(testHash); err != nil {
					t.Fatalf("complete split banks: %v", err)
				}
				a := p.Program.Steps[2].Attention
				a.Cases = slices.DeleteFunc(a.Cases, func(c AttentionCase) bool { return !slices.Contains(tc.modes, c.Mode) })
				if tc.want != "" {
					rejectNativeMetadata(t, d, tc.want)
					return
				}
				data, err := Encode(d)
				if err != nil {
					t.Fatalf("Q=1 C=%d..%d mask=%s: %v", p.Context.Min, p.Context.Max, mask, err)
				}
				if _, err := Read(bytes.NewReader(data), testHash); err != nil {
					t.Fatal(err)
				}
			})
		}
	}
}

func TestBlockAttentionCoverageCausalMultiQuery(t *testing.T) {
	for _, mode := range []string{"causal", "", "array"} {
		t.Run("mode-"+mode, func(t *testing.T) {
			d := blockAttentionFixture(t)
			p := &d.Draft.Block.Forward[3]
			if p.QueryLength != 2 || d.Draft.Caches[0].Window != 4 {
				t.Fatal("fixture must use Q=2 and window=4")
			}
			a := p.Program.Steps[2].Attention
			causal := a.Cases[0]
			causal.Mode, causal.Window, causal.Call.File = "causal", 4, "attention-causal.mlxfn"
			a.Mask, a.Cases = "causal", []AttentionCase{causal}
			hi := *p
			hi.Program = cloneNativeProfile(t, p.profile()).Program
			hi.Context = Span{Trace: 3, Min: 3, Max: p.Context.Max}
			p.Context.Max = 2
			d.Draft.Block.Forward = append(d.Draft.Block.Forward, hi)
			if err := d.Validate(testHash); err != nil {
				t.Fatalf("multi-query causal banks below and above the window: %v", err)
			}
			if mode == "causal" {
				return
			}
			branch := &hi.Program.Steps[2].Attention.Cases[0]
			branch.Mode, branch.Window, branch.Call.File = mode, 0, "replacement-attention.mlxfn"
			if mode == "array" {
				branch.Call.InputCount = 4
			}
			rejectNativeMetadata(t, d, "invalid attention dispatch")
		})
	}
}

func TestAttentionCoverageOrdinaryWriteBoundary(t *testing.T) {
	for _, tc := range []struct {
		name     string
		minQuery int
		modes    []string
		want     string
	}{
		{"complete-bank", 5, []string{"", "array"}, ""},
		{"array-only-above-window", 5, []string{"array"}, ""},
		{"at-window-requires-no-mask", 4, []string{"array"}, "incomplete attention coverage"},
		{"above-window-requires-array", 5, []string{""}, "incomplete attention coverage"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := nativeAttentionFixture(t, false)
			d.Version = BlockDraftVersion
			d.Caches[0].Kind, d.Caches[0].Window = "rotating_kv", 4
			p := &d.Forward[0]
			p.Program.Steps[2] = Step{Inputs: []int{3, 5, 6}, Attention: &Attention{
				Cache: "full", Mask: "none", Cases: []AttentionCase{
					{Call: Function{File: "attention-none.mlxfn", SHA256: testHash, Compile: "raw", Shapeless: true, InputCount: 3, OutputCount: 1}},
					{Mode: "array", Call: Function{File: "attention-array.mlxfn", SHA256: testHash, Compile: "raw", Shapeless: true, InputCount: 4, OutputCount: 1}},
				},
			}}
			if err := d.Validate(testHash); err != nil {
				t.Fatalf("complete original bank: %v", err)
			}
			hi := cloneNativeProfile(t, *p)
			hi.QueryLength, hi.MinQueryLength = tc.minQuery, tc.minQuery
			p.MaxQueryLength = tc.minQuery - 1
			d.Forward = append(d.Forward, hi)
			if err := d.Validate(testHash); err != nil {
				t.Fatalf("complete split banks: %v", err)
			}
			a := d.Forward[1].Program.Steps[2].Attention
			a.Cases = slices.DeleteFunc(a.Cases, func(c AttentionCase) bool { return !slices.Contains(tc.modes, c.Mode) })
			if tc.want != "" {
				rejectNativeMetadata(t, d, tc.want)
				return
			}
			data, err := Encode(d)
			if err != nil {
				t.Fatalf("Q=%d..%d: %v", hi.MinQueryLength, hi.MaxQueryLength, err)
			}
			if _, err := Read(bytes.NewReader(data), testHash); err != nil {
				t.Fatal(err)
			}
		})
	}
}
