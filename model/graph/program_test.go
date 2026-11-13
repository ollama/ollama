package graph

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

func callProgramFixture(t *testing.T) Descriptor {
	t.Helper()
	d := mtpRangeFixture(t)
	p := &d.Forward[0]
	n := len(p.Inputs)
	refs := make([]int, n)
	for i := range refs {
		refs[i] = i
	}
	p.File, p.SHA256 = "", ""
	p.Program = &Program{Steps: []Step{
		{Inputs: refs, Call: &Function{File: "stage0.mlxfn", SHA256: testHash, Shapeless: true, InputCount: n, OutputCount: 2}},
		{Inputs: []int{n, n + 1}, Call: &Function{File: "stage1.mlxfn", SHA256: testHash, Shapeless: true, InputCount: 2, OutputCount: len(p.Outputs)}},
	}}
	for i := range p.Outputs {
		p.Program.Outputs = append(p.Program.Outputs, n+2+i)
	}
	return d
}

func selectionProgramFixture(t *testing.T) Descriptor {
	t.Helper()
	d := callProgramFixture(t)
	p := &d.Forward[0]
	n := len(p.Inputs)
	p.Shapeless = false
	short := Function{File: "short.mlxfn", SHA256: testHash, InputCount: 2, OutputCount: 3}
	scan := &Scan{
		Prepare: Function{File: "scan-prepare.mlxfn", SHA256: testHash, Shapeless: true, InputCount: 2, OutputCount: 3},
		Body:    Function{File: "scan-body.mlxfn", SHA256: testHash, InputCount: 4, OutputCount: 2},
		Axis:    1, StateInput: 1, ValueOutput: 0, StateOutput: 1,
	}
	selectStep := Step{Inputs: []int{n, n + 1}, Select: &Selection{Input: 0, Axis: 1, Cases: []Case{
		{Min: 12, Max: d.ContextLength, Scan: scan}, {Min: 1, Max: 11, Call: &short},
	}}}
	last := p.Program.Steps[1]
	last.Inputs = []int{n + 2, n + 3, n + 4}
	last.Call.InputCount = 3
	p.Program.Steps = []Step{p.Program.Steps[0], selectStep, last}
	for i := range p.Program.Outputs {
		p.Program.Outputs[i] = n + 5 + i
	}
	return d
}

func TestMTPProgramSelectionScan(t *testing.T) {
	d := selectionProgramFixture(t)
	if _, err := Encode(d); err != nil {
		t.Fatalf("call/select/scan: %v", err)
	}
	var names []string
	for _, f := range d.GraphFunctions() {
		names = append(names, f.File)
	}
	want := []string{"stage0.mlxfn", "scan-prepare.mlxfn", "scan-body.mlxfn", "short.mlxfn", "stage1.mlxfn", "head.mlxfn"}
	if !slices.Equal(names, want) {
		t.Fatalf("closure %v want %v", names, want)
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Step)
	}{
		{"two ops", "exactly one", func(s *Step) { s.Call = s.Select.Cases[1].Call }},
		{"input", "selection input", func(s *Step) { s.Select.Input = 2 }},
		{"negative input", "selection input", func(s *Step) { s.Select.Input = -1 }},
		{"axis", "axis", func(s *Step) { s.Select.Axis = 8 }},
		{"negative axis", "axis", func(s *Step) { s.Select.Axis = -1 }},
		{"empty cases", "case count", func(s *Step) { s.Select.Cases = nil }},
		{"gap", "coverage", func(s *Step) { s.Select.Cases[0].Min = 13 }},
		{"missing tail", "coverage", func(s *Step) { s.Select.Cases[0].Max-- }},
		{"overlap", "overlap", func(s *Step) { s.Select.Cases[0].Min = 11 }},
		{"invalid interval", "interval", func(s *Step) { s.Select.Cases[0].Min = -1 }},
		{"both leaves", "exactly one", func(s *Step) { s.Select.Cases[0].Call = s.Select.Cases[1].Call }},
		{"no leaf", "exactly one", func(s *Step) { s.Select.Cases[0].Scan = nil }},
		{"branch arity", "output count", func(s *Step) { s.Select.Cases[1].Call.OutputCount = 2 }},
		{"prepare arity", "input count", func(s *Step) { s.Select.Cases[0].Scan.Prepare.InputCount = 1 }},
		{"prepare empty", "output count", func(s *Step) { s.Select.Cases[0].Scan.Prepare.OutputCount = 0 }},
		{"body arity", "input count", func(s *Step) { s.Select.Cases[0].Scan.Body.InputCount = 3 }},
		{"body outputs", "two outputs", func(s *Step) { s.Select.Cases[0].Scan.Body.OutputCount = 3 }},
		{"scan axis", "axis", func(s *Step) { s.Select.Cases[0].Scan.Axis = -1 }},
		{"state input", "state input", func(s *Step) { s.Select.Cases[0].Scan.StateInput = 2 }},
		{"negative state input", "state input", func(s *Step) { s.Select.Cases[0].Scan.StateInput = -1 }},
		{"value output", "output indices", func(s *Step) { s.Select.Cases[0].Scan.ValueOutput = 2 }},
		{"same output", "output indices", func(s *Step) { s.Select.Cases[0].Scan.ValueOutput = 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := selectionProgramFixture(t)
			tc.change(&bad.Forward[0].Program.Steps[1])
			if err := bad.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
	// A direct scan has the same three-array result contract.
	s := &d.Forward[0].Program.Steps[1]
	s.Scan = s.Select.Cases[0].Scan
	s.Select = nil
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
}

func TestMTPProgramInventoryConflictsAndLimits(t *testing.T) {
	d := callProgramFixture(t)
	first := d.Forward[0].Program.Steps[0]
	d.Forward[0].Program.Steps = append(d.Forward[0].Program.Steps, first)
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	if got := len(d.GraphFunctions()); got != 3 {
		t.Fatalf("duplicate leaf not deduplicated: %d", got)
	}
	for _, tc := range []struct {
		name   string
		change func(*Function)
	}{
		{"hash", func(f *Function) { f.SHA256 = strings.Repeat("b", 64) }},
		{"mode", func(f *Function) { f.Shapeless = !f.Shapeless }},
		{"outputs", func(f *Function) { f.OutputCount++ }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := callProgramFixture(t)
			step := bad.Forward[0].Program.Steps[0]
			f := *step.Call
			tc.change(&f)
			step.Call = &f
			bad.Forward[0].Program.Steps = append(bad.Forward[0].Program.Steps, step)
			if err := bad.Validate(testHash); err == nil || !strings.Contains(err.Error(), "conflicting graph function") {
				t.Fatalf("conflict not rejected: %v", err)
			}
		})
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Program)
	}{
		{"steps", "step count", func(p *Program) { p.Steps = slices.Repeat(p.Steps[:1], maxProgramSteps+1) }},
		{"slots", "slot count", func(p *Program) {
			p.Steps[0].Call.OutputCount = maxFunctionPorts
			p.Steps[1].Call.OutputCount = maxFunctionPorts
		}},
		{"refs", "reference count", func(p *Program) {
			s := p.Steps[0]
			s.Inputs = make([]int, maxFunctionPorts)
			s.Call.InputCount = maxFunctionPorts
			s.Call.OutputCount = 1
			p.Steps = slices.Repeat([]Step{s}, 33)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := callProgramFixture(t)
			tc.change(bad.Forward[0].Program)
			if err := bad.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
}

func TestMTPProgramCalls(t *testing.T) {
	d := callProgramFixture(t)
	if _, err := Encode(d); err != nil {
		t.Fatalf("staged call program: %v", err)
	}
	want := []Function{
		*d.Forward[0].Program.Steps[0].Call, *d.Forward[0].Program.Steps[1].Call,
		{File: d.Head.File, SHA256: testHash, InputCount: 2, OutputCount: 1},
	}
	if got := d.GraphFunctions(); !reflect.DeepEqual(got, want) {
		t.Fatalf("functions: %+v want %+v", got, want)
	}
	files := d.GraphFiles()
	if len(files) != len(want) {
		t.Fatalf("files: %v", files)
	}
	for i, f := range want {
		if files[i] != (File{File: f.File, SHA256: f.SHA256}) {
			t.Fatalf("file %d: %+v", i, files[i])
		}
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"two representations", "file or program", func(d *Descriptor) { d.Forward[0].File = "other.mlxfn"; d.Forward[0].SHA256 = testHash }},
		{"partial file", "file or program", func(d *Descriptor) { d.Forward[0].SHA256 = testHash }},
		{"empty steps", "step count", func(d *Descriptor) { d.Forward[0].Program.Steps = nil }},
		{"no op", "exactly one", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call = nil }},
		{"future ref", "reference", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Inputs[0] = len(d.Forward[0].Inputs) }},
		{"negative ref", "reference", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Inputs[0] = -1 }},
		{"call arity", "input count", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call.InputCount++ }},
		{"no outputs", "output count", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call.OutputCount = 0 }},
		{"output arity", "program output", func(d *Descriptor) { d.Forward[0].Program.Outputs = d.Forward[0].Program.Outputs[:1] }},
		{"output ref", "reference", func(d *Descriptor) { d.Forward[0].Program.Outputs[0] = 99999 }},
		{"bad hash", "digest", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call.SHA256 = "bad" }},
		{"traversal", "member", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call.File = "../stage.mlxfn" }},
		{"bad suffix", "suffix", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call.File = "stage.bin" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := callProgramFixture(t)
			tc.change(&bad)
			if err := bad.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
	// The final mapping may return an original input; repeated operands are legal.
	p := &d.Forward[0]
	p.Program.Steps[1].Inputs = []int{0, 0}
	p.Program.Outputs = slices.Repeat([]int{0}, len(p.Outputs))
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
}
