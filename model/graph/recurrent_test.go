package graph

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func recurrentFunction(name string, inputs, outputs int) Function {
	return Function{File: name + ".mlxfn", SHA256: testHash, Shapeless: true, Compile: "raw", InputCount: inputs, OutputCount: outputs}
}

func recurrentFixture(t *testing.T, short int) Descriptor {
	t.Helper()
	d := nativeNumericalFixture(t)
	d.States = []State{
		{Tensor: Tensor{Name: "conv", Shape: []int{1, 3, 12}, DType: "BF16"}, Init: "zero"},
		{Tensor: Tensor{Name: "delta", Shape: []int{1, 2, 3, 4}, DType: "F32"}, Init: "zero"},
	}
	d.Caches = []Cache{{Name: "rec", Kind: "recurrent", Conv: "conv", Recurrent: "delta"}}
	r := &Recurrent{Cache: "rec", Prepare: recurrentFunction("rec-prepare", 5, 5), Row: recurrentFunction("rec-row", 6, 2), Long: []RecurrentCase{
		{Min: short + 1, Max: d.ContextLength, Call: recurrentFunction("rec-long", 7, 2), Length: true},
	}}
	for q := 1; q <= short; q++ {
		r.Short = append(r.Short, recurrentFunction(fmt.Sprintf("rec-short-%d", q), 5, 2))
		f := recurrentFunction(fmt.Sprintf("rec-capture-%d", q), 5, q+1)
		if q == 1 {
			f = r.Short[0]
		}
		r.Capture = append(r.Capture, f)
	}
	p := &d.Forward[0]
	before := recurrentFunction("before", 3, 4)
	conv := recurrentFunction("conv", 2, 2)
	after := recurrentFunction("after", 1, 1)
	p.Program = &Program{Steps: []Step{
		{Inputs: []int{0, 1, 2}, Call: &before},                                     // 3: activation; 4: BA; 5: bias; 6: decay.
		{Inputs: []int{3}, Effect: &Effect{Kind: "recurrent_read", Cache: "rec"}},   // 7: conv; 8: delta.
		{Inputs: []int{3, 7}, Call: &conv},                                          // 9: activated; 10: concat.
		{Inputs: []int{10, 9, 4, 5, 6, 8}, Recurrent: r},                            // 11: Y.
		{Inputs: []int{11}, Call: &after},                                           // 12: projection.
		{Inputs: []int{12}, Effect: &Effect{Kind: "recurrent_write", Cache: "rec"}}, // 13: identity.
	}, Outputs: []int{13}}
	return d
}

func TestRecurrentAdmission(t *testing.T) {
	for _, short := range []int{1, 3, 12} {
		t.Run(fmt.Sprint(short), func(t *testing.T) {
			d := recurrentFixture(t, short)
			if _, err := Encode(d); err != nil {
				t.Fatalf("complete recurrent recipe rejected: %v", err)
			}
			if _, err := d.SelectForwardExtents(d.ContextLength, nil); err != nil {
				t.Fatal(err)
			}
		})
	}
	d := recurrentFixture(t, 3)
	d.ContextLength, d.Forward[0].MaxQueryLength = 3, 3
	d.Forward[0].Program.Steps[3].Recurrent.Long = []RecurrentCase{}
	if _, err := Encode(d); err != nil {
		t.Fatalf("short-only context: %v", err)
	}
}

func TestRecurrentFunctionClosure(t *testing.T) {
	d := recurrentFixture(t, 3)
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil || !reflect.DeepEqual(got, d) {
		t.Fatalf("recurrent wire round trip: %v", err)
	}
	var names []string
	for _, f := range got.GraphFunctions() {
		names = append(names, f.File)
	}
	want := []string{"prepare.mlxfn", "before.mlxfn", "conv.mlxfn", "rec-short-1.mlxfn", "rec-short-2.mlxfn", "rec-short-3.mlxfn", "rec-capture-2.mlxfn", "rec-capture-3.mlxfn", "rec-prepare.mlxfn", "rec-row.mlxfn", "rec-long.mlxfn", "after.mlxfn", "head.mlxfn"}
	if !slices.Equal(names, want) {
		t.Fatalf("nested function closure: got %v, want %v", names, want)
	}
	files := got.GraphFiles()
	if len(files) != len(want) {
		t.Fatalf("member count %d, want %d", len(files), len(want))
	}
	for i, f := range files {
		if f.File != want[i] || f.SHA256 != testHash {
			t.Fatalf("member %d: %+v", i, f)
		}
	}
}

func recurrentLeaves(r *Recurrent) map[string]*Function {
	return map[string]*Function{"short": &r.Short[1], "capture": &r.Capture[1], "prepare": &r.Prepare, "row": &r.Row, "long": &r.Long[0].Call}
}

func TestRecurrentFunctionPolicyAndIdentity(t *testing.T) {
	for _, leaf := range []string{"short", "capture", "prepare", "row", "long"} {
		t.Run(leaf, func(t *testing.T) {
			d := recurrentFixture(t, 3)
			recurrentLeaves(d.Forward[0].Program.Steps[3].Recurrent)[leaf].Compile = "auto"
			rejectNativeMetadata(t, d, "invalid compilation policy")
		})
	}
	for _, field := range []string{"hash", "compile", "shapeless"} {
		t.Run("shared-"+field, func(t *testing.T) {
			d := recurrentFixture(t, 3)
			d.Verify = []Profile{cloneNativeProfile(t, d.Forward[0])}
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			f := &d.Verify[0].Program.Steps[3].Recurrent.Row
			switch field {
			case "hash":
				f.SHA256 = strings.Repeat("b", 64)
			case "compile":
				f.Compile = "fixed"
			case "shapeless":
				f.Shapeless = !f.Shapeless
			}
			rejectNativeMetadata(t, d, "conflicting graph function rec-row.mlxfn")
		})
	}
}

func TestRecurrentResourceAccounting(t *testing.T) {
	t.Run("operations", func(t *testing.T) {
		d := recurrentFixture(t, 1)
		p := &d.Forward[0]
		r := p.Program.Steps[3].Recurrent
		longCount := maxProgramSteps - len(p.Program.Steps) - 2*len(r.Short) - 2
		d.ContextLength = longCount + 1
		p.MaxQueryLength = d.ContextLength
		r.Long = nil
		for q := 2; q <= d.ContextLength; q++ {
			r.Long = append(r.Long, RecurrentCase{Min: q, Max: q, Call: recurrentFunction("shared-long", 6, 2)})
		}
		if _, err := Encode(d); err != nil {
			t.Fatalf("exact operation budget: %v", err)
		}
		d.ContextLength++
		p.MaxQueryLength = d.ContextLength
		r.Long = append(r.Long, RecurrentCase{Min: d.ContextLength, Max: d.ContextLength, Call: recurrentFunction("shared-long", 6, 2)})
		rejectNativeMetadata(t, d, "program operation count limit")
	})
	t.Run("nested arity references", func(t *testing.T) {
		d := recurrentFixture(t, 1500)
		d.ContextLength = 1600
		d.Forward[0].MaxQueryLength = d.ContextLength
		d.Forward[0].Program.Steps[3].Recurrent.Long[0].Max = d.ContextLength
		rejectNativeMetadata(t, d, "program reference count limit")
	})
}

func TestRecurrentSegmentsAndSignatures(t *testing.T) {
	d := recurrentFixture(t, 3)
	r := d.Forward[0].Program.Steps[3].Recurrent
	r.Long = []RecurrentCase{
		{Min: 16, Max: d.ContextLength, Call: recurrentFunction("long-length", 7, 2), Length: true},
		{Min: 4, Max: 15, Call: recurrentFunction("long-fast", 6, 2)},
	}
	first := cloneNativeProfile(t, d.Forward[0])
	first.MaxQueryLength = 2
	d.Forward[0].QueryLength, d.Forward[0].MinQueryLength = 3, 3
	d.Forward = append(d.Forward, first)
	before, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Encode(d); err != nil {
		t.Fatalf("bounded profiles with complete unordered segment banks: %v", err)
	}
	after, err := json.Marshal(d)
	if err != nil || !bytes.Equal(before, after) {
		t.Fatalf("validation changed caller's case order: %v", err)
	}
	// Even the Q1..2 profile must retain the full sparse-segment bank.
	d.Forward[1].Program.Steps[3].Recurrent.Long[0].Max--
	rejectNativeMetadata(t, d, "incomplete recurrent long coverage")

	for _, tc := range []struct {
		name, want string
		change     func(*Recurrent)
	}{
		{"empty short", "short/capture bank length", func(r *Recurrent) { r.Short = []Function{} }},
		{"unequal banks", "short/capture bank length", func(r *Recurrent) { r.Capture = r.Capture[:2] }},
		{"Q1 reuse", "capture Q1 must reuse", func(r *Recurrent) { r.Capture[0].File = "other.mlxfn" }},
		{"short inputs", "input count mismatch/limit", func(r *Recurrent) { r.Short[1].InputCount++ }},
		{"short outputs", "requires 2 outputs", func(r *Recurrent) { r.Short[1].OutputCount++ }},
		{"capture inputs", "input count mismatch/limit", func(r *Recurrent) { r.Capture[1].InputCount-- }},
		{"capture interiors", "requires 4 outputs", func(r *Recurrent) { r.Capture[2].OutputCount-- }},
		{"prepare inputs", "input count mismatch/limit", func(r *Recurrent) { r.Prepare.InputCount-- }},
		{"prepare outputs", "requires 5 outputs", func(r *Recurrent) { r.Prepare.OutputCount-- }},
		{"row inputs", "input count mismatch/limit", func(r *Recurrent) { r.Row.InputCount-- }},
		{"row outputs", "requires 2 outputs", func(r *Recurrent) { r.Row.OutputCount++ }},
		{"long scalar missing", "input count mismatch/limit", func(r *Recurrent) { r.Long[0].Call.InputCount-- }},
		{"long scalar unexpected", "input count mismatch/limit", func(r *Recurrent) { r.Long[0].Length = false }},
		{"long outputs", "requires 2 outputs", func(r *Recurrent) { r.Long[0].Call.OutputCount++ }},
		{"gap", "coverage gap/overlap", func(r *Recurrent) { r.Long[0].Min++ }},
		{"overlap", "coverage gap/overlap", func(r *Recurrent) { r.Long = append(r.Long, r.Long[0]) }},
		{"short overlap", "invalid recurrent long interval", func(r *Recurrent) { r.Long[0].Min-- }},
		{"bad interval", "invalid recurrent long interval", func(r *Recurrent) { r.Long[0].Min = r.Long[0].Max + 1 }},
		{"context overflow", "invalid recurrent long interval", func(r *Recurrent) { r.Long[0].Max++ }},
		{"missing long", "incomplete recurrent long coverage", func(r *Recurrent) { r.Long = []RecurrentCase{} }},
		{"short digest", "invalid digest", func(r *Recurrent) { r.Short[1].SHA256 = "bad" }},
		{"capture member", "invalid function member", func(r *Recurrent) { r.Capture[1].File = "../escape.mlxfn" }},
		{"prepare suffix", "invalid graph member suffix", func(r *Recurrent) { r.Prepare.File = "prepare.json" }},
		{"port overflow", "function output count limit", func(r *Recurrent) { r.Row.OutputCount = maxFunctionPorts + 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := recurrentFixture(t, 3)
			tc.change(d.Forward[0].Program.Steps[3].Recurrent)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
}

func TestRecurrentOwnerSequence(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Program)
	}{
		{"missing read", "one preceding recurrent_read", func(p *Program) {
			f := recurrentFunction("no-read", 1, 2)
			p.Steps[1].Effect, p.Steps[1].Call = nil, &f
		}},
		{"missing recurrence", "one preceding recurrent", func(p *Program) {
			f := recurrentFunction("no-rec", 6, 1)
			p.Steps[3].Recurrent, p.Steps[3].Call = nil, &f
		}},
		{"missing write", "missing recurrent_read/recurrent/recurrent_write", func(p *Program) {
			f := recurrentFunction("no-write", 1, 1)
			p.Steps[5].Effect, p.Steps[5].Call = nil, &f
		}},
		{"duplicate read", "duplicate/out-of-order recurrent_read", func(p *Program) { p.Steps = append(p.Steps, p.Steps[1]) }},
		{"duplicate recurrence", "one preceding recurrent_read", func(p *Program) { p.Steps = append(p.Steps, p.Steps[3]) }},
		{"duplicate write", "one preceding recurrent", func(p *Program) { p.Steps = append(p.Steps, p.Steps[5]) }},
		{"early write", "one preceding recurrent", func(p *Program) {
			p.Steps = slices.Insert(p.Steps, 1, Step{Inputs: []int{3}, Effect: &Effect{Kind: "recurrent_write", Cache: "rec"}})
		}},
		{"wrong delta slot", "prior delta must be matching recurrent_read output", func(p *Program) { p.Steps[3].Inputs[5] = 7 }},
		{"numerical delta", "prior delta must be matching recurrent_read output", func(p *Program) { p.Steps[3].Inputs[5] = 6 }},
		{"unknown read owner", "recurrent_read requires recurrent cache", func(p *Program) { p.Steps[1].Effect.Cache = "absent" }},
		{"unknown recurrence owner", "recurrent requires recurrent cache", func(p *Program) { p.Steps[3].Recurrent.Cache = "absent" }},
		{"unknown write owner", "recurrent_write requires recurrent cache", func(p *Program) { p.Steps[5].Effect.Cache = "absent" }},
		{"read arity", "recurrent_read requires exactly one input", func(p *Program) { p.Steps[1].Inputs = []int{3, 4} }},
		{"recurrence arity", "recurrent requires exactly six inputs", func(p *Program) { p.Steps[3].Inputs = p.Steps[3].Inputs[:5] }},
		{"write arity", "recurrent_write requires exactly one input", func(p *Program) { p.Steps[5].Inputs = []int{} }},
		{"negative input", "invalid backward reference", func(p *Program) { p.Steps[3].Inputs[0] = -1 }},
		{"future input", "invalid backward reference", func(p *Program) { p.Steps[3].Inputs[0] = 11 }},
		{"extra result", "output reference 14 out of bounds", func(p *Program) { p.Outputs[0] = 14 }},
		{"call conflict", "exactly one operation", func(p *Program) { p.Steps[3].Call = p.Steps[0].Call }},
		{"effect conflict", "exactly one operation", func(p *Program) { p.Steps[3].Effect = p.Steps[1].Effect }},
		{"select conflict", "exactly one operation", func(p *Program) { p.Steps[3].Select = &Selection{Cases: []Case{}} }},
		{"scan conflict", "exactly one operation", func(p *Program) { p.Steps[3].Scan = &Scan{} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := recurrentFixture(t, 3)
			tc.change(d.Forward[0].Program)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
}

func TestRecurrentMixedOwners(t *testing.T) {
	d := recurrentFixture(t, 3)
	other := recurrentFixture(t, 3)
	other.States[0].Name, other.States[1].Name = "other-conv", "other-delta"
	d.States = append(d.States, other.States...)
	d.Caches = append(d.Caches, Cache{Name: "other", Kind: "recurrent", Conv: "other-conv", Recurrent: "other-delta"})
	r := other.Forward[0].Program.Steps[3].Recurrent
	r.Cache = "other"
	p := d.Forward[0].Program
	p.Steps = append(p.Steps,
		Step{Inputs: []int{3}, Effect: &Effect{Kind: "recurrent_read", Cache: "other"}},
		Step{Inputs: []int{3, 14}, Call: p.Steps[2].Call},
		Step{Inputs: []int{17, 16, 4, 5, 6, 15}, Recurrent: r},
		Step{Inputs: []int{18}, Call: p.Steps[4].Call},
		Step{Inputs: []int{19}, Effect: &Effect{Kind: "recurrent_write", Cache: "other"}},
	)
	kv := nativeAttentionFixture(t, false)
	d.States = append(d.States, kv.States...)
	d.Caches = append(d.Caches, kv.Caches...)
	p.Steps = append(p.Steps, Step{Inputs: []int{3, 4}, Effect: &Effect{Kind: "attention_update", Cache: "full"}})
	slices.Reverse(d.Caches)
	if _, err := Encode(d); err != nil {
		t.Fatalf("mixed owners: %v", err)
	}
	p.Steps[8].Inputs[5] = 8
	rejectNativeMetadata(t, d, "prior delta must be matching recurrent_read output")
	p.Steps[8].Inputs[5] = 15
	for _, i := range []int{1, 3, 5} {
		t.Run(fmt.Sprintf("wrong kind step %d", i), func(t *testing.T) {
			bad := d
			bad.Forward = []Profile{cloneNativeProfile(t, d.Forward[0])}
			s := &bad.Forward[0].Program.Steps[i]
			if s.Effect != nil {
				s.Effect.Cache = "full"
			} else {
				s.Recurrent.Cache = "full"
			}
			rejectNativeMetadata(t, bad, "requires recurrent cache")
		})
	}
	p.Steps[11].Effect.Cache = "rec"
	rejectNativeMetadata(t, d, "attention_update requires kv cache")
}

func recurrentMTPFixture(t *testing.T) Descriptor {
	t.Helper()
	d := recurrentFixture(t, 3)
	d.Verify = []Profile{cloneNativeProfile(t, d.Forward[0])}
	draft := recurrentFixture(t, 3)
	draft.States[0].Name, draft.States[1].Name = "draft-conv", "draft-delta"
	draft.Caches = []Cache{{Name: "draft-rec", Kind: "recurrent", Conv: "draft-conv", Recurrent: "draft-delta"}}
	p := &draft.Forward[0]
	n := len(p.Inputs)
	p.Inputs = append(p.Inputs, Port{Role: "conditioning", Name: "hidden"})
	for i := range p.Program.Steps {
		s := &p.Program.Steps[i]
		for j, ref := range s.Inputs {
			if ref >= n {
				s.Inputs[j]++
			}
		}
		if s.Effect != nil {
			s.Effect.Cache = "draft-rec"
		}
		if s.Recurrent != nil {
			s.Recurrent.Cache = "draft-rec"
		}
	}
	p.Program.Outputs[0]++
	d.Draft = &Draft{Method: "mtp", Conditioning: "normalized_hidden", States: draft.States, Caches: draft.Caches, Forward: draft.Forward}
	d.Head.MinQueryLength, d.Head.MaxQueryLength = 1, d.ContextLength
	return d
}

func TestRecurrentVerificationAndDraft(t *testing.T) {
	d := recurrentMTPFixture(t)
	if _, err := Encode(d); err != nil {
		t.Fatalf("owner-snapshot verification and independent draft: %v", err)
	}
	for _, q := range []int{1, 2, 4, 19, d.ContextLength} {
		if _, err := d.SelectVerification(q, nil); err != nil {
			t.Fatal(err)
		}
		if _, err := d.SelectDraft(q, nil); err != nil {
			t.Fatal(err)
		}
	}
	for _, role := range []string{"forward", "verification", "draft"} {
		t.Run(role, func(t *testing.T) {
			d := recurrentMTPFixture(t)
			p := &d.Forward[0]
			if role == "verification" {
				p = &d.Verify[0]
			}
			if role == "draft" {
				p = &d.Draft.Forward[0]
			}
			p.Outputs[0] = Port{Role: "boundary", Name: "conv"}
			rejectNativeMetadata(t, d, "invalid "+role+" ports")
		})
	}
	d.Draft.Forward[0].Program.Steps[1].Effect.Cache = "rec"
	rejectNativeMetadata(t, d, "recurrent_read requires recurrent cache")
	d = recurrentMTPFixture(t)
	d.Head.Program.Steps = append(d.Head.Program.Steps, Step{Inputs: []int{0, 0, 0, 0, 0, 0}, Recurrent: d.Forward[0].Program.Steps[3].Recurrent})
	rejectNativeMetadata(t, d, "head forbids cache effects")
}

func TestRecurrentGeometryAndWire(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"conv dtype", "invalid convolution geometry", func(d *Descriptor) { d.States[0].DType = "I32" }},
		{"conv rank", "invalid convolution geometry", func(d *Descriptor) { d.States[0].Shape = []int{1, 3} }},
		{"conv batch", "invalid convolution geometry", func(d *Descriptor) { d.States[0].Shape[0] = 2 }},
		{"delta dtype", "invalid recurrence geometry", func(d *Descriptor) { d.States[1].DType = "BF16" }},
		{"delta rank", "invalid recurrence geometry", func(d *Descriptor) { d.States[1].Shape = []int{1, 3, 4} }},
		{"cursor", "unexpected recurrent history", func(d *Descriptor) { d.States[0].Cursor = "cursor" }},
		{"init", "invalid component init", func(d *Descriptor) { d.States[0].Init = "history_cursor" }},
		{"state input", "invalid forward ports", func(d *Descriptor) { d.Forward[0].Inputs[2] = Port{Role: "state", Name: "conv"} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := recurrentFixture(t, 3)
			tc.change(&d)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
	data, err := Encode(recurrentFixture(t, 3))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ old, replacement, want string }{
		{`"inputs":[10,9,4,5,6,8]`, `"inputs":[{},9,4,5,6,8]`, "cannot unmarshal object"},
		{`"short":[`, `"schedule":[],"short":[`, `unknown field "schedule"`},
		{`"length":true`, `"length":null`, "null JSON value"},
	} {
		bad := bytes.Replace(data, []byte(tc.old), []byte(tc.replacement), 1)
		if bytes.Equal(data, bad) {
			t.Fatal("wire mutation missed")
		}
		if _, err := Read(bytes.NewReader(bad), testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("non-array/undeclared metadata: want %s, got %v", tc.want, err)
		}
	}
	for version := 1; version < NativeVersion; version++ {
		d := callProgramFixture(t)
		d.Version = version
		d.Forward[0].Program.Steps[0].Recurrent = recurrentFixture(t, 3).Forward[0].Program.Steps[3].Recurrent
		rejectNativeMetadata(t, d, "recurrent recipes require version 6")
	}
}

func TestRecurrentMemberAdmission(t *testing.T) {
	d := recurrentFixture(t, 3)
	dir, base := writeFixture(t)
	d.Assets = base.Assets
	payload := []byte("CPU metadata fixture, not an executable recurrent archive")
	digest := fmt.Sprintf("%x", sha256.Sum256(payload))
	d.Preparation.SHA256 = digest
	for _, p := range []*Profile{&d.Forward[0], &d.Head} {
		for _, s := range p.Program.Steps {
			if s.Call != nil {
				s.Call.SHA256 = digest
			}
			if r := s.Recurrent; r != nil {
				for i := range r.Short {
					r.Short[i].SHA256, r.Capture[i].SHA256 = digest, digest
				}
				r.Prepare.SHA256, r.Row.SHA256 = digest, digest
				for i := range r.Long {
					r.Long[i].Call.SHA256 = digest
				}
			}
		}
	}
	for _, f := range d.GraphFiles() {
		if err := os.WriteFile(filepath.Join(dir, f.File), payload, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "graph.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := Admit(dir, testHash)
	if err != nil || len(a.GraphPaths) != 13 {
		t.Fatalf("complete recurrent member admission: %v", err)
	}
	for _, f := range d.GraphFiles() {
		path := filepath.Join(dir, f.File)
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil || a.GraphPaths[f.File] != resolved {
			t.Fatalf("missing member %s", f.File)
		}
		if err := os.WriteFile(path, []byte("corrupt"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), "digest mismatch for "+f.File) {
			t.Fatalf("nested member %s not checked: %v", f.File, err)
		}
		if err := os.WriteFile(path, payload, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := Admit(dir, testHash); err != nil {
		t.Fatal(err)
	}
}

func TestRecurrentTokenShapePort(t *testing.T) {
	for _, role := range []string{"forward", "verification", "draft"} {
		t.Run(role, func(t *testing.T) {
			d := recurrentMTPFixture(t)
			p := &d.Forward[0]
			if role == "verification" {
				p = &d.Verify[0]
			}
			if role == "draft" {
				p = &d.Draft.Forward[0]
			}
			n := len(p.Inputs)
			p.Inputs = append(p.Inputs, Port{Role: "shape", Name: "tokens"})
			for i := range p.Program.Steps {
				for j, ref := range p.Program.Steps[i].Inputs {
					if ref >= n {
						p.Program.Steps[i].Inputs[j]++
					}
				}
			}
			p.Program.Outputs[0]++
			conv := &p.Program.Steps[2]
			conv.Inputs = append(conv.Inputs, n)
			conv.Call.InputCount++
			conv.Call.File = "conv-shape.mlxfn"
			if _, err := Encode(d); err != nil {
				t.Fatalf("optional token shape operand: %v", err)
			}
			p.Inputs[n].Name = "hidden"
			rejectNativeMetadata(t, d, "invalid "+role+" ports")
			p.Inputs[n].Name = "tokens"
			p.Inputs[2] = p.Inputs[n]
			rejectNativeMetadata(t, d, "invalid "+role+" ports")
		})
	}
	t.Run("head", func(t *testing.T) {
		d := recurrentMTPFixture(t)
		d.Head.Inputs = append(d.Head.Inputs, Port{Role: "shape", Name: "tokens"})
		rejectNativeMetadata(t, d, "invalid head ports")
	})
	for version := 1; version < NativeVersion; version++ {
		t.Run(fmt.Sprintf("legacy-%d", version), func(t *testing.T) {
			d := fixture(t)
			switch version {
			case 3:
				d = cacheFixture(t)
			case 4:
				d = modelContextFixture(t)
			case 5:
				d = callProgramFixture(t)
			}
			d.Version = version
			if _, err := Encode(d); err != nil {
				t.Fatal(err)
			}
			d.Forward[0].Inputs = append(d.Forward[0].Inputs, Port{Role: "shape", Name: "tokens"})
			rejectNativeMetadata(t, d, "invalid forward ports")
		})
	}
}

func TestRecurrentLegacyWirePresence(t *testing.T) {
	for _, version := range []int{1, 2, 3, 4, 5} {
		base := fixture(t)
		switch version {
		case 3:
			base = cacheFixture(t)
		case 4:
			base = modelContextFixture(t)
		case 5:
			base = callProgramFixture(t)
		}
		base.Version = version
		clean, err := Encode(base)
		if err != nil {
			t.Fatalf("legacy positive v%d: %v", version, err)
		}
		for _, value := range []string{"{}", "null"} {
			t.Run(fmt.Sprintf("v%d/%s", version, value), func(t *testing.T) {
				var raw map[string]json.RawMessage
				if err := json.Unmarshal(clean, &raw); err != nil {
					t.Fatal(err)
				}
				original := slices.Clone(raw["forward"])
				raw["forward"] = json.RawMessage(`[{"program":{"steps":[{"ReCuRrEnT":` + value + `}],"outputs":[]}}]`)
				data, err := json.Marshal(raw)
				if err != nil {
					t.Fatal(err)
				}
				// Typed decoding sees the legacy profile, not the shadowed extension.
				data = append(data[:len(data)-1], []byte(`,"FORWARD":`)...)
				data = append(data, original...)
				data = append(data, '}')
				want := "recurrent recipes require version 6"
				if value == "null" {
					want = "null JSON value"
				}
				if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("legacy recurrent field: want %s, got %v", want, err)
				}
			})
		}
	}
}
