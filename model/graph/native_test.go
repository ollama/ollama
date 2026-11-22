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

func nativeNumericalFixture(t *testing.T) Descriptor {
	t.Helper()
	d := fixture(t)
	d.Version = NativeVersion
	d.States = []State{}
	d.Preparation = &Preparation{File: "prepare.mlxfn", SHA256: testHash, Inputs: []Port{{Role: "weight", Name: "embedding"}}, Outputs: []Tensor{{Name: "packed", DType: "BF16", Shape: []int{8, 4}}}}
	d.Forward = []Profile{{
		QueryLength: 1, MinQueryLength: 1, MaxQueryLength: d.ContextLength,
		Inputs:  []Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}, {Role: "prepared", Name: "packed"}},
		Outputs: []Port{{Role: "hidden", Name: "hidden"}},
		Program: &Program{Steps: []Step{{Inputs: []int{0, 1, 2}, Call: &Function{File: "forward.mlxfn", SHA256: testHash, Shapeless: true, Compile: "raw", InputCount: 3, OutputCount: 1}}}, Outputs: []int{3}},
	}}
	d.Head = Profile{
		QueryLength: 1, Inputs: []Port{{Role: "hidden", Name: "hidden"}, {Role: "prepared", Name: "packed"}}, Outputs: []Port{{Role: "logits", Name: "logits"}},
		Program: &Program{Steps: []Step{{Inputs: []int{0, 1}, Call: &Function{File: "head.mlxfn", SHA256: testHash, Compile: "fixed", InputCount: 2, OutputCount: 1}}}, Outputs: []int{2}},
	}
	return d
}

func TestNativeCompilePolicies(t *testing.T) {
	if Version != 2 || LegacyVersion != 1 || CacheVersion != 3 || ModelContextVersion != 4 || MTPVersion != 5 || NativeVersion != 6 {
		t.Fatal("version defaults changed")
	}
	for _, policy := range []string{"raw", "fixed", "shapeless"} {
		for _, shapeless := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/archive-shapeless-%t", policy, shapeless), func(t *testing.T) {
				d := nativeNumericalFixture(t)
				f := d.Forward[0].Program.Steps[0].Call
				f.Compile, f.Shapeless = policy, shapeless
				data, err := Encode(d)
				if err != nil {
					t.Fatalf("independent compile/archive policy: %v", err)
				}
				got, err := Read(bytes.NewReader(data), testHash)
				if err != nil || !reflect.DeepEqual(d, got) {
					t.Fatalf("round trip: %v", err)
				}
				functions := got.GraphFunctions()
				want := []Function{{File: "prepare.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 1, OutputCount: 1}, *f, *d.Head.Program.Steps[0].Call}
				if !slices.Equal(functions, want) {
					t.Fatalf("function identity: %+v want %+v", functions, want)
				}
			})
		}
	}
	for _, policy := range []string{"", "auto", "RAW", "compile", " fixed"} {
		t.Run("reject-"+policy, func(t *testing.T) {
			d := nativeNumericalFixture(t)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			d.Forward[0].Program.Steps[0].Call.Compile = policy
			rejectNativeMetadata(t, d, "invalid compilation policy")
		})
	}
	for _, profile := range []string{"forward", "head"} {
		t.Run("requires-program-"+profile, func(t *testing.T) {
			d := nativeNumericalFixture(t)
			p := &d.Forward[0]
			if profile == "head" {
				p = &d.Head
			}
			p.Program = nil
			p.File, p.SHA256, p.Shapeless = profile+".mlxfn", testHash, true
			rejectNativeMetadata(t, d, "version 6 requires numerical programs")
		})
	}
}

func rejectNativeMetadata(t *testing.T, d Descriptor, want string) {
	t.Helper()
	if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("Validate: want %q, got %v", want, err)
	}
	data, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "graph.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("Admit: want %q before asset access, got %v", want, err)
	}
}

func TestNativeCompileMemberIdentity(t *testing.T) {
	d := nativeNumericalFixture(t)
	step := d.Forward[0].Program.Steps[0]
	f := *step.Call
	step.Call = &f
	d.Forward[0].Program.Steps = append(d.Forward[0].Program.Steps, step)
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	if len(d.GraphFunctions()) != 3 || len(d.GraphFiles()) != 3 {
		t.Fatal("shared members lost uniqueness")
	}
	f.Compile = "fixed"
	rejectNativeMetadata(t, d, "conflicting graph function forward.mlxfn")
	f.File = "forward-fixed.mlxfn"
	if err := d.Validate(testHash); err != nil {
		t.Fatalf("distinct policy member: %v", err)
	}
	if len(d.GraphFunctions()) != 4 || len(d.GraphFiles()) != 4 {
		t.Fatal("distinct policy member missing")
	}
}

func nativeAttentionFixture(t *testing.T, draft bool) Descriptor {
	t.Helper()
	d := nativeNumericalFixture(t)
	axis := 2
	d.States = []State{
		{Tensor: Tensor{Name: "key", Shape: []int{1, 2, d.ContextLength, 2}, DType: "BF16"}, Init: "zero", HistoryAxis: &axis},
		{Tensor: Tensor{Name: "value", Shape: []int{1, 2, d.ContextLength, 3}, DType: "BF16"}, Init: "zero", HistoryAxis: &axis},
	}
	d.Caches = []Cache{{Name: "full", Kind: "kv", Key: "key", Value: "value"}}
	p := &d.Forward[0]
	p.Program.Steps[0].Call.OutputCount = 2
	p.Program.Steps = append(p.Program.Steps,
		Step{Inputs: []int{3, 4}, Effect: &Effect{Kind: "attention_update", Cache: "full"}},
		Step{Inputs: []int{5, 6, 2}, Call: &Function{File: "after.mlxfn", SHA256: testHash, Shapeless: true, Compile: "raw", InputCount: 3, OutputCount: 1}},
	)
	p.Program.Outputs = []int{7}
	if draft {
		d.Verify = []Profile{cloneNativeProfile(t, *p)}
		dp := cloneNativeProfile(t, d.Verify[0])
		dp.Inputs = append(dp.Inputs, Port{Role: "conditioning", Name: "hidden"})
		dp.Program.Steps[0].Inputs = []int{0, 1, 2, 3}
		dp.Program.Steps[0].Call.File = "draft-before.mlxfn"
		dp.Program.Steps[0].Call.InputCount = 4
		dp.Program.Steps[1].Inputs = []int{4, 5}
		dp.Program.Steps[1].Effect.Cache = "draft-full"
		dp.Program.Steps[2].Inputs = []int{6, 7, 2}
		dp.Program.Outputs = []int{8}
		ds := slices.Clone(d.States)
		ds[0].Name, ds[1].Name = "draft-key", "draft-value"
		d.Draft = &Draft{
			Method: "mtp", Conditioning: "normalized_hidden", States: ds,
			Caches: []Cache{{Name: "draft-full", Kind: "kv", Key: "draft-key", Value: "draft-value"}}, Forward: []Profile{dp},
		}
		d.Head.MinQueryLength, d.Head.MaxQueryLength = 1, d.ContextLength
	}
	return d
}

func cloneNativeProfile(t *testing.T, p Profile) Profile {
	t.Helper()
	data, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var copy Profile
	if err := json.Unmarshal(data, &copy); err != nil {
		t.Fatal(err)
	}
	return copy
}

func TestNativeAttentionDescriptor(t *testing.T) {
	for _, draft := range []bool{false, true} {
		t.Run(fmt.Sprintf("draft-%t", draft), func(t *testing.T) {
			d := nativeAttentionFixture(t, draft)
			data, err := Encode(d)
			if err != nil {
				t.Fatalf("native attention metadata: %v", err)
			}
			got, err := Read(bytes.NewReader(data), testHash)
			if err != nil || !reflect.DeepEqual(d, got) {
				t.Fatalf("ordered effect round trip: %v", err)
			}
			var names []string
			for _, f := range got.GraphFunctions() {
				names = append(names, f.File)
			}
			want := []string{"prepare.mlxfn", "forward.mlxfn", "after.mlxfn", "head.mlxfn"}
			if draft {
				want = append(want, "draft-before.mlxfn")
			}
			if !slices.Equal(names, want) || len(got.GraphFiles()) != len(want) {
				t.Fatalf("closure %v want %v", names, want)
			}
			for _, q := range []int{1, 3, 12, d.ContextLength} {
				extents := map[string]int{"key": q, "value": q}
				if !draft {
					if _, err := got.SelectForwardExtents(q, extents); err != nil {
						t.Fatalf("forward query %d: %v", q, err)
					}
					continue
				}
				if _, err := got.SelectVerification(q, extents); err != nil {
					t.Fatalf("verification query %d: %v", q, err)
				}
				if _, err := got.SelectDraft(q, map[string]int{"draft-key": q, "draft-value": q}); err != nil {
					t.Fatalf("draft query %d: %v", q, err)
				}
				if _, err := got.SelectForwardExtents(q, extents); err != nil {
					t.Fatalf("complete forward query coverage at %d: %v", q, err)
				}
			}
			if _, err := got.SelectForward(1, 0); err == nil || !strings.Contains(err.Error(), "requires planned history extents") {
				t.Fatalf("legacy selector: %v", err)
			}
			if draft {
				if _, err := got.SelectDraft(1, map[string]int{"key": 1, "value": 1}); err == nil || !strings.Contains(err.Error(), "unknown history extent") {
					t.Fatalf("draft used target histories: %v", err)
				}
			}
		})
	}
}

func TestNativeAttentionEffects(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"kind", `unsupported effect kind "callback"`, func(d *Descriptor) { d.Forward[0].Program.Steps[1].Effect.Kind = "callback" }},
		{"unknown owner", `unknown attention cache "absent"`, func(d *Descriptor) { d.Forward[0].Program.Steps[1].Effect.Cache = "absent" }},
		{"component is not owner", `unknown attention cache "key"`, func(d *Descriptor) { d.Forward[0].Program.Steps[1].Effect.Cache = "key" }},
		{"empty owner", `unknown attention cache ""`, func(d *Descriptor) { d.Forward[0].Program.Steps[1].Effect.Cache = "" }},
		{"rotating owner", `version 6 does not support cache kind "rotating_kv"`, func(d *Descriptor) { d.Caches[0].Kind, d.Caches[0].Window = "rotating_kv", 4 }},
		{"unsupported owner", `version 6 does not support cache kind "rotating_kv"`, func(d *Descriptor) { d.Caches[0].Kind = "rotating_kv" }},
		{"too few inputs", "attention_update requires exactly two inputs", func(d *Descriptor) { d.Forward[0].Program.Steps[1].Inputs = []int{3} }},
		{"too many inputs", "attention_update requires exactly two inputs", func(d *Descriptor) { d.Forward[0].Program.Steps[1].Inputs = []int{3, 4, 2} }},
		{"future input", "step 1: invalid backward reference 5", func(d *Descriptor) { d.Forward[0].Program.Steps[1].Inputs[0] = 5 }},
		{"negative input", "step 1: invalid backward reference -1", func(d *Descriptor) { d.Forward[0].Program.Steps[1].Inputs[0] = -1 }},
		{"third output", "step 2: invalid backward reference 7", func(d *Descriptor) { d.Forward[0].Program.Steps[2].Inputs[0] = 7 }},
		{"effect after consumer", "step 1: invalid backward reference 5", func(d *Descriptor) {
			p := d.Forward[0].Program
			p.Steps[1], p.Steps[2] = p.Steps[2], p.Steps[1]
		}},
		{"duplicate write", `duplicate attention_update for cache "full"`, func(d *Descriptor) {
			p := d.Forward[0].Program
			p.Steps = append(p.Steps, p.Steps[1])
		}},
		{"missing write", `missing attention_update for cache "full"`, func(d *Descriptor) {
			s := &d.Forward[0].Program.Steps[1]
			s.Effect = nil
			s.Call = &Function{File: "no-update.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 2, OutputCount: 2}
		}},
		{"call and effect", "step requires exactly one operation", func(d *Descriptor) { d.Forward[0].Program.Steps[1].Call = d.Forward[0].Program.Steps[0].Call }},
		{"select and effect", "step requires exactly one operation", func(d *Descriptor) {
			d.Forward[0].Program.Steps[1].Select = &Selection{Input: 0, Axis: 1, Cases: []Case{{Min: 1, Max: 1, Call: &Function{File: "branch.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 2, OutputCount: 2}}}}
		}},
		{"scan and effect", "step requires exactly one operation", func(d *Descriptor) {
			d.Forward[0].Program.Steps[1].Scan = &Scan{
				Prepare: Function{File: "scan-prepare.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 2, OutputCount: 1},
				Body:    Function{File: "scan-body.mlxfn", SHA256: testHash, Compile: "fixed", InputCount: 2, OutputCount: 2},
				Axis:    1, StateInput: 1, ValueOutput: 0, StateOutput: 1,
			}
		}},
		{"head effect", "head forbids cache effects", func(d *Descriptor) {
			d.Head.Program.Steps = append(d.Head.Program.Steps, Step{Inputs: []int{0, 1}, Effect: &Effect{Kind: "attention_update", Cache: "full"}})
		}},
		{"draft wrong namespace", `unknown attention cache "full"`, func(d *Descriptor) { d.Draft.Forward[0].Program.Steps[1].Effect.Cache = "full" }},
		{"verification missing write", `missing attention_update for cache "full"`, func(d *Descriptor) {
			s := &d.Verify[0].Program.Steps[1]
			s.Effect = nil
			s.Call = &Function{File: "no-update.mlxfn", SHA256: testHash, Compile: "raw", InputCount: 2, OutputCount: 2}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := nativeAttentionFixture(t, true)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			tc.change(&d)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
}

func nativeSelectionFixture(t *testing.T) Descriptor {
	t.Helper()
	d := nativeAttentionFixture(t, false)
	p := d.Forward[0].Program
	short := *p.Steps[0].Call
	short.OutputCount = 3
	p.Steps[0].Call = nil
	p.Steps[0].Select = &Selection{Input: 0, Axis: 1, Cases: []Case{
		{Min: 1, Max: 11, Call: &short},
		{Min: 12, Max: d.ContextLength, Scan: &Scan{
			Prepare: Function{File: "scan-prepare.mlxfn", SHA256: testHash, Shapeless: true, Compile: "raw", InputCount: 3, OutputCount: 3},
			Body:    Function{File: "scan-body.mlxfn", SHA256: testHash, Compile: "fixed", InputCount: 4, OutputCount: 2},
			Axis:    1, StateInput: 2, ValueOutput: 0, StateOutput: 1,
		}},
	}}
	p.Steps[2].Inputs = []int{6, 7, 2}
	p.Outputs = []int{8}
	return d
}

func TestNativeNumericalSelectionScan(t *testing.T) {
	d := nativeSelectionFixture(t)
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"branch policy", "invalid compilation policy", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Select.Cases[0].Call.Compile = "" }},
		{"prepare policy", "invalid compilation policy", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Select.Cases[1].Scan.Prepare.Compile = "auto" }},
		{"body policy", "invalid compilation policy", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Select.Cases[1].Scan.Body.Compile = "" }},
		{"branch arity", "selection output count mismatch", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Select.Cases[0].Call.OutputCount = 2 }},
		{"scan arity", "scan body requires exactly two outputs", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Select.Cases[1].Scan.Body.OutputCount = 3 }},
		{"gap", "selection coverage gap", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Select.Cases[1].Min++ }},
		{"operation limit", "program operation count limit", func(d *Descriptor) {
			s := &d.Forward[0].Program.Steps[0]
			s.Select.Cases = slices.Repeat(s.Select.Cases[:1], maxProgramSteps)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := nativeSelectionFixture(t)
			tc.change(&bad)
			rejectNativeMetadata(t, bad, tc.want)
		})
	}
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	for _, marker := range []string{`"file":"forward.mlxfn"`, `"min":12`, `"axis":1,"state_input":2`} {
		bad := bytes.Replace(data, []byte(marker), []byte(`"effect":{"kind":"attention_update","cache":"full"},`+marker), 1)
		if bytes.Equal(data, bad) {
			t.Fatal("JSON mutation missed")
		}
		if _, err := Read(bytes.NewReader(bad), testHash); err == nil || !strings.Contains(err.Error(), `unknown field "effect"`) {
			t.Fatalf("nested effect: %v", err)
		}
	}
	s := &d.Forward[0].Program.Steps[0]
	s.Scan, s.Select = s.Select.Cases[1].Scan, nil
	if _, err := Encode(d); err != nil {
		t.Fatalf("direct numerical scan: %v", err)
	}
}

func TestNativeMultipleOwnersAndLimits(t *testing.T) {
	d := nativeAttentionFixture(t, false)
	states := slices.Clone(d.States)
	states[0].Name, states[1].Name = "other-key", "other-value"
	d.States = append(d.States, states...)
	d.Caches = append(d.Caches, Cache{Name: "other", Kind: "kv", Key: "other-key", Value: "other-value"})
	rejectNativeMetadata(t, d, `missing attention_update for cache "other"`)
	p := d.Forward[0].Program
	p.Steps = append(p.Steps, Step{Inputs: []int{3, 4}, Effect: &Effect{Kind: "attention_update", Cache: "other"}})
	if _, err := Encode(d); err != nil {
		t.Fatalf("one update per owner: %v", err)
	}
	d.Caches[0], d.Caches[1] = d.Caches[1], d.Caches[0]
	if _, err := Encode(d); err != nil {
		t.Fatalf("program order is not declaration order: %v", err)
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"steps", "program step count limit", func(d *Descriptor) {
			d.Forward[0].Program.Steps = slices.Repeat(d.Forward[0].Program.Steps[:1], maxProgramSteps+1)
		}},
		{"slots", "program slot count limit", func(d *Descriptor) {
			p := d.Forward[0].Program
			p.Steps[0].Call.OutputCount = maxFunctionPorts
			p.Steps[2].Call.OutputCount = maxFunctionPorts
		}},
		{"refs", "program reference count limit", func(d *Descriptor) {
			s := d.Forward[0].Program.Steps[0]
			s.Inputs = make([]int, maxFunctionPorts)
			s.Call.InputCount, s.Call.OutputCount = maxFunctionPorts, 1
			d.Forward[0].Program.Steps = slices.Repeat([]Step{s}, 33)
		}},
		{"digest", "invalid digest", func(d *Descriptor) { d.Forward[0].Program.Steps[0].Call.SHA256 = "bad" }},
		{"count conflict", "conflicting graph function", func(d *Descriptor) { d.Verify[0].Program.Steps[0].Call.OutputCount++ }},
		{"digest conflict", "conflicting graph function", func(d *Descriptor) { d.Verify[0].Program.Steps[0].Call.SHA256 = strings.Repeat("b", 64) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := nativeAttentionFixture(t, true)
			tc.change(&bad)
			rejectNativeMetadata(t, bad, tc.want)
		})
	}
}

func TestNativeCoverageAndCacheGeometry(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"verify gap", "query coverage gap", func(d *Descriptor) { d.Verify[0].MaxQueryLength-- }},
		{"draft gap", "query coverage gap", func(d *Descriptor) { d.Draft.Forward[0].MaxQueryLength-- }},
		{"head gap", "incomplete head coverage", func(d *Descriptor) { d.Head.MaxQueryLength-- }},
		{"verify absent", "draft requires complete target verification coverage", func(d *Descriptor) { d.Verify = nil }},
		{"draft method", "unsupported draft method", func(d *Descriptor) { d.Draft.Method = "callback" }},
		{"draft conditioning", "unsupported draft conditioning", func(d *Descriptor) { d.Draft.Conditioning = "raw_hidden" }},
		{"dtype", "invalid history geometry", func(d *Descriptor) { d.States[0].DType = "I32" }},
		{"paired dtype", "incompatible paired geometry/dtype", func(d *Descriptor) { d.States[0].DType = "F32" }},
		{"geometry", "invalid history geometry", func(d *Descriptor) { d.States[0].Shape = []int{2, 2, d.ContextLength, 2} }},
		{"cursor", "unexpected cursor", func(d *Descriptor) { d.States[0].Cursor = "cursor" }},
		{"head input", "invalid head ports", func(d *Descriptor) { d.Head.Inputs[1] = Port{Role: "prepared", Name: "absent"} }},
		{"query overlap", "coverage overlap", func(d *Descriptor) { d.Forward = append(d.Forward, cloneNativeProfile(t, d.Forward[0])) }},
		{"unknown selector", "invalid forward history selector", func(d *Descriptor) {
			d.Forward[0].Selector = &HistorySelector{State: "absent", MinExtent: 1, MaxExtent: d.ContextLength}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := nativeAttentionFixture(t, true)
			tc.change(&d)
			rejectNativeMetadata(t, d, tc.want)
		})
	}
	d := nativeAttentionFixture(t, false)
	low, high := cloneNativeProfile(t, d.Forward[0]), cloneNativeProfile(t, d.Forward[0])
	low.Selector = &HistorySelector{State: "key", MinExtent: 1, MaxExtent: 127}
	high.Selector = &HistorySelector{State: "key", MinExtent: 128, MaxExtent: d.ContextLength}
	d.Forward = []Profile{high, low}
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
	for _, extent := range []int{1, 127, 128, d.ContextLength} {
		p, err := d.SelectForwardExtents(1, map[string]int{"key": extent, "value": extent})
		if err != nil || p.Selector == nil || extent < p.Selector.MinExtent || extent > p.Selector.MaxExtent {
			t.Fatalf("history %d: %v", extent, err)
		}
	}
	for _, extents := range []map[string]int{nil, {"key": 1}, {"key": 1, "value": 2}, {"key": d.ContextLength + 1, "value": d.ContextLength + 1}, {"key": 1, "value": 1, "absent": 1}} {
		if _, err := d.SelectForwardExtents(1, extents); err == nil {
			t.Fatalf("accepted bad extents %v", extents)
		}
	}
	d.Forward[0].Selector.MinExtent++
	rejectNativeMetadata(t, d, "history coverage gap/overlap")
}

func TestNativeForwardCompleteCoverage(t *testing.T) {
	d := nativeAttentionFixture(t, false)
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	d.Forward[0].MinQueryLength, d.Forward[0].MaxQueryLength = 0, 0
	rejectNativeMetadata(t, d, "forward: query coverage gap at 2")
}

func TestNativeCompleteMemberAdmission(t *testing.T) {
	for _, draft := range []bool{false, true} {
		t.Run(fmt.Sprintf("draft-%t", draft), func(t *testing.T) {
			d := nativeAttentionFixture(t, draft)
			dir, base := writeFixture(t)
			d.Assets = base.Assets
			payload := []byte("CPU-only native-contract metadata fixture, not an executable archive")
			digest := fmt.Sprintf("%x", sha256.Sum256(payload))
			d.Preparation.SHA256 = digest
			profiles := []*Profile{&d.Forward[0], &d.Head}
			if draft {
				profiles = append(profiles, &d.Verify[0], &d.Draft.Forward[0])
			}
			for _, p := range profiles {
				for _, s := range p.Program.Steps {
					if s.Call != nil {
						s.Call.SHA256 = digest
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
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(a.Descriptor, d) || len(a.GraphPaths) != len(d.GraphFiles()) || len(a.WeightPaths) != 1 {
				t.Fatal("incomplete admission")
			}
			for _, f := range d.GraphFiles() {
				path := filepath.Join(dir, f.File)
				if a.GraphPaths[f.File] != path {
					t.Fatalf("missing member %s", f.File)
				}
				if err := os.WriteFile(path, []byte("corrupt"), 0o600); err != nil {
					t.Fatal(err)
				}
				if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), "digest mismatch for "+f.File) {
					t.Fatalf("member validation %s: %v", f.File, err)
				}
				if err := os.WriteFile(path, payload, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := Admit(dir, testHash); err != nil {
				t.Fatalf("restored members: %v", err)
			}
		})
	}
}

func TestNativeWirePresence(t *testing.T) {
	for _, version := range []int{1, 2, 3, 4, 5} {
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
		clean, err := Encode(d)
		if err != nil {
			t.Fatalf("legacy positive v%d: %v", version, err)
		}
		if bytes.Contains(clean, []byte(`"compile"`)) || bytes.Contains(clean, []byte(`"effect"`)) {
			t.Fatal("legacy encoding changed")
		}
		for _, field := range []string{"compile", "effect"} {
			for _, value := range []string{`""`, `null`} {
				p := callProgramFixture(t).Forward[0]
				program, err := json.Marshal(p.Program)
				if err != nil {
					t.Fatal(err)
				}
				if field == "compile" {
					program = bytes.Replace(program, []byte(`"input_count":`), []byte(`"CoMpIlE":`+value+`,"input_count":`), 1)
				} else {
					if value != "null" {
						value = `{}`
					}
					program = bytes.Replace(program, []byte(`"call":`), []byte(`"EfFeCt":`+value+`,"call":`), 1)
				}
				// A later case-folded profile must not hide the extension in the first.
				original := d.Forward
				var raw map[string]json.RawMessage
				if err := json.Unmarshal(clean, &raw); err != nil {
					t.Fatal(err)
				}
				forward, err := json.Marshal([]map[string]json.RawMessage{{"program": program}})
				if err != nil {
					t.Fatal(err)
				}
				raw["forward"] = forward
				data, err := json.Marshal(raw)
				if err != nil {
					t.Fatal(err)
				}
				shadow, err := json.Marshal(original)
				if err != nil {
					t.Fatal(err)
				}
				data = append(data[:len(data)-1], []byte(`,"FORWARD":`)...)
				data = append(data, shadow...)
				data = append(data, '}')
				want := "compilation policy requires version 6"
				if field == "effect" {
					want = "cache effects require version 6"
				}
				if value == "null" {
					want = "null JSON value"
				}
				if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("v%d shadowed %s: want %s, got %v", version, field, want, err)
				}
			}
		}
	}
}

func TestNativeWeightCompatibility(t *testing.T) {
	d := nativeAttentionFixture(t, true)
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	d.Weights = append(d.Weights, Weight{Name: "scale", Tensor: "global_scale", Shape: []int{}, DType: "F32"})
	if _, err := Encode(d); err != nil {
		t.Fatalf("native scalar physical weight: %v", err)
	}
	w := d.Weights[0]
	w.Name = "alias"
	d.Weights = append(d.Weights, w)
	rejectNativeMetadata(t, d, "conflicting physical weight")
}

func TestNativeEffectLegacyRejection(t *testing.T) {
	d := callProgramFixture(t)
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
	d.Forward[0].Program.Steps[0].Effect = &Effect{Kind: "attention_update", Cache: "full"}
	rejectNativeMetadata(t, d, "cache effects require version 6")
	clean, err := json.Marshal(callProgramFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{`{}`, `{"kind":"attention_update","cache":"full"}`, `null`} {
		for _, field := range []string{"effect", "EfFeCt"} {
			data := bytes.Replace(clean, []byte(`"call":`), []byte(`"`+field+`":`+value+`,"call":`), 1)
			want := "cache effects require version 6"
			if value == "null" {
				want = "null JSON value"
			}
			if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("legacy effect presence: want %s, got %v", want, err)
			}
		}
	}
}

func TestNativeAttentionPorts(t *testing.T) {
	for _, role := range []string{"forward", "verification", "draft"} {
		for _, tc := range []struct {
			name   string
			change func(*Profile)
		}{
			{"missing tokens", func(p *Profile) { p.Inputs[0] = Port{Role: "weight", Name: "embedding"} }},
			{"positions instead of offset", func(p *Profile) { p.Inputs[1] = Port{Role: "positions", Name: "positions"} }},
			{"wrong offset name", func(p *Profile) { p.Inputs[1].Name = "positions" }},
			{"state input", func(p *Profile) { p.Inputs[2] = Port{Role: "state", Name: "key"} }},
			{"history write", func(p *Profile) { p.Inputs[2] = Port{Role: "history_write", Name: "key"} }},
			{"history positions", func(p *Profile) { p.Inputs[2] = Port{Role: "history_positions", Name: "key"} }},
			{"unknown prepared", func(p *Profile) { p.Inputs[2].Name = "absent" }},
			{"duplicate input", func(p *Profile) { p.Inputs[2] = p.Inputs[1] }},
			{"state output", func(p *Profile) { p.Outputs[0] = Port{Role: "state", Name: "key"} }},
			{"boundary output", func(p *Profile) { p.Outputs[0] = Port{Role: "boundary", Name: "key"} }},
		} {
			t.Run(role+"/"+tc.name, func(t *testing.T) {
				d := nativeAttentionFixture(t, true)
				if err := d.Validate(testHash); err != nil {
					t.Fatal(err)
				}
				p := &d.Forward[0]
				if role == "verification" {
					p = &d.Verify[0]
				}
				if role == "draft" {
					p = &d.Draft.Forward[0]
				}
				tc.change(p)
				rejectNativeMetadata(t, d, "invalid "+role+" ports")
			})
		}
	}
	d := nativeAttentionFixture(t, true)
	d.Draft.Forward[0].Inputs[3] = Port{Role: "weight", Name: "embedding"}
	rejectNativeMetadata(t, d, "invalid draft ports")
}

func TestNativeCompileLegacyRejection(t *testing.T) {
	d := callProgramFixture(t)
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
	d.Forward[0].Program.Steps[0].Call.Compile = "raw"
	rejectNativeMetadata(t, d, "compilation policy requires version 6")
	for _, version := range []int{1, 2, 3, 4, 5} {
		for _, value := range []string{`"raw"`, `""`, `null`} {
			for _, key := range []string{"compile", "CoMpIlE"} {
				t.Run(fmt.Sprintf("v%d/%s/%s", version, key, value), func(t *testing.T) {
					d := callProgramFixture(t)
					d.Version = version
					data, err := json.Marshal(d)
					if err != nil {
						t.Fatal(err)
					}
					data = bytes.Replace(data, []byte(`"input_count":`), []byte(`"`+key+`":`+value+`,"input_count":`), 1)
					want := "compilation policy requires version 6"
					if value == "null" {
						want = "null JSON value"
					}
					if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), want) {
						t.Fatalf("legacy compile presence: want %s, got %v", want, err)
					}
				})
			}
		}
	}
}
