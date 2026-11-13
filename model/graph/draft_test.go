package graph

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func mtpRangeFixture(t *testing.T) Descriptor {
	t.Helper()
	d := modelContextFixture(t)
	d.Version = MTPVersion
	d.Forward[0].MinQueryLength, d.Forward[0].MaxQueryLength = 1, d.ContextLength
	return d
}

func TestMTPRangeCoverage(t *testing.T) {
	d := mtpRangeFixture(t)
	p := d.Forward[0]
	low, high := p, p
	low.File, high.File = "low.mlxfn", "high.mlxfn"
	low.Selector = &HistorySelector{State: "key", MinExtent: 1, MaxExtent: 127}
	high.Selector = &HistorySelector{State: "key", MinExtent: 128, MaxExtent: d.ContextLength}
	d.Forward = []Profile{high, low}
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"incomplete range", "query", func(d *Descriptor) { d.Forward[0].MinQueryLength = 0 }},
		{"outside trace", "query", func(d *Descriptor) { d.Forward[0].MinQueryLength = 2 }},
		{"exceeds context", "query", func(d *Descriptor) { d.Forward[0].MaxQueryLength++ }},
		{"non shapeless", "shapeless", func(d *Descriptor) { d.Forward[0].Shapeless = false }},
		{"gap", "coverage", func(d *Descriptor) { d.Forward[0].Selector.MinExtent++ }},
		{"overlap", "coverage", func(d *Descriptor) { d.Forward[0].Selector.MinExtent-- }},
		{"query overlap", "coverage", func(d *Descriptor) { d.Forward[1].Selector = nil }},
		{"no decode", "coverage", func(d *Descriptor) {
			for i := range d.Forward {
				d.Forward[i].MinQueryLength = 2
				d.Forward[i].QueryLength = 2
				d.Forward[i].Selector.MinExtent = max(2, d.Forward[i].Selector.MinExtent)
			}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data, _ := json.Marshal(d)
			var bad Descriptor
			if err := json.Unmarshal(data, &bad); err != nil {
				t.Fatal(err)
			}
			tc.change(&bad)
			if err := bad.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
}

func mtpFixture(t *testing.T) Descriptor {
	t.Helper()
	d := mtpRangeFixture(t)
	d.Weights = append(d.Weights, Weight{Name: "mtp", Tensor: "mtp.weight", DType: "BF16", Shape: []int{4, 4}})
	d.Preparation = &Preparation{File: "prepare.mlxfn", SHA256: testHash, Inputs: []Port{{Role: "weight", Name: "embedding"}}, Outputs: []Tensor{{Name: "packed", DType: "BF16", Shape: []int{8, 4}}}}
	d.Forward[0].Inputs = append(d.Forward[0].Inputs, Port{Role: "prepared", Name: "packed"})
	verify := d.Forward[0]
	verify.File = "verify.mlxfn"
	verify.Outputs = append(append([]Port(nil), verify.Outputs...), Port{Role: "boundary", Name: "conv"}, Port{Role: "boundary", Name: "recurrent"})
	d.Verify = []Profile{verify}
	d.Forward[0].MinQueryLength, d.Forward[0].MaxQueryLength = 0, 0
	draft := modelContextFixture(t)
	draft.States = draft.States[:2]
	draft.Caches = draft.Caches[:1]
	draft.Weights = d.Weights
	setStatePorts(&draft)
	p := draft.Forward[0]
	p.File = "draft.mlxfn"
	p.MinQueryLength = 1
	p.MaxQueryLength = d.ContextLength
	p.Inputs = append(p.Inputs, Port{Role: "conditioning", Name: "hidden"})
	d.Draft = &Draft{Method: "mtp", Conditioning: "normalized_hidden", States: draft.States, Caches: draft.Caches, Forward: []Profile{p}}
	d.Head.Shapeless = true
	d.Head.MinQueryLength = 1
	d.Head.MaxQueryLength = d.ContextLength
	return d
}

func TestMTPDescriptor(t *testing.T) {
	d := mtpFixture(t)
	data, err := Encode(d)
	if err != nil {
		t.Fatalf("native-aligned MTP descriptor: %v", err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(d, got) {
		t.Fatal("MTP contract lost in round trip")
	}
	for _, q := range []int{1, 2, 11, 12, 511, d.ContextLength} {
		extents := map[string]int{"key": q, "value": q, "window_key": q, "window_value": q}
		if p, err := got.SelectVerification(q, extents); err != nil || p.File != "verify.mlxfn" {
			t.Fatalf("verify %d: %s %v", q, p.File, err)
		}
		if p, err := got.SelectDraft(q, map[string]int{"key": q, "value": q}); err != nil || p.File != "draft.mlxfn" {
			t.Fatalf("draft %d: %s %v", q, p.File, err)
		}
		if !got.Head.AcceptsQuery(q) {
			t.Fatalf("head rejected %d", q)
		}
		if q != 1 {
			if _, err := got.SelectForwardExtents(q, extents); err == nil {
				t.Fatalf("verification widened ordinary prefill at %d", q)
			}
		}
	}
	if _, err := got.SelectDraft(1, nil); err == nil {
		t.Fatal("draft accepted missing own extents")
	}
	if _, err := got.SelectVerification(1, map[string]int{"key": 1, "value": 1}); err == nil {
		t.Fatal("verification accepted missing target extents")
	}
	var names []string
	for _, f := range got.GraphFunctions() {
		names = append(names, f.File)
	}
	if want := []string{"prepare.mlxfn", "forward-1.mlxfn", "verify.mlxfn", "head.mlxfn", "draft.mlxfn"}; !slices.Equal(names, want) {
		t.Fatalf("incomplete closure %v", names)
	}
}

func TestMTPRejectsPartialContract(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"method", "method", func(d *Descriptor) { d.Draft.Method = "dflash" }},
		{"conditioning", "conditioning", func(d *Descriptor) { d.Draft.Conditioning = "raw_hidden" }},
		{"missing verify", "verification", func(d *Descriptor) { d.Verify = nil }},
		{"depth four", "coverage", func(d *Descriptor) { d.Verify[0].MaxQueryLength = 4 }},
		{"short maintenance", "coverage", func(d *Descriptor) { d.Draft.Forward[0].MaxQueryLength = 511 }},
		{"head short", "head coverage", func(d *Descriptor) { d.Head.MaxQueryLength = 4 }},
		{"head trace", "head", func(d *Descriptor) { d.Head.QueryLength = 2 }},
		{"no conditioning port", "draft ports", func(d *Descriptor) { p := &d.Draft.Forward[0]; p.Inputs = p.Inputs[:len(p.Inputs)-1] }},
		{"wrong conditioning port", "draft ports", func(d *Descriptor) { p := &d.Draft.Forward[0]; p.Inputs[len(p.Inputs)-1].Name = "raw" }},
		{"missing boundary", "verification ports", func(d *Descriptor) { d.Verify[0].Outputs = d.Verify[0].Outputs[:len(d.Verify[0].Outputs)-1] }},
		{"history boundary", "verification ports", func(d *Descriptor) { d.Verify[0].Outputs[len(d.Verify[0].Outputs)-1].Name = "key" }},
		{"ordinary boundary", "forward ports", func(d *Descriptor) {
			d.Forward[0].Outputs = append(d.Forward[0].Outputs, Port{Role: "boundary", Name: "conv"})
		}},
		{"unknown draft weight", "draft ports", func(d *Descriptor) { d.Draft.Forward[0].Inputs[2].Name = "absent" }},
		{"duplicate physical", "physical weight", func(d *Descriptor) { w := d.Weights[0]; w.Name = "alias"; d.Weights = append(d.Weights, w) }},
		{"draft cursor", "forbids cursor", func(d *Descriptor) { d.Draft.States[0].Cursor = "cursor" }},
		{"draft owners", "unbound state", func(d *Descriptor) { d.Draft.Caches = []Cache{} }},
		{"draft invalid shape", "history geometry", func(d *Descriptor) { d.Draft.States[0].Shape = []int{2, 2, d.ContextLength, 2} }},
		{"empty draft", "draft", func(d *Descriptor) { d.Draft.Forward = []Profile{} }},
		{"verify bound", "binding count", func(d *Descriptor) { d.Verify = slices.Repeat(d.Verify, 129) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := mtpFixture(t)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			tc.change(&d)
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "graph.json"), data, 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s before asset access: %v", tc.want, err)
			}
		})
	}
}

func TestMTPLegacyFieldRejection(t *testing.T) {
	for _, version := range []int{1, 2, 3, 4} {
		base := fixture(t)
		if version == 3 {
			base = cacheFixture(t)
		}
		if version == 4 {
			base = modelContextFixture(t)
		}
		base.Version = version
		clean, err := Encode(base)
		if err != nil {
			t.Fatal(err)
		}
		for _, field := range []string{"min_query_length", "MAX_QUERY_LENGTH", "Program", "program"} {
			for _, where := range []string{"forward", "head", "shadowed forward", "shadowed head"} {
				t.Run(fmt.Sprintf("v%d/%s/%s", version, where, field), func(t *testing.T) {
					var raw map[string]json.RawMessage
					if err := json.Unmarshal(clean, &raw); err != nil {
						t.Fatal(err)
					}
					value := "0"
					if strings.EqualFold(field, "program") {
						value = `{"steps":[],"outputs":[]}`
					}
					key := "head"
					if strings.Contains(where, "forward") {
						key = "forward"
					}
					original := append([]byte(nil), raw[key]...)
					pos := bytes.IndexByte(raw[key], '{')
					raw[key] = append(append(append([]byte(nil), raw[key][:pos+1]...), []byte(`"`+field+`":`+value+`, `)...), raw[key][pos+1:]...)
					data, err := json.Marshal(raw)
					if err != nil {
						t.Fatal(err)
					}
					if strings.HasPrefix(where, "shadowed") {
						data = append(data[:len(data)-1], []byte(`,"`+strings.ToUpper(key)+`":`)...)
						data = append(data, original...)
						data = append(data, '}')
					}
					if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), "require version 5") {
						t.Fatalf("accepted legacy field or wrong reason: %v", err)
					}
				})
			}
		}
		for _, field := range []string{"verify", "VeRiFy", "draft", "DRAFT"} {
			t.Run(fmt.Sprintf("v%d/%s", version, field), func(t *testing.T) {
				value := "[]"
				if strings.EqualFold(field, "draft") {
					value = "{}"
				}
				data := bytes.TrimSpace(clean)
				data = append(append([]byte(nil), data[:len(data)-1]...), []byte(`,"`+field+`":`+value+`}`)...)
				if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), "require version 5") {
					t.Fatalf("legacy field: %v", err)
				}
			})
		}
		for _, change := range []func(*Descriptor){
			func(d *Descriptor) { d.Verify = []Profile{} }, func(d *Descriptor) { d.Draft = &Draft{} },
			func(d *Descriptor) { d.Forward = append([]Profile(nil), d.Forward...); d.Forward[0].MinQueryLength = 1 },
			func(d *Descriptor) { d.Head.Program = &Program{} },
		} {
			d := base
			change(&d)
			if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), "require version 5") {
				t.Fatalf("legacy typed fields: %v", err)
			}
		}
	}
}

func TestMTPOptionalVerificationAndHistoryBounds(t *testing.T) {
	d := mtpFixture(t)
	d.Draft = nil
	d.Verify[0].QueryLength = 2
	d.Verify[0].MinQueryLength = 0
	d.Verify[0].MaxQueryLength = 0
	if err := d.Validate(testHash); err != nil {
		t.Fatalf("optional exact verification: %v", err)
	}
	d = mtpRangeFixture(t)
	d.Forward[0].MinQueryLength = 0
	d.Forward[0].MaxQueryLength = 0
	d.Forward[0].Selector = &HistorySelector{State: "window_key", MinExtent: 1, MaxExtent: 5}
	if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), "reachable") {
		t.Fatalf("unreachable history bound: %v", err)
	}
}

func TestMTPVersionRangeMetadata(t *testing.T) {
	d := modelContextFixture(t)
	d.Version = 5
	data, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	data = bytes.Replace(data, []byte(`"query_length":1`), []byte(`"query_length":1,"min_query_length":1,"max_query_length":262144`), 1)
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatalf("V5 cursor-free ranged metadata: %v", err)
	}
	for _, q := range []int{1, 12, 511, 262144} {
		p, err := got.SelectForwardExtents(q, map[string]int{"key": q, "value": q, "window_key": q, "window_value": q})
		if err != nil || p.File != d.Forward[0].File {
			t.Fatalf("query %d: %s %v", q, p.File, err)
		}
	}
	encoded, err := Encode(got)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(encoded, []byte(`"max_query_length":262144`)) || strings.Contains(string(encoded), "cursor") {
		t.Fatalf("lost V5 metadata: %s", encoded)
	}
}
