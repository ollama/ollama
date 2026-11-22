package graph

import (
	"bytes"
	"fmt"
	"testing"
)

func rangeFixture(t *testing.T) Descriptor {
	t.Helper()
	d := nativeNumericalFixture(t)
	d.Forward[0].Program.Steps = append(d.Forward[0].Program.Steps, Step{Inputs: []int{0}, Range: &Range{Axis: 1, Width: 4}})
	return d
}

func TestNativeRangeMetadata(t *testing.T) {
	d := rangeFixture(t)
	encoded, err := Encode(d)
	if err != nil {
		t.Fatalf("native index range admission: %v", err)
	}
	if _, err := Read(bytes.NewReader(encoded), testHash); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		mutate func(*Step)
	}{
		{"missing-input", func(s *Step) { s.Inputs = []int{} }},
		{"extra-input", func(s *Step) { s.Inputs = []int{0, 1} }},
		{"axis", func(s *Step) { s.Range.Axis = 8 }},
		{"negative-axis", func(s *Step) { s.Range.Axis = -1 }},
		{"zero-width", func(s *Step) { s.Range.Width = 0 }},
		{"oversize-width", func(s *Step) { s.Range.Width = maxFunctionPorts + 1 }},
		{"other-operation", func(s *Step) { f := *d.Forward[0].Program.Steps[0].Call; s.Call = &f }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bad := rangeFixture(t)
			tc.mutate(&bad.Forward[0].Program.Steps[1])
			if err := bad.Validate(testHash); err == nil {
				t.Fatal("invalid range admitted")
			}
		})
	}
}

func TestLegacyRangeField(t *testing.T) {
	for version := LegacyVersion; version < NativeVersion; version++ {
		for _, value := range []string{"{}", "null"} {
			if err := rejectLegacyNativeJSON([]byte(fmt.Sprintf(`{"range":%s}`, value)), version); err == nil {
				t.Fatalf("version%d accepts range%s", version, value)
			}
		}
	}
}
