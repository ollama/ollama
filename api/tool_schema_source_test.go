package api

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestToolSchemaOriginalJSON(t *testing.T) {
	const data = `{"required":[],"properties":{"z":{"enum":[9007199254740993]},"a":{"type":"string"}},"type":"object"}`
	var p ToolFunctionParameters
	if err := json.Unmarshal([]byte(data), &p); err != nil {
		t.Fatal(err)
	}
	source, ok := any(p).(interface{ OriginalJSON() json.RawMessage })
	if !ok {
		t.Fatal("cannot recover original schema for Muse renderer")
	}
	raw := source.OriginalJSON()
	if string(raw) != data {
		t.Fatalf("got %s", raw)
	}
	raw[0] = '['
	if string(source.OriginalJSON()) != data {
		t.Fatal("original JSON is mutable")
	}
	p.Properties.Set("a", ToolProperty{Description: "changed"})
	if any(p).(interface{ OriginalJSON() json.RawMessage }).OriginalJSON() != nil {
		t.Fatal("mutated schema reused old declaration")
	}
	if !strings.Contains(p.String(), "changed") {
		t.Fatal(p.String())
	}
}

func TestToolFunctionDescriptionSource(t *testing.T) {
	for _, raw := range []string{`null`, `"hello"`, `42`, `{"z":9007199254740993,"a":false}`} {
		var fn ToolFunction
		if err := json.Unmarshal([]byte(`{"name":"lookup","description":`+raw+`}`), &fn); err != nil {
			t.Error(err)
			continue
		}
		if !strings.Contains(fn.String(), `"description":`+raw) {
			t.Errorf("lost %s: %s", raw, fn.String())
		}
		fn.Description = "changed"
		if got := fn.String(); !strings.Contains(got, `"description":"changed"`) {
			t.Errorf("ignored edit: %s", got)
		}
		if err := json.Unmarshal([]byte(`{"name":"other"}`), &fn); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(fn.String(), `"description":`) {
			t.Errorf("stale description: %s", fn.String())
		}
	}
}

func TestGlimmerSchemaShape(t *testing.T) {
	for _, raw := range []string{`{"properties":{"flag":true,"blocked":false}}`, `{"type":["object","null"]}`, `{"properties":{"x":{"anyOf":[true,false]}}}`} {
		var p ToolFunctionParameters
		if err := json.Unmarshal([]byte(raw), &p); err != nil {
			t.Error(err)
			continue
		}
		out, err := json.Marshal(p)
		if err != nil || string(out) != raw {
			t.Errorf("lost unsupported shape %s: got %s %v", raw, out, err)
		}
	}
}
