package graph

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func cacheFixtureJSON(t *testing.T) []byte {
	t.Helper()
	var root map[string]json.RawMessage
	if err := json.Unmarshal([]byte(fixtureJSON()), &root); err != nil {
		t.Fatal(err)
	}
	root["version"] = json.RawMessage(`3`)
	root["states"] = json.RawMessage(`[
		{"name":"key","shape":[1,2,512,2],"dtype":"BF16","history_axis":2,"init":"zero"},
		{"name":"value","shape":[1,2,512,3],"dtype":"BF16","history_axis":2,"init":"zero"},
		{"name":"conv","shape":[1,3,8],"dtype":"BF16","init":"zero"},
		{"name":"recurrent","shape":[1,2,4,3],"dtype":"F32","init":"zero"},
		{"name":"window_key","shape":[1,2,512,2],"dtype":"F16","history_axis":2,"init":"zero","cursor":"cursor"},
		{"name":"window_value","shape":[1,2,512,3],"dtype":"F16","history_axis":2,"init":"zero","cursor":"cursor"},
		{"name":"cursor","shape":[514],"dtype":"I32","init":"history_cursor"}
	]`)
	root["caches"] = json.RawMessage(`[
		{"name":"full","kind":"kv","key":"key","value":"value"},
		{"name":"recurrence","kind":"recurrent","conv":"conv","recurrent":"recurrent"},
		{"name":"window","kind":"rotating_kv","key":"window_key","value":"window_value","window":4}
	]`)
	var states []State
	if err := json.Unmarshal(root["states"], &states); err != nil {
		t.Fatal(err)
	}
	d := fixture(t)
	d.States = states
	setStatePorts(&d)
	data, err := json.Marshal(d.Forward)
	if err != nil {
		t.Fatal(err)
	}
	root["forward"] = data
	data, err = json.Marshal(root)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func setStatePorts(d *Descriptor) {
	for i := range d.Forward {
		p := &d.Forward[i]
		p.Inputs = []Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}}
		p.Outputs = []Port{{Role: "hidden", Name: "hidden"}}
		for _, w := range d.Weights {
			p.Inputs = append(p.Inputs, Port{Role: "weight", Name: w.Name})
		}
		if d.Preparation != nil {
			for _, output := range d.Preparation.Outputs {
				p.Inputs = append(p.Inputs, Port{Role: "prepared", Name: output.Name})
			}
		}
		for _, s := range d.States {
			p.Inputs = append(p.Inputs, Port{Role: "state", Name: s.Name})
			p.Outputs = append(p.Outputs, Port{Role: "state", Name: s.Name})
			if s.HistoryAxis != nil {
				p.Inputs = append(p.Inputs, Port{Role: "history_write", Name: s.Name}, Port{Role: "history_positions", Name: s.Name})
			}
		}
	}
}

func modelContextFixture(t *testing.T) Descriptor {
	t.Helper()
	var d Descriptor
	if err := json.Unmarshal(cacheFixtureJSON(t), &d); err != nil {
		t.Fatal(err)
	}
	d.Version = 4
	d.ContextLength = 262144
	d.States = d.States[:6]
	for i := range d.States {
		d.States[i].Cursor = ""
		if axis := d.States[i].HistoryAxis; axis != nil {
			d.States[i].Shape[*axis] = d.ContextLength
		}
	}
	setStatePorts(&d)
	return d
}

func TestModelContextCursorFreeV4(t *testing.T) {
	d := modelContextFixture(t)
	data, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatalf("cursor-free model-context descriptor: %v", err)
	}
	encoded, err := Encode(got)
	if err != nil {
		t.Fatal(err)
	}
	roundTrip, err := Read(bytes.NewReader(encoded), testHash)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(d, roundTrip) || roundTrip.ContextLength != 262144 {
		t.Fatal("model maximum or engine-owned bindings changed on round trip")
	}
	if bytes.Contains(encoded, []byte("cursor")) {
		t.Fatalf("cursor-free descriptor contains a cursor: %s", encoded)
	}
}

func TestModelContextRejectsCursorReferencesV4(t *testing.T) {
	for _, name := range []string{"key", "value", "conv", "recurrent", "window_key", "window_value"} {
		t.Run(name, func(t *testing.T) {
			d := modelContextFixture(t)
			if err := d.Validate(testHash); err != nil {
				t.Fatal(err)
			}
			for i := range d.States {
				if d.States[i].Name == name {
					d.States[i].Cursor = "cursor"
				}
			}
			if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), "version 4 forbids cursor") {
				t.Fatalf("want V4 cursor rejection, got %v", err)
			}
		})
	}
}

func TestCacheBindingsWireV3(t *testing.T) {
	data := cacheFixtureJSON(t)
	d, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	var want, got map[string]json.RawMessage
	if err := json.Unmarshal(data, &want); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(encoded, &got); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"states", "caches"} {
		var compact bytes.Buffer
		if err := json.Compact(&compact, want[field]); err != nil {
			t.Fatal(err)
		}
		var a, b any
		if err := json.Unmarshal(compact.Bytes(), &a); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(got[field], &b); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("lost %s: got %s want %s", field, got[field], want[field])
		}
	}
}

func cacheFixture(t *testing.T) Descriptor {
	t.Helper()
	d, err := Read(bytes.NewReader(cacheFixtureJSON(t)), testHash)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestCacheBindingsRejectInvalid(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"missing owners", "unbound state", func(d *Descriptor) { d.Caches = nil }},
		{"unknown kind", "cache kind", func(d *Descriptor) { d.Caches[0].Kind = "qwen" }},
		{"owner name", "cache name", func(d *Descriptor) { d.Caches[0].Name = "../owner" }},
		{"duplicate owner", "cache name", func(d *Descriptor) { d.Caches[1].Name = d.Caches[0].Name }},
		{"duplicate component", "component ownership", func(d *Descriptor) { d.Caches[0].Value = d.Caches[0].Key }},
		{"duplicate writer", "component ownership", func(d *Descriptor) { c := d.Caches[0]; c.Name = "second"; d.Caches = append(d.Caches, c) }},
		{"missing component", "unknown component", func(d *Descriptor) { d.Caches[0].Key = "missing" }},
		{"orphan", "unbound state", func(d *Descriptor) { d.Caches = d.Caches[:2] }},
		{"kv extra component", "component fields", func(d *Descriptor) { d.Caches[0].Conv = "conv" }},
		{"recurrent extra component", "component fields", func(d *Descriptor) { d.Caches[1].Key = "key" }},
		{"kv window", "window", func(d *Descriptor) { d.Caches[0].Window = 4 }},
		{"recurrent window", "window", func(d *Descriptor) { d.Caches[1].Window = 4 }},
		{"window zero", "window", func(d *Descriptor) { d.Caches[2].Window = 0 }},
		{"window negative", "window", func(d *Descriptor) { d.Caches[2].Window = -1 }},
		{"window oversized", "window", func(d *Descriptor) { d.Caches[2].Window = 513 }},
		{"kv axis missing", "history geometry", func(d *Descriptor) { d.States[0].HistoryAxis = nil }},
		{"kv rank", "history geometry", func(d *Descriptor) { d.States[0].Shape = []int{1, 2, 512} }},
		{"kv batch", "history geometry", func(d *Descriptor) { d.States[0].Shape[0] = 2 }},
		{"kv signed", "history geometry", func(d *Descriptor) { d.States[0].DType = "I32" }},
		{"pair heads", "paired geometry", func(d *Descriptor) { d.States[1].Shape[1] = 3 }},
		{"pair dtype", "paired geometry", func(d *Descriptor) { d.States[1].DType = "F32" }},
		{"conv rank", "convolution geometry", func(d *Descriptor) { d.States[2].Shape = []int{1, 2, 3, 4} }},
		{"conv signed", "convolution geometry", func(d *Descriptor) { d.States[2].DType = "I32" }},
		{"recurrence dtype", "recurrence geometry", func(d *Descriptor) { d.States[3].DType = "BF16" }},
		{"recurrence rank", "recurrence geometry", func(d *Descriptor) { d.States[3].Shape = []int{1, 2, 3} }},
		{"recurrence batch", "recurrence geometry", func(d *Descriptor) { d.States[3].Shape[0] = 2 }},
		{"conv history", "recurrent history", func(d *Descriptor) { d.States[2].Shape[1] = 512; axis := 1; d.States[2].HistoryAxis = &axis }},
		{"component init missing", "component init", func(d *Descriptor) { d.States[0].Init = "" }},
		{"component init unknown", "component init", func(d *Descriptor) { d.States[0].Init = "random" }},
		{"kv cursor", "unexpected cursor", func(d *Descriptor) { d.States[0].Cursor = "cursor" }},
		{"conv cursor", "recurrent history", func(d *Descriptor) { d.States[2].Cursor = "cursor" }},
		{"window cursor missing", "cursor state", func(d *Descriptor) { d.States[4].Cursor = "" }},
		{"window cursor unknown", "cursor state", func(d *Descriptor) { d.States[4].Cursor = "missing" }},
		{"cursor init", "cursor state", func(d *Descriptor) { d.States[6].Init = "zero" }},
		{"cursor dtype", "cursor state", func(d *Descriptor) { d.States[6].DType = "F32" }},
		{"cursor shape", "cursor state", func(d *Descriptor) { d.States[6].Shape = []int{512} }},
		{"cursor axis", "cursor state", func(d *Descriptor) { d.States[6].Shape = []int{512}; axis := 0; d.States[6].HistoryAxis = &axis }},
		{"cursor cursor", "cursor state", func(d *Descriptor) { d.States[6].Cursor = "cursor" }},
		{"cursor component", "component/cursor", func(d *Descriptor) { d.Caches[1].Conv = "cursor" }},
		{"cross owner cursor", "cursor ownership", func(d *Descriptor) {
			d.Caches[0].Kind = "rotating_kv"
			d.Caches[0].Window = 4
			d.States[0].Cursor = "cursor"
			d.States[1].Cursor = "cursor"
		}},
		{"state port missing", "forward ports", func(d *Descriptor) { d.Forward[0].Outputs = d.Forward[0].Outputs[:len(d.Forward[0].Outputs)-1] }},
		{"history control missing", "forward ports", func(d *Descriptor) { d.Forward[0].Inputs = d.Forward[0].Inputs[:len(d.Forward[0].Inputs)-2] }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := cacheFixture(t)
			tc.change(&d)
			if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %q, got %v", tc.want, err)
			}
		})
	}
}

func TestCacheBindingsLegacy(t *testing.T) {
	if Version != 2 || LegacyVersion != 1 || CacheVersion != 3 || ModelContextVersion != 4 {
		t.Fatal("changed version defaults")
	}
	for _, version := range []int{LegacyVersion, Version} {
		d := fixture(t)
		d.Version = version
		if err := d.Validate(testHash); err != nil {
			t.Fatal(err)
		}
		for _, field := range []string{"caches", "Caches", "init", "INIT", "Init", "cursor", "Cursor", "CuRsOr"} {
			t.Run(fmt.Sprintf("v%d/%s", version, field), func(t *testing.T) {
				data, err := json.Marshal(d)
				if err != nil {
					t.Fatal(err)
				}
				if strings.EqualFold(field, "caches") {
					data = bytes.Replace(data, []byte(`"states":`), []byte(`"`+field+`":[],"states":`), 1)
				} else {
					data = bytes.Replace(data, []byte(`"history_axis":2`), []byte(`"history_axis":2,"`+field+`":""`), 1)
				}
				if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), "cache bindings require version 3") {
					t.Fatalf("legacy %s: %v", field, err)
				}
			})
		}
	}
}

func TestCacheBindingsLegacyShadowedStates(t *testing.T) {
	for _, version := range []int{LegacyVersion, Version} {
		for _, field := range []string{"", "init", "INIT", "Cursor"} {
			t.Run(fmt.Sprintf("v%d/%s", version, field), func(t *testing.T) {
				d := fixture(t)
				d.Version = version
				data, err := json.Marshal(d)
				if err != nil {
					t.Fatal(err)
				}
				original, err := json.Marshal(d.States)
				if err != nil {
					t.Fatal(err)
				}
				if field != "" {
					data = bytes.Replace(data, []byte(`"history_axis":2`), []byte(`"history_axis":2,"`+field+`":""`), 1)
				}
				data = append(data[:len(data)-1], []byte(`,"STATES":`)...)
				data = append(data, original...)
				data = append(data, '}')
				_, err = Read(bytes.NewReader(data), testHash)
				if field == "" {
					if err != nil {
						t.Fatalf("changed legacy case-folded state handling: %v", err)
					}
				} else if err == nil || !strings.Contains(err.Error(), "cache bindings require version 3") {
					t.Fatalf("shadowed legacy %s: %v", field, err)
				}
			})
		}
	}
}

func TestScalarWeightDescriptorV3(t *testing.T) {
	testScalarWeightDescriptor(t, cacheFixture(t))
}

func TestScalarWeightDescriptorV4(t *testing.T) {
	testScalarWeightDescriptor(t, modelContextFixture(t))
}

func testScalarWeightDescriptor(t *testing.T, d Descriptor) {
	t.Helper()
	d.Weights = append(d.Weights, Weight{Name: "global", Tensor: "model.global_scale", DType: "F32", Shape: []int{}})
	setStatePorts(&d)
	encoded, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Read(bytes.NewReader(encoded), testHash)
	if err != nil {
		t.Fatal(err)
	}
	if got.Weights[1].Shape == nil || len(got.Weights[1].Shape) != 0 {
		t.Fatalf("lost explicit scalar shape: %s", encoded)
	}
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"nil", "shape rank", func(d *Descriptor) { d.Weights[1].Shape = nil }},
		{"bf16", "shape rank", func(d *Descriptor) { d.Weights[1].DType = "BF16" }},
		{"u32", "shape rank", func(d *Descriptor) { d.Weights[1].DType = "U32" }},
		{"state", "shape rank", func(d *Descriptor) { d.States[3].Shape = []int{} }},
		{"prepared", "shape rank", func(d *Descriptor) {
			d.Preparation = &Preparation{File: "prepare.mlxfn", SHA256: testHash, Inputs: []Port{{Role: "weight", Name: "embedding"}, {Role: "weight", Name: "global"}}, Outputs: []Tensor{{Name: "prepared", DType: "F32", Shape: []int{}}}}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var copy Descriptor
			if err := json.Unmarshal(encoded, &copy); err != nil {
				t.Fatal(err)
			}
			tc.change(&copy)
			if err := copy.Validate(testHash); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want %s: %v", tc.want, err)
			}
		})
	}
	for _, version := range []int{LegacyVersion, Version} {
		legacy := fixture(t)
		legacy.Version = version
		legacy.Weights = append(legacy.Weights, d.Weights[1])
		setStatePorts(&legacy)
		if err := legacy.Validate(testHash); err == nil || !strings.Contains(err.Error(), "shape rank") {
			t.Fatalf("legacy scalar: %v", err)
		}
	}
	missing := bytes.Replace(encoded, []byte(`"shape":[],`), nil, 1)
	if _, err := Read(bytes.NewReader(missing), testHash); err == nil || !strings.Contains(err.Error(), "shape rank") {
		t.Fatalf("missing scalar shape: %v", err)
	}
	null := bytes.Replace(encoded, []byte(`"shape":[]`), []byte(`"shape":null`), 1)
	if _, err := Read(bytes.NewReader(null), testHash); err == nil || !strings.Contains(err.Error(), "null") {
		t.Fatalf("null scalar shape: %v", err)
	}
}

func TestMultiWeightHeadV3(t *testing.T) {
	testMultiWeightHead(t, cacheFixture)
}

func TestMultiWeightHeadV4(t *testing.T) {
	testMultiWeightHead(t, modelContextFixture)
}

func testMultiWeightHead(t *testing.T, fixture func(*testing.T) Descriptor) {
	t.Helper()
	build := func() Descriptor {
		d := fixture(t)
		d.Weights = append(d.Weights,
			Weight{Name: "packed", Tensor: "model.head", DType: "U32", Shape: []int{8, 1}},
			Weight{Name: "scale", Tensor: "model.head.scale", DType: "U8", Shape: []int{8, 1}},
			Weight{Name: "global", Tensor: "model.head.global_scale", DType: "F32", Shape: []int{}},
		)
		setStatePorts(&d)
		d.Head.Inputs = []Port{{Role: "weight", Name: "scale"}, {Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "global"}, {Role: "weight", Name: "packed"}}
		return d
	}
	if _, err := Encode(build()); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		change func(*Descriptor)
	}{
		{"no weight", func(d *Descriptor) { d.Head.Inputs = []Port{{Role: "hidden", Name: "hidden"}} }},
		{"no hidden", func(d *Descriptor) { d.Head.Inputs = []Port{{Role: "weight", Name: "packed"}} }},
		{"unknown", func(d *Descriptor) { d.Head.Inputs[0].Name = "missing" }},
		{"duplicate weight", func(d *Descriptor) { d.Head.Inputs = append(d.Head.Inputs, d.Head.Inputs[0]) }},
		{"duplicate hidden", func(d *Descriptor) { d.Head.Inputs = append(d.Head.Inputs, Port{Role: "hidden", Name: "hidden"}) }},
		{"wrong hidden", func(d *Descriptor) { d.Head.Inputs[1].Name = "other" }},
		{"prepared", func(d *Descriptor) { d.Head.Inputs[0].Role = "prepared" }},
		{"state", func(d *Descriptor) { d.Head.Inputs[0] = Port{Role: "state", Name: "conv"} }},
		{"shapeless", func(d *Descriptor) { d.Head.Shapeless = true }},
		{"selector", func(d *Descriptor) { d.Head.Selector = &HistorySelector{State: "key", MinExtent: 1, MaxExtent: 512} }},
		{"query", func(d *Descriptor) { d.Head.QueryLength = 2 }},
		{"extra output", func(d *Descriptor) { d.Head.Outputs = append(d.Head.Outputs, Port{Role: "hidden", Name: "hidden"}) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := build()
			tc.change(&d)
			if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), "head") {
				t.Fatalf("head rejection: %v", err)
			}
		})
	}
}

func TestCacheBindingsV3(t *testing.T) {
	testCacheBindingsStateless(t, CacheVersion)
}

func TestCacheBindingsV4(t *testing.T) {
	testCacheBindingsStateless(t, ModelContextVersion)
}

func testCacheBindingsStateless(t *testing.T, version int) {
	t.Helper()
	d := fixture(t)
	d.Version = version
	d.States = []State{}
	d.Forward[0].Inputs = []Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "embedding"}}
	d.Forward[0].Outputs = []Port{{Role: "hidden", Name: "hidden"}}
	data, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatalf("valid zero-state V%d: %v", version, err)
	}
	if got.Version != version || len(got.States) != 0 {
		t.Fatalf("V%d round trip: %+v", version, got)
	}
}

func TestCacheBindingsPreparedV3(t *testing.T) {
	testCacheBindingsPrepared(t, cacheFixture(t))
}

func TestCacheBindingsPreparedV4(t *testing.T) {
	testCacheBindingsPrepared(t, modelContextFixture(t))
}

func testCacheBindingsPrepared(t *testing.T, d Descriptor) {
	t.Helper()
	d.Preparation = &Preparation{
		File: "prepare.mlxfn", SHA256: testHash,
		Inputs:  []Port{{Role: "weight", Name: "embedding"}},
		Outputs: []Tensor{{Name: "packed", Shape: []int{8, 4}, DType: "BF16"}},
	}
	setStatePorts(&d)
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
}

func TestCacheBindingsSeparateCursors(t *testing.T) {
	d := cacheFixture(t)
	cursor := d.States[len(d.States)-1]
	cursor.Name = "value_cursor"
	d.States = append(d.States, cursor)
	d.States[5].Cursor = cursor.Name
	setStatePorts(&d)
	if _, err := Encode(d); err != nil {
		t.Fatal(err)
	}
}
