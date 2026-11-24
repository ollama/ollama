package graph

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

const testHash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

func fixtureJSON() string {
	return `{"version":1,"archive_layout":"mlxfn-64le-query-replay-v1","native_library_sha256":"` + testHash + `","context_length":512,"hidden_size":4,"vocab_size":8,
 "weights":[{"name":"embedding","tensor":"model.embed_tokens.weight","shape":[8,4],"dtype":"BF16"}],
 "states":[{"name":"kv","shape":[1,2,512,2],"dtype":"BF16","history_axis":2},{"name":"recurrent","shape":[1,2,2,2],"dtype":"F32"}],
 "forward":[{"file":"forward-1.mlxfn","sha256":"` + testHash + `","query_length":1,"shapeless":true,"inputs":[{"role":"tokens","name":"tokens"},{"role":"positions","name":"positions"},{"role":"weight","name":"embedding"},{"role":"state","name":"kv"},{"role":"state","name":"recurrent"},{"role":"history_write","name":"kv"},{"role":"history_positions","name":"kv"}],"outputs":[{"role":"hidden","name":"hidden"},{"role":"state","name":"kv"},{"role":"state","name":"recurrent"}]}],
 "head":{"file":"head.mlxfn","sha256":"` + testHash + `","query_length":1,"inputs":[{"role":"hidden","name":"hidden"},{"role":"weight","name":"embedding"}],"outputs":[{"role":"logits","name":"logits"}]},
 "assets":[{"file":"config.json","sha256":"` + testHash + `"},{"file":"tokenizer.json","sha256":"` + testHash + `"},{"file":"tokenizer_config.json","sha256":"` + testHash + `"},{"file":"model.safetensors.index.json","sha256":"` + testHash + `"}]}`
}

func fixture(t *testing.T) Descriptor {
	t.Helper()
	var d Descriptor
	if err := json.Unmarshal([]byte(fixtureJSON()), &d); err != nil {
		t.Fatal(err)
	}
	return d
}

func TestRejectInvalidDescriptor(t *testing.T) {
	cases := []struct{ name, old, replacement, want string }{
		{"version", `"version":1`, `"version":99`, "version"},
		{"layout", `mlxfn-64le-query-replay-v1`, `unknown`, "archive"},
		{"native", `"native_library_sha256":"` + testHash + `"`, `"native_library_sha256":"` + strings.Repeat("b", 64) + `"`, "native library"},
		{"unknown", `"version":1`, `"version":1,"rotation":true`, "unknown field"},
		{"duplicate", `"version":1`, `"version":1,"version":1`, "duplicate"},
		{"null", `"history_axis":2`, `"history_axis":null`, "null"},
		{"context", `"context_length":512`, `"context_length":0`, "dimensions"},
		{"shape", `"shape":[8,4]`, `"shape":[8,-4]`, "shape"},
		{"dtype", `"dtype":"BF16"`, `"dtype":"U64"`, "dtype"},
		{"tensor", `model.embed_tokens.weight`, `../weight`, "name"},
		{"file", `forward-1.mlxfn`, `../forward.mlxfn`, "member"},
		{"axis", `"history_axis":2`, `"history_axis":4`, "history axis"},
		{"head", `"file":"head.mlxfn"`, `"file":"head.mlxfn","selector":{"state":"kv","min_extent":1,"max_extent":512}`, "head"},
		{"ports", `{"role":"history_write","name":"kv"},`, ``, "ports"},
		{"output", `{"role":"hidden","name":"hidden"},{"role":"state"`, `{"role":"logits","name":"logits"},{"role":"state"`, "ports"},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			input := strings.Replace(fixtureJSON(), tt.old, tt.replacement, 1)
			if input == fixtureJSON() {
				t.Fatal("mutation missed")
			}
			_, err := Read(strings.NewReader(input), testHash)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("want %q error, got %v", tt.want, err)
			}
		})
	}
	for _, input := range []string{fixtureJSON() + ` {}`, strings.Repeat(" ", MaxDescriptorBytes+1)} {
		if _, err := Read(strings.NewReader(input), testHash); err == nil {
			t.Fatal("accepted trailing/oversized metadata")
		}
	}
}

func TestProfileCoverage(t *testing.T) {
	d := fixture(t)
	low, high := d.Forward[0], d.Forward[0]
	low.File = "low.mlxfn"
	low.Selector = &HistorySelector{State: "kv", MinExtent: 1, MaxExtent: 127}
	high.File = "high.mlxfn"
	high.Selector = &HistorySelector{State: "kv", MinExtent: 128, MaxExtent: 512}
	d.Forward = []Profile{high, low}
	if err := d.Validate(testHash); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		mutate func(*Descriptor)
	}{
		{"gap", func(d *Descriptor) {
			d.Forward[0].Selector = &HistorySelector{State: "kv", MinExtent: 129, MaxExtent: 512}
		}},
		{"overlap", func(d *Descriptor) {
			d.Forward[0].Selector = &HistorySelector{State: "kv", MinExtent: 127, MaxExtent: 512}
		}},
		{"missing decode", func(d *Descriptor) {
			d.Forward = nil
			p := low
			p.QueryLength = 16
			p.Selector = nil
			d.Forward = []Profile{p}
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			copy := d
			copy.Forward = append([]Profile(nil), d.Forward...)
			tt.mutate(&copy)
			err := copy.Validate(testHash)
			if err == nil || !strings.Contains(err.Error(), "coverage") {
				t.Fatalf("want coverage error, got %v", err)
			}
		})
	}
}

func TestSelectForward(t *testing.T) {
	d := fixture(t)
	low, high := d.Forward[0], d.Forward[0]
	low.File = "low.mlxfn"
	low.Selector = &HistorySelector{State: "kv", MinExtent: 1, MaxExtent: 127}
	high.File = "high.mlxfn"
	high.Selector = &HistorySelector{State: "kv", MinExtent: 128, MaxExtent: 512}
	d.Forward = []Profile{high, low}
	for _, tt := range []struct {
		q, pos int
		want   string
	}{{1, 0, "low.mlxfn"}, {1, 126, "low.mlxfn"}, {1, 127, "high.mlxfn"}, {1, 511, "high.mlxfn"}, {16, 0, ""}, {1, 512, ""}, {1, -1, ""}} {
		p, err := d.SelectForward(tt.q, tt.pos)
		if tt.want == "" {
			if err == nil {
				t.Fatal("accepted invalid geometry")
			}
			continue
		}
		if err != nil || p.File != tt.want {
			t.Fatalf("q=%d pos=%d: %v %v", tt.q, tt.pos, p, err)
		}
	}
}

func TestReadDescriptor(t *testing.T) {
	d, err := Read(strings.NewReader(fixtureJSON()), testHash)
	if err != nil {
		t.Fatal(err)
	}
	if d.ContextLength != 512 || d.Weights[0].Tensor != "model.embed_tokens.weight" || *d.States[0].HistoryAxis != 2 || d.Head.QueryLength != 1 {
		t.Fatalf("descriptor not preserved: %+v", d)
	}
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Read(bytes.NewReader(data), testHash); err != nil {
		t.Fatal(err)
	}
}

func preparationFixtureJSON() string {
	input := strings.Replace(fixtureJSON(), `"version":1`, `"version":2,"preparation":{"file":"prepare.mlxfn","sha256":"`+testHash+`","inputs":[{"role":"weight","name":"embedding"}],"outputs":[{"name":"packed","shape":[8,4],"dtype":"BF16"}]}`, 1)
	return strings.Replace(input, `{"role":"weight","name":"embedding"},{"role":"state"`, `{"role":"weight","name":"embedding"},{"role":"prepared","name":"packed"},{"role":"state"`, 1)
}

func TestReadPreparationDescriptor(t *testing.T) {
	d, err := Read(strings.NewReader(preparationFixtureJSON()), testHash)
	if err != nil {
		t.Fatal(err)
	}
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	var got, want map[string]json.RawMessage
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(preparationFixtureJSON()), &want); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got["preparation"], want["preparation"]) || d.Version != 2 {
		t.Fatalf("preparation not preserved: %s", data)
	}
	if _, err := Read(bytes.NewReader(data), testHash); err != nil {
		t.Fatal(err)
	}
}

func TestReadOptionalPreparationVersions(t *testing.T) {
	for _, version := range []string{"1", "2"} {
		t.Run(version, func(t *testing.T) {
			input := strings.Replace(fixtureJSON(), `"version":1`, `"version":`+version, 1)
			d, err := Read(strings.NewReader(input), testHash)
			if err != nil {
				t.Fatal(err)
			}
			data, err := Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Contains(data, []byte(`"preparation"`)) {
				t.Fatalf("added preparation to ordinary bundle: %s", data)
			}
		})
	}
}

func preparationFixture(t *testing.T) Descriptor {
	t.Helper()
	d, err := Read(strings.NewReader(preparationFixtureJSON()), testHash)
	if err != nil {
		t.Fatal(err)
	}
	d.Weights = append(d.Weights, Weight{Name: "scale", Tensor: "model.scale", Shape: []int{1}, DType: "F32"})
	d.Preparation.Inputs = append(d.Preparation.Inputs, Port{Role: "weight", Name: "scale"})
	d.Forward[0].Inputs = slices.Insert(d.Forward[0].Inputs, 3, Port{Role: "weight", Name: "scale"})
	return d
}

func TestPreparationValidation(t *testing.T) {
	for _, tt := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"legacy", "version 1", func(d *Descriptor) { d.Version = 1 }},
		{"missing inputs", "preparation inputs", func(d *Descriptor) { d.Preparation.Inputs = []Port{} }},
		{"missing weight", "preparation inputs", func(d *Descriptor) { d.Preparation.Inputs = d.Preparation.Inputs[:1] }},
		{"input order", "preparation inputs", func(d *Descriptor) { slices.Reverse(d.Preparation.Inputs) }},
		{"input role", "preparation inputs", func(d *Descriptor) { d.Preparation.Inputs[0].Role = "state" }},
		{"input name", "preparation inputs", func(d *Descriptor) { d.Preparation.Inputs[0].Name = "unknown" }},
		{"duplicate input", "preparation inputs", func(d *Descriptor) { d.Preparation.Inputs[1] = d.Preparation.Inputs[0] }},
		{"extra input", "preparation inputs", func(d *Descriptor) {
			d.Preparation.Inputs = append(d.Preparation.Inputs, Port{Role: "tokens", Name: "tokens"})
		}},
		{"no outputs", "preparation output count", func(d *Descriptor) { d.Preparation.Outputs = []Tensor{} }},
		{"too many outputs", "preparation output count", func(d *Descriptor) {
			d.Preparation.Outputs = make([]Tensor, 8193)
			for i := range d.Preparation.Outputs {
				d.Preparation.Outputs[i] = Tensor{Name: fmt.Sprintf("packed_%d", i), Shape: []int{1}, DType: "U8"}
			}
		}},
		{"output name", "preparation output name", func(d *Descriptor) { d.Preparation.Outputs[0].Name = "../packed" }},
		{"duplicate output", "preparation output name", func(d *Descriptor) { d.Preparation.Outputs = append(d.Preparation.Outputs, d.Preparation.Outputs[0]) }},
		{"weight collision", "preparation output name", func(d *Descriptor) { d.Preparation.Outputs[0].Name = d.Weights[0].Name }},
		{"scalar output", "shape rank", func(d *Descriptor) { d.Preparation.Outputs[0].Shape = []int{} }},
		{"output rank", "shape rank", func(d *Descriptor) { d.Preparation.Outputs[0].Shape = []int{1, 1, 1, 1, 1, 1, 1, 1, 1} }},
		{"zero dimension", "invalid shape", func(d *Descriptor) { d.Preparation.Outputs[0].Shape = []int{0} }},
		{"negative dimension", "invalid shape", func(d *Descriptor) { d.Preparation.Outputs[0].Shape = []int{-1} }},
		{"large dimension", "invalid shape", func(d *Descriptor) { d.Preparation.Outputs[0].Shape = []int{1<<24 + 1} }},
		{"large output", "invalid shape", func(d *Descriptor) { d.Preparation.Outputs[0].Shape = []int{1 << 24, 1 << 24} }},
		{"half output", "preparation output packed: unsupported dtype", func(d *Descriptor) { d.Preparation.Outputs[0].DType = "F16" }},
		{"signed output", "preparation output packed: unsupported dtype", func(d *Descriptor) { d.Preparation.Outputs[0].DType = "I32" }},
		{"unknown output", "preparation output packed: unsupported dtype", func(d *Descriptor) { d.Preparation.Outputs[0].DType = "U64" }},
		{"member traversal", "member", func(d *Descriptor) { d.Preparation.File = "../prepare.mlxfn" }},
		{"member suffix", "suffix", func(d *Descriptor) { d.Preparation.File = "prepare.bin" }},
		{"duplicate forward member", "duplicate member", func(d *Descriptor) { d.Preparation.File = d.Forward[0].File }},
		{"duplicate head member", "duplicate member", func(d *Descriptor) { d.Preparation.File = d.Head.File }},
		{"duplicate asset member", "duplicate member", func(d *Descriptor) { d.Preparation.File = d.Assets[0].File }},
		{"descriptor member", "duplicate member", func(d *Descriptor) { d.Preparation.File = "graph.json" }},
		{"missing digest", "digest", func(d *Descriptor) { d.Preparation.SHA256 = "" }},
		{"uppercase digest", "digest", func(d *Descriptor) { d.Preparation.SHA256 = strings.ToUpper(testHash) }},
		{"short digest", "digest", func(d *Descriptor) { d.Preparation.SHA256 = "aa" }},
		{"missing prepared input", "forward ports", func(d *Descriptor) { d.Forward[0].Inputs = slices.Delete(d.Forward[0].Inputs, 4, 5) }},
		{"wrong prepared input", "forward ports", func(d *Descriptor) { d.Forward[0].Inputs[4].Name = "unknown" }},
		{"wrong prepared role", "forward ports", func(d *Descriptor) { d.Forward[0].Inputs[4].Role = "weight" }},
		{"duplicate prepared input", "forward ports", func(d *Descriptor) { d.Forward[0].Inputs = append(d.Forward[0].Inputs, d.Forward[0].Inputs[4]) }},
		{"prepared head", "head ports", func(d *Descriptor) { d.Head.Inputs[1] = Port{Role: "prepared", Name: "packed"} }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d := preparationFixture(t)
			tt.change(&d)
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("want %q rejection, got %v", tt.want, err)
			}
		})
	}
	for _, dtype := range []string{"BF16", "F32", "U32", "U8"} {
		t.Run(dtype, func(t *testing.T) {
			d := preparationFixture(t)
			d.Preparation.Outputs[0].DType = dtype
			if _, err := Encode(d); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestGraphStorageFiles(t *testing.T) {
	for _, build := range []func(*testing.T) Descriptor{fixture, preparationFixture, cacheFixture, modelContextFixture, selectionProgramFixture, nativeNumericalFixture, blockAttentionFixture} {
		d := build(t)
		t.Run(fmt.Sprint(d.Version), func(t *testing.T) {
			logical, functions := d.GraphFiles(), d.GraphFunctions()
			loose, err := Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Contains(loose, []byte(`"graph_container"`)) || !slices.Equal(d.GraphStorageFiles(), logical) {
				t.Fatal("loose storage compatibility changed")
			}
			packed := File{File: "graphs.mlxpack", SHA256: testHash}
			d.GraphContainer = &packed
			data, err := Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			got, err := Read(bytes.NewReader(data), testHash)
			if err != nil {
				t.Fatal(err)
			}
			if got.GraphContainer == nil || *got.GraphContainer != packed || !slices.Equal(got.GraphStorageFiles(), []File{packed}) || !slices.Equal(got.GraphFiles(), logical) || !slices.Equal(got.GraphFunctions(), functions) {
				t.Fatal("physical storage changed logical declarations")
			}
			storage := got.GraphStorageFiles()
			storage[0].File = "changed.mlxpack"
			if *got.GraphContainer != packed {
				t.Fatal("storage enumeration aliases descriptor")
			}
		})
	}
}

func TestRejectInvalidGraphContainerDescriptor(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*Descriptor)
	}{
		{"empty", func(d *Descriptor) { d.GraphContainer = &File{} }},
		{"traversal", func(d *Descriptor) { d.GraphContainer.File = "../graphs.mlxpack" }},
		{"absolute", func(d *Descriptor) { d.GraphContainer.File = "/graphs.mlxpack" }},
		{"suffix", func(d *Descriptor) { d.GraphContainer.File = "graphs.mlxfn" }},
		{"reserved", func(d *Descriptor) { d.GraphContainer.File = "graph.json" }},
		{"bad hash", func(d *Descriptor) { d.GraphContainer.SHA256 = "bad" }},
		{"asset collision", func(d *Descriptor) { d.Assets = append(d.Assets, *d.GraphContainer) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := fixture(t)
			d.GraphContainer = &File{File: "graphs.mlxpack", SHA256: testHash}
			if err := d.Validate(testHash); err != nil {
				t.Fatalf("positive control: %v", err)
			}
			tc.change(&d)
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := Read(bytes.NewReader(data), testHash); err == nil || !strings.Contains(err.Error(), "graph container") {
				t.Fatalf("want graph container rejection, got %v", err)
			}
		})
	}
}

func TestGraphFiles(t *testing.T) {
	for _, prepared := range []bool{false, true} {
		t.Run(fmt.Sprint(prepared), func(t *testing.T) {
			d := fixture(t)
			var want []File
			if prepared {
				d = preparationFixture(t)
				want = append(want, File{File: "prepare.mlxfn", SHA256: testHash})
			}
			want = append(want, File{File: "forward-1.mlxfn", SHA256: testHash}, File{File: "head.mlxfn", SHA256: testHash})
			files, ok := any(d).(interface{ GraphFiles() []File })
			if !ok {
				t.Fatal("Descriptor does not enumerate executable members")
			}
			got := files.GraphFiles()
			if !slices.Equal(got, want) {
				t.Fatalf("GraphFiles() = %v, want %v", got, want)
			}
			got[0].File = "changed"
			if !slices.Equal(files.GraphFiles(), want) {
				t.Fatal("GraphFiles mutated descriptor members")
			}
		})
	}
}

func packedFixture(t *testing.T) Descriptor {
	t.Helper()
	d := fixture(t)
	for _, w := range []Weight{
		{Name: "model.layers.0.mlp.experts.gate_up_proj", Tensor: "model.layers.0.mlp.experts.gate_up_proj", Shape: []int{4, 32, 8}, DType: "U32"},
		{Name: "model.layers.0.mlp.experts.gate_up_proj.scale", Tensor: "model.layers.0.mlp.experts.gate_up_proj.scale", Shape: []int{4, 32, 4}, DType: "U8"},
	} {
		d.Weights = append(d.Weights, w)
		d.Forward[0].Inputs = append(d.Forward[0].Inputs, Port{Role: "weight", Name: w.Name})
	}
	return d
}

func TestPackedWeightsRoundTrip(t *testing.T) {
	d := packedFixture(t)
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Read(bytes.NewReader(data), testHash)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []int64{64, 4096, 512} {
		w := got.Weights[i]
		size, err := tensorSize(w.Shape, w.DType)
		if err != nil || size != want || w.Name != d.Weights[i].Name || w.Tensor != d.Weights[i].Tensor || w.DType != d.Weights[i].DType {
			t.Fatalf("physical weight %d: %+v size=%d want=%d err=%v", i, w, size, want, err)
		}
	}
}

func TestWeightAndStateMetadataLimits(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*Descriptor)
		want   string
	}{
		{"half weight", func(d *Descriptor) { d.Weights[1].DType = "F16" }, "weight dtype"},
		{"signed weight", func(d *Descriptor) { d.Weights[1].DType = "I32" }, "weight dtype"},
		{"unknown weight", func(d *Descriptor) { d.Weights[1].DType = "U64" }, "dtype"},
		{"scalar weight", func(d *Descriptor) { d.Weights[1].Shape = []int{} }, "shape rank"},
		{"missing weight shape", func(d *Descriptor) { d.Weights[1].Shape = nil }, "shape rank"},
		{"zero dimension", func(d *Descriptor) { d.Weights[1].Shape = []int{4, 0, 8} }, "shape"},
		{"oversized weight", func(d *Descriptor) { d.Weights[1].Shape = []int{1 << 24, 1 << 24} }, "shape"},
		{"packed state", func(d *Descriptor) { d.States[0].DType = "U32" }, "state kv: unsupported dtype"},
		{"byte state", func(d *Descriptor) { d.States[0].DType = "U8" }, "state kv: unsupported dtype"},
		{"scalar state", func(d *Descriptor) { d.States[1].Shape = []int{} }, "state recurrent: invalid shape rank"},
		{"missing state shape", func(d *Descriptor) { d.States[1].Shape = nil }, "state recurrent: invalid shape rank"},
		{"packed head", func(d *Descriptor) { d.Weights[0].DType = "U32" }, "head ports/projection weight"},
		{"float head", func(d *Descriptor) { d.Weights[0].DType = "F32" }, "head ports/projection weight"},
		{"batched head", func(d *Descriptor) { d.Head.QueryLength = 16 }, "head contract"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d := packedFixture(t)
			tt.change(&d)
			if err := d.Validate(testHash); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("want %q error, got %v", tt.want, err)
			}
		})
	}
	for _, dtype := range []string{"BF16", "F16", "F32", "I32"} {
		d := packedFixture(t)
		d.States[1].DType = dtype
		if err := d.Validate(testHash); err != nil {
			t.Fatalf("retained state dtype %s: %v", dtype, err)
		}
	}
}
