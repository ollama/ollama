package graph

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeFixture(t *testing.T) (string, Descriptor) {
	t.Helper()
	dir := t.TempDir()
	d := fixture(t)
	write := func(name string, data []byte) string {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256(data))
	}
	for i := range d.Assets {
		data := []byte(`{}`)
		if d.Assets[i].File == "model.safetensors.index.json" {
			data = []byte(`{"metadata":{"total_size":64},"weight_map":{"model.embed_tokens.weight":"weights.safetensors"}}`)
		}
		d.Assets[i].SHA256 = write(d.Assets[i].File, data)
	}
	for i := range d.Forward {
		d.Forward[i].SHA256 = write(d.Forward[i].File, []byte("test graph bytes"))
	}
	d.Head.SHA256 = write(d.Head.File, []byte("test head bytes"))
	header := []byte(`{"model.embed_tokens.weight":{"dtype":"BF16","shape":[8,4],"data_offsets":[0,64]}}`)
	data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	data = append(data, header...)
	data = append(data, make([]byte, 64)...)
	write("weights.safetensors", data)
	encoded, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	write("graph.json", encoded)
	return dir, d
}

func TestAdmitFilesAndPhysicalWeights(t *testing.T) {
	dir, d := writeFixture(t)
	a, err := Admit(dir, testHash)
	if err != nil {
		t.Fatal(err)
	}
	if a.Descriptor.HiddenSize != 4 || filepath.Base(a.WeightPaths["embedding"]) != "weights.safetensors" || filepath.Base(a.GraphPaths[d.Head.File]) != d.Head.File {
		t.Fatalf("bad admission: %+v", a)
	}
	if err := a.Recheck(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, d.Head.File), []byte("changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := a.Recheck(); err == nil {
		t.Fatal("did not detect replaced graph")
	}
}

func writePreparationFixture(t *testing.T) (string, Descriptor) {
	t.Helper()
	dir, base := writeFixture(t)
	d, err := Read(strings.NewReader(preparationFixtureJSON()), testHash)
	if err != nil {
		t.Fatal(err)
	}
	d.Assets, d.Head.SHA256, d.Forward[0].SHA256 = base.Assets, base.Head.SHA256, base.Forward[0].SHA256
	data := []byte("CPU-only preparation graph")
	d.Preparation.SHA256 = fmt.Sprintf("%x", sha256.Sum256(data))
	if err := os.WriteFile(filepath.Join(dir, d.Preparation.File), data, 0o600); err != nil {
		t.Fatal(err)
	}
	encoded, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "graph.json"), encoded, 0o600); err != nil {
		t.Fatal(err)
	}
	return dir, d
}

func TestAdmitPreparationMember(t *testing.T) {
	dir, d := writePreparationFixture(t)
	a, err := Admit(dir, testHash)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{d.Preparation.File, d.Forward[0].File, d.Head.File}
	if len(a.GraphPaths) != len(want) {
		t.Errorf("graph members = %v, want %v", a.GraphPaths, want)
	}
	for _, name := range want {
		path, err := filepath.EvalSymlinks(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if a.GraphPaths[name] != path {
			t.Errorf("graph path %s = %q, want %q", name, a.GraphPaths[name], path)
		}
	}
	if len(a.WeightPaths) != len(d.Weights) || filepath.Base(a.WeightPaths["embedding"]) != "weights.safetensors" {
		t.Errorf("source weight bindings changed: %v", a.WeightPaths)
	}
	if err := a.Recheck(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, d.Preparation.File)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	replacement := filepath.Join(dir, "replacement.mlxfn")
	if err := os.WriteFile(replacement, data, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
	if err := a.Recheck(); err == nil || !strings.Contains(err.Error(), "changed after admission") || !strings.Contains(err.Error(), d.Preparation.File) {
		t.Fatalf("Recheck() = %v, want preparation replacement rejection", err)
	}
}

func TestAdmitRejectsInvalidPreparationMember(t *testing.T) {
	for _, mode := range []string{"missing", "corrupt", "directory"} {
		t.Run(mode, func(t *testing.T) {
			dir, d := writePreparationFixture(t)
			if _, err := Admit(dir, testHash); err != nil {
				t.Fatalf("valid preparation fixture: %v", err)
			}
			path := filepath.Join(dir, d.Preparation.File)
			if err := os.Remove(path); err != nil {
				t.Fatal(err)
			}
			want := d.Preparation.File
			switch mode {
			case "corrupt":
				if err := os.WriteFile(path, []byte("corrupt"), 0o600); err != nil {
					t.Fatal(err)
				}
				want = "digest mismatch for " + d.Preparation.File
			case "directory":
				if err := os.Mkdir(path, 0o700); err != nil {
					t.Fatal(err)
				}
				want = "member must be regular"
			}
			if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("Admit() = %v, want %q", err, want)
			}
		})
	}
}

func TestAdmitRejectsBeforeImport(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(string, Descriptor)
		want   string
	}{
		{"hash", func(dir string, d Descriptor) {
			_ = os.WriteFile(filepath.Join(dir, d.Head.File), []byte("changed"), 0o600)
		}, "digest"},
		{"physical", func(dir string, d Descriptor) {
			d.Weights[0].Tensor = "absent"
			b, _ := json.Marshal(d)
			_ = os.WriteFile(filepath.Join(dir, "graph.json"), b, 0o600)
		}, "weight absent"},
		{"shape", func(dir string, d Descriptor) {
			d.Weights[0].Shape = []int{8, 5}
			d.HiddenSize = 5
			b, _ := json.Marshal(d)
			_ = os.WriteFile(filepath.Join(dir, "graph.json"), b, 0o600)
		}, "physical tensor"},
		{"truncated", func(dir string, d Descriptor) { _ = os.Truncate(filepath.Join(dir, "weights.safetensors"), 8) }, "header"},
		{"index traversal", func(dir string, d Descriptor) {
			for i := range d.Assets {
				if d.Assets[i].File == "model.safetensors.index.json" {
					b := []byte(`{"weight_map":{"model.embed_tokens.weight":"../weights"}}`)
					_ = os.WriteFile(filepath.Join(dir, d.Assets[i].File), b, 0o600)
					d.Assets[i].SHA256 = fmt.Sprintf("%x", sha256.Sum256(b))
				}
			}
			b, _ := json.Marshal(d)
			_ = os.WriteFile(filepath.Join(dir, "graph.json"), b, 0o600)
		}, "shard"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, d := writeFixture(t)
			tt.change(dir, d)
			_, err := Admit(dir, testHash)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("want %q error, got %v", tt.want, err)
			}
		})
	}
}

func TestScalarWeightAdmissionV3(t *testing.T) {
	for _, tc := range []struct{ name, header, want string }{
		{"valid", `{"dtype":"F32","shape":[],"data_offsets":[0,4]}`, ""},
		{"missing", `{"dtype":"F32","data_offsets":[0,4]}`, "physical tensor mismatch"},
		{"null", `{"dtype":"F32","shape":null,"data_offsets":[0,4]}`, "null"},
		{"short", `{"dtype":"F32","shape":[],"data_offsets":[0,3]}`, "physical tensor mismatch"},
		{"long", `{"dtype":"F32","shape":[],"data_offsets":[0,8]}`, "physical tensor mismatch"},
		{"dtype", `{"dtype":"BF16","shape":[],"data_offsets":[0,4]}`, "physical tensor mismatch"},
		{"vector", `{"dtype":"F32","shape":[1],"data_offsets":[0,4]}`, "physical tensor mismatch"},
		{"negative", `{"dtype":"F32","shape":[],"data_offsets":[-1,3]}`, "physical tensor mismatch"},
		{"offset count", `{"dtype":"F32","shape":[],"data_offsets":[0]}`, "physical tensor mismatch"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, base := writeFixture(t)
			d := cacheFixture(t)
			d.Assets, d.Head.SHA256, d.Forward[0].SHA256 = base.Assets, base.Head.SHA256, base.Forward[0].SHA256
			d.Weights = append(d.Weights, Weight{Name: "global", Tensor: "model.global_scale", DType: "F32", Shape: []int{}})
			setStatePorts(&d)
			write := func(name string, data []byte) {
				t.Helper()
				if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			header := []byte(`{"model.global_scale":` + tc.header + `}`)
			data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
			data = append(data, header...)
			data = append(data, make([]byte, 4)...)
			write("scalar.safetensors", data)
			index := []byte(`{"weight_map":{"model.embed_tokens.weight":"weights.safetensors","model.global_scale":"scalar.safetensors"}}`)
			write("model.safetensors.index.json", index)
			for i := range d.Assets {
				if d.Assets[i].File == "model.safetensors.index.json" {
					d.Assets[i].SHA256 = fmt.Sprintf("%x", sha256.Sum256(index))
				}
			}
			data, err := Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			write("graph.json", data)
			a, err := Admit(dir, testHash)
			if tc.want != "" {
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("want %s: %v", tc.want, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if filepath.Base(a.WeightPaths["global"]) != "scalar.safetensors" {
				t.Fatal("missing scalar binding")
			}
		})
	}
}

func TestAdmitPackedPhysicalHeaders(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(map[string]any, Descriptor)
		want   string
	}{
		{name: "valid"},
		{"weight dtype", func(h map[string]any, d Descriptor) { h[d.Weights[1].Tensor].(map[string]any)["dtype"] = "I32" }, "physical tensor mismatch"},
		{"scale dtype", func(h map[string]any, d Descriptor) { h[d.Weights[2].Tensor].(map[string]any)["dtype"] = "F16" }, "physical tensor mismatch"},
		{"weight shape", func(h map[string]any, d Descriptor) {
			h[d.Weights[1].Tensor].(map[string]any)["shape"] = []int{4, 32, 7}
		}, "physical tensor mismatch"},
		{"weight bytes", func(h map[string]any, d Descriptor) {
			h[d.Weights[1].Tensor].(map[string]any)["data_offsets"] = []int64{64, 1088}
		}, "physical tensor mismatch"},
		{"scale bytes", func(h map[string]any, d Descriptor) {
			h[d.Weights[2].Tensor].(map[string]any)["data_offsets"] = []int64{4160, 4671}
		}, "physical tensor mismatch"},
		{"scalar shape", func(h map[string]any, d Descriptor) { h[d.Weights[2].Tensor].(map[string]any)["shape"] = []int{} }, "physical tensor mismatch"},
		{"missing shape", func(h map[string]any, d Descriptor) { delete(h[d.Weights[2].Tensor].(map[string]any), "shape") }, "physical tensor mismatch"},
		{"null shape", func(h map[string]any, d Descriptor) { h[d.Weights[2].Tensor].(map[string]any)["shape"] = nil }, "null JSON value"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, base := writeFixture(t)
			d := packedFixture(t)
			d.Assets, d.Head.SHA256, d.Forward[0].SHA256 = base.Assets, base.Head.SHA256, base.Forward[0].SHA256
			header, index := map[string]any{}, map[string]string{}
			offset := int64(0)
			for i, size := range []int64{64, 4096, 512} {
				w := d.Weights[i]
				header[w.Tensor] = map[string]any{"dtype": w.DType, "shape": w.Shape, "data_offsets": []int64{offset, offset + size}}
				offset += size
				index[w.Tensor] = "weights.safetensors"
			}
			if tt.change != nil {
				tt.change(header, d)
			}
			write := func(name string, data []byte) {
				t.Helper()
				if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			marshal := func(v any) []byte {
				t.Helper()
				data, err := json.Marshal(v)
				if err != nil {
					t.Fatal(err)
				}
				return data
			}
			b := marshal(header)
			data := binary.LittleEndian.AppendUint64(nil, uint64(len(b)))
			data = append(data, b...)
			data = append(data, make([]byte, offset)...)
			write("weights.safetensors", data)
			b = marshal(map[string]any{"weight_map": index})
			write("model.safetensors.index.json", b)
			for i := range d.Assets {
				if d.Assets[i].File == "model.safetensors.index.json" {
					d.Assets[i].SHA256 = fmt.Sprintf("%x", sha256.Sum256(b))
				}
			}
			write("graph.json", marshal(d))
			a, err := Admit(dir, testHash)
			if tt.want != "" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("want %q error, got %v", tt.want, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(a.WeightPaths) != len(d.Weights) {
				t.Fatal("missing physical bindings")
			}
			for _, w := range d.Weights {
				if filepath.Base(a.WeightPaths[w.Name]) != "weights.safetensors" {
					t.Fatalf("missing exact weight binding %s", w.Name)
				}
			}
			if err := a.Recheck(); err != nil {
				t.Fatal(err)
			}
		})
	}
}
