package graph

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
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

func TestMTPCompleteMemberAdmission(t *testing.T) {
	d := mtpFixture(t)
	d.Forward = selectionProgramFixture(t).Forward
	dir, base := writeFixture(t)
	d.Assets = base.Assets
	write := func(name string, data []byte) string {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256(data))
	}
	header := []byte(`{"mtp.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}`)
	data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	data = append(data, header...)
	data = append(data, make([]byte, 32)...)
	write("mtp.safetensors", data)
	index := []byte(`{"weight_map":{"model.embed_tokens.weight":"weights.safetensors","mtp.weight":"mtp.safetensors"}}`)
	for i := range d.Assets {
		if d.Assets[i].File == "model.safetensors.index.json" {
			d.Assets[i].SHA256 = write(d.Assets[i].File, index)
		}
	}
	stamp := func(f *Function) { f.SHA256 = write(f.File, []byte("CPU-only metadata fixture: "+f.File)) }
	d.Preparation.SHA256 = write(d.Preparation.File, []byte("CPU-only preparation fixture"))
	profiles := []*Profile{&d.Forward[0], &d.Verify[0], &d.Head, &d.Draft.Forward[0]}
	for _, p := range profiles {
		if p.Program == nil {
			p.SHA256 = write(p.File, []byte("CPU-only metadata fixture: "+p.File))
			continue
		}
		leaf := func(f *Function, s *Scan) {
			if f != nil {
				stamp(f)
			}
			if s != nil {
				stamp(&s.Prepare)
				stamp(&s.Body)
			}
		}
		for i := range p.Program.Steps {
			s := &p.Program.Steps[i]
			leaf(s.Call, s.Scan)
			if s.Select != nil {
				for j := range s.Select.Cases {
					c := &s.Select.Cases[j]
					leaf(c.Call, c.Scan)
				}
			}
		}
	}
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	write("graph.json", data)
	a, err := Admit(dir, testHash)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"prepare.mlxfn", "stage0.mlxfn", "scan-prepare.mlxfn", "scan-body.mlxfn", "short.mlxfn", "stage1.mlxfn", "verify.mlxfn", "head.mlxfn", "draft.mlxfn"}
	if len(a.GraphPaths) != len(want) || len(a.WeightPaths) != 2 {
		t.Fatalf("incomplete admission: %v %v", a.GraphPaths, a.WeightPaths)
	}
	for _, name := range want {
		if filepath.Base(a.GraphPaths[name]) != name {
			t.Fatalf("missing member %s", name)
		}
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(dir, name)
			saved, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			write(name, []byte("corrupt"))
			if _, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), "digest mismatch for "+name) {
				t.Fatalf("unvalidated member: %v", err)
			}
			if err := a.Recheck(); err == nil || !strings.Contains(err.Error(), name) {
				t.Fatalf("untracked member: %v", err)
			}
			write(name, saved)
			// Restoring bytes changes the identity timestamp; take a new baseline.
			a, err = Admit(dir, testHash)
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestScalarWeightAdmissionV5(t *testing.T) { testScalarWeightAdmission(t, mtpRangeFixture) }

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

func TestAdmitGraphContainer(t *testing.T) {
	dir, d := writePreparationFixture(t)
	loose, err := Admit(dir, testHash)
	if err != nil {
		t.Fatal(err)
	}
	files := d.GraphFiles()
	path := filepath.Join(dir, "graphs.mlxpack")
	packed, err := WriteContainer(path, files, loose.GraphPaths)
	if err != nil {
		t.Fatal(err)
	}
	d.GraphContainer = &packed
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "graph.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if err := os.Remove(filepath.Join(dir, f.File)); err != nil {
			t.Fatal(err)
		}
	}
	a, err := Admit(dir, testHash)
	if err != nil {
		t.Fatalf("packed admission without loose members: %v", err)
	}
	if !slices.Equal(a.Descriptor.GraphStorageFiles(), []File{packed}) || !slices.Equal(a.Descriptor.GraphFiles(), files) {
		t.Fatal("physical storage changed the logical graph closure")
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.GraphPaths) != 1 || a.GraphPaths[packed.File] != resolved || len(a.GraphLocations) != len(files) {
		t.Fatalf("wrong physical/logical maps: %v %v", a.GraphPaths, a.GraphLocations)
	}
	for _, f := range files {
		location := a.GraphLocations[f.File]
		if location.Path != resolved || location.Offset < 24 || location.Length <= 0 || location.SHA256 != f.SHA256 {
			t.Fatalf("invalid graph location: %+v", location)
		}
		legacy := loose.GraphLocations[f.File]
		if legacy.Path != loose.GraphPaths[f.File] || legacy.Offset != 0 || legacy.Length != location.Length || legacy.SHA256 != f.SHA256 {
			t.Fatalf("invalid loose location: %+v", legacy)
		}
	}
	if a.WeightPaths["embedding"] != loose.WeightPaths["embedding"] {
		t.Fatal("packing changed physical weights")
	}
	if err := a.Recheck(); err != nil {
		t.Fatal(err)
	}
	data, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	replacement := filepath.Join(dir, "replacement.mlxpack")
	if err := os.WriteFile(replacement, data, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
	if err := a.Recheck(); err == nil || !strings.Contains(err.Error(), "changed after admission") || !strings.Contains(err.Error(), packed.File) {
		t.Fatalf("packed source identity was not retained: %v", err)
	}
}

func TestAdmitGraphContainerRejectsCorruption(t *testing.T) {
	for _, mode := range []string{"whole digest", "member digest", "missing", "directory"} {
		t.Run(mode, func(t *testing.T) {
			dir, d := writeFixture(t)
			paths := map[string]string{}
			for _, f := range d.GraphFiles() {
				paths[f.File] = filepath.Join(dir, f.File)
			}
			path := filepath.Join(dir, "graphs.mlxpack")
			packed, err := WriteContainer(path, d.GraphFiles(), paths)
			if err != nil {
				t.Fatal(err)
			}
			d.GraphContainer = &packed
			want := "digest mismatch for " + packed.File
			if mode == "missing" || mode == "directory" {
				if err := os.Remove(path); err != nil {
					t.Fatal(err)
				}
				want = packed.File
				if mode == "directory" {
					if err := os.Mkdir(path, 0o700); err != nil {
						t.Fatal(err)
					}
					want = "member must be regular"
				}
			} else {
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				data[24] ^= 1
				if err := os.WriteFile(path, data, 0o600); err != nil {
					t.Fatal(err)
				}
				if mode == "member digest" {
					d.GraphContainer.SHA256 = fmt.Sprintf("%x", sha256.Sum256(data))
					want = "digest mismatch for " + d.Forward[0].File
				}
			}
			data, err := Encode(d)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "graph.json"), data, 0o600); err != nil {
				t.Fatal(err)
			}
			// The valid loose sources still exist: none may be used as a fallback.
			if a, err := Admit(dir, testHash); err == nil || !strings.Contains(err.Error(), want) || a != nil {
				t.Fatalf("want %q with no admission: %v %v", want, a, err)
			}
		})
	}
}

func TestAdmitGraphContainerBeyondMemberLimit(t *testing.T) {
	dir, d := writeFixture(t)
	source := filepath.Join(dir, d.Forward[0].File)
	if err := os.Truncate(source, 128<<20); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(source)
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.New()
	_, copyErr := io.Copy(h, f)
	closeErr := f.Close()
	if copyErr != nil || closeErr != nil {
		t.Fatalf("hash source: %v %v", copyErr, closeErr)
	}
	d.Forward[0].SHA256 = fmt.Sprintf("%x", h.Sum(nil))
	paths := map[string]string{}
	for _, f := range d.GraphFiles() {
		paths[f.File] = filepath.Join(dir, f.File)
	}
	path := filepath.Join(dir, "graphs.mlxpack")
	packed, err := WriteContainer(path, d.GraphFiles(), paths)
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Size() <= 128<<20 {
		t.Fatal("fixture does not exceed the individual member limit")
	}
	d.GraphContainer = &packed
	data, err := Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "graph.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, f := range d.GraphFiles() {
		if err := os.Remove(filepath.Join(dir, f.File)); err != nil {
			t.Fatal(err)
		}
	}
	a, err := Admit(dir, testHash)
	if err != nil {
		t.Fatal(err)
	}
	if a.GraphLocations[d.Forward[0].File].Length != 128<<20 {
		t.Fatal("maximum-size member was truncated")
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
	testScalarWeightAdmission(t, cacheFixture)
}

func TestScalarWeightAdmissionV4(t *testing.T) {
	testScalarWeightAdmission(t, modelContextFixture)
}

func testScalarWeightAdmission(t *testing.T, fixture func(*testing.T) Descriptor) {
	t.Helper()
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
			d := fixture(t)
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

func TestModelContextAdmissionRejectsBeforeAssetsV4(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	for _, tc := range []struct {
		name, want string
		change     func(*Descriptor)
	}{
		{"zero maximum", "model dimensions", func(d *Descriptor) { d.ContextLength = 0 }},
		{"negative maximum", "model dimensions", func(d *Descriptor) { d.ContextLength = -1 }},
		{"oversize maximum", "model dimensions", func(d *Descriptor) { d.ContextLength = 1<<20 + 1 }},
		{"overflow maximum", "model dimensions", func(d *Descriptor) { d.ContextLength = maxInt }},
		{"unknown version", "unsupported graph version", func(d *Descriptor) { d.Version = 99 }},
		{"no owners", "unbound state", func(d *Descriptor) { d.Caches = nil }},
		{"duplicate writer", "component ownership", func(d *Descriptor) {
			c := d.Caches[0]
			c.Name = "second"
			d.Caches = append(d.Caches, c)
		}},
		{"duplicate component", "component ownership", func(d *Descriptor) { d.Caches[0].Value = d.Caches[0].Key }},
		{"orphan recurrence", "unbound state", func(d *Descriptor) { d.Caches = append(d.Caches[:1], d.Caches[2:]...) }},
		{"unknown component", "unknown component", func(d *Descriptor) { d.Caches[0].Key = "missing" }},
		{"missing init", "component init", func(d *Descriptor) { d.States[0].Init = "" }},
		{"cursor init", "component init", func(d *Descriptor) { d.States[4].Init = "history_cursor" }},
		{"cursor reference", "version 4 forbids cursor", func(d *Descriptor) { d.States[4].Cursor = "cursor" }},
		{"cursor state", "unbound state", func(d *Descriptor) {
			d.States = append(d.States, State{Tensor: Tensor{Name: "cursor", DType: "I32", Shape: []int{d.ContextLength + 2}}, Init: "history_cursor"})
			setStatePorts(d)
		}},
		{"cursor input", "forward ports", func(d *Descriptor) {
			d.Forward[0].Inputs = append(d.Forward[0].Inputs, Port{Role: "state", Name: "cursor"})
		}},
		{"cursor output", "forward ports", func(d *Descriptor) {
			d.Forward[0].Outputs = append(d.Forward[0].Outputs, Port{Role: "state", Name: "cursor"})
		}},
		{"trace history bound", "history axis", func(d *Descriptor) { d.States[0].Shape[2] = 16 }},
		{"oversize window", "invalid window", func(d *Descriptor) { d.Caches[2].Window = d.ContextLength + 1 }},
		{"uncovered model maximum", "incomplete forward coverage", func(d *Descriptor) {
			d.Forward[0].Selector = &HistorySelector{State: "key", MinExtent: 1, MaxExtent: 2048}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := modelContextFixture(t)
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
