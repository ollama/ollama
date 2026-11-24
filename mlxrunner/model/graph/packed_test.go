package graph

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

func packedMetadataFixture(t *testing.T) (*model.Root, contract.Descriptor, string) {
	t.Helper()
	root := &model.Root{Manifest: &manifest.Manifest{}}
	d := contract.Descriptor{
		Version: contract.Version, ArchiveLayout: contract.ArchiveLayout,
		NativeLibrarySHA256: strings.Repeat("a", 64), ContextLength: 4, HiddenSize: 2, VocabSize: 3,
		Weights: []contract.Weight{{Name: "w", Tensor: "w", Shape: []int{3, 2}, DType: "BF16"}},
		States:  []contract.State{{Tensor: contract.Tensor{Name: "s", Shape: []int{1}, DType: "F32"}}},
		Forward: []contract.Profile{{
			File: "forward.mlxfn", QueryLength: 1, Shapeless: true,
			Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}, {Role: "state", Name: "s"}},
			Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "state", Name: "s"}},
		}},
		Head: contract.Profile{
			File: "head.mlxfn", QueryLength: 1,
			Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}},
			Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		},
	}
	for name, data := range map[string]string{
		"config.json":                  `{"eos_token_id":1}`,
		"tokenizer.json":               `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2},"merges":[]}}`,
		"tokenizer_config.json":        `{}`,
		"model.safetensors.index.json": `{"weight_map":{"w":"weights.safetensors"}}`,
	} {
		memberName := name
		if name == "config.json" {
			memberName = "graph-source-config.json"
		}
		l := packedMetadataLayer(t, root, memberName, []byte(data), manifest.MediaTypeImageJSON)
		d.Assets = append(d.Assets, contract.File{File: name, SHA256: strings.TrimPrefix(l.Digest, "sha256:")})
	}
	dir := t.TempDir()
	paths := map[string]string{}
	for _, p := range []*contract.Profile{&d.Forward[0], &d.Head} {
		data := []byte("metadata only: " + p.File)
		p.SHA256 = fmt.Sprintf("%x", sha256.Sum256(data))
		paths[p.File] = filepath.Join(dir, p.File)
		if err := os.WriteFile(paths[p.File], data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(dir, "graphs.mlxpack")
	packed, err := contract.WriteContainer(path, d.GraphFiles(), paths)
	if err != nil {
		t.Fatal(err)
	}
	d.GraphContainer = &packed
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	l := packedMetadataLayer(t, root, packed.File, data, "application/vnd.ollama.image.graph")
	path, err = manifest.BlobsPath(l.Digest)
	if err != nil {
		t.Fatal(err)
	}
	data, err = contract.Encode(d)
	if err != nil {
		t.Fatal(err)
	}
	packedMetadataLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
	return root, d, path
}

func packedMetadataLayer(t *testing.T, root *model.Root, name string, data []byte, mediaType string) manifest.Layer {
	t.Helper()
	l, err := manifest.NewLayer(bytes.NewReader(data), mediaType)
	if err != nil {
		t.Fatal(err)
	}
	l.Name = name
	root.Manifest.Layers = append(root.Manifest.Layers, l)
	return l
}

func TestPackedSourceRanges(t *testing.T) {
	recurrentTestNativeState(t)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root, d, path := packedMetadataFixture(t)
	imports := 0
	load, err := packedLoader(root, d, func(gotPath string, offset, length int64) (importedFunction, error) {
		imports++
		if gotPath != path {
			t.Fatal("import did not use physical container")
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if string(data[offset:offset+length]) != "metadata only: forward.mlxfn" {
			t.Fatal("import did not use exact member range")
		}
		return &packedTestFunction{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if imports != 0 {
		t.Fatal("verification imported graphs")
	}
	m := &Model{descriptor: d}
	defer m.Close()
	if err := m.installPackedFunctions(d.GraphFunctions(), load); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if _, err := m.calls["forward.mlxfn"](); err != nil {
			t.Fatal(err)
		}
	}
	if imports != 1 {
		t.Fatalf("imports=%d, want 1", imports)
	}
}

func TestPackedSourceRecheck(t *testing.T) {
	recurrentTestNativeState(t)
	for _, mutation := range []string{"replace", "modify", "remove"} {
		t.Run(mutation, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			root, d, path := packedMetadataFixture(t)
			imports := 0
			load, err := packedLoader(root, d, func(string, int64, int64) (importedFunction, error) {
				imports++
				return &packedTestFunction{}, nil
			})
			if err != nil {
				t.Fatal(err)
			}
			m := &Model{descriptor: d}
			defer m.Close()
			if err := m.installPackedFunctions(d.GraphFunctions(), load); err != nil {
				t.Fatal(err)
			}
			if _, err := m.calls["forward.mlxfn"](); err != nil {
				t.Fatal(err)
			}
			info, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			switch mutation {
			case "replace":
				replacement := filepath.Join(t.TempDir(), "replacement")
				if err := os.WriteFile(replacement, data, info.Mode()); err != nil {
					t.Fatal(err)
				}
				if err := os.Chtimes(replacement, info.ModTime(), info.ModTime()); err != nil {
					t.Fatal(err)
				}
				if err := os.Rename(replacement, path); err != nil {
					t.Fatal(err)
				}
			case "modify":
				data[24] ^= 1
				if err := os.WriteFile(path, data, info.Mode()); err != nil {
					t.Fatal(err)
				}
				later := info.ModTime().Add(time.Second)
				if err := os.Chtimes(path, later, later); err != nil {
					t.Fatal(err)
				}
			case "remove":
				if err := os.Remove(path); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := m.calls["head.mlxfn"](); err == nil || !strings.Contains(err.Error(), "graph container changed") {
				t.Errorf("delayed import accepted changed source: %v", err)
			}
			if imports != 1 {
				t.Fatalf("changed source reached importer: imports=%d", imports)
			}
		})
	}
}

func TestPackedConstructorRejectsStorage(t *testing.T) {
	recurrentTestNativeState(t)
	for _, corrupt := range []string{"size", "container hash", "member hash", "media type"} {
		t.Run(corrupt, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			root, d, path := packedMetadataFixture(t)
			want := "invalid graph container file"
			switch corrupt {
			case "size":
				if err := os.Truncate(path, 1); err != nil {
					t.Fatal(err)
				}
			case "media type":
				for i := range root.Manifest.Layers {
					if root.Manifest.Layers[i].Name == d.GraphContainer.File {
						root.Manifest.Layers[i].MediaType = manifest.MediaTypeImageJSON
					}
				}
				want = "invalid graph container member"
			default:
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				data[24] ^= 1
				want = "digest mismatch for graphs.mlxpack"
				if corrupt == "container hash" {
					if err := os.WriteFile(path, data, 0o600); err != nil {
						t.Fatal(err)
					}
				} else {
					root.Manifest.Layers = slices.DeleteFunc(root.Manifest.Layers, func(l manifest.Layer) bool { return l.Name == "graph.json" || l.Name == d.GraphContainer.File })
					l := packedMetadataLayer(t, root, d.GraphContainer.File, data, "application/vnd.ollama.image.graph")
					d.GraphContainer.SHA256 = strings.TrimPrefix(l.Digest, "sha256:")
					data, err = contract.Encode(d)
					if err != nil {
						t.Fatal(err)
					}
					packedMetadataLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
					want = "digest mismatch for forward.mlxfn"
				}
			}
			if _, err := New(root); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("constructor did not verify physical storage before import: %v", err)
			}
		})
	}
}

// These fakes only pass opaque identities; no array or native operation runs.
type packedTestFunction struct {
	compiled     []string
	calls        []string
	closed       int
	compileErr   error
	compilePanic bool
	callErr      error
}

func (f *packedTestFunction) Compile() error {
	f.compiled = append(f.compiled, "shapeless")
	return nil
}

func (f *packedTestFunction) CompileFixed() error {
	f.compiled = append(f.compiled, "fixed")
	if f.compilePanic {
		panic("compile failed")
	}
	return f.compileErr
}

func (f *packedTestFunction) Call(in ...*mlx.Array) ([]*mlx.Array, error) {
	f.calls = append(f.calls, "raw")
	return in, f.callErr
}

func (f *packedTestFunction) CallCompiled(in ...*mlx.Array) ([]*mlx.Array, error) {
	f.calls = append(f.calls, "compiled")
	return in, f.callErr
}

func (f *packedTestFunction) Close() { f.closed++ }

func TestPackedLegacyCalls(t *testing.T) {
	recurrentTestNativeState(t)
	m := &Model{descriptor: contract.Descriptor{Version: contract.Version}, functions: map[string]*mlx.Function{}}
	defer m.Close()
	p := contract.Function{File: "legacy.mlxfn"}
	f := &packedTestFunction{}
	if err := m.installPackedFunctions([]contract.Function{p}, func(contract.Function) (importedFunction, error) { return f, nil }); err != nil {
		t.Fatal(err)
	}
	if _, err := m.callFunction(p, nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(f.compiled, []string{"fixed"}) || len(f.calls) != 1 {
		t.Fatal("legacy callable policy changed")
	}
}

func TestPackedPreparationUsesLazyCallable(t *testing.T) {
	recurrentTestNativeState(t)
	for _, version := range []int{contract.Version, contract.NativeVersion} {
		m := &Model{descriptor: contract.Descriptor{Version: version, Preparation: &contract.Preparation{File: "prepare.mlxfn"}}, functions: map[string]*mlx.Function{}}
		defer m.Close()
		failure := errors.New("fake preparation error")
		f := &packedTestFunction{callErr: failure}
		loads := 0
		if err := m.installPackedFunctions([]contract.Function{{File: "prepare.mlxfn", Compile: "raw"}}, func(contract.Function) (importedFunction, error) { loads++; return f, nil }); err != nil {
			t.Fatal(err)
		}
		// The fake fails before output inspection/Eval, and creates no arrays.
		for range 2 {
			if err := m.LoadWeights(nil); !errors.Is(err, failure) || !strings.Contains(err.Error(), "run preparation") {
				t.Fatalf("v%d preparation did not use lazy callable: %v", version, err)
			}
		}
		if loads != 1 || len(f.calls) != 2 || m.loaded || m.preparation != nil || m.prepared != nil {
			t.Fatal("failed preparation leaked or reimported successful function")
		}
	}
}

func TestPackedBoundCallsRetainLazyBindings(t *testing.T) {
	recurrentTestNativeState(t)
	m := &Model{descriptor: contract.Descriptor{Version: contract.NativeVersion}}
	defer m.Close()
	leaf := contract.Function{File: "bound.mlxfn", Compile: "raw", InputCount: 1, OutputCount: 1}
	profile := contract.Profile{
		Inputs:  []contract.Port{{Role: "hidden", Name: "hidden"}},
		Outputs: []contract.Port{{Role: "logits", Name: "logits"}},
		Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0}, Call: &leaf}}, Outputs: []int{1}},
	}
	loads := 0
	if err := m.installPackedFunctions([]contract.Function{leaf}, func(p contract.Function) (importedFunction, error) {
		loads++
		if p.File != "bound.mlxfn" || p.Compile != "raw" {
			t.Fatal("lazy binding captured mutable metadata")
		}
		return &packedTestFunction{}, nil
	}); err != nil {
		t.Fatal(err)
	}
	p, err := bindProgram(profile, nil, nil, m.calls, nil)
	if err != nil {
		t.Fatal(err)
	}
	if loads != 0 {
		t.Fatal("binding imported lazy member")
	}
	clear(m.calls)
	leaf.File, leaf.Compile = "changed.mlxfn", "fixed"
	input := &mlx.Array{}
	for range 2 {
		out, err := p.call(nil, boundInputs{hidden: input})
		if err != nil || len(out) != 1 || out[0] != input {
			t.Fatalf("retained bound call failed: %v", err)
		}
	}
	if loads != 1 {
		t.Fatalf("bound imports=%d", loads)
	}
	m.Close()
	if _, err := p.call(nil, boundInputs{hidden: input}); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("retained bound plan resurrected closed model: %v", err)
	}
}

func TestPackedCallsConcurrentReuse(t *testing.T) {
	recurrentTestNativeState(t)
	m := &Model{descriptor: contract.Descriptor{Version: contract.NativeVersion}}
	defer m.Close()
	f := &packedTestFunction{}
	loads := 0
	if err := m.installPackedFunctions([]contract.Function{{File: "concurrent.mlxfn", Compile: "fixed"}}, func(contract.Function) (importedFunction, error) {
		loads++
		return f, nil
	}); err != nil {
		t.Fatal(err)
	}
	call := m.calls["concurrent.mlxfn"]
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			<-start
			if _, err := call(); err != nil {
				t.Error(err)
			}
		})
	}
	close(start)
	wg.Wait()
	if loads != 1 || len(f.compiled) != 1 || len(f.calls) != 16 {
		t.Fatal("concurrent first use was not cached exactly once")
	}
}

func TestPackedCallsClose(t *testing.T) {
	recurrentTestNativeState(t)
	m := &Model{descriptor: contract.Descriptor{Version: contract.NativeVersion}}
	profiles := []contract.Function{{File: "used.mlxfn", Compile: "raw"}, {File: "unused.mlxfn", Compile: "fixed"}}
	f := &packedTestFunction{}
	loads := 0
	if err := m.installPackedFunctions(profiles, func(contract.Function) (importedFunction, error) {
		loads++
		return f, nil
	}); err != nil {
		t.Fatal(err)
	}
	used, unused := m.calls[profiles[0].File], m.calls[profiles[1].File]
	if _, err := used(); err != nil {
		t.Fatal(err)
	}
	m.Close()
	m.Close()
	if f.closed != 1 || loads != 1 {
		t.Errorf("close retained handle or imported unused leaf: closes=%d imports=%d", f.closed, loads)
	}
	for _, call := range []arrayCall{used, unused} {
		if _, err := call(); err == nil || !strings.Contains(err.Error(), "closed") {
			t.Errorf("retained callable resurrected after close: %v", err)
		}
	}
	if loads != 1 || len(f.calls) != 1 || m.calls != nil {
		t.Fatal("closed model retained executable callables")
	}
}

func TestPackedCallsCloseDuringImport(t *testing.T) {
	recurrentTestNativeState(t)
	m := &Model{descriptor: contract.Descriptor{Version: contract.NativeVersion}}
	entered, release := make(chan struct{}), make(chan struct{})
	f := &packedTestFunction{}
	p := contract.Function{File: "blocked.mlxfn", Compile: "fixed"}
	if err := m.installPackedFunctions([]contract.Function{p}, func(contract.Function) (importedFunction, error) {
		close(entered)
		<-release
		return f, nil
	}); err != nil {
		t.Fatal(err)
	}
	call := m.calls[p.File]
	called := make(chan error, 1)
	go func() { _, err := call(); called <- err }()
	<-entered
	closed := make(chan struct{})
	go func() { m.Close(); close(closed) }()
	select {
	case <-closed:
		t.Error("Close returned while import was still active")
	case <-time.After(20 * time.Millisecond):
	}
	close(release)
	if err := <-called; err != nil {
		t.Fatal(err)
	}
	<-closed
	if f.closed != 1 {
		t.Fatalf("late imported handle leaked: closes=%d", f.closed)
	}
	if _, err := call(); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("call after close: %v", err)
	}
}

func TestPackedCallsFailedImportCleanup(t *testing.T) {
	recurrentTestNativeState(t)
	for _, phase := range []string{"import", "compile", "panic"} {
		t.Run(phase, func(t *testing.T) {
			failure := errors.New("failed " + phase)
			bad, good := &packedTestFunction{}, &packedTestFunction{}
			if phase == "compile" {
				bad.compileErr = failure
			}
			bad.compilePanic = phase == "panic"
			m := &Model{descriptor: contract.Descriptor{Version: contract.NativeVersion}}
			loads := 0
			p := contract.Function{File: "failure.mlxfn", Compile: "fixed"}
			if err := m.installPackedFunctions([]contract.Function{p}, func(contract.Function) (importedFunction, error) {
				loads++
				if loads == 1 {
					if phase == "import" {
						return bad, failure
					}
					return bad, nil
				}
				return good, nil
			}); err != nil {
				t.Fatal(err)
			}
			if phase == "panic" {
				func() {
					defer func() {
						if recover() != "compile failed" {
							t.Error("lost compilation panic")
						}
					}()
					m.calls[p.File]()
				}()
			} else if _, err := m.calls[p.File](); !errors.Is(err, failure) || !strings.Contains(err.Error(), phase+" "+p.File) {
				t.Fatalf("missing contextual error: %v", err)
			}
			if bad.closed != 1 || len(bad.calls) != 0 {
				t.Fatalf("failed import retained handle: closes=%d calls=%d", bad.closed, len(bad.calls))
			}
			for range 2 {
				if _, err := m.calls[p.File](); err != nil {
					t.Fatal(err)
				}
			}
			if loads != 2 || good.closed != 0 || len(good.compiled) != 1 || len(good.calls) != 2 {
				t.Fatal("retry did not retain exactly one successful import")
			}
		})
	}
}

func TestPackedCallsImportOnDemand(t *testing.T) {
	recurrentTestNativeState(t)
	for _, version := range []int{contract.Version, contract.NativeVersion, contract.BlockDraftVersion} {
		profiles := []contract.Function{
			{File: "raw.mlxfn", Shapeless: true, Compile: "raw"},
			{File: "fixed.mlxfn", Shapeless: true, Compile: "fixed"},
			{File: "shapeless.mlxfn", Shapeless: true, Compile: "shapeless"},
			{File: "unused.mlxfn", Compile: "fixed"},
		}
		m := &Model{descriptor: contract.Descriptor{Version: version}}
		loaded := map[string]*packedTestFunction{}
		if err := m.installPackedFunctions(profiles, func(p contract.Function) (importedFunction, error) {
			if loaded[p.File] != nil {
				t.Fatalf("imported %s more than once", p.File)
			}
			f := &packedTestFunction{}
			loaded[p.File] = f
			return f, nil
		}); err != nil {
			t.Fatal(err)
		}
		if len(loaded) != 0 || len(m.calls) != len(profiles) {
			t.Fatal("installation imported graphs or omitted lazy callables")
		}
		for _, p := range profiles[:3] {
			for range 2 {
				if _, err := m.calls[p.File](); err != nil {
					t.Fatal(err)
				}
			}
			f := loaded[p.File]
			policy := p.Compile
			if !usesNativePrograms(version) {
				policy = "shapeless"
			}
			wantCompile, wantCall := []string{policy}, "compiled"
			if policy == "raw" {
				wantCompile, wantCall = nil, "raw"
			}
			if !slices.Equal(f.compiled, wantCompile) || !slices.Equal(f.calls, []string{wantCall, wantCall}) {
				t.Fatalf("v%d %s compilation=%v calls=%v", version, p.File, f.compiled, f.calls)
			}
		}
		if len(loaded) != 3 || loaded["unused.mlxfn"] != nil {
			t.Fatal("first use imported an unselected member")
		}
	}
}
