package mlx

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestGraphExternalInputs(t *testing.T) {
	path := filepath.Join(t.TempDir(), "external.mlxfn")
	withMLXThread(t, func(t *mlxthreadtest.T) {
		fn := func(in ...*Array) []*Array {
			y := in[0].Matmul(in[1])
			return []*Array{y, SliceUpdateDynamic(in[2], y, in[3], 0)}
		}
		if err := ExportShapeless(path, fn,
			Zeros(DTypeFloat32, 1, 2), Zeros(DTypeFloat32, 2, 2),
			Zeros(DTypeFloat32, 3, 2), FromValues([]int32{0}, 1)); err != nil {
			t.Fatal(err)
		}
		f, err := Import(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err := f.Compile(); err != nil {
			t.Fatal(err)
		}
		for _, compiled := range []bool{false, true} {
			for row := range 3 {
				x := []float32{float32(row + 1), -2}
				w := []float32{1, float32(row), 3, -4}
				state := []float32{17, 17, 17, 17, 17, 17}
				want := make([]float32, 2)
				for j := range 2 {
					for k := range 2 {
						want[j] += x[k] * w[k*2+j]
					}
				}
				args := []*Array{FromValues(x, 1, 2), FromValues(w, 2, 2), FromValues(state, 3, 2), FromValues([]int32{int32(row)}, 1)}
				call := f.Call
				if compiled {
					call = f.CallCompiled
				}
				out, err := call(args...)
				if err != nil {
					t.Fatal(err)
				}
				Eval(out...)
				copy(state[row*2:], want)
				if !slices.Equal(out[0].Floats(), want) || !slices.Equal(out[1].Floats(), state) {
					t.Fatalf("compiled=%t row=%d: projection=%v state=%v", compiled, row, out[0].Floats(), out[1].Floats())
				}
			}
		}
		f.Close()
		f.Close()
		if _, err := f.Call(); err == nil {
			t.Fatal("closed import accepted a call")
		}
		if _, err := f.CallCompiled(); err == nil {
			t.Fatal("closed compiled import accepted a call")
		}
	})
}

func TestGraphColdImport(t *testing.T) {
	const fixtureEnv = "OLLAMA_TEST_GRAPH_COLD_IMPORT"
	if path, child := os.LookupEnv(fixtureEnv); child {
		withMLXThread(t, func(t *mlxthreadtest.T) {
			if !GPUIsAvailable() {
				t.Fatal("cold import requires a GPU")
			}
			if got := streamCount(); got != 0 {
				t.Fatalf("cold import started with %d streams, want none", got)
			}
			f, err := Import(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			DefaultStream()
			if got := streamCount(); got != 1 {
				t.Fatalf("cold import created %d streams, want one shared default stream", got)
			}
			if err := f.Compile(); err != nil {
				t.Fatal(err)
			}
			for _, compiled := range []bool{false, true} {
				call := f.Call
				if compiled {
					call = f.CallCompiled
				}
				out, err := call(FromValues([]float32{1, 2}, 2), FromValues([]float32{3, 4}, 2))
				if err != nil {
					t.Fatal(err)
				}
				if len(out) != 1 {
					t.Fatalf("compiled=%t: got %d outputs, want one", compiled, len(out))
				}
				Eval(out...)
				if got := out[0].Floats(); !slices.Equal(got, []float32{4, 6}) {
					t.Fatalf("compiled=%t: got %v, want [4 6]", compiled, got)
				}
			}
		})
		return
	}

	path := filepath.Join(t.TempDir(), "cold.mlxfn")
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !GPUIsAvailable() {
			t.Skip("cold import requires a GPU")
		}
		if err := ExportShapeless(path, func(in ...*Array) []*Array {
			return []*Array{Add(in[0], in[1])}
		}, Zeros(DTypeFloat32, 2), Zeros(DTypeFloat32, 2)); err != nil {
			t.Fatal(err)
		}
	})

	// Export in the parent so the importer has no pre-existing streams.
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestGraphColdImport$", "-test.v", "-test.timeout=30s")
	cmd.Env = append(os.Environ(), fixtureEnv+"="+path)
	out, err := cmd.CombinedOutput()
	if err != nil || !strings.Contains(string(out), "--- PASS: TestGraphColdImport") {
		t.Fatalf("cold import subprocess: %v\n%s", err, out)
	}
}

func TestGraphInvalidFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "invalid.mlxfn")
	if err := os.WriteFile(path, []byte("not a graph"), 0o600); err != nil {
		t.Fatal(err)
	}
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if f, err := Import(path); err == nil {
			f.Close()
			t.Fatal("invalid archive imported")
		}
		if f, err := Import(path + ".missing"); err == nil {
			f.Close()
			t.Fatal("missing archive imported")
		}
	})
}
