package graph

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	contract "github.com/ollama/ollama/model/graph"
)

func TestProgramSelectionAndScan(t *testing.T) {
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			m := &Model{functions: map[string]*mlx.Function{}}
			defer m.Close()
			add := func(name string, shapeless bool, outputs int, fn mlx.CompileFunc, in ...*mlx.Array) contract.Function {
				path := filepath.Join(dir, name)
				export := mlx.Export
				if shapeless {
					export = mlx.ExportShapeless
				}
				if err := export(path, fn, in...); err != nil {
					t.Fatal(err)
				}
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				f, err := mlx.Import(path)
				if err != nil {
					t.Fatal(err)
				}
				m.functions[name] = f
				if shapeless {
					err = f.Compile()
				} else {
					err = f.CompileFixed()
				}
				if err != nil {
					t.Fatal(err)
				}
				return contract.Function{File: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(data)), Shapeless: shapeless, InputCount: len(in), OutputCount: outputs}
			}
			row, state := mlx.Zeros(mlx.DTypeFloat32, 1, 2), mlx.Zeros(mlx.DTypeFloat32, 1, 2)
			short := add("short.mlxfn", false, 3, func(in ...*mlx.Array) []*mlx.Array {
				next := in[0].Add(in[1])
				return []*mlx.Array{next, next, mlx.Stack([]*mlx.Array{in[1], next}, 0)}
			}, row, state)
			prepare := add("prepare.mlxfn", true, 1, func(in ...*mlx.Array) []*mlx.Array {
				return in[:1]
			}, mlx.Zeros(mlx.DTypeFloat32, 3, 2), state)
			body := add("body.mlxfn", false, 2, func(in ...*mlx.Array) []*mlx.Array {
				next := in[0].Add(in[1])
				return []*mlx.Array{next, next}
			}, row, state)
			post := add("post.mlxfn", true, 1, func(in ...*mlx.Array) []*mlx.Array {
				return []*mlx.Array{mlx.MulScalar(in[0], 2)}
			}, row)
			p := contract.Profile{
				QueryLength: 3, MinQueryLength: 1, MaxQueryLength: 16,
				Inputs:  []contract.Port{{Role: "hidden", Name: "x"}, {Role: "state", Name: "s"}},
				Outputs: []contract.Port{{Role: "hidden", Name: "y"}, {Role: "state", Name: "s"}, {Role: "boundary", Name: "s"}},
				Program: &contract.Program{
					Steps: []contract.Step{
						{Inputs: []int{0, 1}, Select: &contract.Selection{Input: 0, Axis: 0, Cases: []contract.Case{
							{Min: 1, Max: 1, Call: &short},
							{Min: 2, Max: 16, Scan: &contract.Scan{Prepare: prepare, Body: body, Axis: 0, StateInput: 1, ValueOutput: 0, StateOutput: 1}},
						}}},
						{Inputs: []int{2}, Call: &post},
					},
					Outputs: []int{5, 3, 4},
				},
			}
			for _, length := range []int{1, 3, 5, 3} {
				values := make([]float32, length*2)
				for i := range values {
					values[i] = float32(i + 1)
				}
				in := []*mlx.Array{mlx.FromValues(values, length, 2), mlx.FromValues([]float32{10, 20}, 1, 2)}
				got, err := m.callProfile(p, in)
				if err != nil {
					t.Fatal(err)
				}
				acc := []float32{10, 20}
				boundaries := slices.Clone(acc)
				var projected []float32
				for i := range length {
					for j := range 2 {
						acc[j] += values[i*2+j]
						projected = append(projected, 2*acc[j])
					}
					boundaries = append(boundaries, acc...)
				}
				want := [][]float32{projected, acc, boundaries}
				shapes := [][]int{{length, 2}, {1, 2}, {length + 1, 1, 2}}
				if len(got) != len(want) {
					t.Fatalf("outputs=%d, want %d", len(got), len(want))
				}
				for i, a := range got {
					if a.DType() != mlx.DTypeFloat32 || !slices.Equal(a.Dims(), shapes[i]) || !slices.Equal(mlx.Contiguous(a, false).Floats(), want[i]) {
						t.Fatalf("Q%d output %d differs", length, i)
					}
				}
			}
		})
	})
}
