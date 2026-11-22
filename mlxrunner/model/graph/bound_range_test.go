package graph

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	contract "github.com/ollama/ollama/model/graph"
)

func shapeRangeProfile() contract.Profile {
	return contract.Profile{Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "shape", Name: "tokens"}}, Program: &contract.Program{
		Steps: []contract.Step{{Inputs: []int{0}, Range: &contract.Range{Axis: 1, Width: 3}}}, Outputs: []int{1, 2},
	}}
}

func TestBoundShapeRangeBinding(t *testing.T) {
	if _, err := bindProgram(shapeRangeProfile(), nil, nil, nil, nil); err != nil {
		t.Fatalf("bind shape-derived range: %v", err)
	}
}

func TestNativeShapeDerivedInputs(t *testing.T) {
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			profile := shapeRangeProfile()
			p, err := bindProgram(profile, nil, nil, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			profile.Program.Steps[0].Range.Width = 1
			for _, query := range []int{1, 3, 5, 1} {
				out, err := p.call(nil, boundInputs{tokens: mlx.Zeros(mlx.DTypeInt32, 1, query)})
				if err != nil {
					t.Fatal(err)
				}
				if len(out) != 2 || out[0].DType() != mlx.DTypeInt32 || !slices.Equal(out[0].Dims(), []int{2}) || !slices.Equal(out[0].Ints(), []int32{1, int32(query)}) {
					t.Fatal("token shape operand is stale")
				}
				if out[1].DType() != mlx.DTypeUint32 || !slices.Equal(out[1].Dims(), []int{query, 3}) {
					t.Fatal("shape range changed bound metadata")
				}
				values := out[1].AsType(mlx.DTypeInt32).Ints()
				if len(values) != query*3 {
					t.Fatal("incomplete range")
				}
				for i, value := range values {
					if value != int32(i) {
						t.Fatal("incorrect native index range")
					}
				}
			}
		})
	})
}
