package graph

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestNativeHeadCallerGeometry(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, _ := nativeModelFixture(t, dir)
			loaded, err := model.New(root)
			if err != nil {
				t.Fatal(err)
			}
			m := loaded.(*Model)
			defer m.Close()
			weight := mlx.FromValues([]float32{1, 2, 3, 4, 5, 6}, 3, 2).AsType(mlx.DTypeBFloat16)
			if err := m.LoadWeights(map[string]*mlx.Array{"w": weight}); err != nil {
				t.Fatal(err)
			}
			for _, shape := range [][]int{{1, 3, 2}, {3, 2}, {1, 2}, {1, 3, 2}} {
				n := 1
				for _, dim := range shape {
					n *= dim
				}
				values := make([]float32, n)
				for i := range values {
					values[i] = float32(i + 1)
				}
				x := mlx.FromValues(values, shape...).AsType(mlx.DTypeBFloat16)
				got := m.Unembed(x)
				want := x.Reshape(-1, 2).Matmul(weight.Transpose(1, 0))
				outputShape := append(slices.Clone(shape[:len(shape)-1]), 3)
				if got.DType() != want.DType() || !slices.Equal(got.Dims(), outputShape) || !slices.Equal(mlx.Contiguous(got, false).AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()) {
					t.Fatalf("head differs for caller shape %v", shape)
				}
			}
		})
	})
}
