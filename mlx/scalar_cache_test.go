package mlx

import (
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestScalarCache(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		// Start from an empty cache so the generation boundaries are known.
		scalarPrevious.scope.Close()
		scalarCurrent.scope.Close()
		scalarPrevious, scalarCurrent = scalarGeneration{}, scalarGeneration{}
		testScalarCache(t)
	})
}

func testScalarCache(t *mlxthreadtest.T) {
	a, b := Scalar(7), Scalar(int32(7))
	if a != b {
		t.Fatal("int and int32 scalars of one value should share an array")
	}
	if f := Scalar(float32(7)); f == a || f.DType() != DTypeFloat32 {
		t.Fatal("a float32 scalar should be its own float32 array")
	}
	if a.DType() != DTypeInt32 || a.Ints()[0] != 7 {
		t.Fatalf("Scalar(7) = %v %v", a.DType(), a.Ints())
	}
	if big := Scalar(1 << 40); big == Scalar(1<<40) {
		t.Fatal("an int outside int32 should not be cached")
	}
	// Filling a generation retires it; a scalar still in use moves on.
	for i := range scalarGenerationLimit - 1 {
		Scalar(1000 + i)
	}
	Scalar(-1) // retires the full generation
	if Scalar(7) != a {
		t.Fatal("a scalar used again after its generation filled should carry over")
	}
	if Scalar(7).Ints()[0] != 7 {
		t.Fatal("a carried-over scalar lost its value")
	}
}
