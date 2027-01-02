package server

import (
	"math"
	"testing"
)

func TestNormalizeLargeFiniteValues(t *testing.T) {
	for _, value := range []float32{1e20, math.MaxFloat32} {
		got, err := normalize([]float32{value, value})
		if err != nil {
			t.Fatal(err)
		}
		want := 1 / math.Sqrt(2)
		for _, v := range got {
			if math.Abs(float64(v)-want) > 1e-6 {
				t.Fatalf("got %v, want approximately %v per component", got, want)
			}
		}
	}
}
