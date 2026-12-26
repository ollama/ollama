package mlx

import (
	"encoding/binary"
	"fmt"
	"testing"
)

// Needs the MLX runtime (skips otherwise); see fromvalues_equiv_test.go.
func BenchmarkFromValues(b *testing.B) {
	thread := mlxTestThread(b)

	run := func(b *testing.B, fn func()) {
		b.ReportAllocs()
		if err := thread.Do(b.Context(), func() error {
			defer ClearCache()
			Scoped(fn) // warm up
			b.ResetTimer()
			for b.Loop() {
				Scoped(fn)
			}
			return nil
		}); err != nil {
			b.Fatal(err)
		}
	}

	for _, shape := range [][2]int{{2048, 2048}, {2048, 6144}} {
		vals := make([]float32, shape[0]*shape[1])
		for i := range vals {
			vals[i] = float32(i)
		}
		b.Run(fmt.Sprintf("float32/%dx%d", shape[0], shape[1]), func(b *testing.B) {
			b.SetBytes(int64(len(vals)) * 4)
			run(b, func() { FromValues(vals, shape[0], shape[1]) })
		})
	}

	b.Run("int32/len=4", func(b *testing.B) {
		vals := []int32{1, 2, 3, 4}
		run(b, func() { FromValues(vals, 4) })
	})
}

// Go-side portion of FromValues only (the []byte copy via binary.Encode);
// excludes mlx_array_new_data and its internal copy. Does not need MLX.
func BenchmarkFromValuesGoSideCopy(b *testing.B) {
	for _, n := range []int{2048 * 2048, 2048 * 6144} {
		s := make([]float32, n)
		b.Run(fmt.Sprintf("float32/len=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				bts := make([]byte, binary.Size(s))
				if _, err := binary.Encode(bts, binary.LittleEndian, s); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	si := make([]int32, 4)
	b.Run("int32/len=4", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			bts := make([]byte, binary.Size(si))
			if _, err := binary.Encode(bts, binary.LittleEndian, si); err != nil {
				b.Fatal(err)
			}
		}
	})
}
