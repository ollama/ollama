package mlx

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestGraphImportRangeInvalidBounds(t *testing.T) {
	path := filepath.Join(t.TempDir(), "short.mlxpack")
	if err := os.WriteFile(path, make([]byte, 16), 0o600); err != nil {
		t.Fatal(err)
	}
	withMLXThread(t, func(t *mlxthreadtest.T) {
		for _, bounds := range [][2]int64{
			{-1, 1},
			{0, -1},
			{0, 0},
			{math.MaxInt64, 1},
			{0, math.MaxInt64},
			{17, 1},
			{15, 2},
		} {
			if f, err := ImportRange(path, bounds[0], bounds[1]); err == nil || f != nil {
				f.Close()
				t.Fatalf("accepted offset=%d length=%d: %v", bounds[0], bounds[1], err)
			}
		}
		if f, err := ImportRange(path+".missing", 0, 1); err == nil || f != nil {
			f.Close()
			t.Fatalf("missing archive imported: %v", err)
		}
	})
}

func TestGraphImportRangeConstants(t *testing.T) {
	dir := t.TempDir()
	withMLXThread(t, func(t *mlxthreadtest.T) {
		path := filepath.Join(dir, "constant.mlxfn")
		constant := FromValues([]float32{11, -7, 23, 5}, 4)
		if err := Export(path, func(in ...*Array) []*Array {
			return []*Array{Add(in[0], constant)}
		}, Zeros(DTypeFloat32, 4)); err != nil {
			t.Fatal(err)
		}
		archive, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		prefix := []byte("not an archive: preceding member\x00")
		packed := append(bytes.Clone(prefix), archive...)
		packed = append(packed, []byte("following member: not an archive")...)
		container := filepath.Join(dir, "graphs.mlxpack")
		if err := os.WriteFile(container, packed, 0o600); err != nil {
			t.Fatal(err)
		}
		f, err := ImportRange(container, int64(len(prefix)), int64(len(archive)))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		out, err := f.Call(FromValues([]float32{1, 2, 3, 4}, 4))
		if err != nil {
			t.Fatal(err)
		}
		// Unevaluated constants must retain their reader after the callable closes.
		f.Close()
		Eval(out...)
		if len(out) != 1 || !slices.Equal(out[0].Floats(), []float32{12, -5, 26, 9}) {
			t.Fatalf("range import returned %v", out)
		}
		if after, err := os.ReadFile(container); err != nil || !bytes.Equal(after, packed) {
			t.Fatalf("range import changed container: %v", err)
		}
	})
}
