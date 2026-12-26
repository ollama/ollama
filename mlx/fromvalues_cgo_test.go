package mlx

import (
	"fmt"
	"runtime"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// fromValuesHolder mixes a Go pointer with an inline value array. Handing cgo
// a pointer into vals would be a pointer into an object that contains Go
// pointers: with the default GODEBUG=cgocheck=1 the runtime scans the whole
// heap object an unsafe.Pointer argument points into and panics if it holds
// unpinned Go pointers. FromValues must therefore never pass Go memory to C.
type fromValuesHolder struct {
	name *string
	vals [64]float32
	next *fromValuesHolder
}

func TestFromValuesSubsliceOfStructWithGoPointers(t *testing.T) {
	s := "x"
	h := &fromValuesHolder{name: &s}
	h.next = h
	for i := range h.vals {
		h.vals[i] = float32(i)
	}
	var panicked any
	withMLXThread(t, func(t *mlxthreadtest.T) {
		func() {
			defer func() { panicked = recover() }()
			a := FromValues(h.vals[:], 8, 8)
			got := a.Floats()
			if got[63] != 63 {
				t.Errorf("got[63]=%v", got[63])
			}
		}()
	})
	runtime.KeepAlive(h)
	if panicked != nil {
		t.Fatalf("FromValues panicked: %v", panicked)
	}
}

// An array field of a slice element whose struct has pointers: same whole-object scan.
type fromValuesRow struct {
	label *string
	f     [4]float32
}

func TestFromValuesArrayFieldOfSliceOfStructs(t *testing.T) {
	lbl := "r"
	rows := make([]fromValuesRow, 4)
	for i := range rows {
		rows[i].label = &lbl
		rows[i].f = [4]float32{1, 2, 3, float32(i)}
	}
	var panicked any
	withMLXThread(t, func(t *mlxthreadtest.T) {
		func() {
			defer func() { panicked = recover() }()
			_ = FromValues(rows[2].f[:], 4)
		}()
	})
	if panicked != nil {
		t.Fatalf("FromValues panicked: %v", panicked)
	}
}

// The values are copied during the call, so mutating or collecting the source
// before the array is evaluated must not change the result.
func TestFromValuesCopiesBeforeSourceMutation(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		vals := make([]float32, 1<<20)
		for i := range vals {
			vals[i] = float32(i % 1000)
		}
		a := FromValues(vals[3:1003:1003], 1000)
		for i := range vals {
			vals[i] = -1
		}
		vals = nil
		runtime.GC()
		runtime.GC()
		got := a.Floats()
		for i := range got {
			if got[i] != float32((i+3)%1000) {
				t.Fatalf("got[%d]=%v", i, got[i])
			}
		}
	})
}

type fromValuesNamedBool bool

func TestFromValuesNamedBool(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		a := FromValues([]fromValuesNamedBool{true, false, true}, 3)
		b := a.AsType(DTypeInt32)
		got := b.Ints()
		if fmt.Sprint(got) != "[1 0 1]" {
			t.Fatalf("got %v", got)
		}
	})
}
