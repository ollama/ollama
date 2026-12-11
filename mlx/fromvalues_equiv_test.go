package mlx

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

// These tests need the MLX runtime. They skip ("MLX not available") when the
// dynamic library cannot be found; to run them from a worktree, make a
// build/ directory containing lib/ollama visible from the repo root (for
// example a symlink to the main checkout's build/).

// npyData saves a to a .npy file and returns its dtype descriptor, shape and
// raw little-endian payload. Save is the only exact, type-agnostic readback
// the package has (Floats/Ints only cover float32/int32).
func npyData(t interface {
	Fatal(args ...any)
	Fatalf(format string, args ...any)
}, dir string, a *Array) (descr string, shape string, payload []byte) {
	path := filepath.Join(dir, "a.npy")
	if err := a.Save(path); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(data, []byte("\x93NUMPY")) {
		t.Fatalf("not an npy file: %q", data[:min(len(data), 16)])
	}
	var headerLen, headerStart int
	switch data[6] {
	case 1:
		headerLen = int(binary.LittleEndian.Uint16(data[8:10]))
		headerStart = 10
	default:
		headerLen = int(binary.LittleEndian.Uint32(data[8:12]))
		headerStart = 12
	}
	header := string(data[headerStart : headerStart+headerLen])
	payload = data[headerStart+headerLen:]

	get := func(key string) string {
		i := bytes.Index([]byte(header), []byte("'"+key+"':"))
		if i < 0 {
			t.Fatalf("npy header %q lacks %s", header, key)
		}
		rest := header[i+len(key)+3:]
		rest = string(bytes.TrimLeft([]byte(rest), " "))
		if rest[0] == '\'' {
			j := bytes.IndexByte([]byte(rest[1:]), '\'')
			return rest[1 : 1+j]
		}
		if rest[0] == '(' {
			j := bytes.IndexByte([]byte(rest), ')')
			return rest[:j+1]
		}
		j := bytes.IndexAny([]byte(rest), ",}")
		return rest[:j]
	}
	return get("descr"), get("shape"), payload
}

// npyShape formats shape the way MLX's npy writer does: every dimension is
// followed by a comma, e.g. "(2, 3, )".
func npyShape(shape []int) string {
	s := "("
	for i, d := range shape {
		if i > 0 {
			s += " "
		}
		s += fmt.Sprintf("%d,", d)
	}
	return s + " )"
}

type fromValuesCase[E arrayTypes] struct {
	name  string
	dtype DType
	descr string
	gen   func(r *rand.Rand, n int) []E
	edge  []E
	// noReadback marks types whose contents cannot be read back on the GPU
	// (float64 is unsupported by Metal); only dtype, dims and size are checked.
	noReadback bool
}

func fromValuesRoundTrip[E arrayTypes](t *testing.T, c fromValuesCase[E]) {
	shapes := [][]int{{1}, {7}, {2, 3}, {3, 1, 4}, {2, 3, 2, 2}, {1000}, {32, 33}}
	for _, shape := range shapes {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			n := 1
			for _, d := range shape {
				n *= d
			}
			r := rand.New(rand.NewPCG(uint64(n), 7))
			vals := c.gen(r, n)
			// Put edge values at the front where they fit.
			for i, e := range c.edge {
				if i < len(vals) {
					vals[i] = e
				}
			}
			want := slices.Clone(vals)
			dir := t.TempDir()

			withMLXThread(t, func(t *mlxthreadtest.T) {
				a := FromValues(vals, shape...)

				if got := a.DType(); got != c.dtype {
					t.Errorf("dtype = %v, want %v", got, c.dtype)
				}
				if diff := cmp.Diff(shape, a.Dims()); diff != "" {
					t.Errorf("dims (-want +got):\n%s", diff)
				}
				if got := a.Size(); got != n {
					t.Errorf("size = %d, want %d", got, n)
				}

				// The array owns a copy: mutating the source afterwards must not show through.
				var zero E
				for i := range vals {
					vals[i] = zero
				}

				if c.noReadback {
					return
				}
				descr, gotShape, payload := npyData(t, dir, a)
				if descr != c.descr {
					t.Errorf("npy descr = %q, want %q", descr, c.descr)
				}
				if gotShape != npyShape(shape) {
					t.Errorf("npy shape = %q, want %q", gotShape, npyShape(shape))
				}
				wantBytes := make([]byte, binary.Size(want))
				if _, err := binary.Encode(wantBytes, binary.LittleEndian, want); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(payload, wantBytes) {
					t.Errorf("element bytes differ (len got %d want %d)", len(payload), len(wantBytes))
					got := make([]E, len(want))
					if _, err := binary.Decode(payload, binary.LittleEndian, got); err == nil {
						for i := range want {
							if fmt.Sprint(got[i]) != fmt.Sprint(want[i]) {
								t.Errorf("first mismatch at %d: got %v want %v", i, got[i], want[i])
								break
							}
						}
					}
				}
			})
		})
	}
}

func genInts[E ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~int8 | ~int16 | ~int32 | ~int64](r *rand.Rand, n int) []E {
	s := make([]E, n)
	for i := range s {
		s[i] = E(r.Uint64())
	}
	return s
}

func TestFromValuesRoundTrip(t *testing.T) {
	t.Run("bool", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[bool]{
			name: "bool", dtype: DTypeBool, descr: "|b1",
			gen: func(r *rand.Rand, n int) []bool {
				s := make([]bool, n)
				for i := range s {
					s[i] = r.IntN(2) == 1
				}
				return s
			},
			edge: []bool{true, false},
		})
	})
	t.Run("uint8", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[uint8]{name: "uint8", dtype: DTypeUint8, descr: "|u1", gen: genInts[uint8], edge: []uint8{0, 255, 1}})
	})
	t.Run("uint16", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[uint16]{name: "uint16", dtype: DTypeUint16, descr: "<u2", gen: genInts[uint16], edge: []uint16{0, math.MaxUint16}})
	})
	t.Run("uint32", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[uint32]{name: "uint32", dtype: DTypeUint32, descr: "<u4", gen: genInts[uint32], edge: []uint32{0, math.MaxUint32}})
	})
	t.Run("uint64", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[uint64]{name: "uint64", dtype: DTypeUint64, descr: "<u8", gen: genInts[uint64], edge: []uint64{0, math.MaxUint64, 1 << 63}})
	})
	t.Run("int8", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[int8]{name: "int8", dtype: DTypeInt8, descr: "|i1", gen: genInts[int8], edge: []int8{math.MinInt8, math.MaxInt8, -1}})
	})
	t.Run("int16", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[int16]{name: "int16", dtype: DTypeInt16, descr: "<i2", gen: genInts[int16], edge: []int16{math.MinInt16, math.MaxInt16, -1}})
	})
	t.Run("int32", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[int32]{name: "int32", dtype: DTypeInt32, descr: "<i4", gen: genInts[int32], edge: []int32{math.MinInt32, math.MaxInt32, -1}})
	})
	t.Run("int64", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[int64]{name: "int64", dtype: DTypeInt64, descr: "<i8", gen: genInts[int64], edge: []int64{math.MinInt64, math.MaxInt64, -1}})
	})
	t.Run("float32", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[float32]{
			name: "float32", dtype: DTypeFloat32, descr: "<f4",
			gen: func(r *rand.Rand, n int) []float32 {
				s := make([]float32, n)
				for i := range s {
					s[i] = float32(r.NormFloat64())
				}
				return s
			},
			edge: []float32{0, float32(math.Copysign(0, -1)), math.MaxFloat32, math.SmallestNonzeroFloat32, float32(math.Inf(1)), float32(math.Inf(-1)), math.Float32frombits(0x7fc01234)},
		})
	})
	t.Run("float64", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[float64]{
			name: "float64", dtype: DTypeFloat64, descr: "<f8", noReadback: true,
			gen: func(r *rand.Rand, n int) []float64 {
				s := make([]float64, n)
				for i := range s {
					s[i] = r.NormFloat64() * 1e10
				}
				return s
			},
			edge: []float64{0, math.Copysign(0, -1), math.MaxFloat64, math.SmallestNonzeroFloat64, math.Inf(1), math.Inf(-1)},
		})
	})
	t.Run("complex64", func(t *testing.T) {
		fromValuesRoundTrip(t, fromValuesCase[complex64]{
			name: "complex64", dtype: DTypeComplex64, descr: "<c8",
			gen: func(r *rand.Rand, n int) []complex64 {
				s := make([]complex64, n)
				for i := range s {
					s[i] = complex(float32(r.NormFloat64()), float32(r.NormFloat64()))
				}
				return s
			},
			edge: []complex64{complex(1, -1), complex(0, math.MaxFloat32)},
		})
	})
}

// Named element and slice types satisfy the ~constraints and map by Kind.
func TestFromValuesNamedTypes(t *testing.T) {
	type myFloat float32
	type mySlice []myFloat
	type myInt int32

	withMLXThread(t, func(t *mlxthreadtest.T) {
		f := FromValues(mySlice{1.5, -2.5, 3.25}, 3)
		if f.DType() != DTypeFloat32 {
			t.Errorf("named float dtype = %v", f.DType())
		}
		if diff := cmp.Diff([]float32{1.5, -2.5, 3.25}, f.Floats()); diff != "" {
			t.Errorf("named float values (-want +got):\n%s", diff)
		}

		i := FromValues([]myInt{4, -5, 6, 7}, 2, 2)
		if i.DType() != DTypeInt32 {
			t.Errorf("named int dtype = %v", i.DType())
		}
		if diff := cmp.Diff([]int32{4, -5, 6, 7}, i.Ints()); diff != "" {
			t.Errorf("named int values (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]int{2, 2}, i.Dims()); diff != "" {
			t.Errorf("dims (-want +got):\n%s", diff)
		}
	})
}

func TestFromValuesFloatsIntsHelpers(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		in := []float32{0.5, -1, 2, 3.5, 4, 5}
		a := FromValues(in, 2, 3)
		if diff := cmp.Diff(in, a.Floats()); diff != "" {
			t.Errorf("Floats (-want +got):\n%s", diff)
		}
		ints := []int32{9, 8, 7, 6}
		if diff := cmp.Diff(ints, FromValues(ints, 4).Ints()); diff != "" {
			t.Errorf("Ints (-want +got):\n%s", diff)
		}
	})
}

// The returned array owns its data: later writes to the input slice are not visible.
func TestFromValuesCopiesInput(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		in := []float32{1, 2, 3, 4}
		a := FromValues(in, 4)
		in[0], in[3] = 100, 400
		if diff := cmp.Diff([]float32{1, 2, 3, 4}, a.Floats()); diff != "" {
			t.Errorf("array saw later mutation of the input (-want +got):\n%s", diff)
		}

		// The same holds when the array is only evaluated after the mutation.
		in2 := []int32{1, 2, 3}
		b := Add(FromValues(in2, 3), FromValues([]int32{10, 10, 10}, 3))
		in2[1] = 999
		if diff := cmp.Diff([]int32{11, 12, 13}, b.Ints()); diff != "" {
			t.Errorf("lazy result saw later mutation of the input (-want +got):\n%s", diff)
		}
	})
}

func TestFromValuesPanics(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		func() {
			defer func() {
				if r := recover(); r == nil {
					t.Error("FromValues without a shape did not panic")
				} else if r != "shape must be provided for non-scalar tensors" {
					t.Errorf("panic = %v", r)
				}
			}()
			FromValues([]float32{1})
		}()

		// Current behavior, logged rather than asserted: an empty slice.
		func() {
			defer func() { t.Logf("FromValues([]float32{}, 0) panic = %v", recover()) }()
			a := FromValues([]float32{}, 0)
			t.Logf("FromValues([]float32{}, 0) returned dims=%v", a.Dims())
		}()
	})
}
