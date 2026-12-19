package mlx

// #include <stdlib.h>
// #include "generated.h"
import "C"

import (
	"encoding/binary"
	"fmt"
	"log/slog"
	"reflect"
	"runtime"
	"strings"
	"unsafe"
)

// An Array's lifetime is governed by the scope it belongs to; see scope.go.
type Array struct {
	ctx   C.mlx_array
	name  string
	scope *Scope
}

// constructor utilities

func New(name string) *Array {
	t := &Array{name: name}
	currentScope.take(t)
	liveArrays++
	return t
}

// Like other MLX state, liveArrays is accessed only on the MLX thread.
var liveArrays int

// LiveArrays returns the number of arrays that have not been freed.
func LiveArrays() int {
	return liveArrays
}

type scalarTypes interface {
	~bool | ~int | ~float32 | ~float64 | ~complex64
}

func FromValue[T scalarTypes](t T) *Array {
	tt := New("")
	switch v := any(t).(type) {
	case bool:
		tt.ctx = mlxCheck(C.mlx_array_new_bool(C.bool(v)))
	case int:
		tt.ctx = mlxCheck(C.mlx_array_new_int(C.int(v)))
	case float32:
		tt.ctx = mlxCheck(C.mlx_array_new_float32(C.float(v)))
	case float64:
		tt.ctx = mlxCheck(C.mlx_array_new_float64(C.double(v)))
	case complex64:
		tt.ctx = mlxCheck(C.mlx_array_new_complex(C.float(real(v)), C.float(imag(v))))
	default:
		panic("unsupported type")
	}
	return tt
}

type arrayTypes interface {
	~bool | ~uint8 | ~uint16 | ~uint32 | ~uint64 |
		~int8 | ~int16 | ~int32 | ~int64 |
		~float32 | ~float64 |
		~complex64
}

func FromValues[S ~[]E, E arrayTypes](s S, shape ...int) *Array {
	if len(shape) == 0 {
		panic("shape must be provided for non-scalar tensors")
	}

	cShape := make([]C.int, len(shape))
	for i := range shape {
		cShape[i] = C.int(shape[i])
	}

	var dtype DType
	switch reflect.TypeFor[E]().Kind() {
	case reflect.Bool:
		dtype = DTypeBool
	case reflect.Uint8:
		dtype = DTypeUint8
	case reflect.Uint16:
		dtype = DTypeUint16
	case reflect.Uint32:
		dtype = DTypeUint32
	case reflect.Uint64:
		dtype = DTypeUint64
	case reflect.Int8:
		dtype = DTypeInt8
	case reflect.Int16:
		dtype = DTypeInt16
	case reflect.Int32:
		dtype = DTypeInt32
	case reflect.Int64:
		dtype = DTypeInt64
	case reflect.Float32:
		dtype = DTypeFloat32
	case reflect.Float64:
		dtype = DTypeFloat64
	case reflect.Complex64:
		dtype = DTypeComplex64
	default:
		panic("unsupported type")
	}

	if len(s) == 0 {
		panic("values must not be empty")
	}

	// mlx_array_new_data copies the buffer synchronously, so a temporary C
	// buffer suffices. Go memory is never handed to C: cgocheck would scan the
	// whole Go object a pointer into it belongs to, and reject it if that
	// object holds other Go pointers.
	var data unsafe.Pointer
	if nativeLittleEndian {
		size := len(s) * int(unsafe.Sizeof(s[0]))
		data = C.malloc(C.size_t(size))
		defer C.free(data)
		copy(unsafe.Slice((*byte)(data), size), unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), size))
	} else {
		bts := make([]byte, binary.Size(s))
		if _, err := binary.Encode(bts, binary.LittleEndian, s); err != nil {
			panic(err)
		}
		cbuf := C.CBytes(bts)
		defer C.free(cbuf)
		data = cbuf
	}

	tt := New("")
	tt.ctx = mlxCheck(C.mlx_array_new_data(data, unsafe.SliceData(cShape), C.int(len(cShape)), C.mlx_dtype(dtype)))
	runtime.KeepAlive(s)
	return tt
}

var nativeLittleEndian = binary.NativeEndian.Uint16([]byte{1, 0}) == 1

func (t *Array) Set(other *Array) {
	mlxCheck(C.mlx_array_set(&t.ctx, other.ctx))
}

func (t *Array) Clone() *Array {
	tt := New(t.name)
	mlxCheck(C.mlx_array_set(&tt.ctx, t.ctx))
	return tt
}

// misc. utilities

// valid reports whether t still refers to an array: false once its scope
// freed it.
func (t *Array) valid() bool {
	return t.ctx.ctx != nil
}

func (t *Array) free() {
	mlxCheck(C.mlx_array_free(t.ctx))
	t.ctx.ctx = nil
	liveArrays--
}

func (t *Array) String() string {
	str := mlxCheck(C.mlx_string_new())
	mlxCheck(C.mlx_array_tostring(&str, t.ctx))
	defer freeString(str)
	return strings.TrimSpace(C.GoString(mlxCheck(C.mlx_string_data(str))))
}

func (t *Array) LogValue() slog.Value {
	attrs := []slog.Attr{
		slog.String("name", t.name),
	}
	if t.valid() {
		attrs = append(attrs,
			slog.Any("dtype", t.DType()),
			slog.Any("shape", t.Dims()),
			slog.Int("num_bytes", t.NumBytes()),
		)
	}
	return slog.GroupValue(attrs...)
}

// shape utilities

func (t *Array) Size() int {
	return int(mlxCheck(C.mlx_array_size(t.ctx)))
}

func (t *Array) NumBytes() int {
	return int(mlxCheck(C.mlx_array_nbytes(t.ctx)))
}

func (t *Array) NumDims() int {
	return int(mlxCheck(C.mlx_array_ndim(t.ctx)))
}

func (t *Array) Dims() []int {
	dims := make([]int, t.NumDims())
	for i := range dims {
		dims[i] = t.Dim(i)
	}

	return dims
}

func (t *Array) Dim(dim int) int {
	n := C.mlx_array_dim(t.ctx, C.int(dim))
	if err := lastError(); err != nil {
		panic(err)
	}
	return int(n)
}

func (t *Array) DType() DType {
	return DType(mlxCheck(C.mlx_array_dtype(t.ctx)))
}

// data utilities

func (t *Array) Int() int32 {
	if dt := t.DType(); dt != DTypeInt32 {
		panic(fmt.Sprintf("mlx: Int requires a DTypeInt32 array, got %v", dt))
	}
	var item C.int32_t
	mlxCheck(C.mlx_array_item_int32(&item, t.ctx))
	return int32(item)
}

func (t *Array) Float() float32 {
	if dt := t.DType(); dt != DTypeFloat32 {
		panic(fmt.Sprintf("mlx: Float requires a DTypeFloat32 array, got %v", dt))
	}
	var item C.float
	mlxCheck(C.mlx_array_item_float32(&item, t.ctx))
	return float32(item)
}

// readRowMajor copies t's elements to the host in row-major order. A view
// whose strides are not row-major (a broadcast, a transpose, a column slice)
// is first copied through Contiguous; reading its buffer directly would skip
// elements or run past the end of it.
func readRowMajor[T int32 | int64 | float32](t *Array) []T {
	out := make([]T, t.Size())
	Eval(t)
	var rowMajor C.bool
	mlxCheck(C._mlx_array_is_row_contiguous(&rowMajor, t.ctx))
	if !rowMajor {
		s := enterScope()
		defer exitScope(s)
		t = Contiguous(t, false)
		Eval(t)
	}
	// The typed mlx-c getters only cast the same base pointer.
	data := mlxCheck(C.mlx_array_data_uint8(t.ctx))
	copy(out, unsafe.Slice((*T)(unsafe.Pointer(data)), len(out)))
	return out
}

func (t *Array) Ints() []int32 {
	if dt := t.DType(); dt != DTypeInt32 {
		panic(fmt.Sprintf("mlx: Ints requires DTypeInt32, got %v", dt))
	}
	return readRowMajor[int32](t)
}

func (t *Array) Int64s() []int64 {
	if dt := t.DType(); dt != DTypeInt64 {
		panic(fmt.Sprintf("mlx: Int64s requires DTypeInt64, got %v", dt))
	}
	return readRowMajor[int64](t)
}

func (t *Array) Floats() []float32 {
	if dt := t.DType(); dt != DTypeFloat32 {
		panic(fmt.Sprintf("mlx: Floats requires DTypeFloat32, got %v", dt))
	}
	return readRowMajor[float32](t)
}

func (t *Array) Save(name string) error {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	if err := mlxError(C.mlx_save(cName, t.ctx)); err != nil {
		return fmt.Errorf("failed to save array to %s: %w", name, err)
	}
	return nil
}
