package mlx

// #include <stdlib.h>
// #include "generated.h"
// extern int closureCallback(mlx_vector_array* res, mlx_vector_array input, void* payload);
// extern void closureDestructor(void* payload);
import "C"

import (
	"fmt"
	"math"
	"runtime/cgo"
	"unsafe"
)

// Export traces Go array operations. Learned arrays must be explicit inputs.
func Export(path string, fn CompileFunc, inputs ...*Array) error {
	return exportFunction(path, fn, false, inputs...)
}

// ExportShapeless traces once while allowing input dimensions to change.
func ExportShapeless(path string, fn CompileFunc, inputs ...*Array) error {
	return exportFunction(path, fn, true, inputs...)
}

func exportFunction(path string, fn CompileFunc, shapeless bool, inputs ...*Array) error {
	payload := (*cgo.Handle)(C.malloc(C.size_t(unsafe.Sizeof(cgo.Handle(0)))))
	if payload == nil {
		return fmt.Errorf("allocate callback handle")
	}
	*payload = cgo.NewHandle(fn)
	closure := mlxCheck(C.mlx_closure_new_func_payload((*[0]byte)(C.closureCallback), unsafe.Pointer(payload), (*[0]byte)(C.closureDestructor)))
	defer freeClosure(closure)
	args := arrayVector(inputs)
	defer freeVectorArray(args)
	file := C.CString(path)
	defer C.free(unsafe.Pointer(file))
	return mlxError(C.mlx_export_function(file, closure, args, C.bool(shapeless)))
}

type Function struct {
	ctx               C.mlx_imported_function
	compiled          C.mlx_closure
	compiledShapeless bool
	compileTraces     int
}

func Import(path string) (*Function, error) {
	DefaultStream()
	file := C.CString(path)
	defer C.free(unsafe.Pointer(file))
	f := C.mlx_imported_function_new(file)
	if err := mlxError(f); err != nil {
		return nil, err
	}
	if f.ctx == nil {
		return nil, fmt.Errorf("import produced an empty function")
	}
	return &Function{ctx: f}, nil
}

// ImportRange imports an archive stored in a bounded range of a file.
func ImportRange(path string, offset, length int64) (*Function, error) {
	if offset < 0 || length <= 0 || offset > math.MaxInt64-length {
		return nil, fmt.Errorf("invalid graph archive range: offset=%d length=%d", offset, length)
	}
	if C.mlx_imported_function_new_range_ == nil {
		return nil, fmt.Errorf("MLX runtime does not support graph archive range import; rebuild the native libraries")
	}
	DefaultStream()
	file := C.CString(path)
	defer C.free(unsafe.Pointer(file))
	f := C.mlx_imported_function_new_range(file, C.int64_t(offset), C.int64_t(length))
	if err := mlxError(f); err != nil {
		return nil, err
	}
	if f.ctx == nil {
		return nil, fmt.Errorf("range import produced an empty function")
	}
	return &Function{ctx: f}, nil
}

func (f *Function) Close() {
	if f != nil && f.compiled.ctx != nil {
		freeClosure(f.compiled)
		f.compiled.ctx = nil
	}
	if f != nil && f.ctx.ctx != nil {
		mlxCheck(C.mlx_imported_function_free(f.ctx))
		f.ctx.ctx = nil
	}
}

// Compile adds a cached, shape-polymorphic optimizer around the imported tape.
func (f *Function) Compile() error {
	return f.compile(true)
}

// CompileFixed optimizes a tape without requiring primitive shape inference.
func (f *Function) CompileFixed() error {
	return f.compile(false)
}

func (f *Function) compile(shapeless bool) error {
	if f == nil || f.ctx.ctx == nil {
		return fmt.Errorf("graph function is closed")
	}
	if f.compiled.ctx != nil {
		if f.compiledShapeless != shapeless {
			return fmt.Errorf("graph is already compiled with a different shape mode")
		}
		return nil
	}
	fn := CompileFunc(func(inputs ...*Array) []*Array {
		f.compileTraces++
		out, err := f.Call(inputs...)
		if err != nil {
			panic(err)
		}
		return out
	})
	payload := (*cgo.Handle)(C.malloc(C.size_t(unsafe.Sizeof(cgo.Handle(0)))))
	if payload == nil {
		return fmt.Errorf("allocate compile callback handle")
	}
	*payload = cgo.NewHandle(fn)
	source := mlxCheck(C.mlx_closure_new_func_payload((*[0]byte)(C.closureCallback), unsafe.Pointer(payload), (*[0]byte)(C.closureDestructor)))
	defer freeClosure(source)
	compiled := mlxCheck(C.mlx_closure_new())
	if err := mlxError(C.mlx_compile(&compiled, source, C.bool(shapeless))); err != nil {
		freeClosure(compiled)
		return err
	}
	f.compiled = compiled
	f.compiledShapeless = shapeless
	return nil
}

func (f *Function) CompileTraces() int { return f.compileTraces }

func (f *Function) CallCompiled(inputs ...*Array) ([]*Array, error) {
	if f == nil || f.ctx.ctx == nil || f.compiled.ctx == nil {
		return nil, fmt.Errorf("graph function is closed or not compiled")
	}
	in := arrayVector(inputs)
	defer freeVectorArray(in)
	out := mlxCheck(C.mlx_vector_array_new())
	defer freeVectorArray(out)
	if err := mlxError(C.mlx_closure_apply(&out, f.compiled, in)); err != nil {
		return nil, err
	}
	n := int(mlxCheck(C.mlx_vector_array_size(out)))
	arrays := make([]*Array, n)
	for i := range n {
		arrays[i] = New("COMPILED_IMPORT")
		mlxCheck(C.mlx_vector_array_get(&arrays[i].ctx, out, C.size_t(i)))
	}
	return arrays, nil
}

func (f *Function) Call(inputs ...*Array) ([]*Array, error) {
	if f == nil || f.ctx.ctx == nil {
		return nil, fmt.Errorf("graph function is closed")
	}
	in := arrayVector(inputs)
	defer freeVectorArray(in)
	out := mlxCheck(C.mlx_vector_array_new())
	defer freeVectorArray(out)
	if err := mlxError(C.mlx_imported_function_apply(&out, f.ctx, in)); err != nil {
		return nil, err
	}
	n := int(mlxCheck(C.mlx_vector_array_size(out)))
	arrays := make([]*Array, n)
	for i := range n {
		arrays[i] = New("IMPORTED")
		mlxCheck(C.mlx_vector_array_get(&arrays[i].ctx, out, C.size_t(i)))
	}
	return arrays, nil
}

func arrayVector(arrays []*Array) C.mlx_vector_array {
	vec := mlxCheck(C.mlx_vector_array_new())
	for _, a := range arrays {
		mlxCheck(C.mlx_vector_array_append_value(vec, a.ctx))
	}
	return vec
}

// SliceUpdateDynamic keeps the write position as graph data rather than a Go index.
func SliceUpdateDynamic(src, update, starts *Array, axes ...int32) *Array {
	ax := make([]C.int, len(axes))
	for i, v := range axes {
		ax[i] = C.int(v)
	}
	out := New("DYNAMIC_UPDATE")
	mlxCheck(C.mlx_slice_update_dynamic(&out.ctx, src.ctx, update.ctx, starts.ctx, unsafe.SliceData(ax), C.size_t(len(ax)), DefaultStream().ctx))
	return out
}
