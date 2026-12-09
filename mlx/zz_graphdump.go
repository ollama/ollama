package mlx

// Local profiling helper (not for upstream): prints the lazy graph that
// produces outputs to path, one primitive per line.

// #include <stdio.h>
// #include <stdlib.h>
// #include "generated.h"
import "C"

import (
	"unsafe"
)

func PrintGraphTo(path string, outputs ...*Array) error {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	mode := C.CString("w")
	defer C.free(unsafe.Pointer(mode))
	f := C.fopen(cpath, mode)
	if f == nil {
		return nil
	}
	defer C.fclose(f)
	vec := C.mlx_vector_array_new()
	defer C.mlx_vector_array_free(vec)
	for _, o := range outputs {
		C.mlx_vector_array_append_value(vec, o.ctx)
	}
	namer := C.mlx_node_namer_new()
	defer C.mlx_node_namer_free(namer)
	C.mlx_print_graph(f, namer, vec)
	return nil
}
