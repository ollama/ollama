//go:build !darwin

package mlx

// #include "generated.h"
import "C"

func newUncachedReader(*C.char) (C.mlx_io_reader, bool) {
	return C.mlx_io_reader{}, false
}

// LoadUncachedHelps reports whether weights of this many bytes should be read
// without the page cache. Only macOS reads them uncached so far.
func LoadUncachedHelps(int64) bool { return false }
