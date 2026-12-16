package mlx

// #include "generated.h"
// mlx_io_reader mlx_nocache_reader_new(const char* path);
import "C"

import "golang.org/x/sys/unix"

// newUncachedReader opens path for safetensors loads without filling the page
// cache. ok is false if the file cannot be opened this way.
func newUncachedReader(path *C.char) (reader C.mlx_io_reader, ok bool) {
	reader = C.mlx_nocache_reader_new(path)
	return reader, reader.ctx != nil
}

// LoadUncachedHelps reports whether weights of this many bytes should be read
// without the page cache. Reading through the cache keeps a second copy of the
// file until the OS reclaims it; once the weights exceed half of RAM, macOS
// may compress the loaded copy instead and end up killing the process.
func LoadUncachedHelps(weightBytes int64) bool {
	ram, err := unix.SysctlUint64("hw.memsize")
	return err == nil && uint64(weightBytes) > ram/2
}
