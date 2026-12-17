package dialog

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Cocoa
// #include <stdbool.h>
// #include <stdlib.h>
// char *chooseFolder(const char *title, bool hidden);
// char *chooseFiles(const char *title);
import "C"

import (
	"strings"
	"unsafe"
)

func (b *DirectoryBuilder) browse() (string, error) {
	title := C.CString(b.title)
	defer C.free(unsafe.Pointer(title))
	path := C.chooseFolder(title, C.bool(b.hidden))
	if path == nil {
		return "", ErrCancelled
	}
	defer C.free(unsafe.Pointer(path))
	return C.GoString(path), nil
}

func (b *FilesBuilder) browse() ([]string, error) {
	title := C.CString(b.title)
	defer C.free(unsafe.Pointer(title))
	paths := C.chooseFiles(title)
	if paths == nil {
		return nil, ErrCancelled
	}
	defer C.free(unsafe.Pointer(paths))
	return strings.Split(C.GoString(paths), "\n"), nil
}
