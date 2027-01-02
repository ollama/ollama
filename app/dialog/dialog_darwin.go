package dialog

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Cocoa
// #include <stdbool.h>
// #include <stdlib.h>
// char *chooseFolder(const char *title, bool hidden);
// char *chooseFiles(const char *title);
// char *chooseSave(const char *name);
import "C"

import (
	"encoding/json"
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

func (b *SaveBuilder) browse() (string, error) {
	name := C.CString(b.name)
	defer C.free(unsafe.Pointer(name))
	path := C.chooseSave(name)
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
	var files []string
	if err := json.Unmarshal([]byte(C.GoString(paths)), &files); err != nil {
		return nil, err
	}
	return files, nil
}
