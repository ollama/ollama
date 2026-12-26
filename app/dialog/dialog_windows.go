package dialog

import (
	"path/filepath"
	"strings"
	"syscall"
	"unicode/utf16"
	"unsafe"

	"github.com/TheTitanrain/w32"
)

func (b *DirectoryBuilder) browse() (string, error) {
	bi := &w32.BROWSEINFO{Flags: w32.BIF_RETURNONLYFSDIRS | w32.BIF_NEWDIALOGSTYLE}
	if b.title != "" {
		bi.Title, _ = syscall.UTF16PtrFromString(b.title)
	}
	res := w32.SHBrowseForFolder(bi)
	if res == 0 {
		return "", ErrCancelled
	}
	return w32.SHGetPathFromIDList(res), nil
}

func (b *SaveBuilder) browse() (string, error) {
	buf := make([]uint16, 32<<10)
	name, err := syscall.UTF16FromString(b.name)
	if err != nil {
		return "", err
	}
	copy(buf[:len(buf)-1], name)
	ofn := &w32.OPENFILENAME{
		File:    &buf[0],
		MaxFile: uint32(len(buf)),
		Flags:   w32.OFN_EXPLORER | w32.OFN_OVERWRITEPROMPT | w32.OFN_PATHMUSTEXIST | w32.OFN_NOCHANGEDIR,
	}
	ofn.StructSize = uint32(unsafe.Sizeof(*ofn))
	if ext := strings.TrimPrefix(filepath.Ext(b.name), "."); ext != "" {
		ofn.DefExt, _ = syscall.UTF16PtrFromString(ext)
		// What the kind of file is called, then its pattern, each ending in a
		// zero, and a zero after the last.
		kind := "*." + ext
		filter := append(utf16.Encode([]rune(kind+"\x00"+kind+"\x00")), 0)
		ofn.Filter = &filter[0]
	}
	if !w32.GetSaveFileName(ofn) {
		return "", ErrCancelled
	}
	return syscall.UTF16ToString(buf), nil
}

func (b *FilesBuilder) browse() ([]string, error) {
	// With more than one file, the buffer holds the folder, then each
	// file's name, each ending in a zero, and a zero after the last. With
	// one, it holds its whole path.
	buf := make([]uint16, 64<<10)
	ofn := &w32.OPENFILENAME{
		File:    &buf[0],
		MaxFile: uint32(len(buf)),
		Flags:   w32.OFN_ALLOWMULTISELECT | w32.OFN_EXPLORER | w32.OFN_FILEMUSTEXIST,
	}
	ofn.StructSize = uint32(unsafe.Sizeof(*ofn))
	if b.title != "" {
		ofn.Title, _ = syscall.UTF16PtrFromString(b.title)
	}
	if !w32.GetOpenFileName(ofn) {
		return nil, ErrCancelled
	}
	var parts []string
	for start, i := 0, 0; i < len(buf); i++ {
		if buf[i] != 0 {
			continue
		}
		if i == start {
			break
		}
		parts = append(parts, syscall.UTF16ToString(buf[start:i]))
		start = i + 1
	}
	if len(parts) < 2 {
		return parts, nil
	}
	paths := make([]string, 0, len(parts)-1)
	for _, name := range parts[1:] {
		paths = append(paths, filepath.Join(parts[0], name))
	}
	return paths, nil
}
