package dialog

import (
	"path/filepath"
	"syscall"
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
