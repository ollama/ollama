package dialog

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"syscall"
	"unicode/utf16"
	"unsafe"

	"github.com/TheTitanrain/w32"
	"golang.org/x/sys/windows"
)

// OnWindow shows a dialog on the thread of the window it belongs to, which it
// stays in front of, and which waits for it.
var OnWindow = func(show func(window windows.HWND)) { show(0) }

// The folder dialog is Windows' own for files, choosing folders. It's a COM
// object: a pointer to a table of its methods.

type object struct{ methods *[32]uintptr }

// The methods' indexes in IFileOpenDialog and IShellItem, from ShObjIdl_core.h.
const (
	objectRelease = 2

	dialogShow       = 3
	dialogSetOptions = 9
	dialogGetOptions = 10
	dialogSetTitle   = 17
	dialogGetResult  = 20

	itemGetDisplayName = 5
)

const (
	pickFolders     = 0x20       // FOS_PICKFOLDERS
	forceFileSystem = 0x40       // FOS_FORCEFILESYSTEM
	showHidden      = 0x10000000 // FOS_FORCESHOWHIDDEN
	fileSystemPath  = 0x80058000 // SIGDN_FILESYSPATH
)

var (
	coCreateInstance = windows.NewLazySystemDLL("ole32.dll").NewProc("CoCreateInstance")

	classFileOpenDialog = windows.GUID{Data1: 0xdc1c5a9c, Data2: 0xe88a, Data3: 0x4dde, Data4: [8]byte{0xa5, 0xa1, 0x60, 0xf8, 0x2a, 0x20, 0xae, 0xf7}}
	iidFileOpenDialog   = windows.GUID{Data1: 0xd57c7288, Data2: 0xd4ad, Data3: 0x4768, Data4: [8]byte{0xbe, 0x02, 0x9d, 0x96, 0x95, 0x32, 0xd9, 0x60}}
)

//go:uintptrescapes
func (o *object) call(method int, args ...uintptr) error {
	r, _, _ := syscall.SyscallN(o.methods[method], append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)...)
	if hr := uint32(r); int32(hr) < 0 {
		if hr == 0x80070000|uint32(windows.ERROR_CANCELLED) {
			return ErrCancelled
		}
		return fmt.Errorf("HRESULT %#08x: %w", hr, syscall.Errno(hr))
	}
	return nil
}

func (b *DirectoryBuilder) browse() (path string, err error) {
	OnWindow(func(window windows.HWND) { path, err = b.choose(window) })
	return path, err
}

func (b *DirectoryBuilder) choose(window windows.HWND) (string, error) {
	const inProcess = 1
	var dialog, item *object
	coCreateInstance.Call(uintptr(unsafe.Pointer(&classFileOpenDialog)), 0, inProcess, uintptr(unsafe.Pointer(&iidFileOpenDialog)), uintptr(unsafe.Pointer(&dialog)))
	if dialog == nil {
		return "", errors.New("couldn't open the folder dialog")
	}
	defer dialog.call(objectRelease)

	var options uint32
	dialog.call(dialogGetOptions, uintptr(unsafe.Pointer(&options)))
	options |= pickFolders | forceFileSystem
	if b.hidden {
		options |= showHidden
	}
	dialog.call(dialogSetOptions, uintptr(options))
	if title, err := windows.UTF16PtrFromString(b.title); err == nil && b.title != "" {
		dialog.call(dialogSetTitle, uintptr(unsafe.Pointer(title)))
	}
	if err := dialog.call(dialogShow, uintptr(window)); err != nil {
		return "", err
	}
	if err := dialog.call(dialogGetResult, uintptr(unsafe.Pointer(&item))); err != nil {
		return "", err
	}
	defer item.call(objectRelease)
	var path *uint16
	if err := item.call(itemGetDisplayName, fileSystemPath, uintptr(unsafe.Pointer(&path))); err != nil {
		return "", err
	}
	defer windows.CoTaskMemFree(unsafe.Pointer(path))
	return windows.UTF16PtrToString(path), nil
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
	var ok bool
	OnWindow(func(window windows.HWND) {
		ofn.Owner = w32.HWND(window)
		ok = w32.GetSaveFileName(ofn)
	})
	if !ok {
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
		Flags:   w32.OFN_ALLOWMULTISELECT | w32.OFN_EXPLORER | w32.OFN_FILEMUSTEXIST | w32.OFN_NOCHANGEDIR,
	}
	ofn.StructSize = uint32(unsafe.Sizeof(*ofn))
	if b.title != "" {
		ofn.Title, _ = syscall.UTF16PtrFromString(b.title)
	}
	var ok bool
	OnWindow(func(window windows.HWND) {
		ofn.Owner = w32.HWND(window)
		ok = w32.GetOpenFileName(ofn)
	})
	if !ok {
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
