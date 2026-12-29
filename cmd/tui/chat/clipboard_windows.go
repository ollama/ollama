package chat

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	user32           = windows.NewLazySystemDLL("user32.dll")
	openClipboard    = user32.NewProc("OpenClipboard")
	emptyClipboard   = user32.NewProc("EmptyClipboard")
	setClipboardData = user32.NewProc("SetClipboardData")
	closeClipboard   = user32.NewProc("CloseClipboard")

	kernel32     = windows.NewLazySystemDLL("kernel32.dll")
	globalAlloc  = kernel32.NewProc("GlobalAlloc")
	globalLock   = kernel32.NewProc("GlobalLock")
	globalUnlock = kernel32.NewProc("GlobalUnlock")
	globalFree   = kernel32.NewProc("GlobalFree")
	moveMemory   = kernel32.NewProc("RtlMoveMemory")
)

// writeWindowsClipboard doesn't use clip, which has no encoding that always works:
// it reads UTF-8 in the console's code page, guesses wrong about some UTF-16, and
// copies the byte order mark that would tell it.
func writeWindowsClipboard(ctx context.Context, text string) error {
	const (
		unicodeText = 13     // CF_UNICODETEXT
		moveable    = 0x0002 // GMEM_MOVEABLE
	)
	// Clipboard text has Windows line endings.
	text = strings.NewReplacer("\r\n", "\r\n", "\n", "\r\n").Replace(text)
	chars, err := windows.UTF16FromString(text)
	if err != nil {
		return fmt.Errorf("copy text: %w", err)
	}

	// The clipboard belongs to the thread that opened it.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := waitForClipboard(ctx); err != nil {
		return err
	}
	defer func() { _, _, _ = closeClipboard.Call() }()

	size := uintptr(len(chars)) * unsafe.Sizeof(chars[0])
	data, _, err := globalAlloc.Call(moveable, size)
	if data == 0 {
		return fmt.Errorf("copy text: %w", err)
	}
	to, _, err := globalLock.Call(data)
	if to == 0 {
		_, _, _ = globalFree.Call(data)
		return fmt.Errorf("copy text: %w", err)
	}
	_, _, _ = moveMemory.Call(to, uintptr(unsafe.Pointer(&chars[0])), size)
	_, _, _ = globalUnlock.Call(data)

	if ok, _, err := emptyClipboard.Call(); ok == 0 {
		_, _, _ = globalFree.Call(data)
		return fmt.Errorf("empty the clipboard: %w", err)
	}
	// Once this works, the memory belongs to Windows.
	if ok, _, err := setClipboardData.Call(unicodeText, data); ok == 0 {
		_, _, _ = globalFree.Call(data)
		return fmt.Errorf("copy text: %w", err)
	}
	return nil
}

// waitForClipboard opens the clipboard, which only one program can do at a time.
func waitForClipboard(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	for {
		ok, _, err := openClipboard.Call(0)
		if ok != 0 {
			return nil
		}
		select {
		case <-ctx.Done():
			return errors.Join(errors.New("another program is using the clipboard"), err)
		case <-time.After(10 * time.Millisecond):
		}
	}
}
