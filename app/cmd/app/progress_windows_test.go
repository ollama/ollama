//go:build windows

package main

import (
	"runtime"
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Exercise the real dialog resource and common control without showing a window.
func TestUpdateProgress(t *testing.T) {
	runtime.LockOSThread()
	var p updateProgress
	hwnd, err := p.open()
	if err != nil {
		t.Fatal(err)
	}
	instance, _, _ := procGetModuleHandleW.Call(0)
	class := windows.StringToUTF16Ptr(progressClass)
	defer user32.NewProc("UnregisterClassW").Call(uintptr(unsafe.Pointer(class)), instance)
	defer procDestroyWindow.Call(hwnd)

	marquee := func() bool {
		style, _, _ := procGetWindowLongPtrW.Call(p.bar, gwlStyle)
		return style&pbsMarquee != 0
	}
	if !marquee() {
		t.Fatal("missing animation during preparation")
	}
	const pbmGetPos = wmUser + 8
	for _, tt := range []struct{ report, want uintptr }{
		{1, 1}, {500, 500}, {500, 500}, {499, 500}, {0, 500}, {1001, 500}, {1000, 1000},
	} {
		procSendMessageW.Call(hwnd, wmProgress, tt.report, 0)
		got, _, _ := procSendMessageW.Call(p.bar, pbmGetPos, 0, 0)
		if marquee() || got != tt.want {
			t.Fatalf("report %d: marquee=%v position=%d, want %d", tt.report, marquee(), got, tt.want)
		}
	}
}
