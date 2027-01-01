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

	const (
		gclStyle      = ^uintptr(25) // GCL_STYLE (-26)
		csNoClose     = 0x0200
		wsMinimizeBox = 0x20000
	)
	classStyle, _, _ := user32.NewProc("GetClassLongPtrW").Call(hwnd, gclStyle)
	style, _, _ := procGetWindowLongPtrW.Call(hwnd, gwlStyle)
	if classStyle&csNoClose == 0 || style&wsMinimizeBox == 0 {
		t.Fatal("progress should allow Minimize but not Close")
	}
	procSendMessageW.Call(hwnd, wmClose, 0, 0)
	if iconic, _, _ := procIsIconic.Call(hwnd); iconic != 0 || windows.IsWindowVisible(windows.HWND(hwnd)) {
		t.Fatal("Close changed the progress window")
	}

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

// Use a child of a hidden window so the test never puts anything on screen.
func TestWindowDuringUpdate(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	const (
		wsPopup   = 0x80000000
		wsChild   = 0x40000000
		wsVisible = 0x10000000
	)
	create := func(parent, style uintptr) uintptr {
		class := windows.StringToUTF16Ptr("STATIC")
		hwnd, _, err := procCreateWindowExW.Call(0, uintptr(unsafe.Pointer(class)), 0, style, 0, 0, 1, 1, parent, 0, 0, 0)
		if hwnd == 0 {
			t.Fatal(err)
		}
		return hwnd
	}
	parent := create(0, wsPopup)
	defer procDestroyWindow.Call(parent)
	child := create(parent, wsChild|wsVisible)
	visible := func() bool {
		style, _, _ := procGetWindowLongPtrW.Call(child, gwlStyle)
		return style&wsVisible != 0
	}
	w := pageWindow{hwnd: windows.HWND(child), loaded: true, wantsShow: true}
	w.setUpdating(true)
	w.show() // A late request to open the app must not interrupt Setup.
	if visible() {
		t.Fatal("chat visible during preparation")
	}
	w.setUpdating(false)
	if !visible() {
		t.Fatal("failed preparation didn't bring the chat back")
	}
	w.hide()
	w.setUpdating(true)
	w.setUpdating(false)
	if visible() {
		t.Fatal("a tray-only update opened a hidden chat")
	}
}
