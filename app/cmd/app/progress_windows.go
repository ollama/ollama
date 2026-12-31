//go:build windows

package main

import (
	"log/slog"
	"runtime"
	"unsafe"

	"golang.org/x/sys/windows"
)

// The dialog and its controls are defined in app/ollama.rc. Setup finds the
// helper's dialog by its class name and posts progress from app/ollama.iss.
const (
	progressClass    = "OllamaUpdateProgress"
	progressDialogID = 101
	progressBarID    = 1001
	wmProgress       = 0x8002 // WM_APP + 2, wParam is 1..1000
	wmProgressDone   = 0x8003

	pbmSetPos     = wmUser + 2
	pbmSetRange32 = wmUser + 6
	pbmSetMarquee = wmUser + 10
	pbsMarquee    = 0x8
	gwlStyle      = ^uintptr(15) // GWL_STYLE (-16)
)

var (
	procInitCommonControlsEx = windows.NewLazySystemDLL("comctl32.dll").NewProc("InitCommonControlsEx")
	procCreateDialogParamW   = user32.NewProc("CreateDialogParamW")
	procDefDlgProcW          = user32.NewProc("DefDlgProcW")
	procGetDlgItem           = user32.NewProc("GetDlgItem")
	procGetWindowLongPtrW    = user32.NewProc("GetWindowLongPtrW")
	procSetWindowLongPtrW    = user32.NewProc("SetWindowLongPtrW")
)

// The helper runs before normal desktop startup and outlives the app.
func showUpdateProgress() func() {
	ready := make(chan uintptr)
	go func() {
		runtime.LockOSThread()
		procSetThreadDpiAwarenessContext.Call(dpiAwarenessPerMonitorV2)
		var p updateProgress
		hwnd, err := p.open()
		if err != nil {
			slog.Warn("open update progress window", "error", err)
			ready <- 0
			return
		}
		procShowWindow.Call(hwnd, swShow)
		ready <- hwnd
		runMessageLoop()
	}()
	hwnd := <-ready
	if hwnd == 0 {
		return nil
	}
	return func() { procPostMessageW.Call(hwnd, wmProgressDone, 0, 0) }
}

type updateProgress struct {
	bar   uintptr
	value uintptr
}

func (p *updateProgress) open() (uintptr, error) {
	const (
		iccProgressClass = 0x20
		dlgWindowExtra   = 30
		csNoClose        = 0x0200
	)
	controls := struct{ size, classes uint32 }{8, iccProgressClass}
	if ok, _, err := procInitCommonControlsEx.Call(uintptr(unsafe.Pointer(&controls))); ok == 0 {
		return 0, err
	}

	instance, _, _ := procGetModuleHandleW.Call(0)
	cursor, _, _ := procLoadCursorW.Call(0, idcArrow)
	wc := wndClassEx{
		style:     csNoClose,
		wndProc:   procDefDlgProcW.Addr(),
		wndExtra:  dlgWindowExtra,
		instance:  windows.Handle(instance),
		cursor:    windows.Handle(cursor),
		className: windows.StringToUTF16Ptr(progressClass),
	}
	wc.size = uint32(unsafe.Sizeof(wc))
	if r, _, err := procRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc))); r == 0 {
		return 0, err
	}
	hwnd, _, err := procCreateDialogParamW.Call(instance, progressDialogID, 0, windows.NewCallback(p.dialogProc), 0)
	if hwnd == 0 {
		return 0, err
	}
	p.bar, _, err = procGetDlgItem.Call(hwnd, progressBarID)
	if p.bar == 0 {
		procDestroyWindow.Call(hwnd)
		return 0, err
	}
	w := pageWindow{hwnd: windows.HWND(hwnd)}
	w.setIcons()
	// Windows 11 can round the frame. Windows 10 keeps its standard dialog.
	w.setAttribute(dwmwaWindowCornerPreference, dwmwcpRound)
	procSendMessageW.Call(p.bar, pbmSetMarquee, 1, 0)
	return hwnd, nil
}

func (p *updateProgress) dialogProc(hwnd, message, wp, lp uintptr) uintptr {
	switch message {
	case wmProgress:
		p.advance(wp)
	case wmClose:
		// Setup can't be canceled. Only the helper closes this dialog.
		return 1
	case wmProgressDone:
		procDestroyWindow.Call(hwnd)
	case wmDestroy:
		procPostQuitMessage.Call(0)
	default:
		return 0 // Let the dialog manager handle layout and DPI changes.
	}
	return 1
}

// Animate during verification and while running older installers. Switch
// to determinate progress when Setup reports its first position.
func (p *updateProgress) advance(value uintptr) {
	if value <= p.value || value > 1000 {
		return
	}
	if p.value == 0 {
		procSendMessageW.Call(p.bar, pbmSetMarquee, 0, 0)
		style, _, _ := procGetWindowLongPtrW.Call(p.bar, gwlStyle)
		procSetWindowLongPtrW.Call(p.bar, gwlStyle, style&^pbsMarquee)
		procSendMessageW.Call(p.bar, pbmSetRange32, 0, 1000)
	}
	p.value = value
	procSendMessageW.Call(p.bar, pbmSetPos, value, 0)
}
