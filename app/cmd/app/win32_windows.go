//go:build windows

package main

import (
	"unsafe"

	"golang.org/x/sys/windows"
)

// The parts of Win32 the window and the tray use.

var (
	user32   = windows.NewLazySystemDLL("user32.dll")
	kernel32 = windows.NewLazySystemDLL("kernel32.dll")
	shell32  = windows.NewLazySystemDLL("shell32.dll")

	procAdjustWindowRectExForDpi     = user32.NewProc("AdjustWindowRectExForDpi")
	procAllowSetForegroundWindow     = user32.NewProc("AllowSetForegroundWindow")
	procAppendMenuW                  = user32.NewProc("AppendMenuW")
	procCreateIconFromResourceEx     = user32.NewProc("CreateIconFromResourceEx")
	procCreatePopupMenu              = user32.NewProc("CreatePopupMenu")
	procCreateWindowExW              = user32.NewProc("CreateWindowExW")
	procDefWindowProcW               = user32.NewProc("DefWindowProcW")
	procDestroyIcon                  = user32.NewProc("DestroyIcon")
	procDestroyMenu                  = user32.NewProc("DestroyMenu")
	procDestroyWindow                = user32.NewProc("DestroyWindow")
	procDispatchMessageW             = user32.NewProc("DispatchMessageW")
	procFindWindowW                  = user32.NewProc("FindWindowW")
	procGetClassNameW                = user32.NewProc("GetClassNameW")
	procGetClientRect                = user32.NewProc("GetClientRect")
	procGetDpiForWindow              = user32.NewProc("GetDpiForWindow")
	procGetForegroundWindow          = user32.NewProc("GetForegroundWindow")
	procGetMessageW                  = user32.NewProc("GetMessageW")
	procGetMonitorInfoW              = user32.NewProc("GetMonitorInfoW")
	procGetSystemMetrics             = user32.NewProc("GetSystemMetrics")
	procGetSystemMetricsForDpi       = user32.NewProc("GetSystemMetricsForDpi")
	procGetWindowPlacement           = user32.NewProc("GetWindowPlacement")
	procIsIconic                     = user32.NewProc("IsIconic")
	procIsZoomed                     = user32.NewProc("IsZoomed")
	procKillTimer                    = user32.NewProc("KillTimer")
	procLoadCursorW                  = user32.NewProc("LoadCursorW")
	procMonitorFromWindow            = user32.NewProc("MonitorFromWindow")
	procPostMessageW                 = user32.NewProc("PostMessageW")
	procPostQuitMessage              = user32.NewProc("PostQuitMessage")
	procRegisterClassExW             = user32.NewProc("RegisterClassExW")
	procRegisterWindowMessageW       = user32.NewProc("RegisterWindowMessageW")
	procSendMessageW                 = user32.NewProc("SendMessageW")
	procSetForegroundWindow          = user32.NewProc("SetForegroundWindow")
	procSetWindowPlacement           = user32.NewProc("SetWindowPlacement")
	procSetMenuDefaultItem           = user32.NewProc("SetMenuDefaultItem")
	procSetThreadDpiAwarenessContext = user32.NewProc("SetThreadDpiAwarenessContext")
	procSetTimer                     = user32.NewProc("SetTimer")
	procSetWindowPos                 = user32.NewProc("SetWindowPos")
	procShowWindow                   = user32.NewProc("ShowWindow")
	procTrackPopupMenuEx             = user32.NewProc("TrackPopupMenuEx")
	procTranslateMessage             = user32.NewProc("TranslateMessage")
	procGetModuleHandleW             = kernel32.NewProc("GetModuleHandleW")
	procPowerClearRequest            = kernel32.NewProc("PowerClearRequest")
	procPowerCreateRequest           = kernel32.NewProc("PowerCreateRequest")
	procPowerSetRequest              = kernel32.NewProc("PowerSetRequest")
	procShellNotifyIconW             = shell32.NewProc("Shell_NotifyIconW")
)

const (
	wmRun = 0x8000 + 1 // WM_APP + 1: run the work handed to the thread

	wmNull          = 0x0000
	wmDestroy       = 0x0002
	wmMove          = 0x0003
	wmSize          = 0x0005
	wmActivate      = 0x0006
	wmSetFocus      = 0x0007
	wmClose         = 0x0010
	wmEndSession    = 0x0016
	wmSettingChange = 0x001a
	wmGetMinMaxInfo = 0x0024
	wmCopyData      = 0x004a
	wmContextMenu   = 0x007b
	wmSetIcon       = 0x0080
	wmNCActivate    = 0x0086
	wmTimer         = 0x0113
	wmExitSizeMove  = 0x0232
	wmDPIChanged    = 0x02e0
	wmUser          = 0x0400

	waInactive         = 0
	sizeMinimized      = 1
	iconSmall          = 0
	iconBig            = 1
	loadTimer          = 1
	idcArrow           = 32512
	swHide             = 0
	swShow             = 5
	swRestore          = 9
	swpNoSize          = 0x0001
	swpNoMove          = 0x0002
	swpNoZOrder        = 0x0004
	swpNoActivate      = 0x0010
	wsOverlappedWindow = 0x00cf0000
	cwUseDefault       = 0x80000000

	monitorDefaultToPrimary = 1

	mbOKCancel      = 0x00000001
	mbIconWarning   = 0x00000030
	mbSetForeground = 0x00010000
	mbTopmost       = 0x00040000
	idOK            = 1

	dwmwaUseImmersiveDarkMode   = 20
	dwmwaWindowCornerPreference = 33
	dwmwaCaptionColor           = 35
	dwmwaTextColor              = 36
	dwmwcpRound                 = 2

	// HWND_TOPMOST and HWND_NOTOPMOST, which are -1 and -2.
	hwndTopmost   = ^uintptr(0)
	hwndNoTopmost = ^uintptr(1)

	// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, which is -4.
	dpiAwarenessPerMonitorV2 = ^uintptr(3)

	ninSelect           = wmUser + 0
	ninKeySelect        = wmUser + 1
	ninBalloonUserClick = wmUser + 5

	nimAdd        = 0
	nimModify     = 1
	nimDelete     = 2
	nimSetVersion = 4

	nifMessage = 0x01
	nifIcon    = 0x02
	nifTip     = 0x04
	nifInfo    = 0x10
	nifShowTip = 0x80

	niifUser             = 0x04
	niifLargeIcon        = 0x20
	niifRespectQuietTime = 0x80

	notifyIconVersion4 = 4

	mfString    = 0x0000
	mfSeparator = 0x0800

	tpmRightAlign  = 0x0008
	tpmRightButton = 0x0002
	tpmNoNotify    = 0x0080
	tpmReturnCmd   = 0x0100

	smCxIcon            = 11
	smMenuDropAlignment = 40
	smCxSmIcon          = 49
)

// pointerAt is the pointer Windows passes as an integer, such as a
// message's lParam.
func pointerAt[T any](p uintptr) *T {
	return *(**T)(unsafe.Pointer(&p))
}

type point struct{ X, Y int32 }

type msg struct {
	hwnd     windows.HWND
	message  uint32
	wParam   uintptr
	lParam   uintptr
	time     uint32
	pt       point
	lPrivate uint32
}

func runMessageLoop() {
	var m msg
	for {
		if r, _, _ := procGetMessageW.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0); int32(r) <= 0 {
			return
		}
		procTranslateMessage.Call(uintptr(unsafe.Pointer(&m)))
		procDispatchMessageW.Call(uintptr(unsafe.Pointer(&m)))
	}
}

type wndClassEx struct {
	size       uint32
	style      uint32
	wndProc    uintptr
	clsExtra   int32
	wndExtra   int32
	instance   windows.Handle
	icon       windows.Handle
	cursor     windows.Handle
	background windows.Handle
	menuName   *uint16
	className  *uint16
	iconSm     windows.Handle
}

// minMaxInfo is MINMAXINFO, of which the window sets only the minimum.
type minMaxInfo struct {
	_            [3]point // ptReserved, ptMaxSize, ptMaxPosition
	minTrackSize point
	_            point // ptMaxTrackSize
}

type monitorInfo struct {
	size    uint32
	monitor windows.Rect
	work    windows.Rect
	flags   uint32
}

// WINDOWPLACEMENT uses workspace coordinates, including on secondary monitors.
type windowPlacement struct {
	length, flags, show uint32
	minPos, maxPos      point
	normal              windows.Rect
}

// notifyIconData is NOTIFYICONDATAW.
type notifyIconData struct {
	size             uint32
	wnd              windows.HWND
	id, flags        uint32
	callbackMessage  uint32
	icon             windows.Handle
	tip              [128]uint16
	state, stateMask uint32
	info             [256]uint16
	version          uint32 // or uTimeout, which Windows ignores
	infoTitle        [64]uint16
	infoFlags        uint32
	guidItem         windows.GUID
	balloonIcon      windows.Handle
}

// copyData is COPYDATASTRUCT.
type copyData struct {
	kind uintptr
	size uint32
	data *byte
}
