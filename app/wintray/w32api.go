//go:build windows

package wintray

import "golang.org/x/sys/windows"

var (
	user32  = windows.NewLazySystemDLL("user32.dll")
	shell32 = windows.NewLazySystemDLL("shell32.dll")

	pAllowSetForegroundWindow     = user32.NewProc("AllowSetForegroundWindow")
	pAppendMenu                   = user32.NewProc("AppendMenuW")
	pCreateIconFromResourceEx     = user32.NewProc("CreateIconFromResourceEx")
	pCreatePopupMenu              = user32.NewProc("CreatePopupMenu")
	pCreateWindowEx               = user32.NewProc("CreateWindowExW")
	pDefWindowProc                = user32.NewProc("DefWindowProcW")
	pDestroyIcon                  = user32.NewProc("DestroyIcon")
	pDestroyMenu                  = user32.NewProc("DestroyMenu")
	pDestroyWindow                = user32.NewProc("DestroyWindow")
	pDispatchMessage              = user32.NewProc("DispatchMessageW")
	pFindWindow                   = user32.NewProc("FindWindowW")
	pGetDpiForWindow              = user32.NewProc("GetDpiForWindow")
	pGetMessage                   = user32.NewProc("GetMessageW")
	pGetSystemMetrics             = user32.NewProc("GetSystemMetrics")
	pGetSystemMetricsForDpi       = user32.NewProc("GetSystemMetricsForDpi")
	pPostMessage                  = user32.NewProc("PostMessageW")
	pPostQuitMessage              = user32.NewProc("PostQuitMessage")
	pRegisterClassEx              = user32.NewProc("RegisterClassExW")
	pRegisterWindowMessage        = user32.NewProc("RegisterWindowMessageW")
	pSendMessage                  = user32.NewProc("SendMessageW")
	pSetForegroundWindow          = user32.NewProc("SetForegroundWindow")
	pSetMenuDefaultItem           = user32.NewProc("SetMenuDefaultItem")
	pSetThreadDpiAwarenessContext = user32.NewProc("SetThreadDpiAwarenessContext")
	pTrackPopupMenuEx             = user32.NewProc("TrackPopupMenuEx")
	pTranslateMessage             = user32.NewProc("TranslateMessage")
	pGetModuleHandle              = windows.NewLazySystemDLL("kernel32.dll").NewProc("GetModuleHandleW")
	pShellNotifyIcon              = shell32.NewProc("Shell_NotifyIconW")
)

const (
	WM_NULL          = 0x0000
	WM_DESTROY       = 0x0002
	WM_CLOSE         = 0x0010
	WM_ENDSESSION    = 0x0016
	WM_SETTINGCHANGE = 0x001a
	WM_COPYDATA      = 0x004a
	WM_CONTEXTMENU   = 0x007b
	WM_DPICHANGED    = 0x02e0
	WM_USER          = 0x0400

	NIN_SELECT           = WM_USER + 0
	NIN_KEYSELECT        = WM_USER + 1
	NIN_BALLOONUSERCLICK = WM_USER + 5

	NIM_ADD        = 0
	NIM_MODIFY     = 1
	NIM_DELETE     = 2
	NIM_SETVERSION = 4

	NIF_MESSAGE = 0x01
	NIF_ICON    = 0x02
	NIF_TIP     = 0x04
	NIF_INFO    = 0x10
	NIF_SHOWTIP = 0x80

	NIIF_USER               = 0x04
	NIIF_LARGE_ICON         = 0x20
	NIIF_RESPECT_QUIET_TIME = 0x80

	NOTIFYICON_VERSION_4 = 4

	MF_STRING    = 0x0000
	MF_SEPARATOR = 0x0800

	TPM_RIGHTALIGN  = 0x0008
	TPM_RIGHTBUTTON = 0x0002
	TPM_NONOTIFY    = 0x0080
	TPM_RETURNCMD   = 0x0100

	SM_CXICON            = 11
	SM_CXSMICON          = 49
	SM_MENUDROPALIGNMENT = 40

	// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, which is -4.
	dpiAwarenessPerMonitorV2 = ^uintptr(3)
)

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

type msg struct {
	hwnd     windows.HWND
	message  uint32
	wParam   uintptr
	lParam   uintptr
	time     uint32
	pt       struct{ x, y int32 }
	lPrivate uint32
}
