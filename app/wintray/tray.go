//go:build windows

// Package wintray is the app's icon in the Windows notification area, and
// its menu.
//
// The icon belongs to a hidden window on the main thread, whose message loop
// is Run. Left-clicking the icon (or selecting it with the keyboard) opens
// the app; right-clicking opens the menu, made afresh each time from the
// current state. The menu follows the system's light or dark mode, and the
// thread is per-monitor DPI aware, so the icon and the menu are crisp at any
// scale.
package wintray

import (
	"encoding/binary"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/ollama/ollama/app/assets"
)

// ClassName is the tray window's class. Other instances of the app find the
// running one by it, and send it focusMessage or a URL in WM_COPYDATA, so
// these stay the same from version to version.
const ClassName = "OllamaClass"

const (
	trayMessage    = WM_USER + 1 // the icon's events
	focusMessage   = WM_USER + 3 // another instance asks to show the app
	updateMessage  = WM_USER + 4 // an update is ready to install
	noticeMessage  = WM_USER + 5 // there's something to tell the person
	installMessage = WM_USER + 6 // install the update, as its menu item does

	urlSchemeData = 1 // WM_COPYDATA's dwData for an ollama:// URL

	// iconID is the icon's ID. Windows remembers by it whether the person
	// keeps the icon on the taskbar or in the overflow.
	iconID = 100
)

// The menu's items.
const (
	openID = iota + 1
	settingsID
	updateID
	logsID
	quitID
)

// App is what the tray asks of the app.
type App interface {
	// UIRun opens the app's window at a path, such as / or /settings.
	UIRun(path string)
	Quit()
	// DoUpdate restarts the app to install the update.
	DoUpdate()
	// HandleURLScheme opens an ollama:// URL another instance was given.
	HandleURLScheme(url string)
}

// Tray is the app's icon in the notification area.
type Tray struct {
	app  App
	hwnd windows.HWND

	// update is the version ready to install, once there is one. It's set
	// from any goroutine; the rest is only touched on the tray's thread.
	update atomic.Pointer[string]
	// notice is the next notification to show, set from any goroutine too,
	// and clicked is what clicking the one showing does, or nil for the
	// update's.
	notice  atomic.Pointer[notice]
	clicked func()

	icon, balloonIcon windows.Handle
	notified          bool // the update has been announced
	taskbarCreated    uint32
}

type notice struct {
	title, body string
	click       func()
}

func init() {
	// The tray's window is made and served by one thread. Locking here keeps
	// the main goroutine, which calls New and Run, on the main thread.
	runtime.LockOSThread()
}

// New adds the icon to the notification area. Call it, and then Run, on
// the main goroutine.
func New(app App) (*Tray, error) {
	// The menu's text is drawn for the monitor it's on, rather than
	// stretched. Only this thread's windows change: the process's awareness
	// is left as it is, as the app's window thread does for its own.
	pSetThreadDpiAwarenessContext.Call(dpiAwarenessPerMonitorV2)
	allowDarkMenus()

	t := &Tray{app: app}
	name, _ := windows.UTF16PtrFromString("TaskbarCreated")
	r, _, err := pRegisterWindowMessage.Call(uintptr(unsafe.Pointer(name)))
	if r == 0 {
		return nil, fmt.Errorf("RegisterWindowMessage: %w", err)
	}
	t.taskbarCreated = uint32(r)

	instance, _, _ := pGetModuleHandle.Call(0)
	class, _ := windows.UTF16PtrFromString(ClassName)
	wc := wndClassEx{
		wndProc:   windows.NewCallback(t.wndProc),
		instance:  windows.Handle(instance),
		className: class,
	}
	wc.size = uint32(unsafe.Sizeof(wc))
	if r, _, err := pRegisterClassEx.Call(uintptr(unsafe.Pointer(&wc))); r == 0 {
		return nil, fmt.Errorf("RegisterClassEx: %w", err)
	}
	// A hidden top-level window: it hears the icon's events and the
	// system's broadcasts, and is never shown.
	hwnd, _, err := pCreateWindowEx.Call(0, uintptr(unsafe.Pointer(class)), 0, 0, 0, 0, 0, 0, 0, 0, instance, 0)
	if hwnd == 0 {
		return nil, fmt.Errorf("CreateWindowEx: %w", err)
	}
	t.hwnd = windows.HWND(hwnd)

	// If the taskbar isn't up yet, the icon is added when it is.
	if err := t.add(); err != nil {
		slog.Warn("failed to add the tray icon", "error", err)
	}
	return t, nil
}

// Run serves the tray's window until Quit. Call it on the goroutine that
// called New.
func (t *Tray) Run() {
	var m msg
	for {
		if r, _, _ := pGetMessage.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0); int32(r) <= 0 {
			return
		}
		pTranslateMessage.Call(uintptr(unsafe.Pointer(&m)))
		pDispatchMessage.Call(uintptr(unsafe.Pointer(&m)))
	}
}

// Quit removes the icon and ends Run. Any goroutine may call it.
func (t *Tray) Quit() {
	pPostMessage.Call(uintptr(t.hwnd), WM_CLOSE, 0, 0)
}

// Install installs the update ready to install on the tray's thread, as
// choosing Restart to update does. Any goroutine may call it.
func (t *Tray) Install() {
	pPostMessage.Call(uintptr(t.hwnd), installMessage, 0, 0)
}

// UpdateAvailable shows that version ver, or a new version if ver is "", is
// ready to install: the menu offers to restart, the icon changes, and a
// notification says so, once. Any goroutine may call it.
func (t *Tray) UpdateAvailable(ver string) {
	if ver != "" || t.update.Load() == nil {
		t.update.Store(&ver)
	}
	pPostMessage.Call(uintptr(t.hwnd), updateMessage, 0, 0)
}

// Notify shows a notification. Clicking it runs click, on the tray's thread.
// Any goroutine may call it.
func (t *Tray) Notify(title, body string, click func()) {
	t.notice.Store(&notice{title: title, body: body, click: click})
	pPostMessage.Call(uintptr(t.hwnd), noticeMessage, 0, 0)
}

func (t *Tray) wndProc(hwnd windows.HWND, message uint32, wparam, lparam uintptr) uintptr {
	switch message {
	case trayMessage:
		// With NOTIFYICON_VERSION_4, the event is lParam's low word, and
		// wParam is where to show the menu.
		switch lparam & 0xffff {
		case NIN_SELECT, NIN_KEYSELECT:
			t.app.UIRun("/")
		case WM_CONTEXTMENU:
			t.showMenu(int32(int16(wparam)), int32(int16(wparam>>16)))
		case NIN_BALLOONUSERCLICK:
			if t.clicked != nil {
				t.clicked()
			} else if t.update.Load() != nil {
				t.app.DoUpdate()
			}
		}
		return 0
	case focusMessage:
		t.app.UIRun("/")
		return 1
	case WM_COPYDATA:
		if cds := pointerAt[copyData](lparam); cds != nil && cds.kind == urlSchemeData && cds.data != nil {
			t.app.HandleURLScheme(string(unsafe.Slice(cds.data, cds.size)))
			return 1
		}
		return 0
	case updateMessage:
		t.announceUpdate()
		return 0
	case installMessage:
		t.app.DoUpdate()
		return 0
	case noticeMessage:
		if n := t.notice.Swap(nil); n != nil {
			t.clicked = n.click
			nid := t.data()
			nid.flags = NIF_INFO
			nid.infoFlags = NIIF_RESPECT_QUIET_TIME
			setText(nid.infoTitle[:], n.title)
			setText(nid.info[:], n.body)
			if err := shellNotifyIcon(NIM_MODIFY, nid); err != nil {
				slog.Debug("failed to show a notification", "error", err)
			}
		}
		return 0
	case WM_SETTINGCHANGE:
		if lparam != 0 && windows.UTF16PtrToString(pointerAt[uint16](lparam)) == "ImmersiveColorSet" {
			refreshMenuTheme()
		}
	case WM_DPICHANGED:
		t.setIcon()
		return 0
	case WM_ENDSESSION:
		if wparam != 0 {
			t.remove()
		}
		return 0
	case WM_CLOSE:
		pDestroyWindow.Call(uintptr(hwnd))
		return 0
	case WM_DESTROY:
		t.remove()
		pPostQuitMessage.Call(0)
		return 0
	default:
		if message == t.taskbarCreated && message != 0 {
			// Explorer restarted, and the icon went with it.
			if err := t.add(); err != nil {
				slog.Warn("failed to add the tray icon again", "error", err)
			}
			return 0
		}
	}
	r, _, _ := pDefWindowProc.Call(uintptr(hwnd), uintptr(message), wparam, lparam)
	return r
}

// The icon.

// data is the icon's NOTIFYICONDATA, with nothing to change yet.
func (t *Tray) data() *notifyIconData {
	nid := &notifyIconData{wnd: t.hwnd, id: iconID}
	nid.size = uint32(unsafe.Sizeof(*nid))
	return nid
}

// add puts the icon in the notification area.
func (t *Tray) add() error {
	nid := t.data()
	// With version 4 the tooltip shows only with NIF_SHOWTIP.
	nid.flags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP
	nid.callbackMessage = trayMessage
	nid.icon = t.newIcon()
	copy(nid.tip[:len(nid.tip)-1], windows.StringToUTF16("Ollama"))
	err := shellNotifyIcon(NIM_ADD, nid)
	t.keepIcon(nid.icon)
	if err != nil {
		return err
	}
	nid.version = NOTIFYICON_VERSION_4
	return shellNotifyIcon(NIM_SETVERSION, nid)
}

func (t *Tray) remove() {
	shellNotifyIcon(NIM_DELETE, t.data())
}

// setIcon shows the icon again as it is now: at the tray's DPI, and marked
// when an update is ready.
func (t *Tray) setIcon() {
	nid := t.data()
	nid.flags = NIF_ICON
	if nid.icon = t.newIcon(); nid.icon == 0 {
		return
	}
	if err := shellNotifyIcon(NIM_MODIFY, nid); err != nil {
		slog.Debug("failed to change the tray icon", "error", err)
	}
	t.keepIcon(nid.icon)
}

// newIcon makes the icon to show, at the size of a small icon at the
// tray's DPI, or returns 0.
func (t *Tray) newIcon() windows.Handle {
	name := "tray.ico"
	if t.update.Load() != nil {
		name = "tray_upgrade.ico"
	}
	icon, err := newIcon(name, t.metric(SM_CXSMICON))
	if err != nil {
		slog.Warn("failed to load the tray icon", "error", err)
	}
	return icon
}

// keepIcon keeps the icon now showing, and destroys the one before, which
// the notification area no longer shows.
func (t *Tray) keepIcon(icon windows.Handle) {
	if icon == 0 {
		return
	}
	if t.icon != 0 {
		pDestroyIcon.Call(uintptr(t.icon))
	}
	t.icon = icon
}

// metric is a system metric, such as an icon size, at the tray's DPI.
func (t *Tray) metric(index uintptr) int {
	dpi, _, _ := pGetDpiForWindow.Call(uintptr(t.hwnd))
	if dpi == 0 {
		dpi = 96
	}
	v, _, _ := pGetSystemMetricsForDpi.Call(index, dpi)
	return int(v)
}

// announceUpdate marks the icon and shows the update's notification, the
// first time it's called after UpdateAvailable.
func (t *Tray) announceUpdate() {
	ver := t.update.Load()
	if ver == nil || t.notified {
		return
	}
	t.notified, t.clicked = true, nil
	t.setIcon()

	nid := t.data()
	nid.flags = NIF_INFO
	nid.infoFlags = NIIF_USER | NIIF_RESPECT_QUIET_TIME
	if t.balloonIcon == 0 {
		t.balloonIcon, _ = newIcon("tray_upgrade.ico", t.metric(SM_CXICON))
	}
	if t.balloonIcon != 0 {
		nid.balloonIcon = t.balloonIcon
		nid.infoFlags |= NIIF_LARGE_ICON
	}
	message := "A new version of Ollama is ready to install"
	if *ver != "" {
		message = fmt.Sprintf("Ollama version %s is ready to install", *ver)
	}
	setText(nid.infoTitle[:], "Update available")
	setText(nid.info[:], message)
	if err := shellNotifyIcon(NIM_MODIFY, nid); err != nil {
		slog.Warn("failed to show the update notification", "error", err)
	}
}

// setText puts s in a fixed space for UTF-16 text, cut to fit.
func setText(space []uint16, s string) {
	text, err := windows.UTF16FromString(s)
	if err != nil {
		return
	}
	copy(space[:len(space)-1], text)
}

func shellNotifyIcon(message uintptr, nid *notifyIconData) error {
	if r, _, err := pShellNotifyIcon.Call(message, uintptr(unsafe.Pointer(nid))); r == 0 {
		return fmt.Errorf("Shell_NotifyIcon(%d): %w", message, err)
	}
	return nil
}

// Icon returns the app's icon at size pixels, or 0. Destroy it with
// DestroyIcon.
func Icon(size int) windows.Handle {
	icon, err := newIcon("tray.ico", size)
	if err != nil {
		slog.Warn("failed to load the app's icon", "error", err)
	}
	return icon
}

// newIcon makes an icon of size pixels from one of the app's .ico files.
func newIcon(name string, size int) (windows.Handle, error) {
	ico, err := assets.GetIcon(name)
	if err != nil {
		return 0, err
	}
	image, err := iconImage(ico, size)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", name, err)
	}
	h, _, err := pCreateIconFromResourceEx.Call(uintptr(unsafe.Pointer(&image[0])), uintptr(len(image)), 1, 0x00030000, uintptr(size), uintptr(size), 0)
	if h == 0 {
		return 0, fmt.Errorf("CreateIconFromResourceEx: %w", err)
	}
	return windows.Handle(h), nil
}

// iconImage returns the image in an .ico file to draw at size pixels: the
// smallest at least that big, or else the biggest. It's a PNG or a DIB, as
// CreateIconFromResourceEx takes.
func iconImage(ico []byte, size int) ([]byte, error) {
	if len(ico) < 6 {
		return nil, errors.New("not an icon")
	}
	best, bestSize := -1, 0
	for i := range int(binary.LittleEndian.Uint16(ico[4:])) {
		e := 6 + 16*i
		if e+16 > len(ico) {
			break
		}
		s := int(ico[e])
		if s == 0 {
			s = 256
		}
		fits, bestFits := s >= size, bestSize >= size
		if best < 0 || (fits && !bestFits) || (fits && s < bestSize) || (!fits && !bestFits && s > bestSize) {
			best, bestSize = i, s
		}
	}
	if best < 0 {
		return nil, errors.New("no images")
	}
	e := 6 + 16*best
	n, off := int(binary.LittleEndian.Uint32(ico[e+8:])), int(binary.LittleEndian.Uint32(ico[e+12:]))
	if n == 0 || off+n > len(ico) {
		return nil, errors.New("truncated")
	}
	return ico[off : off+n], nil
}

// The menu.

type menuItem struct {
	id    int // 0 for a separator
	title string
}

// menuItems is the menu, as it is when updateReady is or isn't.
func menuItems(updateReady bool) []menuItem {
	items := []menuItem{{openID, "Open Ollama"}, {settingsID, "Settings"}, {}}
	if updateReady {
		items = append(items, menuItem{updateID, "Restart to update"})
	}
	return append(items, menuItem{logsID, "View logs"}, menuItem{}, menuItem{quitID, "Quit Ollama"})
}

// showMenu shows the menu at x, y and does what's chosen.
func (t *Tray) showMenu(x, y int32) {
	menu, _, _ := pCreatePopupMenu.Call()
	if menu == 0 {
		return
	}
	defer pDestroyMenu.Call(menu)
	for _, item := range menuItems(t.update.Load() != nil) {
		if item.id == 0 {
			pAppendMenu.Call(menu, MF_SEPARATOR, 0, 0)
			continue
		}
		title, _ := windows.UTF16PtrFromString(item.title)
		pAppendMenu.Call(menu, MF_STRING, uintptr(item.id), uintptr(unsafe.Pointer(title)))
	}
	// What clicking the icon does, drawn bold.
	pSetMenuDefaultItem.Call(menu, openID, 0)

	flags := uintptr(TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY)
	if r, _, _ := pGetSystemMetrics.Call(SM_MENUDROPALIGNMENT); r != 0 {
		flags |= TPM_RIGHTALIGN
	}
	// The menu closes when the person clicks elsewhere only if its window
	// is in front, and WM_NULL lets a second right-click open it again.
	pSetForegroundWindow.Call(uintptr(t.hwnd))
	id, _, _ := pTrackPopupMenuEx.Call(menu, flags, uintptr(x), uintptr(y), uintptr(t.hwnd), 0)
	pPostMessage.Call(uintptr(t.hwnd), WM_NULL, 0, 0)

	switch id {
	case openID:
		t.app.UIRun("/")
	case settingsID:
		t.app.UIRun("/settings")
	case updateID:
		t.app.DoUpdate()
	case logsID:
		showLogs()
	case quitID:
		t.app.Quit()
	}
}

// showLogs opens the folder with the app's and the server's logs.
func showLogs() {
	dir := filepath.Join(os.Getenv("LOCALAPPDATA"), "Ollama")
	if err := exec.Command(filepath.Join(os.Getenv("WINDIR"), "explorer.exe"), dir).Start(); err != nil {
		slog.Warn("failed to open the logs", "error", err)
	}
}

// Dark menus. Windows' own menus follow the system's dark mode, but the
// functions that let an app's do too are exported by uxtheme only by
// ordinal, since Windows 10 1809. Elsewhere these do nothing.

var uxtheme = sync.OnceValue(func() windows.Handle {
	if v := windows.RtlGetVersion(); v.MajorVersion < 10 || v.BuildNumber < 17763 {
		return 0
	}
	h, err := windows.LoadLibraryEx("uxtheme.dll", 0, windows.LOAD_LIBRARY_SEARCH_SYSTEM32)
	if err != nil {
		return 0
	}
	return h
})

// callUxtheme calls the uxtheme function with ordinal n, if there is one.
func callUxtheme(n uintptr, args ...uintptr) {
	if h := uxtheme(); h != 0 {
		if f, err := windows.GetProcAddressByOrdinal(h, n); err == nil {
			syscall.SyscallN(f, args...)
		}
	}
}

// allowDarkMenus lets menus follow the system's dark mode:
// SetPreferredAppMode(AllowDark), which 1809 called AllowDarkModeForApp(TRUE).
func allowDarkMenus() {
	callUxtheme(135, 1)
	callUxtheme(136) // FlushMenuThemes
}

// refreshMenuTheme follows a change to the system's light or dark mode:
// RefreshImmersiveColorPolicyState and FlushMenuThemes.
func refreshMenuTheme() {
	callUxtheme(104)
	callUxtheme(136)
}

// Other instances.

// findExistingInstance returns the running app's tray window, or 0.
func findExistingInstance() uintptr {
	class, _ := windows.UTF16PtrFromString(ClassName)
	hwnd, _, _ := pFindWindow.Call(uintptr(unsafe.Pointer(class)), 0)
	if hwnd != 0 {
		// Let it bring its window to the front, as this instance could.
		var pid uint32
		if _, err := windows.GetWindowThreadProcessId(windows.HWND(hwnd), &pid); err == nil {
			pAllowSetForegroundWindow.Call(uintptr(pid))
		}
	}
	return hwnd
}

// CheckAndSendToExistingInstance sends an ollama:// URL to the running app,
// and reports whether there was one to take it.
func CheckAndSendToExistingInstance(url string) bool {
	hwnd := findExistingInstance()
	if hwnd == 0 || url == "" {
		return false
	}
	data := []byte(url)
	cds := copyData{kind: urlSchemeData, size: uint32(len(data)), data: &data[0]}
	if r, _, err := pSendMessage.Call(hwnd, WM_COPYDATA, 0, uintptr(unsafe.Pointer(&cds))); r == 0 {
		slog.Error("failed to send the URL to the running app", "error", err)
		return false
	}
	return true
}

// CheckAndFocusExistingInstance reports whether the app is running already,
// and if focus is set, asks it to show its window.
func CheckAndFocusExistingInstance(focus bool) bool {
	hwnd := findExistingInstance()
	if hwnd == 0 {
		return false
	}
	if !focus {
		slog.Info("existing instance found, not focusing due to startHidden")
		return true
	}
	if r, _, err := pSendMessage.Call(hwnd, focusMessage, 0, 0); r == 0 {
		slog.Error("failed to send focus message to existing instance", "error", err)
		return false
	}
	slog.Info("sent focus request to existing instance")
	return true
}

// pointerAt is the pointer Windows passes as an integer, such as a
// message's lParam.
func pointerAt[T any](p uintptr) *T {
	return *(**T)(unsafe.Pointer(&p))
}
