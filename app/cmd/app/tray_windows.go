//go:build windows

package main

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
	"github.com/ollama/ollama/app/ui"
)

// The app's icon in the notification area, and its menu.
//
// The icon belongs to a hidden window on the main thread, whose message loop
// is Run. Left-clicking the icon (or selecting it with the keyboard) opens
// the app; right-clicking opens the menu, made afresh each time from the
// current state. The menu follows the system's light or dark mode, and the
// thread is per-monitor DPI aware, so the icon and the menu are crisp at any
// scale.

// trayClassName is the tray window's class. Other instances of the app find the
// running one by it, and send it focusMessage or a URL in wmCopyData, so
// these stay the same from version to version.
const trayClassName = "OllamaClass"

const (
	trayMessage   = wmUser + 1 // the icon's events
	focusMessage  = wmUser + 3 // another instance asks to show the app
	updateMessage = wmUser + 4 // the update state changed
	noticeMessage = wmUser + 5 // there's something to tell the person

	urlSchemeData = 1 // wmCopyData's dwData for an ollama:// URL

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

// trayApp is what the tray asks of the app.
type trayApp interface {
	// UIRun opens the app's window at a path, such as / or /settings.
	UIRun(path string)
	Quit()
	// EndSession saves pending chats before Windows can end the process.
	EndSession()
	// DoUpdate restarts the app to install the update.
	DoUpdate(reopen string)
	// HandleURLScheme opens an ollama:// URL another instance was given.
	HandleURLScheme(url string)
}

// trayIcon is the app's icon in the notification area.
type trayIcon struct {
	app  trayApp
	hwnd windows.HWND

	// The installer and the tray run on different threads.
	update atomic.Pointer[trayUpdate]
	// notice is the next notification to show, set from any goroutine too,
	// and clicked is what clicking the one showing does, or nil for the
	// update's.
	notice  atomic.Pointer[notice]
	clicked func()

	icon, balloonIcon windows.Handle
	notified          bool // the update has been announced
	hidden            bool // the progress window stands in for the icon
	taskbarCreated    uint32
}

type notice struct {
	title, body string
	click       func()
}

func init() {
	// The tray's window is made and served by one thread. Locking here keeps
	// the main goroutine, which calls newTrayIcon and Run, on the main thread.
	runtime.LockOSThread()
}

// newTrayIcon adds the icon to the notification area. Call it, and then Run, on
// the main goroutine.
func newTrayIcon(app trayApp) (*trayIcon, error) {
	// The menu's text is drawn for the monitor it's on, rather than
	// stretched. Only this thread's windows change: the process's awareness
	// is left as it is, as the app's window thread does for its own.
	procSetThreadDpiAwarenessContext.Call(dpiAwarenessPerMonitorV2)
	allowDarkMenus()

	t := &trayIcon{app: app}
	name, _ := windows.UTF16PtrFromString("TaskbarCreated")
	r, _, err := procRegisterWindowMessageW.Call(uintptr(unsafe.Pointer(name)))
	if r == 0 {
		return nil, fmt.Errorf("RegisterWindowMessage: %w", err)
	}
	t.taskbarCreated = uint32(r)

	instance, _, _ := procGetModuleHandleW.Call(0)
	class, _ := windows.UTF16PtrFromString(trayClassName)
	wc := wndClassEx{
		wndProc:   windows.NewCallback(t.wndProc),
		instance:  windows.Handle(instance),
		className: class,
	}
	wc.size = uint32(unsafe.Sizeof(wc))
	if r, _, err := procRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc))); r == 0 {
		return nil, fmt.Errorf("RegisterClassEx: %w", err)
	}
	// A hidden top-level window: it hears the icon's events and the
	// system's broadcasts, and is never shown.
	hwnd, _, err := procCreateWindowExW.Call(0, uintptr(unsafe.Pointer(class)), 0, 0, 0, 0, 0, 0, 0, 0, instance, 0)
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
func (t *trayIcon) Run() {
	runMessageLoop()
}

// Quit removes the icon and ends Run. Any goroutine may call it.
func (t *trayIcon) Quit() {
	procPostMessageW.Call(uintptr(t.hwnd), wmClose, 0, 0)
}

type trayUpdate struct {
	state    ui.UpdateState
	version  string
	progress bool // the progress window is on screen
}

func (t *trayIcon) setUpdate(state ui.UpdateState, ver string) {
	t.update.Store(&trayUpdate{state: state, version: ver})
	procPostMessageW.Call(uintptr(t.hwnd), updateMessage, 0, 0)
}

// progressShown takes the icon away until the update's state changes again.
func (t *trayIcon) progressShown() {
	t.update.Store(&trayUpdate{state: ui.UpdateInstalling, progress: true})
	procPostMessageW.Call(uintptr(t.hwnd), updateMessage, 0, 0)
}

func (t *trayIcon) updateProgress() bool {
	update := t.update.Load()
	return update != nil && update.progress
}

func (t *trayIcon) updateState() ui.UpdateState {
	if update := t.update.Load(); update != nil {
		return update.state
	}
	return ui.UpdateNone
}

// Notify shows a notification. Clicking it runs click, on the tray's thread.
// Any goroutine may call it.
func (t *trayIcon) Notify(title, body string, click func()) {
	t.notice.Store(&notice{title: title, body: body, click: click})
	procPostMessageW.Call(uintptr(t.hwnd), noticeMessage, 0, 0)
}

func (t *trayIcon) wndProc(hwnd windows.HWND, message uint32, wparam, lparam uintptr) uintptr {
	switch message {
	case trayMessage:
		// With notifyIconVersion4, the event is lParam's low word, and
		// wParam is where to show the menu.
		switch lparam & 0xffff {
		case ninSelect, ninKeySelect:
			t.app.UIRun("/")
		case wmContextMenu:
			t.showMenu(int32(int16(wparam)), int32(int16(wparam>>16)))
		case ninBalloonUserClick:
			if t.clicked != nil {
				t.clicked()
			} else if t.updateState() == ui.UpdateReady {
				t.app.DoUpdate(windowForUpdate())
			}
		}
		return 0
	case focusMessage:
		t.app.UIRun("/")
		return 1
	case wmCopyData:
		if cds := pointerAt[copyData](lparam); cds != nil && cds.kind == urlSchemeData && cds.data != nil {
			t.app.HandleURLScheme(string(unsafe.Slice(cds.data, cds.size)))
			return 1
		}
		return 0
	case updateMessage:
		t.announceUpdate()
		return 0
	case noticeMessage:
		if n := t.notice.Swap(nil); n != nil {
			t.clicked = n.click
			nid := t.data()
			nid.flags = nifInfo
			nid.infoFlags = niifRespectQuietTime
			setText(nid.infoTitle[:], n.title)
			setText(nid.info[:], n.body)
			if err := shellNotifyIcon(nimModify, nid); err != nil {
				slog.Debug("failed to show a notification", "error", err)
			}
		}
		return 0
	case wmSettingChange:
		if lparam != 0 && windows.UTF16PtrToString(pointerAt[uint16](lparam)) == "ImmersiveColorSet" {
			refreshMenuTheme()
		}
	case wmDPIChanged:
		t.setIcon()
		return 0
	case wmEndSession:
		if wparam != 0 {
			t.app.EndSession()
			t.remove()
		}
		return 0
	case wmClose:
		procDestroyWindow.Call(uintptr(hwnd))
		return 0
	case wmDestroy:
		t.remove()
		procPostQuitMessage.Call(0)
		return 0
	default:
		if message == t.taskbarCreated && message != 0 {
			// Explorer restarted, and the icon went with it.
			if !t.hidden {
				t.addAgain()
			}
			return 0
		}
	}
	r, _, _ := procDefWindowProcW.Call(uintptr(hwnd), uintptr(message), wparam, lparam)
	return r
}

// The icon.

// data is the icon's NOTIFYICONDATA, with nothing to change yet.
func (t *trayIcon) data() *notifyIconData {
	nid := &notifyIconData{wnd: t.hwnd, id: iconID}
	nid.size = uint32(unsafe.Sizeof(*nid))
	return nid
}

// add puts the icon in the notification area.
func (t *trayIcon) add() error {
	nid := t.data()
	// With version 4 the tooltip shows only with nifShowTip.
	nid.flags = nifMessage | nifIcon | nifTip | nifShowTip
	nid.callbackMessage = trayMessage
	nid.icon = t.newIcon()
	copy(nid.tip[:len(nid.tip)-1], windows.StringToUTF16("Ollama"))
	err := shellNotifyIcon(nimAdd, nid)
	t.keepIcon(nid.icon)
	if err != nil {
		return err
	}
	nid.version = notifyIconVersion4
	return shellNotifyIcon(nimSetVersion, nid)
}

func (t *trayIcon) addAgain() {
	if err := t.add(); err != nil {
		slog.Warn("failed to add the tray icon again", "error", err)
	}
}

func (t *trayIcon) remove() {
	shellNotifyIcon(nimDelete, t.data())
}

// setIcon shows the icon again as it is now: at the tray's DPI, and marked
// when an update is ready.
func (t *trayIcon) setIcon() {
	nid := t.data()
	nid.flags = nifIcon
	if nid.icon = t.newIcon(); nid.icon == 0 {
		return
	}
	if err := shellNotifyIcon(nimModify, nid); err != nil {
		slog.Debug("failed to change the tray icon", "error", err)
	}
	t.keepIcon(nid.icon)
}

// newIcon makes the icon to show, at the size of a small icon at the
// tray's DPI, or returns 0.
func (t *trayIcon) newIcon() windows.Handle {
	name := "tray.ico"
	if t.updateState() != ui.UpdateNone {
		name = "tray_upgrade.ico"
	}
	icon, err := newIcon(name, t.metric(smCxSmIcon))
	if err != nil {
		slog.Warn("failed to load the tray icon", "error", err)
	}
	return icon
}

// keepIcon keeps the icon now showing, and destroys the one before, which
// the notification area no longer shows.
func (t *trayIcon) keepIcon(icon windows.Handle) {
	if icon == 0 {
		return
	}
	if t.icon != 0 {
		procDestroyIcon.Call(uintptr(t.icon))
	}
	t.icon = icon
}

// metric is a system metric, such as an icon size, at the tray's DPI.
func (t *trayIcon) metric(index uintptr) int {
	dpi, _, _ := procGetDpiForWindow.Call(uintptr(t.hwnd))
	if dpi == 0 {
		dpi = 96
	}
	v, _, _ := procGetSystemMetricsForDpi.Call(index, dpi)
	return int(v)
}

// Restore the regular icon when an invalid offer is withdrawn. Retrying
// after a cancelled or failed installation should not show a new balloon.
func (t *trayIcon) announceUpdate() {
	update := t.update.Load()
	if progress := t.updateProgress(); progress != t.hidden {
		t.hidden = progress
		if progress {
			t.remove()
			return
		}
		t.addAgain()
	}
	if update == nil || update.state == ui.UpdateNone {
		t.notified = false
		t.setIcon()
		return
	}
	if update.state != ui.UpdateReady || t.notified {
		return
	}
	t.notified, t.clicked = true, nil
	t.setIcon()

	nid := t.data()
	nid.flags = nifInfo
	nid.infoFlags = niifUser | niifRespectQuietTime
	if t.balloonIcon == 0 {
		t.balloonIcon, _ = newIcon("tray_upgrade.ico", t.metric(smCxIcon))
	}
	if t.balloonIcon != 0 {
		nid.balloonIcon = t.balloonIcon
		nid.infoFlags |= niifLargeIcon
	}
	message := "A new version of Ollama is ready to install"
	if update.version != "" {
		message = fmt.Sprintf("Ollama version %s is ready to install", update.version)
	}
	setText(nid.infoTitle[:], "Update available")
	setText(nid.info[:], message)
	if err := shellNotifyIcon(nimModify, nid); err != nil {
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
	if r, _, err := procShellNotifyIconW.Call(message, uintptr(unsafe.Pointer(nid))); r == 0 {
		return fmt.Errorf("Shell_NotifyIcon(%d): %w", message, err)
	}
	return nil
}

// appIcon returns the app's icon at size pixels, or 0. Destroy it with
// DestroyIcon.
func appIcon(size int) windows.Handle {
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
	h, _, err := procCreateIconFromResourceEx.Call(uintptr(unsafe.Pointer(&image[0])), uintptr(len(image)), 1, 0x00030000, uintptr(size), uintptr(size), 0)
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

func menuItems(state ui.UpdateState) []menuItem {
	items := []menuItem{{openID, "Open Ollama"}, {settingsID, "Settings"}, {}}
	if state == ui.UpdateReady {
		items = append(items, menuItem{updateID, "Restart to update"})
	}
	return append(items, menuItem{logsID, "View logs"}, menuItem{}, menuItem{quitID, "Quit Ollama"})
}

// showMenu shows the menu at x, y and does what's chosen.
func (t *trayIcon) showMenu(x, y int32) {
	menu, _, _ := procCreatePopupMenu.Call()
	if menu == 0 {
		return
	}
	defer procDestroyMenu.Call(menu)
	for _, item := range menuItems(t.updateState()) {
		if item.id == 0 {
			procAppendMenuW.Call(menu, mfSeparator, 0, 0)
			continue
		}
		title, _ := windows.UTF16PtrFromString(item.title)
		procAppendMenuW.Call(menu, mfString, uintptr(item.id), uintptr(unsafe.Pointer(title)))
	}
	// What clicking the icon does, drawn bold.
	procSetMenuDefaultItem.Call(menu, openID, 0)

	flags := uintptr(tpmRightButton | tpmReturnCmd | tpmNoNotify)
	if r, _, _ := procGetSystemMetrics.Call(smMenuDropAlignment); r != 0 {
		flags |= tpmRightAlign
	}
	// Remember which window was in front before the menu takes focus.
	reopen := windowForUpdate()
	// The menu closes when the person clicks elsewhere only if its window
	// is in front, and wmNull lets a second right-click open it again.
	procSetForegroundWindow.Call(uintptr(t.hwnd))
	id, _, _ := procTrackPopupMenuEx.Call(menu, flags, uintptr(x), uintptr(y), uintptr(t.hwnd), 0)
	procPostMessageW.Call(uintptr(t.hwnd), wmNull, 0, 0)

	switch id {
	case openID:
		t.app.UIRun("/")
	case settingsID:
		t.app.UIRun("/settings")
	case updateID:
		t.app.DoUpdate(reopen)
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
	class, _ := windows.UTF16PtrFromString(trayClassName)
	hwnd, _, _ := procFindWindowW.Call(uintptr(unsafe.Pointer(class)), 0)
	if hwnd != 0 {
		// Let it bring its window to the front, as this instance could.
		var pid uint32
		if _, err := windows.GetWindowThreadProcessId(windows.HWND(hwnd), &pid); err == nil {
			procAllowSetForegroundWindow.Call(uintptr(pid))
		}
	}
	return hwnd
}

// sendToExistingInstance sends an ollama:// URL to the running app,
// and reports whether there was one to take it.
func sendToExistingInstance(url string) bool {
	hwnd := findExistingInstance()
	if hwnd == 0 || url == "" {
		return false
	}
	data := []byte(url)
	cds := copyData{kind: urlSchemeData, size: uint32(len(data)), data: &data[0]}
	if r, _, err := procSendMessageW.Call(hwnd, wmCopyData, 0, uintptr(unsafe.Pointer(&cds))); r == 0 {
		slog.Error("failed to send the URL to the running app", "error", err)
		return false
	}
	return true
}

// focusExistingInstance reports whether the app is running already,
// and if focus is set, asks it to show its window.
func focusExistingInstance(focus bool) bool {
	hwnd := findExistingInstance()
	if hwnd == 0 {
		return false
	}
	if !focus {
		slog.Info("existing instance found, not focusing due to startHidden")
		return true
	}
	if r, _, err := procSendMessageW.Call(hwnd, focusMessage, 0, 0); r == 0 {
		slog.Error("failed to send focus message to existing instance", "error", err)
		return false
	}
	slog.Info("sent focus request to existing instance")
	return true
}
