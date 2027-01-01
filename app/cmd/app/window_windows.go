//go:build windows

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"

	"github.com/ollama/ollama/app/dialog"
	"github.com/ollama/ollama/app/ui"
)

// On Windows the window is a Win32 window holding a WebView2, which shows the
// page (page_windows.go).
//
// Win32 windows and WebView2 belong to the thread that made them, and the
// tray already runs the main thread's message loop. So the window gets a
// thread of its own: a goroutine locked to its OS thread, in a COM
// single-threaded apartment, with its own message loop. Everything else
// hands it work with onUI.
//
// The frame is the system's, with its title bar the page's color, so the
// two read as one surface on Windows 11.

const (
	// The window's client size, in 96 DPI pixels.
	defaultWindowWidth  = 1200
	defaultWindowHeight = 820
	minWindowWidth      = 720
	minWindowHeight     = 520

	windowClassName = "OllamaWindow"
)

// The page's colors, from index.css, as COLORREFs (0x00bbggrr).
const (
	pageLight, pageDark   = 0xffffff, 0x161616 // --color-page
	inkLight, inkDark     = 0x0a0a0a, 0xf5f5f5 // --color-ink
	mutedLight, mutedDark = 0x737373, 0x929292 // --color-subtle
)

// openUI shows the window at one of the app's paths, such as /settings, or
// as it is with "/".
func openUI(p string) {
	if t := app.tray.Load(); t != nil && t.updateProgress() {
		return
	}
	if !appUpdater.WindowOpening() {
		return
	}
	show(p)
	onUI(true, func(w *pageWindow) { w.show() })
}

// look is light or dark, or empty for Windows' own.
var look atomic.Value

// setAppearance has the window light or dark, or with "", as Windows is.
func setAppearance(l string) {
	look.Store(l)
	onUI(false, func(w *pageWindow) { w.applyTheme() })
}

func openAppsUI() {
	openUI("/connect")
}

// terminateUI closes the window and its page for good, as the app quits.
func terminateUI() {
	onUI(false, func(w *pageWindow) { w.destroy() })
	thread.mu.Lock()
	thread.closed = true
	thread.mu.Unlock()
}

// sendToPage sends the page an event. Events from before the page is
// listening are dropped: the page asks for what it needs when it loads.
func sendToPage(event json.RawMessage) {
	if thread.ready.Load() {
		message := `{"event":` + string(event) + `}`
		onUI(false, func(w *pageWindow) { w.post(message) })
	}
}

type restartWindow struct {
	Page      string
	Normal    windows.Rect
	Maximized bool
}

const trayForegroundGrace = 5 * time.Second

func isTrayShellClass(class string) bool {
	switch class {
	case "Shell_TrayWnd",
		"Shell_SecondaryTrayWnd",
		"NotifyIconOverflowWindow",
		"TopLevelWindowForOverflowXamlIsland",
		"Windows.UI.Core.CoreWindow",
		"TrayNotifyWnd",
		trayClassName:
		return true
	default:
		return false
	}
}

func windowClassNameOf(hwnd windows.HWND) string {
	if hwnd == 0 {
		return ""
	}
	var buf [256]uint16
	n, _, _ := procGetClassNameW.Call(uintptr(hwnd), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	if n == 0 {
		return ""
	}
	return windows.UTF16ToString(buf[:n])
}

func shouldRestoreForeground(
	hwnd, front windows.HWND,
	allowTray, wasForeground bool,
	deactivatedAt, now time.Time,
	frontClass func(windows.HWND) string,
) bool {
	if hwnd == 0 {
		return false
	}
	if front == hwnd {
		return true
	}
	if !allowTray || !wasForeground || front == 0 {
		return false
	}
	if !deactivatedAt.IsZero() && now.Sub(deactivatedAt) > trayForegroundGrace {
		return false
	}
	return isTrayShellClass(frontClass(front))
}

func foregroundWindow(allowTray bool) (windows.HWND, string) {
	thread.mu.Lock()
	hwnd, reopen := thread.hwnd, thread.reopen
	wasForeground, deactivatedAt := thread.wasForeground, thread.deactivatedAt
	thread.mu.Unlock()
	front, _, _ := procGetForegroundWindow.Call()
	if !shouldRestoreForeground(hwnd, windows.HWND(front), allowTray, wasForeground, deactivatedAt, time.Now(), windowClassNameOf) {
		return 0, ""
	}
	if iconic, _, _ := procIsIconic.Call(uintptr(hwnd)); iconic != 0 || !windows.IsWindowVisible(hwnd) {
		return 0, ""
	}
	if reopen == "" {
		reopen = "new"
	}
	return hwnd, reopen
}

func windowForUpdate() string {
	hwnd, view := foregroundWindow(true)
	if hwnd == 0 {
		return ""
	}
	state := restartWindow{Page: view}
	defer useRealPixels()()
	p := windowPlacement{}
	p.length = uint32(unsafe.Sizeof(p))
	if ok, _, _ := procGetWindowPlacement.Call(uintptr(hwnd), uintptr(unsafe.Pointer(&p))); ok != 0 {
		state.Normal, state.Maximized = p.normal, p.show == windows.SW_SHOWMAXIMIZED
	}
	data, _ := json.Marshal(state)
	return string(data)
}

// Called before the window thread starts. Apply the placement only on the
// first show so the window doesn't flash or jump when reopened later.
func restoreWindow(reopen string) {
	var state restartWindow
	if json.Unmarshal([]byte(reopen), &state) != nil {
		return
	}
	page.Show(state.Page)
	r := state.Normal
	if r.Right > r.Left && r.Bottom > r.Top {
		p := &windowPlacement{normal: r, show: windows.SW_SHOWNORMAL}
		p.length = uint32(unsafe.Sizeof(*p))
		if state.Maximized {
			p.show = windows.SW_SHOWMAXIMIZED
		}
		thread.placement = p
	}
}

// notify shows a notification about a chat, from the tray, unless the person
// is looking at the window.
func notify(n ui.Notice) {
	if hwnd, _ := foregroundWindow(false); hwnd != 0 {
		return
	}
	if t := app.tray.Load(); t != nil {
		t.Notify(n.Title, n.Body, func() {
			openUI("/c/" + n.Chat)
			onUI(false, func(w *pageWindow) { w.raise() })
		})
	}
}

// powerRequest is what keepAwake asks Windows with, which shows its reason in
// powercfg /requests.
var powerRequest = sync.OnceValue(func() uintptr {
	// REASON_CONTEXT, with a plain string.
	reason := struct {
		version, flags uint32
		text           *uint16
		_              [2]uintptr
	}{flags: 1, text: windows.StringToUTF16Ptr("Ollama is working")}
	h, _, _ := procPowerCreateRequest.Call(uintptr(unsafe.Pointer(&reason)))
	return h
})

// keepAwake keeps the computer from going to sleep by itself while a chat
// works, with the window open or not.
func keepAwake(on bool) {
	const systemRequired = 1
	proc := procPowerClearRequest
	if on {
		proc = procPowerSetRequest
	}
	if ok, _, err := proc.Call(powerRequest(), systemRequired); ok == 0 {
		slog.Debug("couldn't change whether the computer sleeps", "on", on, "error", err)
	}
}

func init() { dialog.OnWindow = ask }

// ask shows a dialog that belongs to the window, one at a time, and waits
// for it. The page goes on meanwhile.
func ask(show func(windows.HWND)) {
	done := make(chan struct{})
	if onUI(true, func(w *pageWindow) {
		defer close(done)
		if !w.asking {
			w.asking = true
			defer func() { w.asking = false }()
			show(w.hwnd)
		}
	}) {
		<-done
	}
}

// The window's thread.

var thread struct {
	mu            sync.Mutex
	running       bool
	closed        bool         // the app is quitting, so the window isn't made again
	hwnd          windows.HWND // the window, once there is one
	reopen        string       // the page to return to after an update
	wasForeground bool         // true while foreground, or briefly after switching to taskbar/tray
	deactivatedAt time.Time
	placement     *windowPlacement
	work          []func(*pageWindow)

	// ready is set once the page is listening for messages: when it sends
	// its first one after a navigation starts.
	ready atomic.Bool
}

// onUI runs f on the window's thread, after the work handed to it before.
// If the thread isn't running, start starts it; otherwise f is dropped, and
// it returns false.
//
// Each call posts wmRun, and the window runs all the work waiting, so a
// wmRun that finds none left does nothing.
func onUI(start bool, f func(*pageWindow)) bool {
	thread.mu.Lock()
	defer thread.mu.Unlock()
	if thread.closed || (!thread.running && !start) {
		return false
	}
	if !thread.running {
		thread.running = true
		go runUI()
	}
	thread.work = append(thread.work, f)
	if thread.hwnd != 0 {
		procPostMessageW.Call(uintptr(thread.hwnd), wmRun, 0, 0)
	}
	return true
}

// nextWork takes the oldest work waiting, or returns nil. Work is taken one
// at a time, so work that runs a modal loop, such as a message box, doesn't
// reorder the rest.
func nextWork() func(*pageWindow) {
	thread.mu.Lock()
	defer thread.mu.Unlock()
	if len(thread.work) == 0 {
		return nil
	}
	f := thread.work[0]
	thread.work[0] = nil
	thread.work = thread.work[1:]
	return f
}

// runUI makes the window and runs its thread's message loop until the
// window is destroyed. The thread stays locked: it ends with the goroutine.
func runUI() {
	runtime.LockOSThread()
	defer func() {
		thread.mu.Lock()
		thread.running, thread.hwnd, thread.work = false, 0, nil
		thread.wasForeground, thread.deactivatedAt = false, time.Time{}
		thread.mu.Unlock()
		thread.ready.Store(false)
	}()

	if err := windows.CoInitializeEx(0, windows.COINIT_APARTMENTTHREADED); err != nil && !errors.Is(err, syscall.Errno(windows.S_FALSE)) {
		slog.Error("failed to start COM for the window", "error", err)
		return
	}
	defer windows.CoUninitialize()

	// The window scales itself for each monitor. Only this thread's windows
	// change; the tray's thread does the same for its own.
	procSetThreadDpiAwarenessContext.Call(dpiAwarenessPerMonitorV2)

	w, err := newPageWindow()
	if err != nil {
		slog.Error("failed to open the window", "error", err)
		return
	}

	// Run the work handed over before the window existed.
	thread.mu.Lock()
	thread.hwnd = w.hwnd
	thread.mu.Unlock()
	procPostMessageW.Call(uintptr(w.hwnd), wmRun, 0, 0)

	w.startWebView()

	runMessageLoop()
}

// The window.

// pageWindow is the window and its WebView2. Only its thread touches it.
type pageWindow struct {
	hwnd windows.HWND

	env        unsafe.Pointer // ICoreWebView2Environment
	controller unsafe.Pointer // ICoreWebView2Controller
	webview    unsafe.Pointer // ICoreWebView2

	// loaded is set once the page has loaded, or has taken too long to.
	loaded    bool
	wantsShow bool
	updating  bool
	// failed is set when WebView2 couldn't start.
	failed bool
	closed bool
	dark   bool
	active bool
	// incognito is set while the page shows an incognito chat, whose black
	// frame the title bar joins.
	incognito bool
	// asking is set while a dialog shows.
	asking bool

	savedWidth, savedHeight int
}

// window is the window, for the window procedure, on the window's thread.
var window *pageWindow

func newPageWindow() (*pageWindow, error) {
	class, _ := windows.UTF16PtrFromString(windowClassName)
	title, _ := windows.UTF16PtrFromString("Ollama")
	instance, _, _ := procGetModuleHandleW.Call(0)
	cursor, _, _ := procLoadCursorW.Call(0, idcArrow)
	wc := wndClassEx{
		wndProc:   windows.NewCallback(wndProc),
		instance:  windows.Handle(instance),
		cursor:    windows.Handle(cursor),
		className: class,
	}
	wc.size = uint32(unsafe.Sizeof(wc))
	// The class is still there if the window's thread started before.
	if r, _, err := procRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc))); r == 0 && err != windows.ERROR_CLASS_ALREADY_EXISTS {
		return nil, fmt.Errorf("RegisterClassEx: %w", err)
	}

	w := &pageWindow{}
	window = w
	hwnd, _, err := procCreateWindowExW.Call(
		0,
		uintptr(unsafe.Pointer(class)),
		uintptr(unsafe.Pointer(title)),
		wsOverlappedWindow,
		cwUseDefault, cwUseDefault, cwUseDefault, cwUseDefault,
		0, 0, instance, 0,
	)
	if hwnd == 0 {
		return nil, fmt.Errorf("CreateWindowEx: %w", err)
	}
	w.hwnd = windows.HWND(hwnd)

	w.setAttribute(dwmwaWindowCornerPreference, dwmwcpRound)
	w.applyTheme()
	w.setIcons()
	w.place()

	// Show the window even if the page is slow to load.
	procSetTimer.Call(hwnd, loadTimer, 3000, 0)
	return w, nil
}

// place sizes the window as it was last, and centers it on its monitor.
func (w *pageWindow) place() {
	width, height := defaultWindowWidth, defaultWindowHeight
	if appStore != nil {
		if sw, sh, err := appStore.WindowSize(); err != nil {
			slog.Warn("failed to restore the window size", "error", err)
		} else if sw > 0 && sh > 0 {
			width, height = max(sw, minWindowWidth), max(sh, minWindowHeight)
		}
	}

	monitor, _, _ := procMonitorFromWindow.Call(uintptr(w.hwnd), monitorDefaultToPrimary)
	info := monitorInfo{}
	info.size = uint32(unsafe.Sizeof(info))
	if r, _, _ := procGetMonitorInfoW.Call(monitor, uintptr(unsafe.Pointer(&info))); r == 0 {
		return
	}
	dpi := w.dpi()
	frame := frameSize(scale(width, dpi), scale(height, dpi), dpi)
	work := info.work
	fw := min(frame.Right-frame.Left, work.Right-work.Left)
	fh := min(frame.Bottom-frame.Top, work.Bottom-work.Top)
	x := work.Left + (work.Right-work.Left-fw)/2
	y := work.Top + (work.Bottom-work.Top-fh)/2
	procSetWindowPos.Call(uintptr(w.hwnd), 0, uintptr(x), uintptr(y), uintptr(fw), uintptr(fh), swpNoZOrder|swpNoActivate)
}

// frameSize is the window's size for a client area of width by height
// pixels.
func frameSize(width, height int32, dpi uint32) windows.Rect {
	r := windows.Rect{Right: width, Bottom: height}
	procAdjustWindowRectExForDpi.Call(uintptr(unsafe.Pointer(&r)), wsOverlappedWindow, 0, 0, uintptr(dpi))
	return r
}

// dpi is the window's DPI.
func (w *pageWindow) dpi() uint32 {
	if dpi, _, _ := procGetDpiForWindow.Call(uintptr(w.hwnd)); dpi > 0 {
		return uint32(dpi)
	}
	return 96
}

// scale converts 96 DPI pixels to pixels at dpi.
func scale(v int, dpi uint32) int32 {
	return int32((v*int(dpi) + 48) / 96)
}

// unscale converts pixels at dpi to 96 DPI pixels.
func unscale(v int32, dpi uint32) int {
	return (int(v)*96 + int(dpi)/2) / int(dpi)
}

// setIcons gives the window the app's icon, drawn for its DPI.
func (w *pageWindow) setIcons() {
	dpi := uintptr(w.dpi())
	for _, icon := range []struct{ kind, metric uintptr }{{iconSmall, smCxSmIcon}, {iconBig, smCxIcon}} {
		size, _, _ := procGetSystemMetricsForDpi.Call(icon.metric, dpi)
		h := appIcon(int(size))
		if h == 0 {
			continue
		}
		if old, _, _ := procSendMessageW.Call(uintptr(w.hwnd), wmSetIcon, icon.kind, uintptr(h)); old != 0 {
			procDestroyIcon.Call(old)
		}
	}
}

// show brings the window forward once the page has loaded, so it never
// flashes blank.
func (w *pageWindow) show() {
	if w.updating {
		return
	}
	w.wantsShow = true
	if w.failed {
		// Try again: the person may have installed WebView2 since.
		w.failed = false
		w.startWebView()
		return
	}
	if !w.loaded || w.closed {
		return
	}
	hwnd := uintptr(w.hwnd)
	if p := thread.placement; p != nil {
		thread.placement = nil
		procSetWindowPlacement.Call(hwnd, uintptr(unsafe.Pointer(p)))
	}
	if r, _, _ := procIsIconic.Call(hwnd); r != 0 {
		procShowWindow.Call(hwnd, swRestore)
	} else {
		procShowWindow.Call(hwnd, swShow)
	}
	procSetForegroundWindow.Call(hwnd)
	w.setWebViewVisible(true)
	w.focus()
}

// raise puts the window above the others. A click on a notification is
// Windows' own, so it doesn't let the app come forward as show does.
func (w *pageWindow) raise() {
	for _, after := range []uintptr{hwndTopmost, hwndNoTopmost} {
		procSetWindowPos.Call(uintptr(w.hwnd), after, 0, 0, 0, 0, swpNoSize|swpNoMove|swpNoActivate)
	}
}

// pageLoaded shows the window, if it was asked to, once the page has
// loaded or taken too long to.
func (w *pageWindow) pageLoaded() {
	w.loaded = true
	if w.wantsShow && !windows.IsWindowVisible(w.hwnd) {
		w.show()
	}
}

// Hide immediately but keep the page until the helper verifies Setup. Only
// failed preparation returns here, with the same chat and window placement.
func (w *pageWindow) setUpdating(updating bool) {
	if w.closed || w.updating == updating {
		return
	}
	w.updating = updating
	if !w.wantsShow || !w.loaded {
		return
	}
	if updating {
		procShowWindow.Call(uintptr(w.hwnd), swHide)
		w.setWebViewVisible(false)
		return
	}
	// Don't take focus from the error dialog or restore a minimized window.
	const swShowNA = 8
	procShowWindow.Call(uintptr(w.hwnd), swShowNA)
	iconic, _, _ := procIsIconic.Call(uintptr(w.hwnd))
	w.setWebViewVisible(iconic == 0)
}

func (w *pageWindow) hide() {
	w.wantsShow = false
	thread.mu.Lock()
	thread.wasForeground, thread.deactivatedAt = false, time.Time{}
	thread.mu.Unlock()
	if w.closed {
		return
	}
	w.saveSize()
	procShowWindow.Call(uintptr(w.hwnd), swHide)
	w.setWebViewVisible(false)
}

// destroy closes the window and its WebView2, and ends the thread.
func (w *pageWindow) destroy() {
	if w.closed {
		return
	}
	w.saveSize()
	w.closed = true
	w.closeWebView()
	procDestroyWindow.Call(uintptr(w.hwnd))
}

// saveSize keeps the window's size for next time.
func (w *pageWindow) saveSize() {
	if appStore == nil || w.closed {
		return
	}
	hwnd := uintptr(w.hwnd)
	if r, _, _ := procIsIconic.Call(hwnd); r != 0 {
		return
	}
	if r, _, _ := procIsZoomed.Call(hwnd); r != 0 {
		return
	}
	var r windows.Rect
	if ok, _, _ := procGetClientRect.Call(hwnd, uintptr(unsafe.Pointer(&r))); ok == 0 {
		return
	}
	dpi := w.dpi()
	width, height := unscale(r.Right-r.Left, dpi), unscale(r.Bottom-r.Top, dpi)
	if width < minWindowWidth || height < minWindowHeight || (width == w.savedWidth && height == w.savedHeight) {
		return
	}
	w.savedWidth, w.savedHeight = width, height
	go func() {
		if err := appStore.SetWindowSize(width, height); err != nil {
			slog.Warn("failed to save the window size", "error", err)
		}
	}()
}

// applyTheme matches the frame, the page and its background to light or dark
// mode: the system's, unless the person chose. The title bar takes the page's color, so the two are
// one surface; Windows 10 ignores the attributes it doesn't know.
func (w *pageWindow) applyTheme() {
	w.dark = darkMode()
	dark, caption := uint32(0), uint32(pageLight)
	if w.dark {
		dark, caption = 1, pageDark
	}
	// The page's color, opaque, as the bytes A, R, G and B.
	background := caption<<8 | 0xff
	if w.incognito {
		dark, caption = 1, 0
	}
	w.setAttribute(dwmwaUseImmersiveDarkMode, dark)
	if err := w.setAttribute(dwmwaCaptionColor, caption); err != nil {
		// Windows 10 goes light or dark, but draws the title bar again only as
		// the window becomes active or not.
		active := uintptr(0)
		if w.active {
			active = 1
		}
		procSendMessageW.Call(uintptr(w.hwnd), wmNCActivate, 1-active, 0)
		procSendMessageW.Call(uintptr(w.hwnd), wmNCActivate, active, 0)
	}
	w.setCaptionText()

	if w.controller == nil {
		return
	}
	if c2 := comQuery(w.controller, iidController2); c2 != nil {
		if hr := comCall(c2, controller2PutDefaultBackgroundColor, uintptr(background)); hr < 0 {
			slog.Debug("failed to set the page's background", "error", hresultError(hr))
		}
		comRelease(c2)
	}
	if w.webview == nil {
		return
	}
	if wv13 := comQuery(w.webview, iidWebView13); wv13 != nil {
		if profile := comObject(wv13, webview13GetProfile); profile != nil {
			l, _ := look.Load().(string)
			comCall(profile, profilePutPreferredColorScheme, map[string]uintptr{"light": 1, "dark": 2}[l])
			comRelease(profile)
		}
		comRelease(wv13)
	}
}

// setCaptionText colors the title, dimmed while the window is inactive.
func (w *pageWindow) setCaptionText() {
	text := uint32(inkLight)
	switch {
	case (w.dark || w.incognito) && w.active:
		text = inkDark
	case w.dark || w.incognito:
		text = mutedDark
	case !w.active:
		text = mutedLight
	}
	w.setAttribute(dwmwaTextColor, text)
}

// setAttribute sets one of DWM's window attributes, which fails where Windows
// doesn't have it.
func (w *pageWindow) setAttribute(attribute, value uint32) error {
	return windows.DwmSetWindowAttribute(w.hwnd, attribute, unsafe.Pointer(&value), 4)
}

// darkMode reports whether the window is in dark mode: as the person chose, or
// as apps are.
func darkMode() bool {
	if l, _ := look.Load().(string); l != "" {
		return l == "dark"
	}
	k, err := registry.OpenKey(registry.CURRENT_USER, `Software\Microsoft\Windows\CurrentVersion\Themes\Personalize`, registry.QUERY_VALUE)
	if err != nil {
		return false
	}
	defer k.Close()
	v, _, err := k.GetIntegerValue("AppsUseLightTheme")
	return err == nil && v == 0
}

func wndProc(hwnd windows.HWND, message uint32, wparam, lparam uintptr) uintptr {
	w := window
	if w == nil {
		r, _, _ := procDefWindowProcW.Call(uintptr(hwnd), uintptr(message), wparam, lparam)
		return r
	}
	// Messages such as WM_GETMINMAXINFO come before CreateWindowEx returns.
	w.hwnd = hwnd

	switch message {
	case wmRun:
		for f := nextWork(); f != nil; f = nextWork() {
			runSafely("window work", func() { f(w) })
		}
		return 0
	case wmSize:
		if wparam == sizeMinimized {
			thread.mu.Lock()
			thread.wasForeground, thread.deactivatedAt = false, time.Time{}
			thread.mu.Unlock()
			w.setWebViewVisible(false)
		} else {
			w.resize()
			if windows.IsWindowVisible(hwnd) {
				w.setWebViewVisible(true)
			}
		}
		return 0
	case wmMove:
		if w.controller != nil {
			comCall(w.controller, controllerNotifyParentWindowPositionChanged)
		}
	case wmActivate:
		w.active = wparam&0xffff != waInactive
		w.setCaptionText()
		// Keys go to the page. DefWindowProc would focus the window
		// itself instead.
		if w.active {
			thread.mu.Lock()
			thread.wasForeground = true
			thread.deactivatedAt = time.Time{}
			thread.mu.Unlock()
			w.focus()
			return 0
		}
		other := windows.HWND(lparam)
		if other == 0 {
			front, _, _ := procGetForegroundWindow.Call()
			other = windows.HWND(front)
		}
		// Clicking the tray icon or update notification briefly activates a
		// shell window before the tray menu or balloon handler runs.
		keep := other == hwnd || isTrayShellClass(windowClassNameOf(other))
		thread.mu.Lock()
		if keep && thread.wasForeground {
			if thread.deactivatedAt.IsZero() {
				thread.deactivatedAt = time.Now()
			}
		} else {
			thread.wasForeground = false
			thread.deactivatedAt = time.Time{}
		}
		thread.mu.Unlock()
	case wmSetFocus:
		w.focus()
		return 0
	case wmGetMinMaxInfo:
		dpi := w.dpi()
		frame := frameSize(scale(minWindowWidth, dpi), scale(minWindowHeight, dpi), dpi)
		info := pointerAt[minMaxInfo](lparam)
		info.minTrackSize = point{X: frame.Right - frame.Left, Y: frame.Bottom - frame.Top}
		return 0
	case wmDPIChanged:
		r := pointerAt[windows.Rect](lparam)
		procSetWindowPos.Call(uintptr(hwnd), 0, uintptr(r.Left), uintptr(r.Top), uintptr(r.Right-r.Left), uintptr(r.Bottom-r.Top), swpNoZOrder|swpNoActivate)
		w.setIcons()
		return 0
	case wmSettingChange:
		if lparam != 0 && windows.UTF16PtrToString(pointerAt[uint16](lparam)) == "ImmersiveColorSet" {
			w.applyTheme()
		}
	case wmExitSizeMove:
		w.saveSize()
	case wmTimer:
		if wparam == loadTimer {
			procKillTimer.Call(uintptr(hwnd), loadTimer)
			w.pageLoaded()
			return 0
		}
	case wmClose:
		// Closing the window keeps the page, so opening it again is
		// instant.
		w.hide()
		return 0
	case wmDestroy:
		procPostQuitMessage.Call(0)
		return 0
	}
	r, _, _ := procDefWindowProcW.Call(uintptr(hwnd), uintptr(message), wparam, lparam)
	return r
}
