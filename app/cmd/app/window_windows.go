//go:build windows

package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"mime"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"github.com/wailsapp/go-webview2/pkg/combridge"
	"github.com/wailsapp/go-webview2/pkg/edge"
	"github.com/wailsapp/go-webview2/webviewloader"
	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"

	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/wintray"
)

// On Windows the window is a Win32 window holding a WebView2. The page is
// served from the binary under a made-up https origin, answered in
// WebResourceRequested, so it needs no port and can't reach anything else.
// The page posts {id, op, args} with window.chrome.webview.postMessage; Go
// answers with PostWebMessageAsJson of {id, result} or {id, error}, and sends
// events as {event}.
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
	pageHost = "app.ollama.localhost"
	pageURL  = "https://" + pageHost + "/"
	devURL   = "http://localhost:5173/"

	// pagePolicy is the page's Content-Security-Policy, as on macOS. Account
	// pictures are on ollama.com.
	pagePolicy = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; " +
		"img-src 'self' data: https://ollama.com; font-src 'self' data:; connect-src 'self'; " +
		"base-uri 'none'; form-action 'none'; frame-ancestors 'none'"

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

// pageFiles are the page's built files.
var pageFiles = ui.Page()

// openUI shows the window at one of the app's paths, such as /settings.
func openUI(p string) {
	if page != nil {
		page.Show(show(p))
	}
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

// desktopApps is nil: Claude Desktop and ChatGPT aren't connected on Windows.
func desktopApps() ui.Apps { return nil }

// notify shows a notification about a chat, from the tray, unless the person
// is looking at the window.
func notify(n ui.Notice) {
	thread.mu.Lock()
	hwnd := thread.hwnd
	thread.mu.Unlock()
	if front, _, _ := procGetForegroundWindow.Call(); hwnd != 0 && front == uintptr(hwnd) {
		return
	}
	if t := app.tray.Load(); t != nil {
		t.Notify(n.Title, n.Body, func() { openUI("/c/" + n.Chat) })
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

// installUpdate installs the downloaded update as the tray's menu does, on
// the tray's thread.
func installUpdate() {
	if t := app.tray.Load(); t != nil {
		t.Install()
		return
	}
	app.DoUpdate()
}

// The window's thread.

var thread struct {
	mu      sync.Mutex
	running bool
	closed  bool         // the app is quitting, so the window isn't made again
	hwnd    windows.HWND // the window, once there is one
	work    []func(*pageWindow)

	// ready is set once the page is listening for messages: when it sends
	// its first one after a navigation starts.
	ready atomic.Bool
}

// onUI runs f on the window's thread, after the work handed to it before.
// If the thread isn't running, start starts it; otherwise f is dropped.
//
// Each call posts wmRun, and the window runs all the work waiting, so a
// wmRun that finds none left does nothing.
func onUI(start bool, f func(*pageWindow)) {
	thread.mu.Lock()
	defer thread.mu.Unlock()
	if thread.closed || (!thread.running && !start) {
		return
	}
	if !thread.running {
		thread.running = true
		go runUI()
	}
	thread.work = append(thread.work, f)
	if thread.hwnd != 0 {
		procPostMessageW.Call(uintptr(thread.hwnd), wmRun, 0, 0)
	}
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

	var m msg
	for {
		if r, _, _ := procGetMessageW.Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0); int32(r) <= 0 {
			return
		}
		procTranslateMessage.Call(uintptr(unsafe.Pointer(&m)))
		procDispatchMessageW.Call(uintptr(unsafe.Pointer(&m)))
	}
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
	// failed is set when WebView2 couldn't start.
	failed bool
	closed bool
	dark   bool
	active bool
	// incognito is set while the page shows an incognito chat, whose black
	// frame the title bar joins.
	incognito bool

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
		h := wintray.Icon(int(size))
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
	if r, _, _ := procIsIconic.Call(hwnd); r != 0 {
		procShowWindow.Call(hwnd, swRestore)
	} else {
		procShowWindow.Call(hwnd, swShow)
	}
	procSetForegroundWindow.Call(hwnd)
	w.setWebViewVisible(true)
	w.focus()
}

// pageLoaded shows the window, if it was asked to, once the page has
// loaded or taken too long to.
func (w *pageWindow) pageLoaded() {
	w.loaded = true
	if w.wantsShow && !windows.IsWindowVisible(w.hwnd) {
		w.show()
	}
}

func (w *pageWindow) hide() {
	w.wantsShow = false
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
	background := edge.COREWEBVIEW2_COLOR{A: 255, R: 0xff, G: 0xff, B: 0xff}
	if w.dark {
		dark, caption = 1, pageDark
		background = edge.COREWEBVIEW2_COLOR{A: 255, R: 0x16, G: 0x16, B: 0x16}
	}
	if w.incognito {
		dark, caption = 1, 0
	}
	w.setAttribute(dwmwaUseImmersiveDarkMode, dark)
	w.setAttribute(dwmwaCaptionColor, caption)
	w.setCaptionText()

	if w.controller == nil {
		return
	}
	if c2 := (*edge.ICoreWebView2Controller)(w.controller).GetICoreWebView2Controller2(); c2 != nil {
		if err := c2.PutDefaultBackgroundColor(background); err != nil {
			slog.Debug("failed to set the page's background", "error", err)
		}
		comRelease(unsafe.Pointer(c2))
	}
	if w.webview == nil {
		return
	}
	if wv13 := comQueryInterface(w.webview, iidICoreWebView2_13); wv13 != nil {
		var profile unsafe.Pointer
		if comCall(wv13, webview13GetProfile, uintptr(unsafe.Pointer(&profile))) >= 0 && profile != nil {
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

// setAttribute sets one of DWM's window attributes, quietly failing where
// Windows doesn't have it.
func (w *pageWindow) setAttribute(attribute, value uint32) {
	windows.DwmSetWindowAttribute(w.hwnd, attribute, unsafe.Pointer(&value), 4)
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
			(*edge.ICoreWebView2Controller)(w.controller).NotifyParentWindowPositionChanged()
		}
	case wmActivate:
		w.active = wparam&0xffff != waInactive
		w.setCaptionText()
		// Keys go to the page. DefWindowProc would focus the window
		// itself instead.
		if w.active {
			w.focus()
			return 0
		}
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

// The WebView2.

// startWebView makes the window's WebView2 and loads the page. Making it
// takes two steps, an environment and then a controller, each finished in a
// callback on this thread.
func (w *pageWindow) startWebView() {
	dir, err := os.UserConfigDir()
	if err != nil {
		dir = os.TempDir()
	}
	// The same folder the app's WebView2 used before, under %APPDATA%.
	name := "ollama app.exe"
	if exe, err := os.Executable(); err == nil {
		name = filepath.Base(exe)
	}
	err = webviewloader.CreateCoreWebView2EnvironmentWithOptions(w, webviewloader.WithUserDataFolder(filepath.Join(dir, name)))
	if err != nil {
		w.webViewFailed(err)
	}
}

// EnvironmentCompleted is called with the WebView2's environment, and makes
// its controller.
func (w *pageWindow) EnvironmentCompleted(hr webviewloader.HRESULT, env *webviewloader.ICoreWebView2Environment) webviewloader.HRESULT {
	runSafely("WebView2 environment", func() { w.environmentCreated(int32(hr), env) })
	return 0
}

func (w *pageWindow) environmentCreated(hr int32, env *webviewloader.ICoreWebView2Environment) {
	if w.closed {
		return
	}
	if hr < 0 || env == nil {
		w.webViewFailed(hresultError(hr))
		return
	}
	env.AddRef()
	w.env = unsafe.Pointer(env)

	h := combridge.New[controllerCompletedHandler](invokeFunc(w.controllerCreated))
	defer h.Close()
	if hr := comCall(w.env, envCreateCoreWebView2Controller, uintptr(w.hwnd), h.Ref()); hr < 0 {
		w.webViewFailed(hresultError(hr))
	}
}

func (w *pageWindow) controllerCreated(code uintptr, controller unsafe.Pointer) {
	if hr := int32(code); hr < 0 || controller == nil {
		w.webViewFailed(hresultError(hr))
		return
	}
	if w.closed {
		return
	}
	comAddRef(controller)
	w.controller = controller
	webview, err := (*edge.ICoreWebView2Controller)(controller).GetCoreWebView2()
	if err != nil || webview == nil {
		w.webViewFailed(fmt.Errorf("get_CoreWebView2: %w", err))
		return
	}
	w.webview = unsafe.Pointer(webview)

	inspectable := debug || devMode
	if settings, err := webview.GetSettings(); err != nil {
		slog.Warn("failed to read WebView2's settings", "error", err)
	} else {
		settings.PutAreDevToolsEnabled(inspectable)
		settings.PutIsStatusBarEnabled(false)
		settings.PutIsZoomControlEnabled(false)
		// No reload, find, print, back or forward keys, except to debug.
		if s := settings.GetICoreWebView2Settings3(); s != nil {
			s.PutAreBrowserAcceleratorKeysEnabled(inspectable)
			comRelease(unsafe.Pointer(s))
		}
		if s := settings.GetICoreWebView2Settings4(); s != nil {
			s.PutIsGeneralAutofillEnabled(false)
			s.PutIsPasswordAutosaveEnabled(false)
			comRelease(unsafe.Pointer(s))
		}
		if s := settings.GetICoreWebView2Settings6(); s != nil {
			s.PutIsSwipeNavigationEnabled(false)
			comRelease(unsafe.Pointer(s))
		}
		settings.Release()
	}

	addHandler(w.webview, webviewAddNavigationStarting, combridge.New[navigationStartingHandler](invokeFunc(w.navigationStarting)))
	addHandler(w.webview, webviewAddNavigationCompleted, combridge.New[navigationCompletedHandler](invokeFunc(w.navigationCompleted)))
	addHandler(w.webview, webviewAddProcessFailed, combridge.New[processFailedHandler](invokeFunc(w.processFailed)))
	addHandler(w.webview, webviewAddWebMessageReceived, combridge.New[webMessageReceivedHandler](invokeFunc(w.webMessageReceived)))
	addHandler(w.webview, webviewAddNewWindowRequested, combridge.New[newWindowRequestedHandler](invokeFunc(w.newWindowRequested)))
	addHandler(w.webview, webviewAddWebResourceRequested, combridge.New[webResourceRequestedHandler](invokeFunc(w.webResourceRequested)))
	if wv11 := comQueryInterface(w.webview, iidICoreWebView2_11); wv11 != nil {
		addHandler(wv11, webview11AddContextMenuRequested, combridge.New[contextMenuRequestedHandler](invokeFunc(w.contextMenuRequested)))
		comRelease(wv11)
	}

	start := devURL
	if !devMode {
		start = pageURL
		if err := webview.AddWebResourceRequestedFilter(pageURL+"*", edge.COREWEBVIEW2_WEB_RESOURCE_CONTEXT_ALL); err != nil {
			w.webViewFailed(fmt.Errorf("AddWebResourceRequestedFilter: %w", err))
			return
		}
	}

	w.applyTheme()
	w.resize()
	if err := webview.Navigate(start); err != nil {
		w.webViewFailed(fmt.Errorf("Navigate: %w", err))
	}
}

// webViewFailed is what happens when WebView2 can't start: the window can't
// show the page.
func (w *pageWindow) webViewFailed(err error) {
	slog.Error("failed to start WebView2", "error", err)
	w.closeWebView()
	w.failed = true
	if !w.wantsShow {
		return
	}
	w.wantsShow = false
	// Ask after the WebView2 callback this may be in returns.
	onUI(false, func(*pageWindow) {
		text, _ := windows.UTF16PtrFromString("Ollama needs the Microsoft Edge WebView2 Runtime to show its window, and it couldn't start.\n\nOpen the page to download it?")
		caption, _ := windows.UTF16PtrFromString("Ollama")
		if r, _ := windows.MessageBox(0, text, caption, mbOKCancel|mbIconWarning|mbSetForeground); r == idOK {
			go openInBrowser("https://developer.microsoft.com/microsoft-edge/webview2/")
		}
	})
}

// closeWebView closes the WebView2, keeping the window.
func (w *pageWindow) closeWebView() {
	thread.ready.Store(false)
	if w.controller != nil {
		comCall(w.controller, controllerClose)
	}
	for _, p := range []*unsafe.Pointer{&w.webview, &w.controller, &w.env} {
		if *p != nil {
			comRelease(*p)
			*p = nil
		}
	}
}

func (w *pageWindow) resize() {
	if w.controller == nil {
		return
	}
	var r windows.Rect
	if ok, _, _ := procGetClientRect.Call(uintptr(w.hwnd), uintptr(unsafe.Pointer(&r))); ok == 0 {
		return
	}
	putBounds(w.controller, r)
}

func (w *pageWindow) setWebViewVisible(visible bool) {
	if w.controller != nil {
		(*edge.ICoreWebView2Controller)(w.controller).PutIsVisible(visible)
	}
}

func (w *pageWindow) focus() {
	if w.controller != nil {
		(*edge.ICoreWebView2Controller)(w.controller).MoveFocus(edge.COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC)
	}
}

// post sends the page a message, a JSON object.
func (w *pageWindow) post(message string) {
	if w.webview == nil {
		return
	}
	p, err := windows.UTF16PtrFromString(message)
	if err != nil {
		slog.Error("failed to send the page a message", "error", err)
		return
	}
	if hr := comCall(w.webview, webviewPostWebMessageAsJSON, uintptr(unsafe.Pointer(p))); hr < 0 {
		slog.Debug("failed to send the page a message", "error", hresultError(hr))
	}
}

// reply answers the page's message id with a result or an error.
// scale sets how big the page is, if factor is given, and says what it is.
// The page keeps it between runs and sets it as it starts.
func (w *pageWindow) scale(factor float64) float64 {
	if w.controller == nil {
		return 1
	}
	c := (*edge.ICoreWebView2Controller)(w.controller)
	if factor > 0 {
		// At most 110%, as zoom.ts says.
		if err := c.PutZoomFactor(min(max(factor, 0.5), 1.1)); err != nil {
			slog.Warn("couldn't zoom the page", "error", err)
		}
	}
	z, err := c.GetZoomFactor()
	if err != nil || z <= 0 {
		return 1
	}
	return z
}

func (w *pageWindow) reply(id, result json.RawMessage, err error) {
	m := map[string]any{"id": id, "result": result}
	if err != nil {
		m = map[string]any{"id": id, "error": cmp.Or(err.Error(), "failed")}
	}
	if b, err := json.Marshal(m); err == nil {
		w.post(string(b))
	}
}

// isPage reports whether uri is the page's, rather than somewhere else.
func isPage(uri string) bool {
	u, err := url.Parse(uri)
	if err != nil {
		return false
	}
	if devMode {
		return u.Scheme == "http" && strings.EqualFold(u.Host, "localhost:5173")
	}
	return u.Scheme == "https" && strings.EqualFold(u.Host, pageHost)
}

// Messages from the page are operations, answered with reply.
func (w *pageWindow) webMessageReceived(_ uintptr, args unsafe.Pointer) {
	source, err := (*edge.ICoreWebView2WebMessageReceivedEventArgs)(args).GetSource()
	if err != nil || !isPage(source) {
		slog.Warn("ignoring a message from outside the page", "source", source)
		return
	}
	data, ok := comString(args, messageArgsGetWebMessageAsJSON)
	if !ok {
		return
	}
	// The page listens before it sends anything, so events can go now.
	thread.ready.Store(true)

	var m pageMessage
	if err := json.Unmarshal([]byte(data), &m); err != nil {
		slog.Warn("ignoring a message the page can't have meant", "error", err)
		return
	}
	// What the page shows: Windows has no View menu to tick, but the title
	// bar turns black for an incognito chat.
	if m.Op == "window.view" {
		var a struct {
			Incognito *bool `json:"incognito"`
		}
		json.Unmarshal(m.Args, &a)
		if a.Incognito != nil && *a.Incognito != w.incognito {
			w.incognito = *a.Incognito
			w.applyTheme()
		}
		w.reply(m.ID, nil, nil)
		return
	}
	// How big the page is, which the window answers itself.
	if m.Op == "window.scale" {
		var a struct {
			Factor float64 `json:"factor"`
		}
		json.Unmarshal(m.Args, &a)
		result, err := json.Marshal(w.scale(a.Factor))
		w.reply(m.ID, result, err)
		return
	}
	go func() {
		result, err := call(context.Background(), m.Op, m.Args)
		onUI(false, func(w *pageWindow) { w.reply(m.ID, result, err) })
	}()
}

// The page's files come from Go. Any path without a file is the page.
func (w *pageWindow) webResourceRequested(_ uintptr, args unsafe.Pointer) {
	a := (*edge.ICoreWebView2WebResourceRequestedEventArgs)(args)
	req, err := a.GetRequest()
	if err != nil || req == nil {
		return
	}
	uri, err := req.GetUri()
	req.Release()
	if err != nil {
		return
	}
	u, err := url.Parse(uri)
	if err != nil {
		return
	}

	file := strings.TrimPrefix(path.Clean(u.Path), "/")
	data, err := fs.ReadFile(pageFiles, file)
	if err != nil && path.Ext(file) == "" {
		file = "index.html"
		if data, err = fs.ReadFile(pageFiles, file); err != nil {
			slog.Error("the page isn't built into the app", "error", err)
		}
	}
	status, reason, headers := 404, "Not Found", ""
	if err == nil {
		status, reason = 200, "OK"
		headers = "Content-Type: " + contentType(file) + "\n" +
			"Content-Security-Policy: " + pagePolicy + "\n" +
			"Cache-Control: no-cache"
	}
	// The content goes in separately: go-webview2's
	// CreateWebResourceResponse drops what it's given.
	resp, err := (*edge.ICoreWebView2Environment)(w.env).CreateWebResourceResponse(nil, status, reason, headers)
	if err != nil {
		slog.Error("failed to answer the page", "path", u.Path, "error", err)
		return
	}
	defer resp.Release()
	if len(data) > 0 {
		if err := resp.PutByteContent(data); err != nil {
			slog.Error("failed to answer the page", "path", u.Path, "error", err)
			return
		}
	}
	if err := a.PutResponse(resp); err != nil {
		slog.Error("failed to answer the page", "path", u.Path, "error", err)
	}
}

// contentType is a file's type. The page's own are fixed: Windows' registry,
// which mime reads, can say .js is text/plain, and the page's scripts are
// modules, which must be JavaScript.
func contentType(file string) string {
	ext := strings.ToLower(path.Ext(file))
	if t, ok := pageTypes[ext]; ok {
		return t
	}
	return cmp.Or(mime.TypeByExtension(ext), "application/octet-stream")
}

var pageTypes = map[string]string{
	".html": "text/html; charset=utf-8",
	".js":   "text/javascript; charset=utf-8",
	".css":  "text/css; charset=utf-8",
	".svg":  "image/svg+xml",
}

// Links leave the page for the browser.
func (w *pageWindow) navigationStarting(_ uintptr, args unsafe.Pointer) {
	uri, _ := comString(args, navigationArgsGetURI)
	if isPage(uri) {
		// The page is loading again, and isn't listening yet.
		thread.ready.Store(false)
		return
	}
	if strings.HasPrefix(uri, "about:") {
		return
	}
	comCall(args, navigationArgsPutCancel, 1)
	if u, err := url.Parse(uri); err == nil && (u.Scheme == "http" || u.Scheme == "https" || u.Scheme == "mailto") {
		go openInBrowser(uri)
	}
}

func (w *pageWindow) newWindowRequested(_ uintptr, args unsafe.Pointer) {
	uri, _ := comString(args, newWindowArgsGetURI)
	comCall(args, newWindowArgsPutHandled, 1)
	if u, err := url.Parse(uri); err == nil && (u.Scheme == "http" || u.Scheme == "https") && !isPage(uri) {
		go openInBrowser(uri)
	}
}

func (w *pageWindow) navigationCompleted(_ uintptr, _ unsafe.Pointer) {
	w.pageLoaded()
}

// processFailed reloads the page when its process exits, after the handler
// returns.
func (w *pageWindow) processFailed(_ uintptr, args unsafe.Pointer) {
	kind, err := (*edge.ICoreWebView2ProcessFailedEventArgs)(args).GetProcessFailedKind()
	if err != nil || kind != edge.COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED {
		return
	}
	slog.Warn("the page's process exited, reloading")
	onUI(false, func(w *pageWindow) {
		if w.webview != nil {
			comCall(w.webview, webviewReload)
		}
	})
}

// The context menu keeps editing and copying, and leaves out what would
// leave the page, open other windows or save files, and the browser's
// writing direction. Inspect shows only when debugging.
func (w *pageWindow) contextMenuRequested(_ uintptr, args unsafe.Pointer) {
	var items unsafe.Pointer
	if comCall(args, menuArgsGetMenuItems, uintptr(unsafe.Pointer(&items))) < 0 || items == nil {
		return
	}
	defer comRelease(items)

	// From the end, removing hidden items and the separators they'd leave
	// at the end or in a row.
	var count uint32
	comCall(items, menuItemsGetCount, uintptr(unsafe.Pointer(&count)))
	separatorAfter := true
	for i := int(count) - 1; i >= 0; i-- {
		separator, name := contextMenuItem(items, i)
		if (separator && separatorAfter) || (!separator && hiddenMenuItem(name)) {
			comCall(items, menuItemsRemoveValueAtIndex, uintptr(i))
			continue
		}
		separatorAfter = separator
	}
	// And at the start.
	if separator, _ := contextMenuItem(items, 0); separator {
		comCall(items, menuItemsRemoveValueAtIndex, 0)
	}
	if comCall(items, menuItemsGetCount, uintptr(unsafe.Pointer(&count))); count == 0 {
		comCall(args, menuArgsPutHandled, 1)
	}
}

// contextMenuItem reports whether item i of a context menu is a separator,
// and its name.
func contextMenuItem(items unsafe.Pointer, i int) (separator bool, name string) {
	var item unsafe.Pointer
	if comCall(items, menuItemsGetValueAtIndex, uintptr(i), uintptr(unsafe.Pointer(&item))) < 0 || item == nil {
		return false, ""
	}
	defer comRelease(item)
	var kind int32
	comCall(item, menuItemGetKind, uintptr(unsafe.Pointer(&kind)))
	name, _ = comString(item, menuItemGetName)
	return kind == menuItemKindSeparator, name
}

// hiddenMenuItem reports whether a context menu item, by its name, would
// leave the page, open another window or save a file, or is a browser's
// rather than the app's.
func hiddenMenuItem(name string) bool {
	name = strings.ToLower(name)
	for _, s := range []string{
		"back", "forward", "reload", "save", "print", "share", "screenshot", "webcapture",
		"createqrcode", "copylinktohighlight", "innewwindow", "innewtab", "writingdirection",
	} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// COM.

// invoker is a WebView2 handler. COM calls its Invoke with two arguments:
// the sender and the event's arguments, or an HRESULT and what was made.
type invoker interface {
	invoke(a uintptr, b unsafe.Pointer) uintptr
}

// Each handler interface is its own type, so combridge can tell their
// vtables apart.
type (
	controllerCompletedHandler  interface{ invoker }
	navigationStartingHandler   interface{ invoker }
	navigationCompletedHandler  interface{ invoker }
	processFailedHandler        interface{ invoker }
	webMessageReceivedHandler   interface{ invoker }
	newWindowRequestedHandler   interface{ invoker }
	webResourceRequestedHandler interface{ invoker }
	contextMenuRequestedHandler interface{ invoker }
)

func init() {
	registerHandler[controllerCompletedHandler]("{6c4819f3-c9b7-4260-8127-c9f5bde7f68c}")
	registerHandler[navigationStartingHandler]("{9adbe429-f36d-432b-9ddc-f8881fbd76e3}")
	registerHandler[navigationCompletedHandler]("{d33a35bf-1c49-4f98-93ab-006e0533fe1c}")
	registerHandler[processFailedHandler]("{79e0aea4-990b-42d9-aa1d-0fcc2e5bc7f1}")
	registerHandler[webMessageReceivedHandler]("{57213f19-00e6-49fa-8e07-898ea01ecbd2}")
	registerHandler[newWindowRequestedHandler]("{d4c185fe-c81c-4989-97af-2d3fa7ab5651}")
	registerHandler[webResourceRequestedHandler]("{ab00b74c-15f1-4646-80e8-e76341d25d71}")
	registerHandler[contextMenuRequestedHandler]("{04d3fe1d-ab87-42fb-a898-da241d35b63c}")
}

// registerHandler registers the vtable of a handler interface whose only
// method is Invoke.
func registerHandler[T invoker](iid string) {
	combridge.RegisterVTable[combridge.IUnknown, T](iid, func(this, a uintptr, b unsafe.Pointer) uintptr {
		if h := combridge.Resolve[T](this); any(h) != nil {
			return h.invoke(a, b)
		}
		return 0
	})
}

// invokeFunc is a handler's Invoke.
type invokeFunc func(a uintptr, b unsafe.Pointer)

func (f invokeFunc) invoke(a uintptr, b unsafe.Pointer) uintptr {
	runSafely("WebView2 handler", func() { f(a, b) })
	return 0 // S_OK
}

// addHandler adds an event handler with the add_ method at index of obj.
// The WebView2 keeps its own reference to the handler.
func addHandler[T invoker](obj unsafe.Pointer, index int, h *combridge.ComObject[T]) {
	defer h.Close()
	var token int64
	if hr := comCall(obj, index, h.Ref(), uintptr(unsafe.Pointer(&token))); hr < 0 {
		slog.Warn("failed to add a WebView2 handler", "method", index, "error", hresultError(hr))
	}
}

// runSafely runs f, logging a panic rather than crashing the app from
// inside a Windows callback.
func runSafely(what string, f func()) {
	defer func() {
		if r := recover(); r != nil {
			slog.Error("panic in the window", "in", what, "panic", r)
		}
	}()
	f()
}

// comCall calls the method at index in COM object obj's vtable and returns
// its HRESULT.
//
//go:uintptrescapes
func comCall(obj unsafe.Pointer, index int, args ...uintptr) int32 {
	vtbl := *(*unsafe.Pointer)(obj)
	fn := *(*uintptr)(unsafe.Add(vtbl, uintptr(index)*unsafe.Sizeof(uintptr(0))))
	r, _, _ := syscall.SyscallN(fn, append([]uintptr{uintptr(obj)}, args...)...)
	return int32(r)
}

func comAddRef(obj unsafe.Pointer)  { comCall(obj, 1) }
func comRelease(obj unsafe.Pointer) { comCall(obj, 2) }

// comQueryInterface returns obj's interface iid, or nil. Release it.
func comQueryInterface(obj unsafe.Pointer, iid *windows.GUID) unsafe.Pointer {
	var out unsafe.Pointer
	if comCall(obj, 0, uintptr(unsafe.Pointer(iid)), uintptr(unsafe.Pointer(&out))) < 0 {
		return nil
	}
	return out
}

// comString calls a getter at index of obj that returns a string.
func comString(obj unsafe.Pointer, index int) (string, bool) {
	var p *uint16
	if comCall(obj, index, uintptr(unsafe.Pointer(&p))) < 0 || p == nil {
		return "", false
	}
	defer windows.CoTaskMemFree(unsafe.Pointer(p))
	return windows.UTF16PtrToString(p), true
}

// putBounds sets a controller's bounds. RECT is passed by value: on amd64
// as a pointer to a copy, on arm64 in two registers.
func putBounds(controller unsafe.Pointer, r windows.Rect) {
	var hr int32
	if runtime.GOARCH == "arm64" {
		words := (*[2]uintptr)(unsafe.Pointer(&r))
		hr = comCall(controller, controllerPutBounds, words[0], words[1])
	} else {
		hr = comCall(controller, controllerPutBounds, uintptr(unsafe.Pointer(&r)))
	}
	if hr < 0 {
		slog.Debug("failed to size the page", "error", hresultError(hr))
	}
}

func hresultError(hr int32) error {
	return fmt.Errorf("HRESULT %#08x: %w", uint32(hr), syscall.Errno(uint32(hr)))
}

// pointerAt is the pointer Windows passes as an integer, such as a
// message's lParam.
func pointerAt[T any](p uintptr) *T {
	return *(**T)(unsafe.Pointer(&p))
}

var iidICoreWebView2_11 = &windows.GUID{Data1: 0x0be78e56, Data2: 0xc193, Data3: 0x4051, Data4: [8]byte{0xb9, 0x43, 0x23, 0xb4, 0x60, 0xc0, 0x8b, 0xdb}}

var iidICoreWebView2_13 = &windows.GUID{Data1: 0xf75f09a8, Data2: 0x667e, Data3: 0x4983, Data4: [8]byte{0x88, 0xd6, 0xc8, 0x77, 0x3f, 0x31, 0x5e, 0x84}}

// Indexes of the WebView2 methods called by vtable, from WebView2.h. Index
// 0, 1 and 2 are IUnknown's.
const (
	envCreateCoreWebView2Controller = 3 // ICoreWebView2Environment

	controllerPutBounds = 6 // ICoreWebView2Controller
	controllerClose     = 24

	webviewAddNavigationStarting   = 7 // ICoreWebView2
	webviewAddNavigationCompleted  = 15
	webviewAddProcessFailed        = 25
	webviewReload                  = 31
	webviewPostWebMessageAsJSON    = 32
	webviewAddWebMessageReceived   = 34
	webviewAddNewWindowRequested   = 44
	webviewAddWebResourceRequested = 55

	webview11AddContextMenuRequested = 100 // ICoreWebView2_11
	webview13GetProfile              = 105 // ICoreWebView2_13

	profilePutPreferredColorScheme = 9 // ICoreWebView2Profile

	messageArgsGetWebMessageAsJSON = 4 // ICoreWebView2WebMessageReceivedEventArgs

	navigationArgsGetURI    = 3 // ICoreWebView2NavigationStartingEventArgs
	navigationArgsPutCancel = 8

	newWindowArgsGetURI     = 3 // ICoreWebView2NewWindowRequestedEventArgs
	newWindowArgsPutHandled = 6

	menuArgsGetMenuItems = 3 // ICoreWebView2ContextMenuRequestedEventArgs
	menuArgsPutHandled   = 8

	menuItemsGetCount           = 3 // ICoreWebView2ContextMenuItemCollection
	menuItemsGetValueAtIndex    = 4
	menuItemsRemoveValueAtIndex = 5

	menuItemGetName       = 3 // ICoreWebView2ContextMenuItem
	menuItemGetKind       = 8
	menuItemKindSeparator = 3
)

// Win32.

var (
	user32                           = windows.NewLazySystemDLL("user32.dll")
	procRegisterClassExW             = user32.NewProc("RegisterClassExW")
	procCreateWindowExW              = user32.NewProc("CreateWindowExW")
	procDefWindowProcW               = user32.NewProc("DefWindowProcW")
	procDestroyWindow                = user32.NewProc("DestroyWindow")
	procDestroyIcon                  = user32.NewProc("DestroyIcon")
	procShowWindow                   = user32.NewProc("ShowWindow")
	procGetMessageW                  = user32.NewProc("GetMessageW")
	procTranslateMessage             = user32.NewProc("TranslateMessage")
	procDispatchMessageW             = user32.NewProc("DispatchMessageW")
	procPostMessageW                 = user32.NewProc("PostMessageW")
	procSendMessageW                 = user32.NewProc("SendMessageW")
	procPostQuitMessage              = user32.NewProc("PostQuitMessage")
	procGetClientRect                = user32.NewProc("GetClientRect")
	procSetWindowPos                 = user32.NewProc("SetWindowPos")
	procSetForegroundWindow          = user32.NewProc("SetForegroundWindow")
	procGetForegroundWindow          = user32.NewProc("GetForegroundWindow")
	procIsIconic                     = user32.NewProc("IsIconic")
	procIsZoomed                     = user32.NewProc("IsZoomed")
	procLoadCursorW                  = user32.NewProc("LoadCursorW")
	procMonitorFromWindow            = user32.NewProc("MonitorFromWindow")
	procGetMonitorInfoW              = user32.NewProc("GetMonitorInfoW")
	procAdjustWindowRectExForDpi     = user32.NewProc("AdjustWindowRectExForDpi")
	procGetDpiForWindow              = user32.NewProc("GetDpiForWindow")
	procGetSystemMetricsForDpi       = user32.NewProc("GetSystemMetricsForDpi")
	procSetThreadDpiAwarenessContext = user32.NewProc("SetThreadDpiAwarenessContext")
	procSetTimer                     = user32.NewProc("SetTimer")
	procKillTimer                    = user32.NewProc("KillTimer")
	procGetModuleHandleW             = windows.NewLazySystemDLL("kernel32.dll").NewProc("GetModuleHandleW")
	procPowerCreateRequest           = windows.NewLazySystemDLL("kernel32.dll").NewProc("PowerCreateRequest")
	procPowerSetRequest              = windows.NewLazySystemDLL("kernel32.dll").NewProc("PowerSetRequest")
	procPowerClearRequest            = windows.NewLazySystemDLL("kernel32.dll").NewProc("PowerClearRequest")
)

const (
	wmRun = 0x8000 + 1 // WM_APP + 1: run the work handed to the thread

	wmDestroy          = 0x0002
	wmMove             = 0x0003
	wmSize             = 0x0005
	wmActivate         = 0x0006
	wmSetFocus         = 0x0007
	wmClose            = 0x0010
	wmSettingChange    = 0x001a
	wmGetMinMaxInfo    = 0x0024
	wmSetIcon          = 0x0080
	wmTimer            = 0x0113
	wmExitSizeMove     = 0x0232
	wmDPIChanged       = 0x02e0
	waInactive         = 0
	sizeMinimized      = 1
	iconSmall          = 0
	iconBig            = 1
	smCxIcon           = 11
	smCxSmIcon         = 49
	loadTimer          = 1
	idcArrow           = 32512
	swHide             = 0
	swShow             = 5
	swRestore          = 9
	swpNoZOrder        = 0x0004
	swpNoActivate      = 0x0010
	wsOverlappedWindow = 0x00cf0000
	cwUseDefault       = 0x80000000

	monitorDefaultToPrimary = 1

	mbOKCancel      = 0x00000001
	mbIconWarning   = 0x00000030
	mbSetForeground = 0x00010000
	idOK            = 1

	dwmwaUseImmersiveDarkMode   = 20
	dwmwaWindowCornerPreference = 33
	dwmwaCaptionColor           = 35
	dwmwaTextColor              = 36
	dwmwcpRound                 = 2

	// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, which is -4.
	dpiAwarenessPerMonitorV2 = ^uintptr(3)
)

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
