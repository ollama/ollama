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
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/ollama/ollama/app/ui"
)

// The page is served from the binary under a made-up https origin, answered in
// WebResourceRequested, so it needs no port and can't reach anything else.
// The page posts {id, op, args} with window.chrome.webview.postMessage; Go
// answers with PostWebMessageAsJson of {id, result} or {id, error}, and sends
// events as {event}.

const (
	pageHost = "app.ollama.localhost"
	pageURL  = "https://" + pageHost + "/"
	devURL   = "http://localhost:5173/"

	// pagePolicy is the page's Content-Security-Policy, as on macOS. Account
	// pictures are on ollama.com.
	pagePolicy = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; " +
		"img-src 'self' data: https://ollama.com; font-src 'self' data:; connect-src 'self'; " +
		"base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)

// pageFiles are the page's built files.
var pageFiles = ui.Page()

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
	if err := createEnvironment(filepath.Join(dir, name), w.environmentCreated); err != nil {
		w.webViewFailed(err)
	}
}

func (w *pageWindow) environmentCreated(code uintptr, env unsafe.Pointer) {
	if w.closed {
		return
	}
	if hr := int32(code); hr < 0 || env == nil {
		w.webViewFailed(hresultError(hr))
		return
	}
	comAddRef(env)
	w.env = env

	h := newHandler(iidControllerCompleted, w.controllerCreated)
	defer h.release()
	if hr := comCall(env, envCreateController, uintptr(w.hwnd), uintptr(unsafe.Pointer(h))); hr < 0 {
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
	w.webview = comObject(controller, controllerGetWebView)
	if w.webview == nil {
		w.webViewFailed(errors.New("the controller has no WebView2"))
		return
	}

	if settings := comObject(w.webview, webviewGetSettings); settings != nil {
		inspectable := debug || devMode
		for _, s := range []struct {
			iid   windows.GUID
			index int
			on    bool
		}{
			{iidSettings, settingsPutAreDevToolsEnabled, inspectable},
			{iidSettings, settingsPutIsStatusBarEnabled, false},
			{iidSettings, settingsPutIsZoomControlEnabled, false},
			// No reload, find, print, back or forward keys, except to debug.
			{iidSettings3, settings3PutAreBrowserAcceleratorKeysEnabled, inspectable},
			{iidSettings4, settings4PutIsGeneralAutofillEnabled, false},
			{iidSettings4, settings4PutIsPasswordAutosaveEnabled, false},
			{iidSettings6, settings6PutIsSwipeNavigationEnabled, false},
		} {
			if obj := comQuery(settings, s.iid); obj != nil {
				comCall(obj, s.index, comBool(s.on))
				comRelease(obj)
			}
		}
		comRelease(settings)
	}

	addHandler(w.webview, webviewAddNavigationStarting, iidNavigationStarting, w.navigationStarting)
	addHandler(w.webview, webviewAddNavigationCompleted, iidNavigationCompleted, w.navigationCompleted)
	addHandler(w.webview, webviewAddProcessFailed, iidProcessFailed, w.processFailed)
	addHandler(w.webview, webviewAddWebMessageReceived, iidWebMessageReceived, w.webMessageReceived)
	addHandler(w.webview, webviewAddNewWindowRequested, iidNewWindowRequested, w.newWindowRequested)
	addHandler(w.webview, webviewAddWebResourceRequested, iidWebResourceRequested, w.webResourceRequested)
	if wv11 := comQuery(w.webview, iidWebView11); wv11 != nil {
		addHandler(wv11, webview11AddContextMenuRequested, iidContextMenuRequested, w.contextMenuRequested)
		comRelease(wv11)
	}

	start := devURL
	if !devMode {
		start = pageURL
		const all = 0 // of the page's requests, not just some kinds
		if hr := comCall(w.webview, webviewAddWebResourceRequestedFilter, uintptr(unsafe.Pointer(windows.StringToUTF16Ptr(pageURL+"*"))), all); hr < 0 {
			w.webViewFailed(fmt.Errorf("AddWebResourceRequestedFilter: %w", hresultError(hr)))
			return
		}
	}

	w.applyTheme()
	w.resize()
	if hr := comCall(w.webview, webviewNavigate, uintptr(unsafe.Pointer(windows.StringToUTF16Ptr(start)))); hr < 0 {
		w.webViewFailed(fmt.Errorf("Navigate: %w", hresultError(hr)))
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
		comCall(w.controller, controllerPutIsVisible, comBool(visible))
	}
}

func (w *pageWindow) focus() {
	if w.controller != nil {
		comCall(w.controller, controllerMoveFocus, 0)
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

// scale sets how big the page is, if factor is given, and says what it is.
// The page keeps it between runs and sets it as it starts.
func (w *pageWindow) scale(factor float64) float64 {
	if w.controller == nil {
		return 1
	}
	if factor > 0 {
		// At most 110%, as zoom.ts says.
		if hr := comCallFloat(w.controller, controllerPutZoomFactor, min(max(factor, 0.5), 1.1)); hr < 0 {
			slog.Warn("couldn't zoom the page", "error", hresultError(hr))
		}
	}
	var z float64
	if hr := comCall(w.controller, controllerGetZoomFactor, uintptr(unsafe.Pointer(&z))); hr < 0 || z <= 0 {
		return 1
	}
	return z
}

// reply answers the page's message id with a result or an error.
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
	if source, _ := comString(args, messageArgsGetSource); !isPage(source) {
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
	// Keep the page to reopen after an update and color the title bar
	// black for an incognito chat.
	if m.Op == "window.view" {
		var a struct {
			Incognito *bool  `json:"incognito"`
			Reopen    string `json:"reopen"`
		}
		json.Unmarshal(m.Args, &a)
		if a.Reopen != "" {
			thread.mu.Lock()
			thread.reopen = a.Reopen
			thread.mu.Unlock()
		}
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
	req := comObject(args, resourceArgsGetRequest)
	if req == nil {
		return
	}
	uri, _ := comString(req, requestGetURI)
	comRelease(req)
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
	resp, err := webResponse(w.env, status, reason, headers, data)
	if err != nil {
		slog.Error("failed to answer the page", "path", u.Path, "error", err)
		return
	}
	defer comRelease(resp)
	if hr := comCall(args, resourceArgsPutResponse, uintptr(resp)); hr < 0 {
		slog.Error("failed to answer the page", "path", u.Path, "error", hresultError(hr))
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

// processFailed loads the page again when its process exits, after the
// handler returns. WebView2's own exiting ends everything made with it, so
// that starts again too, unless it's ending as it starts.
func (w *pageWindow) processFailed(_ uintptr, args unsafe.Pointer) {
	var kind int32
	if comCall(args, failedArgsGetKind, uintptr(unsafe.Pointer(&kind))) < 0 {
		return
	}
	switch kind {
	case failedBrowserExited:
		slog.Warn("WebView2 exited, starting it again")
		onUI(false, func(w *pageWindow) {
			if !w.loaded {
				w.webViewFailed(errors.New("it exited"))
				return
			}
			w.loaded = false
			w.closeWebView()
			w.startWebView()
		})
	case failedRendererExited:
		slog.Warn("the page's process exited, reloading")
		onUI(false, func(w *pageWindow) {
			if w.webview != nil {
				comCall(w.webview, webviewReload)
			}
		})
	}
}

// The context menu keeps editing and copying, and leaves out what would
// leave the page, open other windows or save files, and the browser's
// writing direction. Inspect shows only when debugging.
func (w *pageWindow) contextMenuRequested(_ uintptr, args unsafe.Pointer) {
	items := comObject(args, menuArgsGetMenuItems)
	if items == nil {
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
		"createqrcode", "copylinktohighlight", "innewwindow", "innewtab", "moretools",
		"other", // Writing direction, which has no name of its own
	} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// addHandler has f called with an event of obj's, by the add_ method at
// index. The WebView2 keeps its own reference to the handler.
func addHandler(obj unsafe.Pointer, index int, iid windows.GUID, f func(sender uintptr, args unsafe.Pointer)) {
	h := newHandler(iid, f)
	defer h.release()
	var token int64
	if hr := comCall(obj, index, uintptr(unsafe.Pointer(h)), uintptr(unsafe.Pointer(&token))); hr < 0 {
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
