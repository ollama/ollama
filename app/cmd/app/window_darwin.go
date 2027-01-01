//go:build darwin

package main

// #include <stdlib.h>
// #include "window_darwin.h"
import "C"

import (
	"context"
	"encoding/json"
	"io/fs"
	"log/slog"
	"mime"
	"path"
	"runtime"
	"strings"
	"unsafe"

	"github.com/ollama/ollama/app/ui"
)

// AppKit runs on the main thread, so main stays on it.
func init() {
	runtime.LockOSThread()
}

// pageFiles are the page's built files.
var pageFiles = ui.Page()

// openUI shows the window at one of the app's paths, such as /settings, or
// as it is with "/".
func openUI(p string) {
	if !appUpdater.WindowOpening() {
		return
	}
	show(p)
	var dev *C.char
	if devMode {
		dev = C.CString("http://localhost:5173/")
		defer C.free(unsafe.Pointer(dev))
	}
	C.openWindow(dev, C.bool(debug || devMode))
}

func windowForUpdate() string {
	view := C.foregroundPage()
	defer C.free(unsafe.Pointer(view))
	return C.GoString(view)
}

// AppKit already restores the frame with setFrameAutosaveName.
func restoreWindow(reopen string) { page.Show(reopen) }

// setAppearance has the window light or dark, or with "", as the Mac is.
func setAppearance(look string) {
	l := C.CString(look)
	defer C.free(unsafe.Pointer(l))
	C.setAppearance(l)
}

func openAppsUI() {
	openUI("/connect")
}

// closeUI returns the app to the menu bar, keeping the page.
func closeUI() {
	C.quitToMenuBar()
}

func hideForRestart(hide bool) { C.hideForRestart(C.bool(hide)) }

// sendToPage sends the page an event.
func sendToPage(event json.RawMessage) {
	e := C.CString(string(event))
	defer C.free(unsafe.Pointer(e))
	C.sendEvent(e)
}

// notify shows a notification about a chat, unless the person is looking at
// the window.
func notify(n ui.Notice) {
	chat, title, body := C.CString(n.Chat), C.CString(n.Title), C.CString(n.Body)
	defer C.free(unsafe.Pointer(chat))
	defer C.free(unsafe.Pointer(title))
	defer C.free(unsafe.Pointer(body))
	C.notifyPerson(chat, title, body)
}

// keepAwake keeps the Mac from going to sleep by itself while a chat works.
func keepAwake(on bool) { C.keepAwake(C.bool(on)) }

// noticeClicked opens the window at the chat a clicked notification is
// about.
//
//export noticeClicked
func noticeClicked(chat *C.char) {
	openUI("/c/" + C.GoString(chat))
}

// pageCall runs a message from the page and answers it.
//
//export pageCall
func pageCall(id C.long, message *C.char) {
	data := []byte(C.GoString(message))
	go func() {
		var m pageMessage
		result, err := json.RawMessage(nil), json.Unmarshal(data, &m)
		if err == nil {
			result, err = call(context.Background(), m.Op, m.Args)
		}
		var r, e *C.char
		if err != nil {
			e = C.CString(err.Error())
			defer C.free(unsafe.Pointer(e))
		} else {
			r = C.CString(string(result))
			defer C.free(unsafe.Pointer(r))
		}
		C.replyToPage(id, r, e)
	}()
}

// pageAsset returns one of the page's files, or nil. The window frees the
// bytes and content type.
//
//export pageAsset
func pageAsset(name *C.char, length *C.int, contentType **C.char) unsafe.Pointer {
	file := strings.TrimPrefix(path.Clean(C.GoString(name)), "/")
	if file == "" {
		file = "index.html"
	}
	data, err := fs.ReadFile(pageFiles, file)
	if err != nil || len(data) == 0 {
		if err != nil && file == "index.html" {
			slog.Error("the page isn't built into the app", "error", err)
		}
		return nil
	}
	t := mime.TypeByExtension(path.Ext(file))
	if t == "" {
		t = "application/octet-stream"
	}
	*length = C.int(len(data))
	*contentType = C.CString(t)
	return C.CBytes(data)
}

// toggleView turns one of the page's view options on or off, by name, as
// the menus do.
//
//export toggleView
func toggleView(name *C.char) {
	if page != nil {
		page.Events.Emit("view.toggle", map[string]any{"name": C.GoString(name)})
	}
}
