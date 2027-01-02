//go:build linux

package main

// #cgo pkg-config: gtk+-3.0 webkit2gtk-4.1
// #include <stdlib.h>
// #include "window_linux.h"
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
	"sync/atomic"
	"unsafe"

	"github.com/ollama/ollama/app/ui"
)

// GTK runs on the main thread, so main stays on it.
func init() {
	runtime.LockOSThread()
}

// pageFiles are the page's built files.
var pageFiles = ui.Page()

// hideOnClose keeps the app running once its window is closed, which needs
// the tray to bring it back.
var hideOnClose atomic.Bool

// active is set while the person is on the window.
var active atomic.Bool

// openUI shows the window at one of the app's paths, such as /settings, or
// as it is with "/".
func openUI(p string) {
	show(p)
	var dev *C.char
	if devMode {
		dev = C.CString("http://localhost:5173/")
		defer C.free(unsafe.Pointer(dev))
	}
	C.openWindow(dev, C.bool(debug || devMode))
}

func openAppsUI() {
	openUI("/connect")
}

// setAppearance has the window light or dark, or with "", as the desktop is.
func setAppearance(look string) {
	l := C.CString(look)
	defer C.free(unsafe.Pointer(l))
	C.setAppearance(l)
}

// sendToPage sends the page an event.
func sendToPage(event json.RawMessage) {
	e := C.CString(string(event))
	defer C.free(unsafe.Pointer(e))
	C.sendEvent(e)
}

//export windowClosing
func windowClosing() C.bool {
	return C.bool(hideOnClose.Load())
}

//export windowActive
func windowActive(on C.bool) {
	active.Store(bool(on))
}

//export openLink
func openLink(url *C.char) {
	openInBrowser(C.GoString(url))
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
			result, err = windowCall(context.Background(), m)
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

// windowCall answers the window's own operations, and passes on the rest.
func windowCall(ctx context.Context, m pageMessage) (json.RawMessage, error) {
	switch m.Op {
	case "window.view":
		// There are no menus to tick.
		return nil, nil
	case "window.scale":
		var a struct {
			Factor float64 `json:"factor"`
		}
		if err := json.Unmarshal(m.Args, &a); err != nil {
			return nil, err
		}
		// The page keeps its size and sets it as it starts.
		factor := min(max(a.Factor, 0.5), 1.1)
		C.setZoom(C.double(factor))
		return json.Marshal(factor)
	}
	return call(ctx, m.Op, m.Args)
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
