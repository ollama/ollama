//go:build windows

package main

import (
	"bytes"
	"slices"
	"testing"
	"unsafe"

	"github.com/ollama/ollama/app/assets"
	"github.com/ollama/ollama/app/ui"
)

type fakeApp struct {
	paths, urls []string
	updates     int
	endSessions int
}

func (a *fakeApp) UIRun(path string)          { a.paths = append(a.paths, path) }
func (a *fakeApp) Quit()                      {}
func (a *fakeApp) EndSession()                { a.endSessions++ }
func (a *fakeApp) DoUpdate()                  { a.updates++ }
func (a *fakeApp) HandleURLScheme(url string) { a.urls = append(a.urls, url) }

func TestEndSession(t *testing.T) {
	app := &fakeApp{}
	tray := &trayIcon{app: app}
	tray.wndProc(0, wmEndSession, 0, 0)
	if app.endSessions != 0 {
		t.Fatal("canceled logout closed chats")
	}
	tray.wndProc(0, wmEndSession, 1, 0)
	if app.endSessions != 1 {
		t.Fatal("confirmed logout returned without closing chats")
	}
}

func TestMenuItems(t *testing.T) {
	titles := func(items []menuItem) []string {
		var s []string
		for _, item := range items {
			s = append(s, item.title)
		}
		return s
	}
	if got, want := titles(menuItems(ui.UpdateNone)), []string{"Open Ollama", "Settings", "", "View logs", "", "Quit Ollama"}; !slices.Equal(got, want) {
		t.Errorf("menu = %q, want %q", got, want)
	}
	if got, want := titles(menuItems(ui.UpdateReady)), []string{"Open Ollama", "Settings", "", "Restart to update", "View logs", "", "Quit Ollama"}; !slices.Equal(got, want) {
		t.Errorf("menu with an update = %q, want %q", got, want)
	}
}

// TestIconImage checks that the tray icon is drawn from the image made for
// each scale, rather than stretched from another.
func TestIconImage(t *testing.T) {
	ico, err := assets.GetIcon("tray.ico")
	if err != nil {
		t.Fatal(err)
	}
	for size, want := range map[int]int{16: 16, 20: 20, 24: 24, 28: 32, 32: 32, 48: 48, 300: 256} {
		image, err := iconImage(ico, size)
		if err != nil {
			t.Fatal(err)
		}
		got := 256 // a PNG: only the 256 pixel image is one
		if !bytes.HasPrefix(image, []byte("\x89PNG")) {
			got = int(image[4]) // BITMAPINFOHEADER's width
		}
		if got != want {
			t.Errorf("image for %d pixels is %d, want %d", size, got, want)
		}
	}
	if _, err := iconImage([]byte{0, 0}, 16); err == nil {
		t.Error("iconImage of a short file succeeded")
	}
}

func TestIcon(t *testing.T) {
	for _, size := range []int{16, 24, 32} {
		icon := appIcon(size)
		if icon == 0 {
			t.Fatalf("appIcon(%d) = 0", size)
		}
		procDestroyIcon.Call(uintptr(icon))
	}
}

func TestEvents(t *testing.T) {
	app := &fakeApp{}
	tray := &trayIcon{app: app}

	tray.wndProc(0, trayMessage, 0, ninSelect|iconID<<16)
	tray.wndProc(0, trayMessage, 0, ninKeySelect|iconID<<16)
	if r := tray.wndProc(0, focusMessage, 0, 0); r != 1 {
		t.Errorf("focus message returned %d, want 1", r)
	}
	if want := []string{"/", "/", "/"}; !slices.Equal(app.paths, want) {
		t.Errorf("paths = %q, want %q", app.paths, want)
	}

	url := []byte("ollama://connect")
	cds := copyData{kind: urlSchemeData, size: uint32(len(url)), data: &url[0]}
	if r := tray.wndProc(0, wmCopyData, 0, uintptr(unsafe.Pointer(&cds))); r != 1 {
		t.Errorf("wmCopyData returned %d, want 1", r)
	}
	cds.kind = 2
	tray.wndProc(0, wmCopyData, 0, uintptr(unsafe.Pointer(&cds)))
	if want := []string{"ollama://connect"}; !slices.Equal(app.urls, want) {
		t.Errorf("urls = %q, want %q", app.urls, want)
	}

	// Clicking the notification installs the update only once there is one.
	tray.wndProc(0, trayMessage, 0, ninBalloonUserClick)
	tray.update.Store(&trayUpdate{state: ui.UpdateInstalling})
	tray.wndProc(0, trayMessage, 0, ninBalloonUserClick)
	if tray.wndProc(0, updateMessage, 0, 0); tray.hidden {
		t.Fatal("the icon went before the progress window opened")
	}
	tray.progressShown()
	if tray.wndProc(0, updateMessage, 0, 0); !tray.hidden {
		t.Fatal("the icon stayed next to the progress window")
	}
	tray.update.Store(&trayUpdate{state: ui.UpdateNone})
	if tray.wndProc(0, updateMessage, 0, 0); tray.hidden {
		t.Fatal("the icon didn't come back after a failed update")
	}
	tray.wndProc(0, trayMessage, 0, ninBalloonUserClick)
	tray.update.Store(&trayUpdate{state: ui.UpdateReady})
	tray.wndProc(0, trayMessage, 0, ninBalloonUserClick)
	if app.updates != 1 {
		t.Errorf("updates = %d, want 1", app.updates)
	}

	// Clicking another notification does what it's for instead.
	clicked := 0
	tray.notice.Store(&notice{title: "A chat", body: "Finished", click: func() { clicked++ }})
	tray.wndProc(0, noticeMessage, 0, 0)
	tray.wndProc(0, trayMessage, 0, ninBalloonUserClick)
	if clicked != 1 || app.updates != 1 {
		t.Errorf("clicked = %d, updates = %d, want 1 and 1", clicked, app.updates)
	}
}
