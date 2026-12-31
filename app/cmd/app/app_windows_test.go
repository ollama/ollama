//go:build windows

package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"golang.org/x/sys/windows"

	"github.com/ollama/ollama/app/ui"
)

func TestRestoreWindow(t *testing.T) {
	oldPage, oldPlacement := page, thread.placement
	t.Cleanup(func() { page, thread.placement = oldPage, oldPlacement })
	page = &ui.Server{Events: &ui.Events{}}
	if windowForUpdate() != "" {
		t.Fatal("a tray-only update requested a window")
	}
	// A maximized window on a monitor to the left of the primary.
	r := windows.Rect{Left: -1540, Top: 30, Right: -340, Bottom: 850}
	data, err := json.Marshal(restartWindow{Page: "chat/second", Normal: r, Maximized: true})
	if err != nil {
		t.Fatal(err)
	}
	restoreWindow(string(data))
	if p := thread.placement; p == nil || p.normal != r || p.show != windows.SW_SHOWMAXIMIZED {
		t.Fatalf("wrong placement: %+v", p)
	}
}

func TestShouldRestoreForeground(t *testing.T) {
	now := time.Unix(1000, 0)
	const (
		ollama = windows.HWND(1)
		other  = windows.HWND(2)
	)
	for _, tt := range []struct {
		name          string
		hwnd, front   windows.HWND
		allowTray     bool
		wasForeground bool
		deactivatedAt time.Time
		frontClass    string
		want          bool
	}{
		{name: "no window", hwnd: 0, front: other, allowTray: true, wasForeground: true, frontClass: "Shell_TrayWnd", want: false},
		{name: "direct foreground", hwnd: ollama, front: ollama, allowTray: false, want: true},
		{name: "taskbar tray click before deactivate", hwnd: ollama, front: other, allowTray: true, wasForeground: true, frontClass: "Shell_TrayWnd", want: true},
		{name: "secondary taskbar within grace", hwnd: ollama, front: other, allowTray: true, wasForeground: true, deactivatedAt: now.Add(-time.Second), frontClass: "Shell_SecondaryTrayWnd", want: true},
		{name: "overflow flyout within grace", hwnd: ollama, front: other, allowTray: true, wasForeground: true, deactivatedAt: now.Add(-2 * time.Second), frontClass: "TopLevelWindowForOverflowXamlIsland", want: true},
		{name: "balloon click within grace", hwnd: ollama, front: other, allowTray: true, wasForeground: true, deactivatedAt: now.Add(-100 * time.Millisecond), frontClass: "Windows.UI.Core.CoreWindow", want: true},
		{name: "tray click expired", hwnd: ollama, front: other, allowTray: true, wasForeground: true, deactivatedAt: now.Add(-trayForegroundGrace - time.Second), frontClass: "Shell_TrayWnd", want: false},
		{name: "not previously foreground", hwnd: ollama, front: other, allowTray: true, wasForeground: false, frontClass: "Shell_TrayWnd", want: false},
		{name: "another app foreground", hwnd: ollama, front: other, allowTray: true, wasForeground: true, deactivatedAt: now.Add(-time.Second), frontClass: "Chrome_WidgetWin_1", want: false},
		{name: "strict check for notices", hwnd: ollama, front: other, allowTray: false, wasForeground: true, frontClass: "Shell_TrayWnd", want: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := shouldRestoreForeground(tt.hwnd, tt.front, tt.allowTray, tt.wasForeground, tt.deactivatedAt, now, func(windows.HWND) string {
				return tt.frontClass
			})
			if got != tt.want {
				t.Fatalf("shouldRestoreForeground() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestLoginShortcut(t *testing.T) {
	dir := t.TempDir()
	link := loginShortcut{
		source: filepath.Join(dir, "Ollama.lnk"),
		path:   filepath.Join(dir, "Startup", "test-ollama.lnk"),
	}
	if err := link.SetEnabled(true); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing installer shortcut: %v", err)
	}
	if err := os.WriteFile(link.source, []byte("original"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, on := range []bool{true, true, false, false, true} {
		if err := link.SetEnabled(on); err != nil {
			t.Fatal(err)
		}
		status, err := link.Status()
		if err != nil || status.Enabled != on {
			t.Fatalf("enabled = %v: got %+v, err = %v", on, status, err)
		}
		if on {
			if data, err := os.ReadFile(link.path); err != nil || string(data) != "original" {
				t.Fatalf("startup shortcut: %q, %v", data, err)
			}
		}
	}
	if err := os.Remove(link.source); err != nil {
		t.Fatal(err)
	}
	if err := link.SetEnabled(false); err != nil {
		t.Fatalf("couldn't disable startup without the installer shortcut: %v", err)
	}
}

func TestPrepareWindowsUpdate(t *testing.T) {
	for _, ready := range []bool{true, false} {
		synctest.Test(t, func(t *testing.T) {
			release := make(chan struct{})
			quit := false
			prepareWindowsUpdate(func() bool {
				<-release
				return ready
			}, func() { quit = true })
			synctest.Wait()
			if quit {
				t.Fatal("quit before preparation finished")
			}
			close(release)
			synctest.Wait()
			if quit != ready {
				t.Fatalf("helper ready = %v, quit = %v", ready, quit)
			}
		})
	}
}
