//go:build windows

package main

import (
	"log/slog"
	"math"
	"runtime"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

// The helper has no tray or WebView. Its window stays on screen while the
// desktop exits and Setup replaces it. See CurInstallProgressChanged in ollama.iss.
const (
	progressClass                 = "OllamaUpdateProgress"
	progressTitle                 = "Updating Ollama"
	progressWidth, progressHeight = 360, 160
	wmProgress                    = 0x8002 // WM_APP + 2, wParam is 1..1000
	wmProgressDone                = 0x8003
)

// Drawing uses the system font and the same icon and colors as the desktop.
var (
	gdi32                  = windows.NewLazySystemDLL("gdi32.dll")
	procBeginPaint         = user32.NewProc("BeginPaint")
	procEndPaint           = user32.NewProc("EndPaint")
	procInvalidateRect     = user32.NewProc("InvalidateRect")
	procFillRect           = user32.NewProc("FillRect")
	procDrawIconEx         = user32.NewProc("DrawIconEx")
	procDrawTextW          = user32.NewProc("DrawTextW")
	procCreateFontW        = gdi32.NewProc("CreateFontW")
	procCreateSolidBrush   = gdi32.NewProc("CreateSolidBrush")
	procCreateRoundRectRgn = gdi32.NewProc("CreateRoundRectRgn")
	procFillRgn            = gdi32.NewProc("FillRgn")
	procSetTextColor       = gdi32.NewProc("SetTextColor")
	procSetBkMode          = gdi32.NewProc("SetBkMode")
	procSelectObject       = gdi32.NewProc("SelectObject")
	procDeleteObject       = gdi32.NewProc("DeleteObject")
)

func showUpdateProgress() func() {
	ready := make(chan uintptr)
	go func() {
		runtime.LockOSThread()
		procSetThreadDpiAwarenessContext.Call(dpiAwarenessPerMonitorV2)
		p := &updateProgress{start: time.Now(), dark: darkMode()}
		hwnd, err := p.open()
		if err != nil {
			slog.Warn("open update progress window", "error", err)
			ready <- 0
			return
		}
		ready <- hwnd
		runMessageLoop()
	}()
	hwnd := <-ready
	if hwnd == 0 {
		return nil
	}
	return func() { procPostMessageW.Call(hwnd, wmProgressDone, 0, 0) }
}

type updateProgress struct {
	start time.Time
	dark  bool
	value int
}

func (p *updateProgress) open() (uintptr, error) {
	instance, _, _ := procGetModuleHandleW.Call(0)
	cursor, _, _ := procLoadCursorW.Call(0, idcArrow)
	wc := wndClassEx{
		wndProc:   windows.NewCallback(p.wndProc),
		instance:  windows.Handle(instance),
		cursor:    windows.Handle(cursor),
		className: windows.StringToUTF16Ptr(progressClass),
	}
	wc.size = uint32(unsafe.Sizeof(wc))
	if r, _, err := procRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc))); r == 0 {
		return 0, err
	}
	const wsPopup = 0x80000000
	title := windows.StringToUTF16Ptr(progressTitle)
	hwnd, _, err := procCreateWindowExW.Call(0, uintptr(unsafe.Pointer(wc.className)), uintptr(unsafe.Pointer(title)), wsPopup, 0, 0, 0, 0, 0, 0, instance, 0)
	if hwnd == 0 {
		return 0, err
	}
	w := pageWindow{hwnd: windows.HWND(hwnd)}
	w.setAttribute(dwmwaWindowCornerPreference, dwmwcpRound)
	w.setIcons()
	dpi := w.dpi()
	width, height := scale(progressWidth, dpi), scale(progressHeight, dpi)
	screenX, _, _ := procGetSystemMetrics.Call(0)
	screenY, _, _ := procGetSystemMetrics.Call(1)
	x, y := (int32(screenX)-width)/2, (int32(screenY)-height)/2
	if ok, _, err := procSetWindowPos.Call(hwnd, 0, uintptr(x), uintptr(y), uintptr(width), uintptr(height), swpNoActivate); ok == 0 {
		procDestroyWindow.Call(hwnd)
		return 0, err
	}
	if id, _, err := procSetTimer.Call(hwnd, 1, 20, 0); id == 0 {
		procDestroyWindow.Call(hwnd)
		return 0, err
	}
	procShowWindow.Call(hwnd, swShow)
	return hwnd, nil
}

func (p *updateProgress) wndProc(hwnd, message, wp, lp uintptr) uintptr {
	const (
		wmPaint     = 0x0f
		wmNCHitTest = 0x84
		htCaption   = 2
	)
	switch message {
	case wmNCHitTest:
		return htCaption // Drag anywhere on the borderless window.
	case wmDPIChanged:
		r := pointerAt[windows.Rect](lp)
		procSetWindowPos.Call(hwnd, 0, uintptr(r.Left), uintptr(r.Top), uintptr(r.Right-r.Left), uintptr(r.Bottom-r.Top), swpNoZOrder|swpNoActivate)
		procInvalidateRect.Call(hwnd, 0, 0)
		return 0
	case wmProgress:
		first := p.value == 0
		if !p.advance(wp) {
			return 0
		}
		if first {
			procKillTimer.Call(hwnd, 1)
		}
		fallthrough
	case wmTimer:
		w := pageWindow{hwnd: windows.HWND(hwnd)}
		r := progressTrack(w.dpi())
		procInvalidateRect.Call(hwnd, uintptr(unsafe.Pointer(&r)), 0)
		return 0
	case wmPaint:
		p.paint(windows.HWND(hwnd))
		return 0
	case wmClose:
		// Alt+F4 can put the window away, but can't cancel an install.
		const swMinimize = 6
		procShowWindow.Call(hwnd, swMinimize)
		return 0
	case wmProgressDone:
		procDestroyWindow.Call(hwnd)
		return 0
	case wmDestroy:
		procPostQuitMessage.Call(0)
		return 0
	}
	r, _, _ := procDefWindowProcW.Call(hwnd, message, wp, lp)
	return r
}

func (p *updateProgress) advance(value uintptr) bool {
	if value <= uintptr(p.value) || value > 1000 {
		return false
	}
	p.value = int(value)
	return true
}

func progressTrack(dpi uint32) windows.Rect {
	return windows.Rect{Left: scale(36, dpi), Top: scale(120, dpi), Right: scale(progressWidth-36, dpi), Bottom: scale(125, dpi)}
}

// Sweep back and forth until Setup reports real progress. Older installers
// don't report progress, so the sweep continues until they exit.
func (p *updateProgress) fill(r windows.Rect, elapsed time.Duration) windows.Rect {
	width := r.Right - r.Left
	if p.value == 0 {
		span := width / 4
		r.Left += int32(float64(width-span) * (1 - math.Cos(elapsed.Seconds()*math.Pi)) / 2)
		r.Right = r.Left + span
	} else {
		r.Right = r.Left + max(r.Bottom-r.Top, width*int32(p.value)/1000)
	}
	return r
}

func (p *updateProgress) paint(hwnd windows.HWND) {
	var ps struct { // PAINTSTRUCT
		dc                 uintptr
		erase              int32
		rect               windows.Rect
		restore, incUpdate int32
		reserved           [32]byte
	}
	dc, _, _ := procBeginPaint.Call(uintptr(hwnd), uintptr(unsafe.Pointer(&ps)))
	defer procEndPaint.Call(uintptr(hwnd), uintptr(unsafe.Pointer(&ps)))
	w := pageWindow{hwnd: hwnd}
	p.draw(dc, w.dpi(), ps.rect)
}

func (p *updateProgress) draw(dc uintptr, dpi uint32, dirty windows.Rect) {
	bg, ink, track := uintptr(pageLight), uintptr(inkLight), uintptr(0xe9e9e9)
	if p.dark {
		bg, ink, track = pageDark, inkDark, 0x393939
	}
	r := progressTrack(dpi)
	if dirty != r {
		brush, _, _ := procCreateSolidBrush.Call(bg)
		procFillRect.Call(dc, uintptr(unsafe.Pointer(&dirty)), brush)
		procDeleteObject.Call(brush)
		px := func(n int) uintptr { return uintptr(scale(n, dpi)) }
		if icon := appIcon(int(px(40))); icon != 0 {
			procDrawIconEx.Call(dc, px(160), px(24), uintptr(icon), px(40), px(40), 0, 0, 3)
			procDestroyIcon.Call(uintptr(icon))
		}
		face := windows.StringToUTF16Ptr("Segoe UI")
		font, _, _ := procCreateFontW.Call(-px(17), 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, uintptr(unsafe.Pointer(face)))
		old, _, _ := procSelectObject.Call(dc, font)
		procSetTextColor.Call(dc, ink)
		procSetBkMode.Call(dc, 1)
		text := windows.StringToUTF16Ptr(progressTitle)
		rect := windows.Rect{Top: int32(px(76)), Right: int32(px(progressWidth)), Bottom: int32(px(100))}
		const center = 0x01 | 0x04 | 0x20 // DT_CENTER | DT_VCENTER | DT_SINGLELINE
		procDrawTextW.Call(dc, uintptr(unsafe.Pointer(text)), ^uintptr(0), uintptr(unsafe.Pointer(&rect)), center)
		procSelectObject.Call(dc, old)
		procDeleteObject.Call(font)
	}
	bar := func(r windows.Rect, color uintptr) {
		d := uintptr(r.Bottom - r.Top)
		region, _, _ := procCreateRoundRectRgn.Call(uintptr(r.Left), uintptr(r.Top), uintptr(r.Right+1), uintptr(r.Bottom+1), d, d)
		brush, _, _ := procCreateSolidBrush.Call(color)
		procFillRgn.Call(dc, region, brush)
		procDeleteObject.Call(brush)
		procDeleteObject.Call(region)
	}
	bar(r, track)
	bar(p.fill(r, time.Since(p.start)), ink)
}
