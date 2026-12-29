package chat

import (
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"
)

func TestWriteSystemClipboard(t *testing.T) {
	useTestClipboard(t)

	for _, tt := range []struct{ text, want string }{
		{"plain text", "plain text"},
		{"café — “quoted”", "café — “quoted”"},
		{"你好世界", "你好世界"},
		{"done 👍", "done 👍"},
		{"one\ntwo\r\nthree\n", "one\r\ntwo\r\nthree\r\n"},
	} {
		if err := writeSystemClipboard(t.Context(), tt.text); err != nil {
			t.Fatalf("copy %q: %v", tt.text, err)
		}
		if got := readTestClipboard(t); got != tt.want {
			t.Errorf("copied %q, but the clipboard has %q", tt.text, got)
		}
	}
}

// useTestClipboard gives the test a window station of its own. Each has its own
// clipboard, so what the person running the tests copied stays where it is.
func useTestClipboard(t *testing.T) {
	t.Helper()
	const (
		allAccess  = 0x37f // WINSTA_ALL_ACCESS
		objectName = 2     // UOI_NAME
	)
	user32 := windows.NewLazySystemDLL("user32.dll")
	setStation := user32.NewProc("SetProcessWindowStation")

	before, _, err := user32.NewProc("GetProcessWindowStation").Call()
	if before == 0 {
		t.Fatal(err)
	}
	station, _, err := user32.NewProc("CreateWindowStationW").Call(0, 0, allAccess, 0)
	if station == 0 {
		t.Skipf("no window station for the test: %v", err)
	}
	if ok, _, err := setStation.Call(station); ok == 0 {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_, _, _ = setStation.Call(before)
		_, _, _ = user32.NewProc("CloseWindowStation").Call(station)
	})

	var name [128]uint16
	if ok, _, err := user32.NewProc("GetUserObjectInformationW").Call(station, objectName, uintptr(unsafe.Pointer(&name[0])), unsafe.Sizeof(name), 0); ok == 0 {
		t.Fatal(err)
	}
	if got := windows.UTF16ToString(name[:]); got == "WinSta0" {
		t.Fatal("this is the clipboard people use")
	}
}

func readTestClipboard(t *testing.T) string {
	t.Helper()
	const unicodeText = 13 // CF_UNICODETEXT
	user32 := windows.NewLazySystemDLL("user32.dll")
	kernel32 := windows.NewLazySystemDLL("kernel32.dll")
	if ok, _, err := user32.NewProc("OpenClipboard").Call(0); ok == 0 {
		t.Fatal(err)
	}
	defer func() { _, _, _ = user32.NewProc("CloseClipboard").Call() }()
	data, _, err := user32.NewProc("GetClipboardData").Call(unicodeText)
	if data == 0 {
		t.Fatal(err)
	}
	size, _, _ := kernel32.NewProc("GlobalSize").Call(data)
	text := make([]uint16, size/2)
	from, _, err := kernel32.NewProc("GlobalLock").Call(data)
	if from == 0 {
		t.Fatal(err)
	}
	defer func() { _, _, _ = kernel32.NewProc("GlobalUnlock").Call(data) }()
	_, _, _ = kernel32.NewProc("RtlMoveMemory").Call(uintptr(unsafe.Pointer(&text[0])), from, size)
	return windows.UTF16ToString(text)
}
