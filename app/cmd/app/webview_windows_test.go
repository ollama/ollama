//go:build windows

package main

import (
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"
)

func TestHandler(t *testing.T) {
	var got uintptr
	h := newHandler(iidNavigationStarting, func(a uintptr, _ unsafe.Pointer) { got = a })
	obj := unsafe.Pointer(h)

	if comQuery(obj, iidProcessFailed) != nil {
		t.Error("the handler answered to another handler's ID")
	}
	for _, iid := range []windows.GUID{iidUnknown, iidNavigationStarting} {
		if p := comQuery(obj, iid); p != obj {
			t.Fatalf("QueryInterface(%v) = %p, want %p", iid, p, obj)
		}
	}

	comCall(obj, 3, 42)
	if got != 42 {
		t.Errorf("the handler was called with %d, want 42", got)
	}

	// Two references came from QueryInterface, and one is ours.
	for range 2 {
		comRelease(obj)
	}
	if _, ok := handlers.Load(h); !ok {
		t.Error("the handler was dropped while it had a reference")
	}
	h.release()
	if _, ok := handlers.Load(h); ok {
		t.Error("the handler was kept after its last reference")
	}
}
