package mlxthread

import (
	"errors"
	"runtime"
	"testing"

	"golang.org/x/sys/windows"
)

func TestRaiseQoSWindows(t *testing.T) {
	type result struct {
		priority   uintptr
		throttling error
	}
	done := make(chan result)
	go func() {
		// The settings stay with this thread, so retire it with the goroutine.
		runtime.LockOSThread()
		raiseQoS()
		thread := windows.CurrentThread()
		var r result
		r.priority, _, _ = kernel32.NewProc("GetThreadPriority").Call(uintptr(thread))
		// The setting can't be read back, so check that the call succeeded.
		r.throttling = disablePowerThrottling(thread)
		done <- r
	}()
	r := <-done
	if int32(r.priority) != threadPriorityAboveNormal {
		t.Errorf("thread priority %d, want %d", int32(r.priority), threadPriorityAboveNormal)
	}
	var missing *windows.DLLError
	switch {
	case r.throttling == nil:
	case errors.As(r.throttling, &missing):
		t.Skipf("SetThreadInformation unavailable: %v", r.throttling)
	case errors.Is(r.throttling, windows.ERROR_INVALID_PARAMETER):
		// How Windows rejects an unknown information class.
		t.Skipf("thread power throttling unavailable: %v", r.throttling)
	default:
		t.Errorf("SetThreadInformation(ThreadPowerThrottling): %v", r.throttling)
	}
}
