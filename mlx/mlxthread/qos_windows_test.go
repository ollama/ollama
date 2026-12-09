package mlxthread

import (
	"runtime"
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"
)

func TestRaiseQoSWindows(t *testing.T) {
	type result struct {
		priority             uintptr
		state                threadPowerThrottlingState
		throttling, readable bool
	}
	done := make(chan result)
	go func() {
		// The settings stay with this thread, so retire it with the goroutine.
		runtime.LockOSThread()
		raiseQoS()
		thread := windows.CurrentThread()
		var r result
		r.priority, _, _ = kernel32.NewProc("GetThreadPriority").Call(uintptr(thread))
		get := kernel32.NewProc("GetThreadInformation")
		if r.throttling = get.Find() == nil && procSetThreadInformation.Find() == nil; r.throttling {
			// The query fails unless the caller names the struct version.
			r.state.Version = threadPowerThrottlingCurrentVersion
			ok, _, _ := get.Call(uintptr(thread), threadPowerThrottling, uintptr(unsafe.Pointer(&r.state)), unsafe.Sizeof(r.state))
			r.readable = ok != 0
		}
		done <- r
	}()
	r := <-done
	if int32(r.priority) != threadPriorityAboveNormal {
		t.Errorf("thread priority %d, want %d", int32(r.priority), threadPriorityAboveNormal)
	}
	if !r.throttling {
		t.Skip("thread power throttling unavailable")
	}
	if !r.readable {
		t.Fatal("GetThreadInformation(ThreadPowerThrottling) failed")
	}
	if r.state.ControlMask&threadPowerThrottlingExecutionSpeed == 0 || r.state.StateMask&threadPowerThrottlingExecutionSpeed != 0 {
		t.Errorf("power throttling state %+v, want execution speed controlled and off", r.state)
	}
}
