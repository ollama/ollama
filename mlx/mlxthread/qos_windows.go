package mlxthread

import (
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	kernel32                 = windows.NewLazySystemDLL("kernel32.dll")
	procSetThreadInformation = kernel32.NewProc("SetThreadInformation")
	procSetThreadPriority    = kernel32.NewProc("SetThreadPriority")
)

const (
	threadPowerThrottling               = 3 // THREAD_INFORMATION_CLASS ThreadPowerThrottling
	threadPowerThrottlingCurrentVersion = 1
	threadPowerThrottlingExecutionSpeed = 1
	threadPriorityAboveNormal           = 1
)

// threadPowerThrottlingState is THREAD_POWER_THROTTLING_STATE.
type threadPowerThrottlingState struct {
	Version     uint32
	ControlMask uint32
	StateMask   uint32
}

// raiseQoS marks the calling thread as latency critical. The MLX worker
// builds and submits every GPU command buffer, so a token's latency includes
// its CPU time. Opting out of execution-speed throttling (EcoQoS) stops
// Windows from treating it as background work that may run on efficiency
// cores at low clocks, and an above-normal priority keeps it ahead of
// ordinary work under contention, much as macOS's user-interactive QoS class
// does. Neither needs privilege; failures, such as on Windows versions
// without power throttling, are ignored.
func raiseQoS() {
	thread := windows.CurrentThread()
	if procSetThreadInformation.Find() == nil {
		state := threadPowerThrottlingState{
			Version:     threadPowerThrottlingCurrentVersion,
			ControlMask: threadPowerThrottlingExecutionSpeed,
			StateMask:   0, // controlled and off: never throttle this thread
		}
		procSetThreadInformation.Call(uintptr(thread), threadPowerThrottling, uintptr(unsafe.Pointer(&state)), unsafe.Sizeof(state))
	}
	if procSetThreadPriority.Find() == nil {
		procSetThreadPriority.Call(uintptr(thread), threadPriorityAboveNormal)
	}
}
