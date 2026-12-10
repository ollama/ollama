package hardware

import "syscall"

// hardwareModel reads the hw.model sysctl.
func hardwareModel() string {
	model, _ := syscall.Sysctl("hw.model")
	return model
}
