//go:build windows

package server

import (
	"golang.org/x/sys/windows"
)

// Prevent Windows from sleeping while the server is running
func preventWindowsSleep() (uint32, error) {
	const (
		ES_CONTINUOUS       = 0x80000000
		ES_SYSTEM_REQUIRED  = 0x00000001
	)
	return windows.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
}

func restoreWindowsSleep(prevState uint32) error {
	_, err := windows.SetThreadExecutionState(prevState)
	return err
}
