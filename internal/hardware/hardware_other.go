//go:build !darwin

package hardware

// hardwareModel is only implemented on macOS.
func hardwareModel() string { return "" }
