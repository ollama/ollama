//go:build !darwin && !linux && !windows

package catalog

// Memory returns zero where this computer's memory isn't known, so every
// model fits.
func Memory() uint64 { return 0 }

// Machine is unknown here.
func Machine() string { return "" }
