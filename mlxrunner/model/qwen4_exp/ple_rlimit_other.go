//go:build !darwin && !linux

package qwen4_exp

// raiseOpenFileLimit is a no-op where the platform has no portable limit to
// raise; the shard opens surface any failure themselves.
func raiseOpenFileLimit(int) {}
