//go:build !darwin || !cgo

package chat

func systemDark() bool { return false }
