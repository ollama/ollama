//go:build !unix

package chat

func (*keyInput) escapeContinues() bool { return false }
