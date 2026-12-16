//go:build !windows

package llm

func isDroppedConnectionPlatform(error) bool { return false }
