//go:build windows

package llm

import (
	"errors"
	"syscall"
)

// isDroppedConnectionPlatform matches the Winsock codes for a connection
// closed by the peer. syscall.EPIPE and syscall.ECONNRESET are invented values
// on Windows, so they never match a real socket error.
func isDroppedConnectionPlatform(err error) bool {
	return errors.Is(err, syscall.WSAECONNRESET) || errors.Is(err, syscall.WSAECONNABORTED)
}
