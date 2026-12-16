//go:build windows

package llm

import (
	"net"
	"os"
	"syscall"
	"testing"
)

func TestIsDroppedConnectionWindows(t *testing.T) {
	for _, errno := range []syscall.Errno{syscall.WSAECONNRESET, syscall.WSAECONNABORTED} {
		err := &net.OpError{Op: "write", Net: "tcp", Err: os.NewSyscallError("wsasend", errno)}
		if !isDroppedConnection(err) {
			t.Errorf("isDroppedConnection(%v) = false, want true", err)
		}
	}

	// 10061 is WSAECONNREFUSED, which the syscall package does not name.
	refused := &net.OpError{Op: "dial", Net: "tcp", Err: os.NewSyscallError("connectex", syscall.Errno(10061))}
	if isDroppedConnection(refused) {
		t.Errorf("isDroppedConnection(%v) = true, want false", refused)
	}
}
