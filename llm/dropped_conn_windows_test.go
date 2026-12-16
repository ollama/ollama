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

	refused := &net.OpError{Op: "dial", Net: "tcp", Err: os.NewSyscallError("connectex", syscall.Errno(10061)) // WSAECONNREFUSED}
	if isDroppedConnection(refused) {
		t.Errorf("isDroppedConnection(%v) = true, want false", refused)
	}
}
