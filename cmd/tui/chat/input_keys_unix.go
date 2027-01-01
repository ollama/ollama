//go:build unix

package chat

import (
	"io"
	"time"

	"golang.org/x/sys/unix"
)

// Poll without consuming input so Bubble Tea can still cancel the next read.
func (in *keyInput) escapeContinues() bool {
	fds := []unix.PollFd{{Fd: int32(in.Fd()), Events: unix.POLLIN}}
	deadline := time.Now().Add(25 * time.Millisecond)
	for {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return false
		}
		n, err := unix.Poll(fds, int((remaining+time.Millisecond-1)/time.Millisecond))
		if err != unix.EINTR {
			return n > 0 && fds[0].Revents&unix.POLLIN != 0
		}
	}
}

// consoleInput is how Windows reads keys. Here they come from the file.
type consoleInput struct{ io.Reader }

func newConsoleInput() *consoleInput { return nil }

func (*consoleInput) pause()  {}
func (*consoleInput) resume() {}
