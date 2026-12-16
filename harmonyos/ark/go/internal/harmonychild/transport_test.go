//go:build harmonyos && harmony_ark

package harmonychild

import (
	"fmt"
	"io"
	"os"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// A sibling may not be able to read the new process through /proc. Bind
// the service identity and its lifetime to the same private socket.
func testHost(t *testing.T, header string) (*Process, *os.File, error) {
	t.Helper()
	fds, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_SEQPACKET|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		t.Fatal(err)
	}
	Init(fds[0])
	t.Cleanup(func() {
		control = 0
		unix.Close(fds[0])
		unix.Close(fds[1])
	})
	type reply struct {
		process *Process
		err     error
	}
	result := make(chan reply, 1)
	go func() {
		p, err := Launch('s')
		result <- reply{p, err}
	}()
	var role [1]byte
	oob := make([]byte, unix.CmsgSpace(4))
	unix.SetsockoptTimeval(fds[1], unix.SOL_SOCKET, unix.SO_RCVTIMEO, &unix.Timeval{Sec: 2})
	n, k, _, _, err := unix.Recvmsg(fds[1], role[:], oob, 0)
	if err != nil || n != 1 || role[0] != 's' {
		t.Fatalf("bad service request: %d %q %v", n, role, err)
	}
	msgs, err := unix.ParseSocketControlMessage(oob[:k])
	if err != nil || len(msgs) != 1 {
		t.Fatalf("missing file descriptor: %v", err)
	}
	rights, err := unix.ParseUnixRights(&msgs[0])
	if err != nil || len(rights) != 1 {
		t.Fatalf("invalid file descriptor: %v", err)
	}
	peer := OpenChannel(rights[0])
	t.Cleanup(func() { peer.Close() })
	if err := peer.SetDeadline(time.Now().Add(3 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := io.WriteString(peer, header); err != nil {
		t.Fatal(err)
	}
	select {
	case res := <-result:
		return res.process, peer, res.err
	case <-time.After(3 * time.Second):
		t.Fatal("no startup result")
		return nil, nil, nil
	}
}

func TestServiceLifetime(t *testing.T) {
	p, peer, err := testHost(t, fmt.Sprintf("%08d%020d", 1234, 5678))
	if err != nil || p.PID != 1234 || p.Start != "5678" || p.Exited() {
		t.Fatalf("unexpected launch: %+v %v", p, err)
	}
	defer p.Channel.Close()
	if err := p.CloseWrite(); err != nil {
		t.Fatal(err)
	}
	var signal [1]byte
	if _, err := peer.Read(signal[:]); err != io.EOF {
		t.Fatalf("stop signal: %v", err)
	}
	if p.Exited() {
		t.Fatal("our half-close cannot confirm peer exit")
	}
	peer.Close()
	select {
	case <-p.gone:
		p.Wait()
	case <-time.After(3 * time.Second):
		t.Fatal("peer exit not observed")
	}
}

func TestRejectInvalidIdentity(t *testing.T) {
	for _, header := range []string{fmt.Sprintf("%08d%020d", 1, 10), fmt.Sprintf("%08d%020d", 9, 0)} {
		if p, _, err := testHost(t, header); err == nil || p != nil {
			t.Fatal("accepted invalid bootstrap")
		}
	}
}

func TestNoArbitraryRoles(t *testing.T) {
	if _, err := Launch('a'); err == nil {
		t.Fatal("service must not create another desktop")
	}
}
