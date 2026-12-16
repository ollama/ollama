//go:build harmonyos && harmony_ark

// Package harmonychild launches one typed service through its owning HAP.
// Only the application host can create an Ark child. The control socket and
// per-launch private channel are never named in the filesystem.
package harmonychild

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/sys/unix"
)

const Root = "/data/storage/el1/bundle/libs/arm64"

var control int
var launchMu sync.Mutex

func Init(fd int) {
	control = fd
	unix.CloseOnExec(fd)
}

func OpenChannel(fd int) *os.File {
	unix.CloseOnExec(fd)
	if err := unix.SetNonblock(fd, true); err != nil {
		panic(err)
	}
	return os.NewFile(uintptr(fd), "service-channel")
}

type Process struct {
	PID      int
	Start    string
	Channel  *os.File
	lifetime int
	gone     chan struct{}
}

func Ticks(pid int) (string, error) {
	if pid <= 1 {
		return "", errors.New("invalid service PID")
	}
	path := "/proc/" + strconv.Itoa(pid)
	var s unix.Stat_t
	if err := unix.Stat(path, &s); err != nil {
		return "", err
	}
	if s.Uid != uint32(os.Getuid()) {
		return "", errors.New("unexpected service UID")
	}
	b, err := os.ReadFile(path + "/stat")
	if err != nil {
		return "", err
	}
	end := strings.LastIndexByte(string(b), ')')
	if end < 1 {
		return "", errors.New("invalid service stat")
	}
	words := strings.Fields(string(b[end+1:]))
	if len(words) < 20 {
		return "", errors.New("short service stat")
	}
	if words[0] == "Z" {
		return "", os.ErrNotExist
	}
	return words[19], nil
}

// CloseWrite signals shutdown even while the monitor holds a duplicate
// descriptor. Calling Close alone would leave the other endpoint waiting.
func (p *Process) CloseWrite() error {
	raw, err := p.Channel.SyscallConn()
	if err != nil {
		return err
	}
	var result error
	if err := raw.Control(func(fd uintptr) {
		result = unix.Shutdown(int(fd), unix.SHUT_WR)
	}); err != nil {
		return err
	}
	return result
}

func (p *Process) Exited() bool {
	select {
	case <-p.gone:
		return true
	default:
		return false
	}
}

func (p *Process) Wait() { <-p.gone }

// Only a hangup confirms that the service has gone away. A failed poll
// must keep the host's shutdown gate closed until ownership is resolved.
func (p *Process) monitor() {
	defer unix.Close(p.lifetime)
	fds := []unix.PollFd{{Fd: int32(p.lifetime), Events: unix.POLLRDHUP}}
	for {
		n, err := unix.Poll(fds, -1)
		if err == unix.EINTR {
			continue
		}
		if err != nil || n < 1 {
			return
		}
		if fds[0].Revents&(unix.POLLHUP|unix.POLLRDHUP) != 0 {
			close(p.gone)
			return
		}
		if fds[0].Revents&(unix.POLLERR|unix.POLLNVAL) != 0 {
			return
		}
	}
}

func Launch(role byte) (*Process, error) {
	launchMu.Lock()
	defer launchMu.Unlock()
	if role != 'c' && role != 's' && role != 'l' {
		return nil, errors.New("unknown Ark service")
	}
	if control < 3 {
		return nil, errors.New("no service host")
	}
	pair, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	if err = unix.Sendmsg(control, []byte{role}, unix.UnixRights(pair[1]), nil, unix.MSG_NOSIGNAL|unix.MSG_DONTWAIT); err != nil {
		unix.Close(pair[0])
		unix.Close(pair[1])
		return nil, fmt.Errorf("requesting Ark service: %w", err)
	}
	unix.Close(pair[1])
	f := OpenChannel(pair[0])
	ok := false
	defer func() {
		if !ok {
			f.Close()
		}
	}()
	// The bootstrap writes its actual pid to the private socket before it
	// touches the service. The host validates it against the platform PID.
	var header [28]byte
	if err = f.SetReadDeadline(time.Now().Add(12 * time.Second)); err != nil {
		return nil, err
	}
	if _, err = io.ReadFull(f, header[:]); err != nil {
		return nil, fmt.Errorf("service %c startup: %w", role, err)
	}
	if err = f.SetReadDeadline(time.Time{}); err != nil {
		return nil, err
	}
	pid, err := strconv.Atoi(string(header[:8]))
	if err != nil || pid <= 1 {
		return nil, errors.New("invalid service identity")
	}
	ticks, err := strconv.ParseUint(string(header[8:]), 10, 64)
	if err != nil || ticks == 0 {
		return nil, errors.New("invalid service start time")
	}
	lifetime, err := unix.Dup(pair[0])
	if err != nil {
		return nil, err
	}
	unix.CloseOnExec(lifetime)
	ok = true
	p := &Process{
		PID: pid, Start: strconv.FormatUint(ticks, 10),
		Channel: f, lifetime: lifetime, gone: make(chan struct{}),
	}
	go p.monitor()
	return p, nil
}
