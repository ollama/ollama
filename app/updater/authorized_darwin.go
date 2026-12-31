package updater

// #include "updater_darwin.h"
import "C"

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

func submitUpdateHelper(socket string) error {
	path := C.CString(socket)
	defer C.free(unsafe.Pointer(path))
	if status := C.submitUpdateHelper(path); status != 0 {
		return fmt.Errorf("authorize macOS update (status %d)", status)
	}
	return nil
}

// Pass the installer a descriptor opened by the desktop user. The privileged
// process never opens a user-supplied archive or destination path.
func requestAuthorizedInstall(archive *os.File, original os.FileInfo, submit func(string) error) error {
	dir, err := os.MkdirTemp("/private/tmp", "ollama-install-")
	if err != nil {
		return err
	}
	defer os.Remove(dir)
	addr := &net.UnixAddr{Name: filepath.Join(dir, "update"), Net: "unix"}
	listener, err := net.ListenUnix("unix", addr)
	if err != nil {
		return err
	}
	defer listener.Close()

	if err := submit(addr.Name); err != nil {
		return err
	}
	// Submission only means launchd accepted the job. Wait for the actual
	// exchange before discarding the archive or launching the replacement.
	if err := listener.SetDeadline(time.Now().Add(30 * time.Second)); err != nil {
		return err
	}
	conn, err := listener.AcceptUnix()
	if err != nil {
		return fmt.Errorf("wait for macOS installer: %w", err)
	}
	defer conn.Close()
	uid, _, err := updatePeer(conn)
	if err != nil || uid != 0 {
		return errors.New("unexpected macOS installer")
	}
	return sendUpdate(conn, archive, original)
}

func updatePeer(conn *net.UnixConn) (uint32, int, error) {
	// File().Fd() puts the shared socket in blocking mode, defeating deadlines.
	raw, err := conn.SyscallConn()
	if err != nil {
		return 0, 0, err
	}
	var cred *unix.Xucred
	var pid int
	var peerErr error
	err = raw.Control(func(fd uintptr) {
		cred, peerErr = unix.GetsockoptXucred(int(fd), unix.SOL_LOCAL, unix.LOCAL_PEERCRED)
		if peerErr == nil {
			pid, peerErr = unix.GetsockoptInt(int(fd), unix.SOL_LOCAL, unix.LOCAL_PEERPID)
		}
	})
	if err != nil {
		return 0, 0, err
	}
	if peerErr != nil {
		return 0, 0, peerErr
	}
	return cred.Uid, pid, nil
}

func bundleFileID(info os.FileInfo) string {
	stat := info.Sys().(*syscall.Stat_t)
	return fmt.Sprintf("%d:%d", stat.Dev, stat.Ino)
}

func sendUpdate(conn *net.UnixConn, archive *os.File, original os.FileInfo) error {
	if err := conn.SetDeadline(time.Now().Add(5 * time.Minute)); err != nil {
		return err
	}
	id := []byte(bundleFileID(original))
	n, _, err := conn.WriteMsgUnix(id, unix.UnixRights(int(archive.Fd())), nil)
	if err != nil {
		return err
	}
	if n != len(id) {
		return io.ErrShortWrite
	}
	reply, err := io.ReadAll(io.LimitReader(conn, 4096))
	if err != nil {
		return fmt.Errorf("wait for macOS installation: %w", err)
	}
	switch string(reply) {
	case "ok":
		return nil
	case "obsolete":
		return ErrUpdateObsolete
	case "invalid":
		return errInvalidBundle
	case "":
		return errors.New("macOS installer exited without a result")
	default:
		return fmt.Errorf("macOS installation failed: %s", reply)
	}
}

// RunAuthorizedInstall is the entry point of the bundled one-shot installer.
func RunAuthorizedInstall(socket, parentPID string) error {
	conn, err := net.DialUnix("unix", nil, &net.UnixAddr{Name: socket, Net: "unix"})
	if err != nil {
		return err
	}
	defer conn.Close()
	_, pid, err := updatePeer(conn)
	if err != nil || strconv.Itoa(pid) != parentPID {
		return errors.New("unexpected update requester")
	}
	return installFromDesktop(conn, SystemWidePath, verifyExtractedBundle)
}

func installFromDesktop(conn *net.UnixConn, installed string, verify func(string) error) error {
	err := receiveUpdate(conn, installed, verify)
	switch {
	case err == nil:
		_, err = io.WriteString(conn, "ok")
	case errors.Is(err, ErrUpdateObsolete):
		_, _ = io.WriteString(conn, "obsolete")
	case errors.Is(err, errInvalidBundle):
		_, _ = io.WriteString(conn, "invalid")
	default:
		_, _ = io.WriteString(conn, err.Error())
	}
	return err
}

func receiveUpdate(conn *net.UnixConn, installed string, verify func(string) error) error {
	if err := conn.SetReadDeadline(time.Now().Add(30 * time.Second)); err != nil {
		return err
	}
	id := make([]byte, 64)
	control := make([]byte, unix.CmsgSpace(4))
	n, oob, flags, _, err := conn.ReadMsgUnix(id, control)
	if err != nil {
		return err
	}
	msgs, err := unix.ParseSocketControlMessage(control[:oob])
	if err != nil || len(msgs) != 1 || flags&unix.MSG_CTRUNC != 0 {
		return errors.New("missing update descriptor")
	}
	fds, err := unix.ParseUnixRights(&msgs[0])
	if err != nil || len(fds) != 1 {
		return errors.New("expected one update descriptor")
	}
	archive := os.NewFile(uintptr(fds[0]), "update.zip")
	defer archive.Close()
	original, err := os.Lstat(installed)
	if err != nil {
		return err
	}
	if !original.IsDir() || bundleFileID(original) != string(id[:n]) {
		return ErrUpdateObsolete
	}

	// Clean up any root-owned staging directory left by an interrupted privileged install.
	cleanupBundleDirs(installed)

	// Only change ownership of the verified copy inside the private staging
	// directory. Leave the installed bundle untouched until the exchange.
	return withPreparedBundle(archive, installed, verify, func(candidate string) error {
		stat := original.Sys().(*syscall.Stat_t)
		err := filepath.WalkDir(candidate, func(path string, _ os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			return os.Lchown(path, int(stat.Uid), int(stat.Gid))
		})
		if err != nil {
			return fmt.Errorf("preserve application ownership: %w", err)
		}
		return swapBundle(candidate, installed, original)
	})
}
