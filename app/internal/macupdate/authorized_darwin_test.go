package macupdate

import (
	"archive/zip"
	"errors"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

type testPayload struct {
	Name string
	Body []byte
	Mode fs.FileMode
}

func versionPlist(version string) []byte {
	return []byte("<plist version=\"1.0\"><dict><key>CFBundleVersion</key><string>" + version + "</string></dict></plist>")
}

func writeTestZip(filename string, files []testPayload) error {
	fd, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer fd.Close()
	w := zip.NewWriter(fd)
	for _, file := range files {
		fh := &zip.FileHeader{Name: file.Name}
		if file.Mode != 0 {
			fh.SetMode(file.Mode)
		}
		f, err := w.CreateHeader(fh)
		if err != nil {
			return err
		}
		if _, err := f.Write(file.Body); err != nil {
			return err
		}
	}
	return w.Close()
}

func TestUpdatePeerPreservesDeadlines(t *testing.T) {
	// A full temporary path can exceed the macOS Unix socket path limit.
	t.Chdir(t.TempDir())
	addr := &net.UnixAddr{Name: "socket", Net: "unix"}
	listener, err := net.ListenUnix("unix", addr)
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	client, err := net.DialUnix("unix", nil, addr)
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	server, err := listener.AcceptUnix()
	if err != nil {
		t.Fatal(err)
	}
	defer server.Close()

	for _, conn := range []*net.UnixConn{client, server} {
		uid, pid, err := updatePeer(conn)
		if err != nil || uid != uint32(os.Geteuid()) || pid != os.Getpid() {
			t.Fatalf("peer uid=%d pid=%d err=%v", uid, pid, err)
		}
	}
	// Wake a blocking socket if a regression prevents the deadline from firing.
	stop := time.AfterFunc(time.Second, func() { server.CloseWrite() })
	defer stop.Stop()
	if err := client.SetReadDeadline(time.Now().Add(10 * time.Millisecond)); err != nil {
		t.Fatal(err)
	}
	if _, err := client.Read(make([]byte, 1)); !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("read from silent peer: %v", err)
	}
}

func TestAuthorizedInstall(t *testing.T) {
	const binary = "Contents/MacOS/Ollama"
	for _, tc := range []string{"success", "downgrade", "invalid signature", "replaced during prompt", "replaced during verification", "cancelled", "helper exit"} {
		t.Run(tc, func(t *testing.T) {
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			parent := t.TempDir()
			installed := filepath.Join(parent, ArchiveRoot)
			create := func(version string) {
				check(os.MkdirAll(filepath.Join(installed, "Contents/MacOS"), 0o755))
				build := "1.0.0"
				if tc == "downgrade" {
					build = "3.0.0"
				}
				check(os.WriteFile(filepath.Join(installed, "Contents/Info.plist"), versionPlist(build), 0o644))
				check(os.WriteFile(filepath.Join(installed, binary), []byte(version), 0o755))
			}
			create("old")
			before, err := os.Lstat(installed)
			check(err)
			archive := filepath.Join(t.TempDir(), "update.zip")
			check(writeTestZip(archive, []testPayload{
				{Name: "Ollama.app/Contents/Info.plist", Body: versionPlist("2.0.0"), Mode: 0o644},
				{Name: "Ollama.app/" + binary, Body: []byte("new"), Mode: 0o755},
				{Name: "Ollama.app/Contents/link", Body: []byte("MacOS/Ollama"), Mode: os.ModeSymlink},
			}))
			file, err := os.Open(archive)
			check(err)
			defer file.Close()

			if tc == "cancelled" {
				cancelled := errors.New("cancelled")
				err := RequestAuthorizedInstall(file, before, func(string) error { return cancelled })
				if !errors.Is(err, cancelled) {
					t.Fatalf("cancelled authorization: %v", err)
				}
				if _, err := os.Stat(archive); err != nil {
					t.Fatal(err)
				}
			} else {
				// The helper must use the original descriptor, even if the
				// cached path no longer refers to the downloaded file.
				check(os.Rename(archive, archive+".previous"))
				check(os.WriteFile(archive, []byte("unrelated"), 0o600))
				replace := func() {
					check(os.Rename(installed, installed+".previous"))
					create("manual")
				}
				if tc == "replaced during prompt" {
					replace()
				}
				if tc == "success" {
					// Simulate a leftover staging directory from an interrupted privileged install.
					stale := filepath.Join(parent, TempPrefix+"99")
					check(os.MkdirAll(filepath.Join(stale, ArchiveRoot, "Contents"), 0o700))
					check(os.Chmod(stale, 0o700))
				}
				desktop, installer := updateSockets(t)
				result := make(chan error, 1)
				go func() {
					result <- sendUpdate(desktop, file, before)
				}()
				verified := false
				var helperErr error
				if tc != "helper exit" {
					helperErr = installFromDesktop(installer, installed, func(candidate string) error {
						verified = true
						if tc == "invalid signature" {
							return errors.New("unexpected signer")
						}
						if tc == "replaced during verification" {
							replace()
						}
						return nil
					})
				}
				check(installer.Close())
				err := <-result
				if (err == nil) != (tc == "success") || (helperErr == nil) != (tc == "success" || tc == "helper exit") {
					t.Fatalf("desktop: %v, helper: %v", err, helperErr)
				}
				if errors.Is(err, ErrInvalidBundle) != (tc == "invalid signature") {
					t.Fatalf("wrong failure classification: %v", err)
				}
				if errors.Is(err, ErrObsolete) != (tc == "downgrade" || tc == "replaced during prompt" || tc == "replaced during verification") {
					t.Fatalf("wrong obsolete result: %v", err)
				}
				if verified != (tc != "replaced during prompt" && tc != "helper exit") {
					t.Fatalf("verification called = %t", verified)
				}
			}

			want := "old"
			switch tc {
			case "success":
				want = "new"
				original := before.Sys().(*syscall.Stat_t)
				for _, path := range []string{"", binary, "Contents/link"} {
					info, err := os.Lstat(filepath.Join(installed, path))
					check(err)
					stat := info.Sys().(*syscall.Stat_t)
					if stat.Uid != original.Uid || stat.Gid != original.Gid {
						t.Fatalf("ownership changed on %s", path)
					}
				}
			case "replaced during prompt", "replaced during verification":
				want = "manual"
			}
			data, err := os.ReadFile(filepath.Join(installed, binary))
			check(err)
			if string(data) != want {
				t.Fatalf("installed %q, want %q", data, want)
			}
			left, err := filepath.Glob(filepath.Join(parent, TempPrefix+"*"))
			check(err)
			if len(left) != 0 {
				t.Fatalf("left staging directories: %v", left)
			}
		})
	}
}

func updateSockets(t *testing.T) (*net.UnixConn, *net.UnixConn) {
	t.Helper()
	fds, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM, 0)
	if err != nil {
		t.Fatal(err)
	}
	wrap := func(fd int) *net.UnixConn {
		f := os.NewFile(uintptr(fd), "update")
		defer f.Close()
		c, err := net.FileConn(f)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { c.Close() })
		return c.(*net.UnixConn)
	}
	return wrap(fds[0]), wrap(fds[1])
}
