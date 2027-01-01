package updater

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/app/internal/macupdate"
	"golang.org/x/sys/unix"
)

func versionPlist(version string) []byte {
	return []byte("<plist version=\"1.0\"><dict><key>CFBundleVersion</key><string>" + version + "</string></dict></plist>")
}

func TestFailedRelaunchAllowsWindow(t *testing.T) {
	u := testUpdater(t)
	if !u.beginStartupRestart() {
		t.Fatal("could not begin restart")
	}
	u.markUpgraded()
	u.RelaunchFailed()
	if !u.WindowOpening() || u.AfterUpgrade() {
		t.Fatal("failed relaunch left this copy blocked or the next launch hidden")
	}
}

func TestInstallBundle(t *testing.T) {
	const binary = "Contents/MacOS/Ollama"
	for _, test := range []string{
		"success", "symlink", "newer installed", "same version", "corrupt archive",
		"invalid signature", "failed exchange", "read-only contents", "protected parent",
		"disabled during verification", "window during verification", "unpacked", "unpacked copy changed",
	} {
		t.Run(test, func(t *testing.T) {
			dir := t.TempDir()
			installed := filepath.Join(dir, "Ollama 2.app")
			if err := os.MkdirAll(filepath.Join(installed, "Contents", "MacOS"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(installed, binary), []byte("old"), 0o755); err != nil {
				t.Fatal(err)
			}
			version := "1.0.0"
			if test == "newer installed" {
				version = "3.0.0"
			} else if test == "same version" {
				version = "2.0.0"
			}
			if err := os.WriteFile(filepath.Join(installed, "Contents/Info.plist"), versionPlist(version), 0o644); err != nil {
				t.Fatal(err)
			}
			entry := installed
			if test == "symlink" {
				entry = filepath.Join(t.TempDir(), "Ollama.app")
				if err := os.Symlink(installed, entry); err != nil {
					t.Fatal(err)
				}
			}
			archive := filepath.Join(t.TempDir(), "update.zip")
			if err := zipCreationHelper(archive, []testPayload{
				{Name: "Ollama.app/Contents/Info.plist", Body: versionPlist("2.0.0"), Mode: 0o644},
				{Name: "Ollama.app/" + binary, Body: []byte("new"), Mode: 0o755},
				{Name: "Ollama.app/Contents/Resources/link", Body: []byte("../MacOS/Ollama"), Mode: os.ModeSymlink},
			}); err != nil {
				t.Fatal(err)
			}
			if test == "corrupt archive" {
				// Change the stored payload without updating the ZIP checksum.
				data, err := os.ReadFile(archive)
				if err != nil {
					t.Fatal(err)
				}
				data = bytes.Replace(data, []byte("new"), []byte("bad"), 1)
				if err := os.WriteFile(archive, data, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			check := func(path, want string) {
				t.Helper()
				if data, err := os.ReadFile(path); err != nil || string(data) != want {
					t.Fatalf("read %s = %q, %v, want %q", path, data, err, want)
				}
			}
			if test == "protected parent" {
				if os.Geteuid() == 0 {
					t.Skip("root can write read-only directories")
				}
				if err := os.Chmod(dir, 0o555); err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
			}
			unpacked := filepath.Join(filepath.Dir(archive), "Ollama.app")
			if strings.HasPrefix(test, "unpacked") {
				if err := macupdate.ExtractAndVerify(t.Context(), archive, filepath.Dir(archive), func(string) error { return nil }); err != nil {
					t.Fatal(err)
				}
			}
			if test == "unpacked" {
				// Installing must not need the archive's contents again.
				if err := os.Truncate(archive, 0); err != nil {
					t.Fatal(err)
				}
			}
			u := testUpdater(t)
			verified := false
			err := u.installBundle(archive, entry, false, func(candidate string) error {
				if test == "unpacked copy changed" && candidate == unpacked {
					return errors.New("signature rejected")
				}
				check(filepath.Join(installed, binary), "old")
				check(filepath.Join(candidate, "Contents/Resources/link"), "new")
				verified = true
				switch test {
				case "invalid signature":
					return errors.New("signature rejected")
				case "disabled during verification":
					u.store = testStore{enabled: false}
				case "window during verification":
					if !u.WindowOpening() {
						t.Fatal("the window should open during verification")
					}
				case "read-only contents":
					if os.Geteuid() == 0 {
						t.Skip("root can write read-only directories")
					}
					contents := filepath.Join(installed, "Contents")
					if err := os.Chmod(contents, 0o555); err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() { _ = os.Chmod(contents, 0o755) })
				case "failed exchange":
					// Force the atomic rename itself to fail.
					if err := os.RemoveAll(candidate); err != nil {
						t.Fatal(err)
					}
				}
				return nil
			})
			success := test == "success" || test == "symlink" || strings.HasPrefix(test, "unpacked")
			if (err == nil) != success || verified != (test != "corrupt archive" && test != "protected parent") {
				t.Fatalf("installBundle error = %v, verified = %v", err, verified)
			}
			if test == "protected parent" && !mayAuthorizeReplacement(SystemWidePath, true, err) {
				t.Fatalf("staging failure did not qualify for authorization: %v", err)
			}
			if errors.Is(err, ErrUpdateObsolete) != (test == "newer installed" || test == "same version") {
				t.Fatalf("obsolete result: %v", err)
			}
			invalid := test == "corrupt archive" || test == "invalid signature"
			if errors.Is(err, errInvalidBundle) != invalid {
				t.Fatalf("expected invalid=%v for install error %v", invalid, err)
			}
			discard := invalid || errors.Is(err, ErrUpdateObsolete)
			if test == "disabled during verification" && !errors.Is(err, errAutomaticUpdatesDisabled) {
				t.Fatalf("did not recheck preference before swapping: %v", err)
			}
			if test == "window during verification" && !errors.Is(err, errWindowOpened) {
				t.Fatalf("did not defer to the open window: %v", err)
			}
			if u.WindowOpening() == success {
				t.Fatalf("the window should be blocked only after a successful swap, got %v", err)
			}
			if test == "symlink" {
				if target, err := os.Readlink(entry); err != nil || target != installed {
					t.Fatalf("installation link changed: %q, %v", target, err)
				}
			}
			if !success {
				check(filepath.Join(installed, binary), "old")
			}
			if !success && !discard {
				// A deferred update must still work from the menu using the same ZIP.
				if test == "protected parent" {
					if err := os.Chmod(dir, 0o755); err != nil {
						t.Fatal(err)
					}
				}
				if test == "read-only contents" {
					if err := os.Chmod(filepath.Join(installed, "Contents"), 0o755); err != nil {
						t.Fatal(err)
					}
				}
				if err := u.installBundle(archive, entry, true, func(candidate string) error {
					check(filepath.Join(candidate, binary), "new")
					return nil
				}); err != nil {
					t.Fatalf("manual retry: %v", err)
				}
			}
			if !discard {
				check(filepath.Join(installed, binary), "new")
			}
			if entries, err := os.ReadDir(dir); err != nil || len(entries) != 1 {
				t.Fatalf("leftover staging files %v, %v", entries, err)
			}
		})
	}
}

func TestAuthorizeOnlyInteractiveSystemReplacement(t *testing.T) {
	if !mayAuthorizeReplacement(SystemWidePath, true, os.ErrPermission) ||
		mayAuthorizeReplacement(SystemWidePath, false, os.ErrPermission) ||
		mayAuthorizeReplacement("/Applications/Ollama 2.app", true, os.ErrPermission) ||
		mayAuthorizeReplacement(SystemWidePath, true, unix.EROFS) ||
		mayAuthorizeReplacement(SystemWidePath, true, errors.Join(errInvalidBundle, os.ErrPermission)) ||
		mayAuthorizeReplacement(SystemWidePath, true, os.ErrNotExist) {
		t.Fatal("unexpected authorization decision")
	}
}

func TestManualReplacementBeforeInstall(t *testing.T) {
	u := testUpdater(t)
	u.bundlePath = filepath.Join(t.TempDir(), "Ollama.app")
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(os.Mkdir(u.bundlePath, 0o755))
	info, err := os.Stat(u.bundlePath)
	check(err)
	u.runningBundle = info
	archive := filepath.Join(u.stageDir, "update-1", installerName)
	check(os.MkdirAll(filepath.Dir(archive), 0o700))
	check(os.WriteFile(archive, []byte("must not be extracted"), 0o600))
	publishFixture(t, u, archive)

	check(os.Rename(u.bundlePath, u.bundlePath+".old"))
	check(os.Mkdir(u.bundlePath, 0o755))
	manual, err := os.Stat(u.bundlePath)
	check(err)
	if err := u.Install(InstallOptions{}); !errors.Is(err, ErrUpdateObsolete) {
		t.Fatalf("expected obsolete download before extraction, got %v", err)
	}
	after, err := os.Stat(u.bundlePath)
	check(err)
	if !os.SameFile(manual, after) || hasPending(t, u) {
		t.Fatal("manual installation replaced or stale offer retained")
	}
	for _, path := range []string{archive, u.markerFile()} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("unexpected %s: %v", path, err)
		}
	}
}

func TestInstallAtStartupRejectsInvalidSignature(t *testing.T) {
	u := testUpdater(t)
	u.bundlePath = filepath.Join(t.TempDir(), "Ollama.app")
	if err := os.Mkdir(u.bundlePath, 0o755); err != nil {
		t.Fatal(err)
	}
	bundle := filepath.Join(u.stageDir, "update-1", installerName)
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := zipCreationHelper(bundle, []testPayload{{Name: "Ollama.app/Contents/MacOS/Ollama", Body: []byte("unsigned")}}); err != nil {
		t.Fatal(err)
	}
	publishFixture(t, u, bundle)
	if _, err := u.InstallAtStartup(false); !errors.Is(err, errInvalidBundle) {
		t.Fatalf("rejected update would trigger a relaunch: %v", err)
	}
	for _, path := range []string{bundle, u.markerFile()} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("unexpected %s: %v", path, err)
		}
	}
}

func TestInstallCancelsDownload(t *testing.T) {
	for _, mode := range []string{"manual", "startup"} {
		t.Run(mode, func(t *testing.T) {
			u := testUpdater(t)
			u.bundlePath = filepath.Join(t.TempDir(), "Ollama.app")
			if err := os.Mkdir(u.bundlePath, 0o755); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(u.stageDir, "update-1", installerName)
			if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
				t.Fatal(err)
			}
			// The ready archive is deliberately invalid. Reaching extraction proves
			// the installation acquired the lock and selected it.
			if err := os.WriteFile(path, []byte("invalid archive"), 0o600); err != nil {
				t.Fatal(err)
			}
			publishFixture(t, u, path)
			started := make(chan struct{})
			u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodHead {
					return response(200, ""), nil
				}
				close(started)
				<-req.Context().Done()
				return nil, req.Context().Err()
			})
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan error, 1)
			go func() {
				done <- u.Download(ctx, testRelease())
			}()
			<-started
			var err error
			if mode == "startup" {
				_, err = u.InstallAtStartup(false)
			} else {
				err = u.Install(InstallOptions{})
			}
			if !errors.Is(err, errInvalidBundle) {
				cancel()
				t.Errorf("install did not reach the pending archive: %v", err)
			}
			if err := <-done; !errors.Is(err, context.Canceled) {
				t.Fatalf("download was not canceled: %v", err)
			}
		})
	}
}

func TestVerifyDownloadFailures(t *testing.T) {
	u := testUpdater(t)
	tmpDir := t.TempDir()
	tests := []struct {
		n        string
		in       []testPayload
		expected string
	}{
		{"wrong root", []testPayload{{Name: "Another.app/Contents/Ollama"}}, "bundle contains invalid path"},
		{"cyclic links", []testPayload{
			{Name: "Ollama.app/a", Body: []byte("b"), Mode: os.ModeSymlink},
			{Name: "Ollama.app/b", Body: []byte("a"), Mode: os.ModeSymlink},
		}, "bundle contains invalid symlink"},
		{"invalid symlink target", []testPayload{
			{
				Name: "Ollama.app/",
				Body: []byte{},
			}, {
				Name: "Ollama.app/Resources/ollama",
				Body: []byte("cli payload here"),
			}, {
				Name: "Ollama.app/Contents/MacOS/Ollama",
				Body: []byte("../../../../invalid-target"),
				Mode: os.ModeSymlink,
			},
		}, "bundle contains invalid symlink"},
		{"invalid archive symlink target", []testPayload{
			{
				Name: "Ollama.app/Contents/MacOS/Ollama",
				Body: []byte("../../../invalid-target"),
				Mode: os.ModeSymlink,
			},
		}, "bundle contains invalid symlink"},
		{"absolute", []testPayload{{
			Name: "Ollama.app/Contents/MacOS/Ollama",
			Body: []byte("/etc/foo"),
			Mode: os.ModeSymlink,
		}}, "bundle contains absolute"},
		{"invalid relative file", []testPayload{{
			Name: "Ollama.app/../invalid-entry",
			Body: []byte("payload"),
		}}, "bundle contains invalid path"},
		{"invalid relative directory", []testPayload{{
			Name: "Ollama.app/../invalid-entry/",
			Body: []byte{},
		}}, "bundle contains invalid path"},
		{"absolute file", []testPayload{{
			Name: filepath.Join(tmpDir, "invalid-entry"),
			Body: []byte("payload"),
		}}, "bundle contains invalid path"},
		{"missing", []testPayload{{
			Name: "Ollama.app/Contents/MacOS/Ollama",
			Body: []byte("../nothere"),
			Mode: os.ModeSymlink,
		}}, "no such file or directory"},
		{"unsigned", []testPayload{{
			Name: "Ollama.app/Contents/MacOS/Ollama",
			Body: []byte{0xfa, 0xcf, 0xfe, 0xed, 0x00, 0x0c, 0x01, 0x00},
		}}, "signature verification failed"},
	}

	for _, tt := range tests {
		t.Run(tt.n, func(t *testing.T) {
			bundle := filepath.Join(t.TempDir(), "ollama-darwin.zip")
			if err := zipCreationHelper(bundle, tt.in); err != nil {
				t.Fatal(err)
			}
			err := u.verifyDownload(t.Context(), bundle)
			if err == nil || !strings.Contains(err.Error(), tt.expected) {
				t.Fatalf("expected \"%s\" got %s", tt.expected, err)
			}
			if _, err := os.Stat(filepath.Join(tmpDir, "invalid-entry")); err == nil {
				t.Fatal("invalid bundle path wrote unexpected file")
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("unexpected stat error for invalid file: %s", err)
			}
		})
	}
}

func TestVerifyDownloadCancelsDuringExtraction(t *testing.T) {
	u := testUpdater(t)
	bundle := filepath.Join(u.stageDir, "update-1", installerName)
	if err := os.MkdirAll(filepath.Dir(bundle), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := zipCreationHelper(bundle, []testPayload{{
		Name: "Ollama.app/Contents/MacOS/Ollama",
		Body: []byte("payload"),
	}}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := u.verifyDownload(ctx, bundle); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled verifyDownload returned %v, want context.Canceled", err)
	}
}

type testPayload struct {
	Name string
	Body []byte
	Mode fs.FileMode
}

func zipCreationHelper(filename string, files []testPayload) error {
	fd, err := os.Create(filename)
	if err != nil {
		return err
	}

	defer fd.Close()
	w := zip.NewWriter(fd)
	for _, file := range files {
		fh := &zip.FileHeader{
			Name:  file.Name,
			Flags: 0,
		}
		if file.Mode != 0 {
			fh.SetMode(file.Mode)
		}
		f, err := w.CreateHeader(fh)
		if err != nil {
			return err
		}
		_, err = f.Write(file.Body)
		if err != nil {
			return err
		}
	}
	return w.Close()
}

func TestAlreadyMoved(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal("failed to find executable path")
	}
	tmpDir := t.TempDir()
	testApp := filepath.Join(tmpDir, "Ollama.app")
	err = os.MkdirAll(filepath.Join(testApp, "Contents", "MacOS"), 0o755)
	if err != nil {
		t.Fatal("failed to create Contents dir")
	}
	systemPath := testApp
	testBinary := filepath.Join(testApp, "Contents", "MacOS", "Ollama")
	if err := os.Symlink(exe, testBinary); err != nil {
		t.Fatalf("failed to create symlink to executable: %s", err)
	}

	bundle := alreadyMoved(systemPath)
	if bundle != testApp {
		t.Fatalf("expected %s, got %s", testApp, bundle)
	}

	// "Keep scenario"
	testApp = filepath.Join(tmpDir, "Ollama 2.app")
	err = os.MkdirAll(filepath.Join(testApp, "Contents", "MacOS"), 0o755)
	if err != nil {
		t.Fatal("failed to create Contents dir")
	}
	testBinary = filepath.Join(testApp, "Contents", "MacOS", "Ollama")
	if err := os.Symlink(exe, testBinary); err != nil {
		t.Fatalf("failed to create symlink to executable: %s", err)
	}

	bundle = alreadyMoved(systemPath)
	if bundle != testApp {
		t.Fatalf("expected %s, got %s", testApp, bundle)
	}
}

func TestTranslocatedFrom(t *testing.T) {
	const root = "/private/var/folders/test/T/AppTranslocation/UUID"
	const bundle = "/Applications/Ollama.app"
	const exe = root + "/d/Ollama.app/Contents/MacOS/Ollama"
	const kept = "/Applications/Ollama 2.app"
	const keptExe = root + "/d/Ollama 2.app/Contents/MacOS/Ollama"

	for _, tc := range []struct {
		name, path, candidate, source, fsType string
		flags                                 uint32
		want                                  bool
	}{
		{"installed", exe, bundle, bundle, "nullfs", unix.MNT_RDONLY, true},
		{"kept copy", keptExe, kept, kept, "nullfs", unix.MNT_RDONLY, true},
		{"different installation", exe, kept, bundle, "nullfs", unix.MNT_RDONLY, false},
		{"download", exe, bundle, "/Users/test/Downloads/Ollama.app", "nullfs", unix.MNT_RDONLY, false},
		{"different volume", exe, bundle, bundle, "hfs", unix.MNT_RDONLY, false},
		{"writable mount", exe, bundle, bundle, "nullfs", 0, false},
		{"different executable", exe + "Helper", bundle, bundle, "nullfs", unix.MNT_RDONLY, false},
		{"different mount", "/Volumes/Other/Ollama.app/Contents/MacOS/Ollama", bundle, bundle, "nullfs", unix.MNT_RDONLY, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mount := unix.Statfs_t{Flags: tc.flags}
			copy(mount.Mntonname[:], root)
			copy(mount.Mntfromname[:], tc.source)
			copy(mount.Fstypename[:], tc.fsType)
			if got := translocatedFrom(tc.path, tc.candidate, &mount); got != tc.want {
				t.Fatalf("translocatedFrom(%q, %q) = %t, want %t", tc.path, tc.candidate, got, tc.want)
			}
		})
	}
}
