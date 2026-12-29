package updater

import (
	"archive/zip"
	"context"
	"errors"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"
)

func versionPlist(version string) []byte {
	return []byte("<plist version=\"1.0\"><dict><key>CFBundleVersion</key><string>" + version + "</string></dict></plist>")
}

func TestBundleVersion(t *testing.T) {
	dir := t.TempDir()
	write := func(name, version string) string {
		t.Helper()
		path := filepath.Join(dir, name+".app")
		if err := os.MkdirAll(filepath.Join(path, "Contents"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(path, "Contents", "Info.plist"), versionPlist(version), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}

	// Reuse both paths throughout to catch cached bundle metadata.
	for _, tc := range []struct {
		old, next string
		want      error
	}{
		{"0.40.25-rc2", "0.40.25-rc10", nil},
		{"0.40.25-rc10", "0.40.25-rc2", ErrUpdateObsolete},
		{"0.40.25-rc10", "0.40.25", nil},
		{"0.40.25", "0.40.25-rc10", ErrUpdateObsolete},
		{"v0.40.25", "0.40.25", ErrUpdateObsolete},
		{"0.41.0-rc0", "0.40.25-rc0", ErrUpdateObsolete},
		{"0.40.25", "bad", errInvalidBundle},
	} {
		err := checkBundleVersion(write("next", tc.next), write("old", tc.old))
		if !errors.Is(err, tc.want) {
			t.Errorf("%s -> %s: %v, want %v", tc.old, tc.next, err, tc.want)
		}
	}
	if err := checkBundleVersion(write("next", "1.0.0"), write("old", "")); err == nil || errors.Is(err, errInvalidBundle) {
		t.Fatalf("unreadable installed version must leave the update for retry: %v", err)
	}
}

func TestInstallBundle(t *testing.T) {
	const binary = "Contents/MacOS/Ollama"
	for _, test := range []string{"success", "symlink", "newer installed", "same version", "corrupt archive", "invalid signature", "failed exchange", "read-only contents", "protected parent"} {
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
			if test == "corrupt archive" {
				if err := os.WriteFile(archive, corruptZipData, 0o600); err != nil {
					t.Fatal(err)
				}
			} else if err := zipCreationHelper(archive, []testPayload{
				{Name: "Ollama.app/Contents/Info.plist", Body: versionPlist("2.0.0"), Mode: 0o644},
				{Name: "Ollama.app/" + binary, Body: []byte("new"), Mode: 0o755},
				{Name: "Ollama.app/Contents/Resources/link", Body: []byte("../MacOS/Ollama"), Mode: os.ModeSymlink},
			}); err != nil {
				t.Fatal(err)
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
			verified := false
			err := (&Updater{}).installBundle(archive, entry, true, func(candidate string) error {
				check(filepath.Join(installed, binary), "old")
				check(filepath.Join(candidate, "Contents/Resources/link"), "new")
				verified = true
				switch test {
				case "invalid signature":
					return errors.New("signature rejected")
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
			success := test == "success" || test == "symlink"
			if (err == nil) != success || verified != (test != "corrupt archive" && test != "protected parent") {
				t.Fatalf("installBundle error = %v, verified = %v", err, verified)
			}
			if test == "protected parent" && !mayAuthorizeReplacement(SystemWidePath, true, err) {
				t.Fatalf("staging failure did not qualify for authorization: %v", err)
			}
			if errors.Is(err, ErrUpdateObsolete) != (test == "newer installed" || test == "same version") {
				t.Fatalf("obsolete result: %v", err)
			}
			discard := test == "corrupt archive" || test == "invalid signature"
			if errors.Is(err, errInvalidBundle) != discard {
				t.Fatalf("expected discard=%v for install error %v", discard, err)
			}
			if test == "symlink" {
				if target, err := os.Readlink(entry); err != nil || target != installed {
					t.Fatalf("installation link changed: %q, %v", target, err)
				}
			}
			if success {
				check(filepath.Join(installed, binary), "new")
			} else {
				check(filepath.Join(installed, binary), "old")
			}
			if entries, err := os.ReadDir(dir); err != nil || len(entries) != 1 {
				t.Fatalf("leftover staging files %v, %v", entries, err)
			}
		})
	}
}

func TestRejectLinkOutsideAppBundle(t *testing.T) {
	link := filepath.Join(t.TempDir(), "Ollama.app")
	if err := os.Symlink(t.TempDir(), link); err != nil {
		t.Fatal(err)
	}
	if _, err := resolveBundlePath(link); err == nil {
		t.Fatal("accepted a link to a non-app directory")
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
	setupUpdateTest(t)
	oldPath, oldMarker, oldInfo := BundlePath, UpgradeMarkerFile, runningBundle
	t.Cleanup(func() { BundlePath, UpgradeMarkerFile, runningBundle = oldPath, oldMarker, oldInfo })
	BundlePath = filepath.Join(t.TempDir(), "Ollama.app")
	UpgradeMarkerFile = filepath.Join(t.TempDir(), "upgraded")
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(os.Mkdir(BundlePath, 0o755))
	info, err := os.Stat(BundlePath)
	check(err)
	runningBundle = info
	archive := filepath.Join(UpdateStageDir, "update-1", Installer)
	check(os.MkdirAll(filepath.Dir(archive), 0o700))
	check(os.WriteFile(archive, []byte("must not be extracted"), 0o600))
	publishFixture(t, archive)

	check(os.Rename(BundlePath, BundlePath+".old"))
	check(os.Mkdir(BundlePath, 0o755))
	manual, err := os.Stat(BundlePath)
	check(err)
	if err := new(Updater).Install(); !errors.Is(err, ErrUpdateObsolete) {
		t.Fatalf("expected obsolete download before extraction, got %v", err)
	}
	after, err := os.Stat(BundlePath)
	check(err)
	if !os.SameFile(manual, after) || IsUpdatePending() {
		t.Fatal("manual installation replaced or stale offer retained")
	}
	for _, path := range []string{archive, UpgradeMarkerFile} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("unexpected %s: %v", path, err)
		}
	}
}

func TestCleanupBundleDirs(t *testing.T) {
	parent := t.TempDir()
	target := filepath.Join(parent, "Ollama.app")
	if err := os.Mkdir(target, 0o755); err != nil {
		t.Fatal(err)
	}
	installed := filepath.Join(t.TempDir(), "Ollama.app")
	if err := os.Symlink(target, installed); err != nil {
		t.Fatal(err)
	}
	makeDir := func(name string) string {
		t.Helper()
		path := filepath.Join(parent, name)
		if err := os.MkdirAll(filepath.Join(path, updateArchiveRoot, "Contents"), 0o700); err != nil {
			t.Fatal(err)
		}
		return path
	}
	stale := makeDir(bundleTempPrefix + "1")
	busy := makeDir(bundleTempPrefix + "2")
	other := makeDir(bundleTempPrefix + "3")
	unrelated := makeDir(bundleTempPrefix + "notes")
	if err := os.WriteFile(filepath.Join(other, "keep"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(parent, bundleTempPrefix+"4")
	if err := os.Symlink(unrelated, link); err != nil {
		t.Fatal(err)
	}
	lock, err := lockBundleDir(busy)
	if err != nil {
		t.Fatal(err)
	}
	cleanupBundleDirs(installed)
	lock.Close()
	if _, err := os.Stat(stale); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("abandoned bundle still present: %v", err)
	}
	for _, path := range []string{busy, other, unrelated, link} {
		if _, err := os.Stat(filepath.Join(path, updateArchiveRoot, "Contents")); err != nil {
			t.Fatalf("removed active or unrelated directory: %v", err)
		}
	}
	cleanupBundleDirs(installed)
	if _, err := os.Stat(busy); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unlocked directory still present: %v", err)
	}
}

func TestDoUpgradeAtStartupRejectsInvalidSignature(t *testing.T) {
	setupUpdateTest(t)
	oldPath, oldMarker := BundlePath, UpgradeMarkerFile
	t.Cleanup(func() { BundlePath, UpgradeMarkerFile = oldPath, oldMarker })
	BundlePath = filepath.Join(t.TempDir(), "Ollama.app")
	UpgradeMarkerFile = filepath.Join(t.TempDir(), "upgraded")
	if err := os.Mkdir(BundlePath, 0o755); err != nil {
		t.Fatal(err)
	}
	bundle := filepath.Join(UpdateStageDir, "update-1", Installer)
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := zipCreationHelper(bundle, []testPayload{{Name: "Ollama.app/Contents/MacOS/Ollama", Body: []byte("unsigned")}}); err != nil {
		t.Fatal(err)
	}
	publishFixture(t, bundle)
	if _, err := preferenceUpdater(t, true).InstallAtStartup(false); !errors.Is(err, errInvalidBundle) {
		t.Fatalf("rejected update would trigger a relaunch: %v", err)
	}
	for _, path := range []string{bundle, UpgradeMarkerFile} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("unexpected %s: %v", path, err)
		}
	}
}

func TestInstallCancelsDownload(t *testing.T) {
	for _, mode := range []string{"manual", "startup"} {
		t.Run(mode, func(t *testing.T) {
			setupUpdateTest(t)
			oldPath := BundlePath
			t.Cleanup(func() { BundlePath = oldPath })
			BundlePath = filepath.Join(t.TempDir(), "Ollama.app")
			if err := os.Mkdir(BundlePath, 0o755); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(UpdateStageDir, "update-1", Installer)
			if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
				t.Fatal(err)
			}
			// The ready archive is deliberately invalid. Reaching extraction proves
			// the installation acquired the lock and selected it.
			if err := os.WriteFile(path, []byte("invalid archive"), 0o600); err != nil {
				t.Fatal(err)
			}
			publishFixture(t, path)
			started := make(chan struct{})
			u := preferenceUpdater(t, true)
			u.client = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodHead {
					return response(200, ""), nil
				}
				close(started)
				<-req.Context().Done()
				return nil, req.Context().Err()
			})}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan error, 1)
			go func() {
				done <- u.DownloadNewRelease(ctx, UpdateResponse{UpdateURL: "https://example.invalid/new"})
			}()
			<-started
			var err error
			if mode == "startup" {
				_, err = u.InstallAtStartup(false)
			} else {
				err = u.Install()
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

func TestRejectAdHocSignature(t *testing.T) {
	app := filepath.Join(t.TempDir(), "Ollama.app")
	if err := os.MkdirAll(filepath.Join(app, "Contents/MacOS"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, file := range []struct{ src, dst string }{
		{"/usr/bin/true", "MacOS/Ollama"},
		{"../darwin/Ollama.app/Contents/Info.plist", "Info.plist"},
	} {
		data, err := os.ReadFile(file.src)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(app, "Contents", file.dst), data, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, args := range [][]string{{"--force", "--sign", "-", app}, {"--verify", "--strict", app}} {
		if out, err := exec.Command("/usr/bin/codesign", args...).CombinedOutput(); err != nil {
			t.Fatalf("codesign: %s: %v", out, err)
		}
	}
	if err := verifyExtractedBundle(app); err == nil {
		t.Fatal("accepted a valid ad hoc signature with Ollama's identifier")
	}
}

func TestVerifyDownloadFailures(t *testing.T) {
	setupUpdateTest(t)
	tmpDir := t.TempDir()
	bundle := filepath.Join(UpdateStageDir, "foo", "ollama-darwin.zip")
	if err := os.MkdirAll(filepath.Dir(bundle), 0o755); err != nil {
		t.Fatal("failed to create empty dirs")
	}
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
			_ = os.Remove(bundle)
			if err := zipCreationHelper(bundle, tt.in); err != nil {
				t.Fatal(err)
			}
			err := VerifyDownload(bundle)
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

// One file has been corrupted to cause a checksum mismatch
var corruptZipData = []byte{0x50, 0x4b, 0x3, 0x4, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xed, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xb, 0x0, 0x1c, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x55, 0x54, 0x9, 0x0, 0x3, 0x6d, 0x6c, 0x5f, 0x67, 0x6e, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x3, 0x4, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xd8, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x14, 0x0, 0x1c, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x55, 0x54, 0x9, 0x0, 0x3, 0x48, 0x6c, 0x5f, 0x67, 0x58, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x3, 0x4, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe3, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x1a, 0x0, 0x1c, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x4d, 0x61, 0x63, 0x4f, 0x53, 0x2f, 0x55, 0x54, 0x9, 0x0, 0x3, 0x59, 0x6c, 0x5f, 0x67, 0x9f, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x3, 0x4, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe3, 0x7e, 0x8f, 0x59, 0xe3, 0x6, 0x15, 0x70, 0x14, 0x0, 0x0, 0x0, 0x14, 0x0, 0x0, 0x0, 0x20, 0x0, 0x1c, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x4d, 0x61, 0x63, 0x4f, 0x53, 0x2f, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x55, 0x54, 0x9, 0x0, 0x3, 0x59, 0x6c, 0x5f, 0x67, 0x83, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x43, 0x4f, 0x52, 0x52, 0x55, 0x50, 0x54, 0xa, 0x50, 0x4b, 0x3, 0x4, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe9, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x1e, 0x0, 0x1c, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x52, 0x65, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x73, 0x2f, 0x55, 0x54, 0x9, 0x0, 0x3, 0x66, 0x6c, 0x5f, 0x67, 0x83, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x3, 0x4, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe9, 0x7e, 0x8f, 0x59, 0x19, 0xa5, 0x62, 0xf7, 0x11, 0x0, 0x0, 0x0, 0x11, 0x0, 0x0, 0x0, 0x24, 0x0, 0x1c, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x52, 0x65, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x73, 0x2f, 0x6f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x55, 0x54, 0x9, 0x0, 0x3, 0x66, 0x6c, 0x5f, 0x67, 0x66, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x77, 0x6f, 0x75, 0x6c, 0x64, 0x20, 0x62, 0x65, 0x20, 0x74, 0x68, 0x65, 0x20, 0x63, 0x6c, 0x69, 0xa, 0x50, 0x4b, 0x1, 0x2, 0x1e, 0x3, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xed, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xb, 0x0, 0x18, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x10, 0x0, 0xed, 0x41, 0x0, 0x0, 0x0, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x55, 0x54, 0x5, 0x0, 0x3, 0x6d, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x1, 0x2, 0x1e, 0x3, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xd8, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x14, 0x0, 0x18, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x10, 0x0, 0xed, 0x41, 0x45, 0x0, 0x0, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x55, 0x54, 0x5, 0x0, 0x3, 0x48, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x1, 0x2, 0x1e, 0x3, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe3, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x1a, 0x0, 0x18, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x10, 0x0, 0xed, 0x41, 0x93, 0x0, 0x0, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x4d, 0x61, 0x63, 0x4f, 0x53, 0x2f, 0x55, 0x54, 0x5, 0x0, 0x3, 0x59, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x1, 0x2, 0x1e, 0x3, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe3, 0x7e, 0x8f, 0x59, 0xe3, 0x6, 0x15, 0x70, 0x14, 0x0, 0x0, 0x0, 0x14, 0x0, 0x0, 0x0, 0x20, 0x0, 0x18, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xa4, 0x81, 0xe7, 0x0, 0x0, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x4d, 0x61, 0x63, 0x4f, 0x53, 0x2f, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x55, 0x54, 0x5, 0x0, 0x3, 0x59, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x1, 0x2, 0x1e, 0x3, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe9, 0x7e, 0x8f, 0x59, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x1e, 0x0, 0x18, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x10, 0x0, 0xed, 0x41, 0x55, 0x1, 0x0, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x52, 0x65, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x73, 0x2f, 0x55, 0x54, 0x5, 0x0, 0x3, 0x66, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x1, 0x2, 0x1e, 0x3, 0xa, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe9, 0x7e, 0x8f, 0x59, 0x19, 0xa5, 0x62, 0xf7, 0x11, 0x0, 0x0, 0x0, 0x11, 0x0, 0x0, 0x0, 0x24, 0x0, 0x18, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xa4, 0x81, 0xad, 0x1, 0x0, 0x0, 0x4f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2e, 0x61, 0x70, 0x70, 0x2f, 0x43, 0x6f, 0x6e, 0x74, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x52, 0x65, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x73, 0x2f, 0x6f, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x55, 0x54, 0x5, 0x0, 0x3, 0x66, 0x6c, 0x5f, 0x67, 0x75, 0x78, 0xb, 0x0, 0x1, 0x4, 0xf5, 0x1, 0x0, 0x0, 0x4, 0x14, 0x0, 0x0, 0x0, 0x50, 0x4b, 0x5, 0x6, 0x0, 0x0, 0x0, 0x0, 0x6, 0x0, 0x6, 0x0, 0x3f, 0x2, 0x0, 0x0, 0x1c, 0x2, 0x0, 0x0, 0x0, 0x0}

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
	oldPath := SystemWidePath
	defer func() {
		SystemWidePath = oldPath
	}()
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
	SystemWidePath = testApp
	testBinary := filepath.Join(testApp, "Contents", "MacOS", "Ollama")
	if err := os.Symlink(exe, testBinary); err != nil {
		t.Fatalf("failed to create symlink to executable: %s", err)
	}

	bundle := alreadyMoved()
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

	bundle = alreadyMoved()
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
