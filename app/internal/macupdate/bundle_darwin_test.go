package macupdate

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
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
		{"0.40.25-rc10", "0.40.25-rc2", ErrObsolete},
		{"0.40.25-rc10", "0.40.25", nil},
		{"0.40.25", "0.40.25-rc10", ErrObsolete},
		{"v0.40.25", "0.40.25", ErrObsolete},
		{"0.41.0-rc0", "0.40.25-rc0", ErrObsolete},
		{"0.40.25", "bad", ErrInvalidBundle},
	} {
		err := CheckVersion(write("next", tc.next), write("old", tc.old))
		if !errors.Is(err, tc.want) {
			t.Errorf("%s -> %s: %v, want %v", tc.old, tc.next, err, tc.want)
		}
	}
	if err := CheckVersion(write("next", "1.0.0"), write("old", "")); err == nil || errors.Is(err, ErrInvalidBundle) {
		t.Fatalf("unreadable installed version must leave the update for retry: %v", err)
	}
}

func TestRejectLinkOutsideAppBundle(t *testing.T) {
	link := filepath.Join(t.TempDir(), "Ollama.app")
	if err := os.Symlink(t.TempDir(), link); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveBundlePath(link); err == nil {
		t.Fatal("accepted a link to a non-app directory")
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
		if err := os.MkdirAll(filepath.Join(path, ArchiveRoot, "Contents"), 0o700); err != nil {
			t.Fatal(err)
		}
		return path
	}
	stale := makeDir(TempPrefix + "1")
	busy := makeDir(TempPrefix + "2")
	other := makeDir(TempPrefix + "3")
	unrelated := makeDir(TempPrefix + "notes")
	if err := os.WriteFile(filepath.Join(other, "keep"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(parent, TempPrefix+"4")
	if err := os.Symlink(unrelated, link); err != nil {
		t.Fatal(err)
	}
	lock, err := LockBundleDir(busy)
	if err != nil {
		t.Fatal(err)
	}
	CleanupBundleDirs(installed)
	lock.Close()
	if _, err := os.Stat(stale); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("abandoned bundle still present: %v", err)
	}
	for _, path := range []string{busy, other, unrelated, link} {
		if _, err := os.Stat(filepath.Join(path, ArchiveRoot, "Contents")); err != nil {
			t.Fatalf("removed active or unrelated directory: %v", err)
		}
	}
	CleanupBundleDirs(installed)
	if _, err := os.Stat(busy); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unlocked directory still present: %v", err)
	}
}

func TestRejectAdHocSignature(t *testing.T) {
	app := filepath.Join(t.TempDir(), "Ollama.app")
	if err := os.MkdirAll(filepath.Join(app, "Contents/MacOS"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, file := range []struct{ src, dst string }{
		{"/usr/bin/true", "MacOS/Ollama"},
		{"../../darwin/Ollama.app/Contents/Info.plist", "Info.plist"},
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
	if err := Verify(app); err == nil {
		t.Fatal("accepted a valid ad hoc signature with Ollama's identifier")
	}
}

func TestCancelBetweenBundleReads(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	src := strings.NewReader("ab")
	r := ctxReader{check: ctx.Err, r: src}
	var buf [1]byte
	if n, err := r.Read(buf[:]); n != 1 || err != nil {
		t.Fatalf("first read = %d, %v", n, err)
	}
	cancel()
	if n, err := r.Read(buf[:]); n != 0 || !errors.Is(err, context.Canceled) {
		t.Fatalf("read after cancel = %d, %v", n, err)
	}
	if src.Len() != 1 {
		t.Fatal("read past cancellation")
	}
}
