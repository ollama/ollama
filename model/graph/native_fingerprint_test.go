package graph

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestNativeLibraryFingerprint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "runtime")
	if err := os.WriteFile(path, []byte("monolithic test library\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := NativeLibraryFingerprint(path, path)
	if err != nil {
		t.Fatal(err)
	}
	const want = "6544c07941d943b9ca82bbfe23309d73948078651e209f5afdea344a4d1da737"
	if got != want {
		t.Fatalf("fingerprint = %s, want %s", got, want)
	}
}

func TestNativeLibraryFingerprintLegacy(t *testing.T) {
	image := legacyTestThin(binary.LittleEndian, true,
		legacyTestStringCommand(binary.LittleEndian, 0xc, 24, "/usr/lib/libSystem.B.dylib"),
		legacyTestStringCommand(binary.LittleEndian, 0x80000018, 24, "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation"))
	image = append(image, []byte("test library payload")...)
	path := filepath.Join(t.TempDir(), "legacy")
	if err := os.WriteFile(path, image, 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := NativeLibraryFingerprint(path, "")
	if err != nil {
		t.Fatal(err)
	}
	if want := fmt.Sprintf("%x", sha256.Sum256(image)); got != want {
		t.Fatalf("legacy fingerprint = %s, want %s", got, want)
	}
	image = legacyTestThin(binary.LittleEndian, true,
		legacyTestStringCommand(binary.LittleEndian, 0x80000018, 24, "@rpath/libcore.dylib"))
	if err := os.WriteFile(path, image, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := NativeLibraryFingerprint(path, ""); err == nil {
		t.Fatal("accepted a bridge-less shared core")
	}
}

func TestNativeLibraryFingerprintShared(t *testing.T) {
	dir := t.TempDir()
	wrapper := filepath.Join(dir, "wrapper")
	core := filepath.Join(dir, "core")
	if err := os.WriteFile(wrapper, []byte("wrapper test library\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(core, []byte("core test library\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := NativeLibraryFingerprint(wrapper, core)
	if err != nil {
		t.Fatal(err)
	}
	const want = "92d000025decb611e5df2e2f7bcb37a4e479255f35d13fdf97a935e625a4f7bc"
	if got != want {
		t.Fatalf("fingerprint = %s, want %s", got, want)
	}
	for _, path := range []string{wrapper, core} {
		t.Run(filepath.Base(path), func(t *testing.T) {
			original, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, append(original, '!'), 0o600); err != nil {
				t.Fatal(err)
			}
			changed, err := NativeLibraryFingerprint(wrapper, core)
			if err != nil {
				t.Fatal(err)
			}
			if changed == want {
				t.Fatal("changed library retained its fingerprint")
			}
			if err := os.WriteFile(path, original, 0o600); err != nil {
				t.Fatal(err)
			}
		})
	}
	reversed, err := NativeLibraryFingerprint(core, wrapper)
	if err != nil {
		t.Fatal(err)
	}
	if reversed == want {
		t.Fatal("wrapper and core roles were lost")
	}
}

func TestNativeLibraryFingerprintLocations(t *testing.T) {
	dir := t.TempDir()
	original := filepath.Join(dir, "original")
	copyPath := filepath.Join(dir, "copy")
	alias := filepath.Join(dir, "alias")
	for _, path := range []string{original, copyPath} {
		if err := os.WriteFile(path, []byte("same test library bytes\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Link(original, alias); err != nil {
		t.Fatal(err)
	}
	monolithic, err := NativeLibraryFingerprint(original, original)
	if err != nil {
		t.Fatal(err)
	}
	linked, err := NativeLibraryFingerprint(original, alias)
	if err != nil {
		t.Fatal(err)
	}
	if linked != monolithic {
		t.Fatal("same-file alias changed the monolithic fingerprint")
	}
	shared, err := NativeLibraryFingerprint(original, copyPath)
	if err != nil {
		t.Fatal(err)
	}
	if shared == monolithic {
		t.Fatal("distinct libraries with equal bytes collapsed to one file")
	}
	relocated := filepath.Join(t.TempDir(), "renamed")
	if err := os.Rename(copyPath, relocated); err != nil {
		t.Fatal(err)
	}
	moved, err := NativeLibraryFingerprint(alias, relocated)
	if err != nil {
		t.Fatal(err)
	}
	if moved != shared {
		t.Fatal("library paths changed the fingerprint")
	}
}

func TestNativeLibraryFingerprintInvalidFiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "runtime")
	if err := os.WriteFile(path, []byte("test library\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"", filepath.Join(dir, "missing"), dir} {
		for _, paths := range [][2]string{{path, bad}, {bad, path}} {
			if _, err := NativeLibraryFingerprint(paths[0], paths[1]); err == nil {
				t.Errorf("accepted invalid native paths %q", paths)
			}
		}
	}
}
