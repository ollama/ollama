package auth

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestEnsureKeypair(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)

	created, err := EnsureKeypair()
	if err != nil {
		t.Fatalf("EnsureKeypair: %v", err)
	}
	if !created {
		t.Fatal("EnsureKeypair = false, want a new key")
	}

	privPath := filepath.Join(dir, ".ollama", "id_ed25519")
	info, err := os.Stat(privPath)
	if err != nil {
		t.Fatalf("stat private key: %v", err)
	}
	if runtime.GOOS != "windows" {
		if mode := info.Mode().Perm(); mode != 0o600 {
			t.Errorf("private key mode = %o, want 600", mode)
		}
	}
	if _, err := os.Stat(privPath + ".pub"); err != nil {
		t.Errorf("stat public key: %v", err)
	}

	publicKey, err := GetPublicKey()
	if err != nil {
		t.Fatalf("GetPublicKey: %v", err)
	}
	if !strings.HasPrefix(publicKey, "ssh-ed25519 ") {
		t.Errorf("public key = %q, want an ssh-ed25519 key", publicKey)
	}

	created, err = EnsureKeypair()
	if err != nil {
		t.Fatalf("EnsureKeypair on existing key: %v", err)
	}
	if created {
		t.Error("EnsureKeypair = true, want false when the key already exists")
	}
}
