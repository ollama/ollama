package auth

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/pem"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/crypto/ssh"
)

type errReader struct{}

func (errReader) Read([]byte) (int, error) {
	return 0, errors.New("read failed")
}

func setupTempKey(t *testing.T) (ed25519.PublicKey, string) {
	t.Helper()
	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	t.Setenv("USERPROFILE", tmpHome)

	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}

	block, err := ssh.MarshalPrivateKey(priv, "")
	if err != nil {
		t.Fatalf("marshal private key: %v", err)
	}

	ollamaDir := filepath.Join(tmpHome, ".ollama")
	if err := os.MkdirAll(ollamaDir, 0o700); err != nil {
		t.Fatalf("mkdir .ollama: %v", err)
	}

	keyPath := filepath.Join(ollamaDir, defaultPrivateKey)
	if err := os.WriteFile(keyPath, pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatalf("write private key: %v", err)
	}

	return pub, keyPath
}

func TestNewNonce(t *testing.T) {
	r := bytes.NewReader([]byte{1, 2, 3, 4, 5, 6, 7, 8})
	nonce, err := NewNonce(r, 8)
	if err != nil {
		t.Fatalf("NewNonce unexpected error: %v", err)
	}
	if nonce != base64.RawURLEncoding.EncodeToString([]byte{1, 2, 3, 4, 5, 6, 7, 8}) {
		t.Fatalf("unexpected nonce: %q", nonce)
	}

	if _, err := NewNonce(errReader{}, 8); err == nil {
		t.Fatal("expected error from failing reader, got nil")
	}
}

func TestGetPublicKey(t *testing.T) {
	t.Run("missing key", func(t *testing.T) {
		tmpHome := t.TempDir()
		t.Setenv("HOME", tmpHome)
		t.Setenv("USERPROFILE", tmpHome)

		if _, err := GetPublicKey(); err == nil {
			t.Fatal("expected error when key is missing")
		}
	})

	t.Run("invalid key", func(t *testing.T) {
		tmpHome := t.TempDir()
		t.Setenv("HOME", tmpHome)
		t.Setenv("USERPROFILE", tmpHome)

		ollamaDir := filepath.Join(tmpHome, ".ollama")
		if err := os.MkdirAll(ollamaDir, 0o700); err != nil {
			t.Fatalf("mkdir: %v", err)
		}
		if err := os.WriteFile(filepath.Join(ollamaDir, defaultPrivateKey), []byte("not-a-key"), 0o600); err != nil {
			t.Fatalf("write: %v", err)
		}

		if _, err := GetPublicKey(); err == nil {
			t.Fatal("expected error for invalid key")
		}
	})

	t.Run("valid key", func(t *testing.T) {
		pub, _ := setupTempKey(t)
		sshPub, err := ssh.NewPublicKey(pub)
		if err != nil {
			t.Fatalf("ssh.NewPublicKey: %v", err)
		}
		want := strings.TrimSpace(string(ssh.MarshalAuthorizedKey(sshPub)))

		got, err := GetPublicKey()
		if err != nil {
			t.Fatalf("GetPublicKey unexpected error: %v", err)
		}
		if got != want {
			t.Fatalf("GetPublicKey = %q, want %q", got, want)
		}
	})
}

func TestSign(t *testing.T) {
	t.Run("missing key", func(t *testing.T) {
		tmpHome := t.TempDir()
		t.Setenv("HOME", tmpHome)
		t.Setenv("USERPROFILE", tmpHome)

		if _, err := Sign(context.Background(), []byte("payload")); err == nil {
			t.Fatal("expected error when key is missing")
		}
	})

	t.Run("valid key", func(t *testing.T) {
		pub, _ := setupTempKey(t)
		sshPub, err := ssh.NewPublicKey(pub)
		if err != nil {
			t.Fatalf("ssh.NewPublicKey: %v", err)
		}

		payload := []byte("GET,/api/tags,nonce123")
		sig, err := Sign(context.Background(), payload)
		if err != nil {
			t.Fatalf("Sign unexpected error: %v", err)
		}

		parts := strings.SplitN(sig, ":", 2)
		if len(parts) != 2 {
			t.Fatalf("expected <pubkey>:<sig>, got %q", sig)
		}

		sigBlob, err := base64.StdEncoding.DecodeString(parts[1])
		if err != nil {
			t.Fatalf("decode signature: %v", err)
		}

		if err := sshPub.Verify(payload, &ssh.Signature{
			Format: sshPub.Type(),
			Blob:   sigBlob,
		}); err != nil {
			t.Fatalf("signature verification failed: %v", err)
		}
	})
}
