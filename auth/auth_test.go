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

func writeKeyPair(t *testing.T) ssh.PublicKey {
	t.Helper()

	_, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}

	block, err := ssh.MarshalPrivateKey(priv, "")
	if err != nil {
		t.Fatalf("marshal private key: %v", err)
	}

	home := t.TempDir()
	keyDir := filepath.Join(home, ".ollama")
	if err := os.MkdirAll(keyDir, 0o700); err != nil {
		t.Fatalf("create key dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(keyDir, defaultPrivateKey), pem.EncodeToMemory(block), 0o600); err != nil {
		t.Fatalf("write private key: %v", err)
	}
	t.Setenv("HOME", home)

	pub, err := ssh.NewPublicKey(priv.Public())
	if err != nil {
		t.Fatalf("derive public key: %v", err)
	}
	return pub
}

func TestGetPublicKey(t *testing.T) {
	want := writeKeyPair(t)

	got, err := GetPublicKey()
	if err != nil {
		t.Fatalf("GetPublicKey: %v", err)
	}

	if strings.TrimSpace(got) != got {
		t.Errorf("public key has surrounding whitespace: %q", got)
	}

	parsed, _, _, _, err := ssh.ParseAuthorizedKey([]byte(got))
	if err != nil {
		t.Fatalf("parse authorized key: %v", err)
	}
	if !bytes.Equal(parsed.Marshal(), want.Marshal()) {
		t.Errorf("public key = %q, want the key in ~/.ollama/%s", got, defaultPrivateKey)
	}
}

func TestGetPublicKeyMissingKey(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	if _, err := GetPublicKey(); err == nil {
		t.Fatal("expected an error when the private key is missing")
	}
}

func TestNewNonce(t *testing.T) {
	raw := []byte("0123456789abcdef")

	nonce, err := NewNonce(bytes.NewReader(raw), len(raw))
	if err != nil {
		t.Fatalf("NewNonce: %v", err)
	}

	decoded, err := base64.RawURLEncoding.DecodeString(nonce)
	if err != nil {
		t.Fatalf("nonce is not raw URL base64: %v", err)
	}
	if !bytes.Equal(decoded, raw) {
		t.Errorf("nonce decodes to %q, want %q", decoded, raw)
	}
}

func TestNewNonceShortReader(t *testing.T) {
	if _, err := NewNonce(bytes.NewReader([]byte("short")), 8); err == nil {
		t.Fatal("expected an error when the reader has fewer bytes than requested")
	}
}

func TestSign(t *testing.T) {
	pub := writeKeyPair(t)
	payload := []byte("ollama sign-in payload")

	signature, err := Sign(context.Background(), payload)
	if err != nil {
		t.Fatalf("Sign: %v", err)
	}

	keyPart, sigPart, ok := strings.Cut(signature, ":")
	if !ok {
		t.Fatalf("signature %q is not <public key>:<signature>", signature)
	}

	keyBytes, err := base64.StdEncoding.DecodeString(keyPart)
	if err != nil {
		t.Fatalf("public key part is not standard base64: %v", err)
	}
	if !bytes.Equal(keyBytes, pub.Marshal()) {
		t.Errorf("signature carries public key %q, want the key in ~/.ollama/%s", keyPart, defaultPrivateKey)
	}

	sigBytes, err := base64.StdEncoding.DecodeString(sigPart)
	if err != nil {
		t.Fatalf("signature part is not standard base64: %v", err)
	}

	if err := pub.Verify(payload, &ssh.Signature{Format: pub.Type(), Blob: sigBytes}); err != nil {
		t.Errorf("signature does not verify: %v", err)
	}
}

func TestSignMissingKey(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	_, err := Sign(context.Background(), []byte("payload"))
	if err == nil {
		t.Fatal("expected an error when the private key is missing")
	}
	if !errors.Is(err, os.ErrNotExist) {
		t.Errorf("error = %v, want a not-exist error for the missing key", err)
	}
}
