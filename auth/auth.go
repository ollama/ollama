package auth

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/crypto/ssh"
)

const defaultPrivateKey = "id_ed25519"

func GetPublicKey() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}

	keyPath := filepath.Join(home, ".ollama", defaultPrivateKey)
	privateKeyFile, err := os.ReadFile(keyPath)
	if err != nil {
		slog.Info(fmt.Sprintf("Failed to load private key: %v", err))
		return "", err
	}

	privateKey, err := ssh.ParsePrivateKey(privateKeyFile)
	if err != nil {
		return "", err
	}

	publicKey := ssh.MarshalAuthorizedKey(privateKey.PublicKey())

	return strings.TrimSpace(string(publicKey)), nil
}

func NewNonce(r io.Reader, length int) (string, error) {
	nonce := make([]byte, length)
	if _, err := io.ReadFull(r, nonce); err != nil {
		return "", err
	}

	return base64.RawURLEncoding.EncodeToString(nonce), nil
}

func Sign(ctx context.Context, bts []byte) (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}

	keyPath := filepath.Join(home, ".ollama", defaultPrivateKey)
	privateKeyFile, err := os.ReadFile(keyPath)
	if err != nil {
		slog.Info(fmt.Sprintf("Failed to load private key: %v", err))
		return "", err
	}

	privateKey, err := ssh.ParsePrivateKey(privateKeyFile)
	if err != nil {
		return "", err
	}

	// get the pubkey, but remove the type
	publicKey := ssh.MarshalAuthorizedKey(privateKey.PublicKey())
	parts := bytes.Split(publicKey, []byte(" "))
	if len(parts) < 2 {
		return "", errors.New("malformed public key")
	}

	signedData, err := privateKey.Sign(rand.Reader, bts)
	if err != nil {
		return "", err
	}

	// signature is <pubkey>:<signature>
	return fmt.Sprintf("%s:%s", bytes.TrimSpace(parts[1]), base64.StdEncoding.EncodeToString(signedData.Blob)), nil
}

// EnsureKeypair creates the user's signing key under ~/.ollama when missing.
// It reports whether a new key was generated. The desktop app uses it so that
// signing in and signing cloud requests work on systems where the Ollama
// service keeps its key elsewhere (for example a root-owned system service).
func EnsureKeypair() (bool, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return false, err
	}

	privKeyPath := filepath.Join(home, ".ollama", defaultPrivateKey)
	pubKeyPath := privKeyPath + ".pub"

	if _, err := os.Stat(privKeyPath); err == nil {
		return false, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return false, err
	}

	cryptoPublicKey, cryptoPrivateKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return false, err
	}

	privateKeyBytes, err := ssh.MarshalPrivateKey(cryptoPrivateKey, "")
	if err != nil {
		return false, err
	}

	if err := os.MkdirAll(filepath.Dir(privKeyPath), 0o755); err != nil {
		return false, fmt.Errorf("could not create directory %w", err)
	}

	// Write through a temporary file so a failed write cannot leave a partial
	// key that later runs would accept as complete.
	tmp, err := os.CreateTemp(filepath.Dir(privKeyPath), ".id_ed25519-*")
	if err != nil {
		return false, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return false, err
	}
	if _, err := tmp.Write(pem.EncodeToMemory(privateKeyBytes)); err != nil {
		tmp.Close()
		return false, err
	}
	if err := tmp.Close(); err != nil {
		return false, err
	}
	if err := os.Link(tmpName, privKeyPath); err != nil {
		if errors.Is(err, fs.ErrExist) {
			// Another initializer won the race; keep its key.
			return false, nil
		}
		// Some filesystems have no hard links; use exclusive creation.
		f, createErr := os.OpenFile(privKeyPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if createErr != nil {
			if errors.Is(createErr, fs.ErrExist) {
				return false, nil
			}
			return false, err
		}
		if _, writeErr := f.Write(pem.EncodeToMemory(privateKeyBytes)); writeErr != nil {
			f.Close()
			os.Remove(privKeyPath)
			return false, writeErr
		}
		if closeErr := f.Close(); closeErr != nil {
			return false, closeErr
		}
	}

	sshPublicKey, err := ssh.NewPublicKey(cryptoPublicKey)
	if err != nil {
		return false, err
	}

	if err := os.WriteFile(pubKeyPath, ssh.MarshalAuthorizedKey(sshPublicKey), 0o644); err != nil {
		return false, err
	}

	return true, nil
}
