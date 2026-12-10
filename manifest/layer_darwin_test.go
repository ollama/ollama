//go:build darwin

package manifest

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestNewLayerFromFileCopyLockedSource(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	src := filepath.Join(t.TempDir(), "locked.gguf")
	data := []byte("immutable locked gguf payload")
	if err := os.WriteFile(src, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := unix.Chflags(src, unix.UF_IMMUTABLE); err != nil {
		t.Skipf("UF_IMMUTABLE unsupported: %v", err)
	}
	t.Cleanup(func() { _ = unix.Chflags(src, 0) })

	layer, err := NewLayerFromFileCopy(src, MediaTypeImageModel, nil)
	if err != nil {
		t.Fatalf("NewLayerFromFileCopy on locked source: %v", err)
	}
	wantDigest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	if layer.Digest != wantDigest {
		t.Fatalf("Digest = %q, want %q", layer.Digest, wantDigest)
	}
	blobPath, err := BlobsPath(wantDigest)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(blobPath); err != nil || !bytes.Equal(got, data) {
		t.Fatalf("blob read/mismatch: err=%v", err)
	}
	if temps := blobStoreTempEntries(t); len(temps) > 0 {
		t.Fatalf("leaked temp entries: %v", temps)
	}
}
