package manifest

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
)

type byteCounter int64

func (c *byteCounter) Write(p []byte) (int, error) {
	*c += byteCounter(len(p))
	return len(p), nil
}

func blobStoreTempEntries(t *testing.T) []string {
	t.Helper()
	blobsDir, err := BlobsPath("")
	if err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(blobsDir)
	if err != nil {
		t.Fatal(err)
	}
	var temps []string
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || strings.HasPrefix(name, "sha256-clone-") || len(name) != len("sha256-")+64 {
			temps = append(temps, name)
		}
	}
	return temps
}

func TestNewLayerFromFileCopy(t *testing.T) {
	tests := []struct {
		name      string
		data      []byte
		mode      os.FileMode
		symlink   bool
		cloneErr  error
		wantErr   error
		checkIsol bool
	}{
		{
			name:      "regular file preserves CoW isolation and normalizes 0600",
			data:      bytes.Repeat([]byte("0123456789abcdef"), 64*1024),
			mode:      0o600,
			checkIsol: true,
		},
		{
			name: "world-writable 0666 normalized to 0644",
			data: []byte("world writable payload"),
			mode: 0o666,
		},
		{
			name: "read-only 0444 normalized to 0644",
			data: []byte("read-only payload"),
			mode: 0o444,
		},
		{
			name:    "symlink follows target",
			data:    []byte("symlinked payload"),
			mode:    0o644,
			symlink: true,
		},
		{
			name: "empty file",
			data: nil,
			mode: 0o644,
		},
		{
			name:     "falls back on EXDEV",
			data:     bytes.Repeat([]byte("fallback-"), 4096),
			mode:     0o600,
			cloneErr: fmt.Errorf("%w: %w", errReflinkUnavailable, syscall.EXDEV),
		},
		{
			name:     "propagates storage errors",
			data:     []byte("payload"),
			mode:     0o644,
			cloneErr: syscall.ENOSPC,
			wantErr:  syscall.ENOSPC,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			if tt.cloneErr != nil {
				orig := cloneFileToTemp
				t.Cleanup(func() { cloneFileToTemp = orig })
				cloneFileToTemp = func(*os.File, string) (string, error) {
					return "", tt.cloneErr
				}
			}

			dir := t.TempDir()
			src := filepath.Join(dir, "model.gguf")
			if err := os.WriteFile(src, tt.data, 0o644); err != nil {
				t.Fatal(err)
			}
			if runtime.GOOS != "windows" {
				if err := os.Chmod(src, tt.mode); err != nil {
					t.Fatal(err)
				}
			}
			importPath := src
			if tt.symlink {
				importPath = filepath.Join(dir, "link.gguf")
				if err := os.Symlink(src, importPath); err != nil {
					t.Skipf("symlinks unsupported: %v", err)
				}
			}

			var prog byteCounter
			layer, err := NewLayerFromFileCopy(importPath, MediaTypeImageModel, &prog)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("err = %v, want %v", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewLayerFromFileCopy: %v", err)
			}

			wantDigest := fmt.Sprintf("sha256:%x", sha256.Sum256(tt.data))
			if layer.Digest != wantDigest || layer.Size != int64(len(tt.data)) {
				t.Fatalf("layer = %+v, want digest=%s size=%d", layer, wantDigest, len(tt.data))
			}
			if int64(prog) != int64(len(tt.data)) {
				t.Fatalf("progress = %d, want %d", prog, len(tt.data))
			}

			blobPath, err := BlobsPath(wantDigest)
			if err != nil {
				t.Fatal(err)
			}
			blobInfo, err := os.Stat(blobPath)
			if err != nil {
				t.Fatal(err)
			}
			if runtime.GOOS != "windows" && blobInfo.Mode().Perm() != 0o644 {
				t.Fatalf("blob mode = %o, want 0644", blobInfo.Mode().Perm())
			}

			if tt.checkIsol {
				srcInfo, err := os.Stat(src)
				if err != nil {
					t.Fatal(err)
				}
				if os.SameFile(srcInfo, blobInfo) {
					t.Fatal("blob shares inode with source; expected clone or copy, not hardlink")
				}
				if err := os.WriteFile(src, []byte("mutated"), 0o600); err != nil {
					t.Fatal(err)
				}
			}

			got, err := os.ReadFile(blobPath)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, tt.data) {
				t.Fatal("blob contents mismatch")
			}
			if temps := blobStoreTempEntries(t); len(temps) > 0 {
				t.Fatalf("leaked temp entries: %v", temps)
			}
		})
	}
}

func TestNewLayerFromFileCopyExistingAndErrors(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, []byte("payload"), 0o644); err != nil {
		t.Fatal(err)
	}
	first, err := NewLayerFromFileCopy(src, MediaTypeImageModel, nil)
	if err != nil {
		t.Fatal(err)
	}
	second, err := NewLayerFromFileCopy(src, MediaTypeImageModel, nil)
	if err != nil {
		t.Fatal(err)
	}
	if second.Digest != first.Digest || !strings.HasPrefix(second.Status, "using existing layer ") {
		t.Fatalf("second = %+v, want existing layer %s", second, first.Digest)
	}
	if temps := blobStoreTempEntries(t); len(temps) > 0 {
		t.Fatalf("leaked temp entries: %v", temps)
	}

	if _, err := NewLayerFromFileCopy(filepath.Join(t.TempDir(), "missing.gguf"), "", nil); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing file err = %v, want os.ErrNotExist", err)
	}
	if _, err := NewLayerFromFileCopy(t.TempDir(), "", nil); err == nil {
		t.Fatal("expected error importing directory")
	}
}
