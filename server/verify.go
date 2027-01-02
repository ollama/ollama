package server

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

const verifyReadBufferSize = 1 << 20 // 1 MiB

type blobRef struct {
	path   string
	digest string
}

type verifiedBlobEntry struct {
	size    int64
	modTime time.Time
}

// blobVerifier verifies content-addressed model blobs on load and caches
// successful checks keyed by cleaned file path, size, and modification time.
// Caching avoids re-hashing unchanged multi-GB blobs on reload while still
// invalidating immediately when a blob is replaced or modified.
// The zero value is ready for use.
type blobVerifier struct {
	mu    sync.Mutex
	cache map[string]verifiedBlobEntry
}

func (v *blobVerifier) isCached(path string, size int64, modTime time.Time) bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	entry, ok := v.cache[path]
	return ok && entry.size == size && entry.modTime.Equal(modTime)
}

func (v *blobVerifier) store(path string, entry verifiedBlobEntry) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.cache == nil {
		v.cache = make(map[string]verifiedBlobEntry)
	}
	v.cache[path] = entry
}

func (v *blobVerifier) delete(path string) {
	v.mu.Lock()
	defer v.mu.Unlock()
	delete(v.cache, path)
}

func (v *blobVerifier) verifyModel(ctx context.Context, m *Model) error {
	if m == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}

	refs, err := modelBlobRefs(m)
	if err != nil {
		return err
	}
	for _, ref := range refs {
		if err := v.verifyBlobFile(ctx, ref.path, ref.digest); err != nil {
			return err
		}
	}
	return nil
}

func (v *blobVerifier) verifyBlobFile(ctx context.Context, path, expectedDigest string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	cleanPath := filepath.Clean(path)
	if info, err := os.Stat(cleanPath); err != nil {
		v.delete(cleanPath)
		return fmt.Errorf("stat model blob %s: %w", cleanPath, err)
	} else if v.isCached(cleanPath, info.Size(), info.ModTime()) {
		return nil
	}

	f, err := os.Open(cleanPath)
	if err != nil {
		v.delete(cleanPath)
		return fmt.Errorf("open model blob %s: %w", cleanPath, err)
	}
	defer f.Close()

	before, err := f.Stat()
	if err != nil {
		v.delete(cleanPath)
		return fmt.Errorf("stat model blob %s: %w", cleanPath, err)
	}
	if v.isCached(cleanPath, before.Size(), before.ModTime()) {
		return nil
	}

	slog.Debug("verifying model blob", "path", cleanPath, "digest", expectedDigest)
	fileDigest, err := sha256File(ctx, f)
	if err != nil {
		return fmt.Errorf("read model blob %s: %w", cleanPath, err)
	}
	if !strings.EqualFold(fileDigest, expectedDigest) {
		v.delete(cleanPath)
		return fmt.Errorf("model blob %s: %w: want %s, got %s", cleanPath, errDigestMismatch, expectedDigest, fileDigest)
	}

	after, err := f.Stat()
	if err == nil && before.Size() == after.Size() && before.ModTime().Equal(after.ModTime()) {
		v.store(cleanPath, verifiedBlobEntry{
			size:    after.Size(),
			modTime: after.ModTime(),
		})
	}
	return nil
}

// sha256File computes the SHA-256 digest of f while checking ctx cancellation
// between chunks. Unlike GetSHA256Digest, it returns read errors instead of
// calling log.Fatal.
func sha256File(ctx context.Context, f *os.File) (string, error) {
	h := sha256.New()
	buf := make([]byte, verifyReadBufferSize)
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		n, err := f.Read(buf)
		if n > 0 {
			if _, werr := h.Write(buf[:n]); werr != nil {
				return "", werr
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return fmt.Sprintf("sha256:%x", h.Sum(nil)), nil
			}
			return "", err
		}
	}
}

func modelBlobRefs(m *Model) ([]blobRef, error) {
	seen := make(map[string]struct{})
	var refs []blobRef
	addPath := func(path string) {
		if path == "" {
			return
		}
		cleanPath := filepath.Clean(path)
		if _, ok := seen[cleanPath]; ok {
			return
		}
		digest, ok := digestFromBlobPath(cleanPath)
		if !ok {
			return
		}
		seen[cleanPath] = struct{}{}
		refs = append(refs, blobRef{path: cleanPath, digest: digest})
	}

	addPath(m.ModelPath)
	for _, p := range m.ModelShardPaths {
		addPath(p)
	}
	addPath(m.DraftPath)
	for _, p := range m.DraftShardPaths {
		addPath(p)
	}
	for _, p := range m.AdapterPaths {
		addPath(p)
	}
	for _, p := range m.ProjectorPaths {
		addPath(p)
	}

	if m.IsMLX() && m.Name != "" {
		n := model.ParseName(m.Name)
		if !n.IsFullyQualified() {
			return nil, fmt.Errorf("cannot verify MLX model %q: unqualified model name", m.Name)
		}
		runner := m.Runner
		if runner == "" {
			runner = m.runnerSelection
		}
		mf, err := manifest.ParseNamedManifestForRunner(n, runner)
		if err != nil {
			return nil, fmt.Errorf("cannot load manifest for MLX model %q: %w", m.Name, err)
		}
		for _, layer := range mf.Layers {
			if layer.MediaType != manifest.MediaTypeImageTensor {
				continue
			}
			p, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				return nil, err
			}
			cleanPath := filepath.Clean(p)
			if _, ok := seen[cleanPath]; ok {
				continue
			}
			seen[cleanPath] = struct{}{}
			refs = append(refs, blobRef{path: cleanPath, digest: layer.Digest})
		}
	}

	return refs, nil
}

func digestFromBlobPath(path string) (string, bool) {
	base := filepath.Base(path)
	if !strings.HasPrefix(base, "sha256-") {
		return "", false
	}
	digest := "sha256:" + strings.TrimPrefix(base, "sha256-")
	if err := manifest.ValidateDigest(digest); err != nil {
		return "", false
	}
	return digest, true
}
