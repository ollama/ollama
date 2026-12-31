// Package transfer moves blobs between the local store and a registry.
package transfer

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/manifest"
)

// Blob represents a content-addressed blob to transfer.
type Blob struct {
	Digest string // sha256:...
	Size   int64

	// From enables cross-repository blob mounting (upload only).
	// When set, the upload will first attempt to mount the blob from this source
	// repository instead of uploading the data. This is a Docker Registry v2 API
	// feature that avoids re-uploading blobs that already exist elsewhere.
	//
	// Example: From="library/source-model" will add ?mount=<digest>&from=library/source-model
	// to the POST /blobs/uploads/ request. If the registry returns 201 Created,
	// the blob was mounted successfully and no upload is needed.
	//
	// See: https://distribution.github.io/distribution/spec/api/#cross-repository-blob-mount
	From string
}

// DownloadOptions configures Download.
type DownloadOptions struct {
	Blobs             []Blob
	BaseURL           string                                                             // Registry base URL
	DestDir           string                                                             // Destination directory for blobs
	Repository        string                                                             // Repository path for blob URLs (e.g., "library/model")
	Client            *http.Client                                                       // HTTP client (optional, has default)
	Token             string                                                             // Auth token (optional)
	GetToken          func(ctx context.Context, challenge AuthChallenge) (string, error) // Token refresh callback
	UserAgent         string                                                             // User-Agent header (optional, has default)
	MaxStreams        int                                                                // Most requests at once (default 64)
	AllowPrivateHosts bool                                                               // Permits cross-host redirects to local addresses

	// Progress, if set, is called about ten times a second, and once more
	// before Download returns, with the bytes on disk of each of Blobs.
	Progress func(completed []int64)
}

// UploadOptions configures a parallel upload operation.
type UploadOptions struct {
	Blobs             []Blob                                                             // Blobs to upload
	BaseURL           string                                                             // Registry base URL
	SrcDir            string                                                             // Source directory containing blobs
	Concurrency       int                                                                // Max parallel uploads (default DefaultUploadConcurrency)
	BodyConcurrency   int                                                                // Max simultaneous body-bearing transfers; 0 or negative serializes (capacity 1)
	Progress          func(completed, total int64)                                       // Progress callback (optional)
	Client            *http.Client                                                       // HTTP client (optional, uses default)
	Token             string                                                             // Auth token (optional)
	GetToken          func(ctx context.Context, challenge AuthChallenge) (string, error) // Token refresh callback
	Logger            *slog.Logger                                                       // Optional structured logger
	UserAgent         string                                                             // User-Agent header (optional, has default)
	AllowPrivateHosts bool                                                               // Permits cross-host redirects to local addresses

	// Manifest fields (optional) - if set, manifest is pushed after all blobs complete
	Manifest          []byte // Raw manifest JSON to push
	ManifestMediaType string // Manifest Content-Type; required when Manifest is set
	ManifestRef       string // Tag or digest for the manifest (e.g., "latest", "sha256:...")
	Repository        string // Repository path for manifest URL (e.g., "library/model")
}

// AuthChallenge represents a parsed WWW-Authenticate challenge.
type AuthChallenge struct {
	Realm   string
	Service string
	Scope   string
}

// Default concurrency limits and settings
const (
	DefaultUploadConcurrency = 64
	maxRetries               = 6
	defaultUserAgent         = "ollama-transfer/1.0"
)

var (
	errMaxRetriesExceeded = errors.New("max retries exceeded")
	// ErrAuth reports a non-retryable registry authorization failure (such as
	// an untrusted realm host, scheme downgrade, or rejected credentials).
	ErrAuth = errors.New("authorization failed")
)

// progressTracker aggregates progress across concurrent operations.
type progressTracker struct {
	completed atomic.Int64
	total     int64
	callback  func(completed, total int64)
}

func newProgressTracker(total int64, callback func(completed, total int64)) *progressTracker {
	return &progressTracker{
		total:    total,
		callback: callback,
	}
}

func (p *progressTracker) add(n int64) {
	if p == nil || p.callback == nil {
		return
	}
	completed := p.completed.Add(n)
	defer func() {
		if r := recover(); r != nil {
			slog.Debug("progress callback panic (likely closed channel)", "recovered", r)
		}
	}()
	p.callback(completed, p.total)
}

// Upload uploads blobs in parallel.
func Upload(ctx context.Context, opts UploadOptions) error {
	if err := validateBlobs(opts.Blobs); err != nil {
		return err
	}
	return upload(ctx, opts)
}

func validateBlobs(blobs []Blob) error {
	for _, blob := range blobs {
		if err := manifest.ValidateDigest(blob.Digest); err != nil {
			return fmt.Errorf("blob %q: %w", blob.Digest, err)
		}
		// Require canonical lowercase sha256:<hex> so digests map 1:1 to
		// filenames even on case-insensitive filesystems (macOS/Windows).
		if !strings.HasPrefix(blob.Digest, "sha256:") || blob.Digest != strings.ToLower(blob.Digest) {
			return fmt.Errorf("blob %q: %w", blob.Digest, manifest.ErrInvalidDigestFormat)
		}
	}
	return nil
}

// digestToPath converts sha256:abc123 to sha256-abc123
func digestToPath(digest string) string {
	if len(digest) > 7 && digest[6] == ':' {
		return digest[:6] + "-" + digest[7:]
	}
	return digest
}

// parseAuthChallenge parses a WWW-Authenticate header value.
// Example: Bearer realm="https://auth.example.com",service="registry",scope="repository:foo:pull"
func parseAuthChallenge(header string) AuthChallenge {
	header = strings.TrimPrefix(header, "Bearer ")

	getValue := func(key string) string {
		startIdx := strings.Index(header, key+"=")
		if startIdx == -1 {
			return ""
		}
		startIdx += len(key) + 1
		if startIdx >= len(header) {
			return ""
		}

		// Handle quoted values
		if header[startIdx] == '"' {
			startIdx++
			endIdx := strings.Index(header[startIdx:], "\"")
			if endIdx == -1 {
				return header[startIdx:]
			}
			return header[startIdx : startIdx+endIdx]
		}

		// Unquoted value - ends at comma or end of string
		endIdx := strings.Index(header[startIdx:], ",")
		if endIdx == -1 {
			return header[startIdx:]
		}
		return header[startIdx : startIdx+endIdx]
	}

	return AuthChallenge{
		Realm:   getValue("realm"),
		Service: getValue("service"),
		Scope:   getValue("scope"),
	}
}

// backoff returns a function that sleeps with exponential backoff.
func backoff(ctx context.Context, attempt int, maxBackoff time.Duration) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}

	// n^2 backoff with jitter
	d := min(time.Duration(attempt*attempt)*10*time.Millisecond, maxBackoff)
	d = time.Duration(float64(d) * (rand.Float64() + 0.5))

	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
