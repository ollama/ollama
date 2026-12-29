//go:build windows || darwin

package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Only the active download reads or writes this. Retry from scratch on restart.
type rejectedDownload struct {
	release Release
	etag    string
	err     error
}

// Download stages a verified update if automatic updates are enabled.
func (u *Updater) Download(ctx context.Context, release Release) error {
	// Limit inactivity, not the total time needed to transfer a large update.
	ctx, cancel := context.WithCancel(ctx)
	u.mu.Lock()
	if u.installing || u.downloadDone != nil {
		u.mu.Unlock()
		cancel()
		return errUpdateBusy
	}
	if until := u.retryAfter; time.Now().Before(until) {
		u.mu.Unlock()
		cancel()
		return fmt.Errorf("update download deferred until %s", until)
	}
	u.cancelDownload = cancel
	u.downloadDone = make(chan struct{})
	u.mu.Unlock()
	defer func() {
		u.mu.Lock()
		u.cancelDownload = nil
		close(u.downloadDone)
		u.downloadDone = nil
		u.mu.Unlock()
		cancel()
	}()

	// Signal completion only after releasing the stage for installation.
	lock, err := u.lockStage()
	if err != nil {
		return err
	}
	defer lock.Close()

	// Register cancellation before reading settings, so a concurrent toggle
	// either cancels this context or is observed here.
	if !u.automaticUpdatesEnabled() {
		return errAutomaticUpdatesDisabled
	}

	for attempt := 1; ; attempt++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := u.downloadAttempt(ctx, release)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		var transient *transferError
		if attempt == 2 || !errors.As(err, &transient) {
			return err
		}
		slog.Debug("retrying update download", "attempt", attempt, "error", err)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Second):
		}
	}
}

// Only network failures and transient server responses are retried. Local
// file, verification and cancellation errors should return immediately.
type transferError struct{ error }

func (e *transferError) Unwrap() error { return e.error }

func connectionError(err error) error {
	var op *net.OpError
	if errors.As(err, &op) || errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.ErrClosedPipe) {
		return &transferError{err}
	}
	return err
}

func retryAfter(value string) time.Time {
	if seconds, err := strconv.ParseUint(value, 10, 32); err == nil {
		return time.Now().Add(time.Duration(seconds) * time.Second)
	}
	when, _ := http.ParseTime(value)
	return when
}

func (u *Updater) request(ctx context.Context, method, address string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, address, nil)
	if err != nil {
		return nil, err
	}
	resp, err := u.client.Do(req)
	if err != nil {
		if cause := context.Cause(ctx); cause != nil {
			err = cause
		}
		return nil, connectionError(err)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		err := fmt.Errorf("update %s returned HTTP %d", method, resp.StatusCode)
		switch resp.StatusCode {
		case http.StatusRequestTimeout, http.StatusTooManyRequests, http.StatusInternalServerError,
			http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
			// Leave server-directed delays to the regular check loop. A long
			// Retry-After must not tie up the downloader or delay heartbeats.
			if until := retryAfter(resp.Header.Get("Retry-After")); until.After(time.Now()) {
				u.mu.Lock()
				u.retryAfter = until
				u.mu.Unlock()
				return nil, err
			}
			return nil, &transferError{err}
		}
		return nil, err
	}
	return resp, nil
}

const downloadIdleTimeout = 90 * time.Second

// Bound the wait for headers and each read, without timing out a large
// transfer that is still making progress.
type progressReader struct {
	io.Reader
	timer *time.Timer
}

func (r progressReader) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if n > 0 {
		r.timer.Reset(downloadIdleTimeout)
	}
	return n, err
}

func (u *Updater) downloadAttempt(ctx context.Context, release Release) error {
	address := release.URL
	headCtx, cancelHead := context.WithTimeout(ctx, 30*time.Second)
	head, err := u.request(headCtx, http.MethodHead, address)
	cancelHead()
	if err != nil {
		return err
	}
	head.Body.Close()
	_, params, err := mime.ParseMediaType(head.Header.Get("Content-Disposition"))
	if err == nil && params["filename"] != "" {
		if err := validateFilename(params["filename"]); err != nil {
			return err
		}
	}

	// The regular check only needs metadata. Installation checks the
	// contents again under the stage lock before using the file.
	etag := head.Header.Get("ETag")
	if rejected := u.rejected; rejected != nil {
		if rejected.release == release && rejected.etag == etag {
			return rejected.err
		}
		u.rejected = nil
	}
	pending, _ := u.readPending()
	if etag != "" && pending != nil &&
		pending.Release == release && pending.ETag == etag {
		return nil
	}

	transferCtx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	timer := time.AfterFunc(downloadIdleTimeout, func() { cancel(context.DeadlineExceeded) })
	defer timer.Stop()
	resp, err := u.request(transferCtx, http.MethodGet, address)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	timer.Reset(downloadIdleTimeout)

	dir, err := os.MkdirTemp(u.stageDir, "update-")
	if err != nil {
		return err
	}
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(dir)
		}
	}()
	stage := stagedUpdate{
		root: u.stageDir, Release: release, FromVersion: u.version,
		Dir: filepath.Base(dir), ETag: resp.Header.Get("ETag"),
	}
	partial := stage.path() + ".partial"
	fp, err := os.OpenFile(partial, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	digest := sha256.New()
	n, copyErr := io.Copy(io.MultiWriter(fp, digest), progressReader{resp.Body, timer})
	timer.Stop()
	closeErr := fp.Close()
	// Once bytes have arrived, leave a fresh download to the next check.
	if cause := context.Cause(transferCtx); cause != nil {
		copyErr = cause
	}
	if copyErr != nil {
		if n == 0 {
			copyErr = connectionError(copyErr)
		}
		return fmt.Errorf("download update: %w", copyErr)
	}
	if closeErr != nil {
		return closeErr
	}
	if n == 0 {
		return &transferError{io.ErrUnexpectedEOF}
	}
	if resp.ContentLength >= 0 && n != resp.ContentLength {
		return io.ErrUnexpectedEOF
	}
	stage.Size = n
	stage.SHA256 = hex.EncodeToString(digest.Sum(nil))
	if err := os.Rename(partial, stage.path()); err != nil {
		return err
	}
	if err := u.verify(stage.path()); err != nil {
		err = fmt.Errorf("verify download: %w", err)
		// A corrected artifact gets a new ETag. Retry local file errors
		// and untagged downloads on the next check.
		var pathErr *os.PathError
		if stage.ETag != "" && ctx.Err() == nil && !errors.As(err, &pathErr) {
			u.rejected = &rejectedDownload{release, stage.ETag, err}
		}
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !u.automaticUpdatesEnabled() {
		return errAutomaticUpdatesDisabled
	}
	if err := stage.publish(); err != nil {
		return err
	}
	published = true
	u.cleanupStage(&stage)
	return nil
}

func validateFilename(filename string) error {
	filename = strings.TrimSpace(filename)
	if filename == "" {
		return errors.New("missing update filename")
	}
	if filename == "." || filename == ".." ||
		filepath.IsAbs(filename) || path.IsAbs(filename) ||
		strings.ContainsAny(filename, `/\:`) ||
		filepath.Base(filename) != filename || path.Base(filename) != filename {
		return fmt.Errorf("unsafe update filename %q", filename)
	}
	return nil
}
