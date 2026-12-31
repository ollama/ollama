//go:build windows || darwin

package updater

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/version"
	"github.com/ollama/ollama/auth"
)

var (
	UpdateCheckURLBase      = "https://ollama.com/api/update"
	UpdateDownloaded        = false
	UpdateCheckInterval     = 60 * 60 * time.Second
	UpdateCheckInitialDelay = 3 * time.Second // 30 * time.Second

	UpdateStageDir    string
	UpgradeLogFile    string
	UpgradeMarkerFile string
	Installer         string
	UserAgentOS       string

	VerifyDownload func() error
)

// TODO - maybe move up to the API package?
type UpdateResponse struct {
	UpdateURL     string `json:"url"`
	UpdateVersion string `json:"version"`
}

func (u *Updater) checkForUpdate(ctx context.Context) (bool, UpdateResponse) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	var updateResp UpdateResponse

	requestURL, err := url.Parse(UpdateCheckURLBase)
	if err != nil {
		return false, updateResp
	}

	query := requestURL.Query()
	query.Add("os", runtime.GOOS)
	query.Add("arch", runtime.GOARCH)
	currentVersion := version.Version
	query.Add("version", currentVersion)
	query.Add("ts", strconv.FormatInt(time.Now().Unix(), 10))

	// The original macOS app used to use the device ID
	// to check for updates so include it if present
	if runtime.GOOS == "darwin" && u.Store != nil {
		if id, err := u.Store.ID(); err == nil && id != "" {
			query.Add("id", id)
		}
	}

	var signature string

	nonce, err := auth.NewNonce(rand.Reader, 16)
	if err != nil {
		// Don't sign if we haven't yet generated a key pair for the server
		slog.Debug("unable to generate nonce for update check request", "error", err)
	} else {
		query.Add("nonce", nonce)
		requestURL.RawQuery = query.Encode()

		data := []byte(fmt.Sprintf("%s,%s", http.MethodGet, requestURL.RequestURI()))
		signature, err = auth.Sign(ctx, data)
		if err != nil {
			slog.Debug("unable to generate signature for update check request", "error", err)
		}
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, requestURL.String(), nil)
	if err != nil {
		slog.Warn(fmt.Sprintf("failed to check for update: %s", err))
		return false, updateResp
	}
	if signature != "" {
		req.Header.Set("Authorization", signature)
	}
	ua := fmt.Sprintf("ollama/%s %s Go/%s %s", version.Version, runtime.GOARCH, runtime.Version(), UserAgentOS)
	req.Header.Set("User-Agent", ua)

	slog.Debug("checking for available update", "requestURL", requestURL, "User-Agent", ua)
	resp, err := u.httpClient().Do(req)
	if err != nil {
		slog.Warn(fmt.Sprintf("failed to check for update: %s", err))
		return false, updateResp
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNoContent {
		slog.Debug("check update response 204 (current version is up to date)")
		return false, updateResp
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		slog.Warn("failed to read update response", "error", err)
		return false, updateResp
	}

	if resp.StatusCode != http.StatusOK {
		slog.Info(fmt.Sprintf("check update error %d - %.96s", resp.StatusCode, string(body)))
		return false, updateResp
	}
	err = json.Unmarshal(body, &updateResp)
	if err != nil {
		slog.Warn(fmt.Sprintf("malformed response checking for update: %s", err))
		return false, updateResp
	}
	// If the version is missing, use the tag from the GitHub release URL.
	if updateResp.UpdateVersion == "" {
		updateResp.UpdateVersion = path.Base(path.Dir(updateResp.UpdateURL))
	}

	slog.Info("New update available at " + updateResp.UpdateURL)
	return true, updateResp
}

func (u *Updater) DownloadNewRelease(ctx context.Context, updateResp UpdateResponse) error {
	// Limit inactivity, not the total time needed to transfer a large update.
	downloadCtx, cancel := context.WithCancel(ctx)
	u.cancelDownloadLock.Lock()
	if until := u.retryAfter; time.Now().Before(until) {
		u.cancelDownloadLock.Unlock()
		cancel()
		return fmt.Errorf("update download deferred until %s", until)
	}
	u.cancelDownload = cancel
	u.cancelDownloadLock.Unlock()
	defer func() {
		u.cancelDownloadLock.Lock()
		u.cancelDownload = nil
		u.cancelDownloadLock.Unlock()
		cancel()
	}()

	// In case of slow downloads, continue the update check in the background.
	// Drain the goroutine before returning: it reads package-level knobs
	// (e.g. UpdateCheckInterval), which callers may mutate once we return.
	bgctx, bgcancel := context.WithCancel(downloadCtx)
	var bgwg sync.WaitGroup
	bgwg.Go(func() {
		for {
			select {
			case <-bgctx.Done():
				return
			case <-time.After(UpdateCheckInterval):
				u.checkForUpdate(bgctx)
			}
		}
	})
	defer func() {
		bgcancel()
		bgwg.Wait()
	}()

	for attempt := 1; ; attempt++ {
		if err := downloadCtx.Err(); err != nil {
			return err
		}
		err := u.downloadAttempt(downloadCtx, updateResp.UpdateURL)
		if downloadCtx.Err() != nil {
			return downloadCtx.Err()
		}
		var transient *transferError
		if attempt == 2 || !errors.As(err, &transient) {
			return err
		}
		slog.Debug("retrying update download", "attempt", attempt, "error", err)
		select {
		case <-downloadCtx.Done():
			return downloadCtx.Err()
		case <-time.After(time.Second):
		}
	}
}

func (u *Updater) httpClient() *http.Client {
	if u.client != nil {
		return u.client
	}
	return http.DefaultClient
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

const maxRetryAfter = 24 * time.Hour

func retryAfter(value string) time.Time {
	value = strings.TrimSpace(value)
	now := time.Now()
	var when time.Time
	if seconds, err := strconv.ParseUint(value, 10, 32); err == nil {
		when = now.Add(time.Duration(seconds) * time.Second)
	} else {
		when, _ = http.ParseTime(value)
	}
	if limit := now.Add(maxRetryAfter); when.After(limit) {
		return limit
	}
	return when
}

func (u *Updater) request(ctx context.Context, method, address string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, address, nil)
	if err != nil {
		return nil, err
	}
	resp, err := u.httpClient().Do(req)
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
				u.cancelDownloadLock.Lock()
				u.retryAfter = until
				u.cancelDownloadLock.Unlock()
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

func (u *Updater) downloadAttempt(ctx context.Context, address string) error {
	headCtx, cancelHead := context.WithTimeout(ctx, 30*time.Second)
	head, err := u.request(headCtx, http.MethodHead, address)
	cancelHead()
	if err != nil {
		return err
	}
	head.Body.Close()
	filename := Installer
	_, params, err := mime.ParseMediaType(head.Header.Get("Content-Disposition"))
	if err == nil && params["filename"] != "" {
		filename = params["filename"]
	}

	stageFilename, err := updateStagePath(UpdateStageDir, head.Header.Get("ETag"), filename)
	if err != nil {
		return err
	}
	if _, err := os.Stat(stageFilename); err == nil {
		UpdateDownloaded = true
		return nil
	}

	cleanupOldDownloads(UpdateStageDir)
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

	stageFilename, err = updateStagePath(UpdateStageDir, resp.Header.Get("ETag"), filename)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(stageFilename), 0o700); err != nil {
		return err
	}

	fp, err := os.CreateTemp(filepath.Dir(stageFilename), "*.partial")
	if err != nil {
		return err
	}
	defer os.Remove(fp.Name())
	n, copyErr := io.Copy(fp, progressReader{resp.Body, timer})
	timer.Stop()
	closeErr := fp.Close()
	// Once bytes have arrived, leave a fresh download to the next check.
	if copyErr != nil {
		if cause := context.Cause(transferCtx); cause != nil {
			copyErr = cause
		}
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
	if err := os.Rename(fp.Name(), stageFilename); err != nil {
		return fmt.Errorf("stage payload: %w", err)
	}
	if err := VerifyDownload(); err != nil {
		_ = os.Remove(stageFilename)
		return fmt.Errorf("verify download: %w", err)
	}
	if err := ctx.Err(); err != nil {
		_ = os.Remove(stageFilename)
		return err
	}
	UpdateDownloaded = true
	return nil
}

func updateStagePath(stageDir, etag, filename string) (string, error) {
	filename, err := safeUpdateFilename(filename)
	if err != nil {
		return "", err
	}

	stageDir, err = filepath.Abs(stageDir)
	if err != nil {
		return "", fmt.Errorf("resolve update stage dir: %w", err)
	}

	stageFilename := filepath.Join(stageDir, updateStageETagDir(etag), filename)
	if err := ensurePathInDir(stageDir, stageFilename); err != nil {
		return "", err
	}

	return stageFilename, nil
}

func safeUpdateFilename(filename string) (string, error) {
	filename = strings.TrimSpace(filename)
	if filename == "" {
		return "", errors.New("missing update filename")
	}
	if filename == "." || filename == ".." ||
		filepath.IsAbs(filename) || path.IsAbs(filename) ||
		strings.ContainsAny(filename, `/\:`) ||
		filepath.Base(filename) != filename || path.Base(filename) != filename {
		return "", fmt.Errorf("unsafe update filename %q", filename)
	}
	return filename, nil
}

func updateStageETagDir(etag string) string {
	etag = strings.Trim(strings.TrimSpace(etag), "\"")
	if etag == "" {
		slog.Debug("no etag detected, falling back to filename based dedup")
		return "_"
	}

	sum := sha256.Sum256([]byte(etag))
	return hex.EncodeToString(sum[:])
}

func ensurePathInDir(dir, name string) error {
	rel, err := filepath.Rel(dir, name)
	if err != nil {
		return fmt.Errorf("resolve update staging path: %w", err)
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return fmt.Errorf("update staging path escapes stage dir: %s", name)
	}
	return nil
}

func cleanupOldDownloads(stageDir string) {
	files, err := os.ReadDir(stageDir)
	if err != nil && errors.Is(err, os.ErrNotExist) {
		// Expected behavior on first run
		return
	} else if err != nil {
		slog.Warn(fmt.Sprintf("failed to list stage dir: %s", err))
		return
	}
	for _, file := range files {
		fullname := filepath.Join(stageDir, file.Name())
		slog.Debug("cleaning up old download: " + fullname)
		err = os.RemoveAll(fullname)
		if err != nil {
			slog.Warn(fmt.Sprintf("failed to cleanup stale update download %s", err))
		}
	}
}

// cleanupPartialDownloads removes downloads left behind when the app was killed
// before they finished. No download may be running.
func cleanupPartialDownloads(stageDir string) {
	files, err := filepath.Glob(filepath.Join(stageDir, "*", "*.partial"))
	if err != nil {
		slog.Warn("failed to look up partial update downloads", "error", err)
		return
	}
	for _, file := range files {
		slog.Debug("removing partial update download", "file", file)
		if err := os.Remove(file); err != nil {
			slog.Warn("failed to remove partial update download", "error", err)
		}
	}
}

type Updater struct {
	client             *http.Client
	Store              *store.Store
	retryAfter         time.Time
	cancelDownload     context.CancelFunc
	cancelDownloadLock sync.Mutex
	checkNow           chan struct{}
}

// CancelOngoingDownload cancels any currently running download
func (u *Updater) CancelOngoingDownload() {
	u.cancelDownloadLock.Lock()
	defer u.cancelDownloadLock.Unlock()
	if u.cancelDownload != nil {
		slog.Info("cancelling ongoing update download")
		u.cancelDownload()
		u.cancelDownload = nil
	}
}

// TriggerImmediateCheck signals the background checker to check for updates immediately
func (u *Updater) TriggerImmediateCheck() {
	if u.checkNow != nil {
		select {
		case u.checkNow <- struct{}{}:
		default:
			// Check already pending, no need to queue another
		}
	}
}

func (u *Updater) StartBackgroundUpdaterChecker(ctx context.Context, cb func(string) error) {
	u.startBackgroundUpdaterChecker(ctx, cb)
}

func (u *Updater) startBackgroundUpdaterChecker(ctx context.Context, cb func(string) error) <-chan struct{} {
	u.checkNow = make(chan struct{}, 1)
	u.checkNow <- struct{}{} // Trigger first check after initial delay
	done := make(chan struct{})
	go func() {
		defer close(done)
		cleanupPartialDownloads(UpdateStageDir)
		cleanupInstallFiles()
		// Don't blast an update message immediately after startup
		initialDelay := time.NewTimer(UpdateCheckInitialDelay)
		defer initialDelay.Stop()
		select {
		case <-ctx.Done():
			return
		case <-initialDelay.C:
		}
		slog.Info("beginning update checker", "interval", UpdateCheckInterval)
		ticker := time.NewTicker(UpdateCheckInterval)
		defer ticker.Stop()

		for {
			select {
			case <-ctx.Done():
				slog.Debug("stopping background update checker")
				return
			case <-u.checkNow:
				// Immediate check triggered
			case <-ticker.C:
				// Regular interval check
			}

			// Always check for updates
			available, resp := u.checkForUpdate(ctx)
			if !available {
				continue
			}

			// Update is available - check if auto-update is enabled for downloading
			settings, err := u.Store.Settings()
			if err != nil {
				slog.Error("failed to load settings", "error", err)
				continue
			}

			if !settings.AutoUpdateEnabled {
				// Auto-update disabled - don't download, just log
				slog.Debug("update available but auto-update disabled", "version", resp.UpdateVersion)
				continue
			}

			// Auto-update is enabled - download
			err = u.DownloadNewRelease(ctx, resp)
			if err != nil {
				slog.Error("failed to download new release", "error", err)
				continue
			}

			// Download successful - show tray notification
			err = cb(resp.UpdateVersion)
			if err != nil {
				slog.Warn("failed to register update available with tray", "error", err)
			}
		}
	}()
	return done
}
