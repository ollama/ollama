//go:build windows || darwin

package updater

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/version"
	"github.com/ollama/ollama/auth"
)

type Release struct {
	URL     string `json:"url"`
	Version string `json:"version"`
}

type updateStore interface {
	ID() (string, error)
	Settings() (store.Settings, error)
}

type Updater struct {
	paths
	store    updateStore
	version  string
	checkURL string
	client   *http.Client
	sign     func(context.Context, []byte) (string, error)
	verify   func(context.Context, string) error

	reenabled      chan struct{}
	startupCleanup sync.Once
	startup        atomic.Uint32
	rejected       *rejectedDownload
	mu             sync.Mutex
	cancelDownload context.CancelFunc
	downloadDone   chan struct{}
	installing     bool
	retryAfter     time.Time
}

func New(st updateStore) *Updater {
	p := defaultPaths()
	return &Updater{
		paths:     p,
		store:     st,
		version:   version.Version,
		checkURL:  "https://ollama.com/api/update",
		client:    http.DefaultClient,
		sign:      auth.Sign,
		verify:    p.verifyDownload,
		reenabled: make(chan struct{}, 1),
	}
}

// Run owns one periodic check loop and at most one download. Checking stays
// on its own schedule while the download runs, including when updates are
// disabled. Cancellation joins the download before returning.
func (u *Updater) Run(ctx context.Context, notify func(string) error) {
	u.startupCleanup.Do(u.cleanupPartialDownloads)
	var cleanup sync.WaitGroup
	cleanup.Go(func() { u.cleanupInstallFiles(ctx) })
	defer cleanup.Wait()

	next := time.NewTimer(3 * time.Second)
	defer next.Stop()
	var downloading <-chan error
	defer func() {
		if downloading != nil {
			<-downloading
		}
	}()

	for {
		// If a cancelled transfer is still draining, keep a rapid off/on
		// toggle queued until the download slot is available.
		var reenabled <-chan struct{}
		if downloading == nil {
			reenabled = u.reenabled
		}
		select {
		case <-ctx.Done():
			return
		case err := <-downloading:
			downloading = nil
			switch {
			case ctx.Err() != nil:
				return
			case err == nil:
				u.NotifyPending(notify)
			case errors.Is(err, context.Canceled), errors.Is(err, errAutomaticUpdatesDisabled), errors.Is(err, errUpdateBusy):
				// A preference change or an installation interrupted this attempt.
			default:
				slog.Warn("download desktop update", "error", err)
			}
			continue
		case <-reenabled:
			if u.NotifyPending(notify) {
				continue
			}
		case <-next.C:
			next.Reset(time.Hour)
		}

		r, err := u.Check(ctx)
		if err != nil {
			if ctx.Err() == nil {
				slog.Warn("check for desktop updates", "error", err)
			}
			continue
		}
		if r == nil || downloading != nil {
			continue
		}
		done := make(chan error, 1)
		downloading = done
		go func() { done <- u.Download(ctx, *r) }()
	}
}

// NotifyPending is also used when the tray becomes ready on startup.
func (u *Updater) NotifyPending(notify func(string) error) bool {
	r, err := u.Pending()
	if err != nil {
		slog.Warn("read pending update", "error", err)
	}
	if r == nil {
		return false
	}
	if err := notify(r.Version); err != nil {
		slog.Warn("show pending update", "error", err)
	}
	return true
}

// RestartWindowEnv passes window state directly to the replacement process,
// keeping chat IDs out of command lines and files.
const RestartWindowEnv = "OLLAMA_RESTART_WINDOW"

// TakeRestartWindow consumes the state before launching Setup or the server.
func TakeRestartWindow() string {
	state := os.Getenv(RestartWindowEnv)
	_ = os.Unsetenv(RestartWindowEnv)
	return state
}

func (u *Updater) markerFile() string {
	return filepath.Join(filepath.Dir(u.stageDir), "upgraded")
}

func (u *Updater) markUpgraded() {
	if err := os.WriteFile(u.markerFile(), nil, 0o600); err != nil {
		slog.Warn("write upgrade marker", "error", err)
	}
}

// AfterUpgrade consumes the marker left by a successful installation.
func (u *Updater) AfterUpgrade() bool {
	if err := os.Remove(u.markerFile()); err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			slog.Warn("remove upgrade marker", "error", err)
		}
		return false
	}
	return true
}
