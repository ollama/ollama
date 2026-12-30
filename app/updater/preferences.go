//go:build windows || darwin

package updater

import (
	"errors"
	"log/slog"

	"github.com/ollama/ollama/app/store"
)

var errAutomaticUpdatesDisabled = errors.New("automatic updates disabled")
var errWindowOpened = errors.New("window opened during startup")

const (
	startupHidden uint32 = iota
	startupActive
	startupRestarting
)

// WindowOpening and the final startup handoff are mutually exclusive. Once
// opened, even a hidden window may have a chat in progress.
func (u *Updater) WindowOpening() bool {
	return u.startup.CompareAndSwap(startupHidden, startupActive) || u.startup.Load() == startupActive
}

func (u *Updater) beginStartupRestart() bool {
	return u.startup.CompareAndSwap(startupHidden, startupRestarting)
}

// Keep the stable heartbeat on a failed settings read, without authorizing
// automatic downloads or installations.
func (u *Updater) preferences() store.Settings {
	if u.store == nil {
		return store.Settings{}
	}
	settings, err := u.store.Settings()
	if err != nil {
		slog.Warn("cannot read update preferences", "error", err)
		return store.Settings{}
	}
	return settings
}

// A manual install can bypass the download toggle but must still match the
// channel. This also applies to ready records from a previous app session.
func (u *Updater) allows(release Release, interactive bool) bool {
	settings := u.preferences()
	return (interactive || settings.AutoUpdateEnabled) && settings.PreviewUpdates == release.Preview
}

// PreferencesChanged runs after saving the new download toggle or channel.
func (u *Updater) PreferencesChanged() {
	u.mu.Lock()
	if u.cancelDownload != nil {
		u.cancelDownload()
	}
	u.mu.Unlock()

	// A transfer may still hold the stage lock. Even then, readPending
	// rejects a mismatched channel before the update can be installed.
	u.cleanupPartialDownloads()
	if !u.preferences().AutoUpdateEnabled {
		return
	}
	select {
	case u.reenabled <- struct{}{}:
	default: // already queued
	}
}

// InstallAtStartup is only called on hidden startup. The tray can always
// install a pending update explicitly, including after a fast startup.
func (u *Updater) InstallAtStartup(fast bool) (bool, error) {
	if fast || u.startup.Load() != startupHidden {
		return false, nil
	}
	pending, err := u.Pending()
	if err != nil || pending == nil {
		return false, err
	}
	if !u.allows(*pending, false) {
		return false, nil
	}
	err = u.install(false)
	if errors.Is(err, errWindowOpened) {
		return false, nil
	}
	return err == nil, err
}
