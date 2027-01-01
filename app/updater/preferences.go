//go:build windows || darwin

package updater

import (
	"errors"
	"log/slog"
)

var (
	errAutomaticUpdatesDisabled = errors.New("automatic updates disabled")
	errWindowOpened             = errors.New("window opened during startup")
)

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

// Keep the effective preference in one place. A missing or unreadable setting
// must never authorize an automatic download or installation.
func (u *Updater) automaticUpdatesEnabled() bool {
	if u.store == nil {
		return false
	}
	settings, err := u.store.Settings()
	if err != nil {
		slog.Warn("cannot read automatic update preference", "error", err)
		return false
	}
	return settings.AutoUpdateEnabled
}

// PreferencesChanged runs after saving the new preference.
func (u *Updater) PreferencesChanged() {
	if !u.automaticUpdatesEnabled() {
		u.mu.Lock()
		defer u.mu.Unlock()
		if u.cancelDownload != nil {
			u.cancelDownload()
		}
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
	if !u.automaticUpdatesEnabled() {
		return false, nil
	}
	err = u.install(false, InstallOptions{})
	if errors.Is(err, errWindowOpened) {
		return false, nil
	}
	return err == nil, err
}
