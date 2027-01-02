//go:build linux

package updater

import (
	"context"

	"github.com/ollama/ollama/app/store"
)

// UpdateDownloaded reports whether an update has been staged. Linux uses the
// distribution package manager, so the in-app updater is a no-op.
var UpdateDownloaded = false

// UpdateStageDir is the directory used for staged updates.
var UpdateStageDir = ""

// Updater is the Linux no-op implementation of the desktop updater.
type Updater struct {
	Store *store.Store
}

// IsUpdatePending reports whether an update is ready to install.
func IsUpdatePending() bool { return false }

// CancelOngoingDownload is a no-op on Linux.
func (u *Updater) CancelOngoingDownload() {}

// TriggerImmediateCheck is a no-op on Linux.
func (u *Updater) TriggerImmediateCheck() {}

// StartBackgroundUpdaterChecker is a no-op on Linux.
func (u *Updater) StartBackgroundUpdaterChecker(context.Context, func(string) error) {}

// UpgradeMarkerFile is never written on Linux.
var UpgradeMarkerFile = ""

// DoPostUpgradeCleanup is a no-op on Linux.
func DoPostUpgradeCleanup() error { return nil }

// DoUpgradeAtStartup is a no-op on Linux.
func DoUpgradeAtStartup() error { return nil }
