//go:build windows || darwin

package updater

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/ollama/ollama/app/version"
)

var (
	errUpdateBusy   = errors.New("an update is already in progress")
	errInvalidStage = errors.New("invalid staged update")
)

// Keep one lock file across generations. The OS releases the lock on crash.
// Readers only look at the atomically published ready record.
func lockStage() (*os.File, error) {
	if err := os.MkdirAll(UpdateStageDir, 0o700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(filepath.Join(UpdateStageDir, "lock"), os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, err
	}
	if err := lockFile(f); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

// The digest identifies the bytes we verified locally. It never substitutes
// for checking the native signature again at installation.
type stagedUpdate struct {
	UpdateResponse
	FromVersion string
	Dir         string
	ETag        string
	Size        int64
	SHA256      string
}

func (s stagedUpdate) path() string {
	return filepath.Join(UpdateStageDir, s.Dir, Installer)
}

func (s stagedUpdate) unchanged() error {
	f, err := os.Open(s.path())
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if hex.EncodeToString(h.Sum(nil)) != s.SHA256 {
		return errors.New("staged update changed after verification")
	}
	return nil
}

func (s stagedUpdate) publish() error {
	f, err := os.CreateTemp(UpdateStageDir, "ready-*.partial")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = json.NewEncoder(f).Encode(s)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), filepath.Join(UpdateStageDir, "ready.json"))
}

func stageDirectory(name string) bool {
	id, ok := strings.CutPrefix(name, "update-")
	_, err := strconv.ParseUint(id, 10, 64)
	return ok && err == nil
}

func readPending() (*stagedUpdate, error) {
	data, err := os.ReadFile(filepath.Join(UpdateStageDir, "ready.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var s stagedUpdate
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("%w: %w", errInvalidStage, err)
	}
	digest, err := hex.DecodeString(s.SHA256)
	if !stageDirectory(s.Dir) || s.Size <= 0 || err != nil || len(digest) != sha256.Size || s.UpdateURL == "" {
		return nil, fmt.Errorf("%w: invalid record", errInvalidStage)
	}
	// A manual install may have superseded this download. Only the build
	// that staged it may offer or install it. Startup cleanup holds the
	// lock when removing obsolete records and their files.
	if s.FromVersion == "" || s.FromVersion != version.Version {
		return nil, nil
	}
	dir, err := os.Lstat(filepath.Join(UpdateStageDir, s.Dir))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("%w: missing directory", errInvalidStage)
		}
		return nil, err
	}
	if !dir.IsDir() {
		return nil, fmt.Errorf("%w: invalid directory", errInvalidStage)
	}
	info, err := os.Lstat(s.path())
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("%w: missing installer", errInvalidStage)
		}
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() != s.Size {
		return nil, fmt.Errorf("%w: invalid installer", errInvalidStage)
	}
	return &s, nil
}

func IsUpdatePending() bool {
	pending, _ := readPending()
	return pending != nil
}

// Call only while holding the stage lock.
func (s stagedUpdate) discard() {
	if err := os.Remove(filepath.Join(UpdateStageDir, "ready.json")); err != nil {
		slog.Warn("remove update record", "error", err)
	}
	if err := os.RemoveAll(filepath.Join(UpdateStageDir, s.Dir)); err != nil {
		slog.Warn("remove update", "error", err)
	}
}

// A stale tray action must not interrupt a download with nothing ready.
func (u *Updater) Install() error {
	pending, err := readPending()
	if err != nil {
		return err
	}
	if pending == nil {
		return errors.New("no pending update")
	}
	return u.install(true)
}

// Both manual and eligible startup installs take priority over a download.
// Recheck the pending file under the stage lock after the download stops.
func (u *Updater) install(interactive bool) error {
	u.cancelDownloadLock.Lock()
	if u.installing {
		u.cancelDownloadLock.Unlock()
		return errUpdateBusy
	}
	u.installing = true
	if u.cancelDownload != nil {
		u.cancelDownload()
	}
	done := u.downloadDone
	u.cancelDownloadLock.Unlock()
	defer func() {
		u.cancelDownloadLock.Lock()
		u.installing = false
		u.cancelDownloadLock.Unlock()
	}()
	if done != nil {
		<-done
	}
	return u.installPending(interactive)
}

func (u *Updater) installPending(interactive bool) error {
	lock, err := lockStage()
	if err != nil {
		return err
	}
	defer lock.Close()
	s, err := readPending()
	if err != nil {
		if errors.Is(err, errInvalidStage) {
			cleanupStage(nil)
		}
		return err
	}
	if s == nil {
		return errors.New("no pending update")
	}
	if err := s.unchanged(); err != nil {
		s.discard()
		return fmt.Errorf("check staged update: %w", err)
	}
	return u.installPlatform(s, interactive)
}

func cleanupPartialDownloads() {
	lock, err := lockStage()
	if err != nil {
		return
	}
	defer lock.Close()
	pending, err := readPending()
	if err != nil {
		slog.Warn("read pending update", "error", err)
		if !errors.Is(err, errInvalidStage) {
			return
		}
	}
	cleanupStage(pending)
}

// Called under the stage lock. Older clients used an ETag directory or
// placed the installer directly in the cache.
func cleanupStage(keep *stagedUpdate) {
	if keep == nil {
		if err := os.Remove(filepath.Join(UpdateStageDir, "ready.json")); err != nil && !errors.Is(err, os.ErrNotExist) {
			slog.Warn("remove obsolete update record", "error", err)
		}
	}
	files, err := os.ReadDir(UpdateStageDir)
	if err != nil {
		slog.Warn("read update stage", "error", err)
		return
	}
	for _, file := range files {
		name := file.Name()
		if keep != nil && name == keep.Dir {
			continue
		}
		path := filepath.Join(UpdateStageDir, name)
		switch {
		case stageDirectory(name):
			if err := os.RemoveAll(path); err != nil {
				slog.Warn("remove stale download", "error", err)
			}
		case !file.IsDir() && legacyDownload(name):
			_ = os.Remove(path)
		case file.IsDir():
			entries, _ := os.ReadDir(path)
			removed := false
			for _, entry := range entries {
				if !entry.IsDir() && legacyDownload(entry.Name()) {
					if err := os.Remove(filepath.Join(path, entry.Name())); err == nil {
						removed = true
					}
				}
			}
			if removed {
				_ = os.Remove(path) // Only succeeds for empty directories.
			}
		}
	}
}

func legacyDownload(name string) bool {
	return strings.EqualFold(name, Installer) || strings.HasSuffix(name, ".partial")
}
