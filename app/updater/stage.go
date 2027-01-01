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
)

// ErrUpdateObsolete means the installed copy changed or already includes this update.
var ErrUpdateObsolete = errors.New("this update no longer applies to the installed app")

var (
	errUpdateBusy   = errors.New("an update is already in progress")
	errInvalidStage = errors.New("invalid staged update")
)

// Keep one lock file across generations. The OS releases the lock on crash.
// Readers only look at the atomically published ready record.
func (u *Updater) lockStage() (*os.File, error) {
	if err := os.MkdirAll(u.stageDir, 0o700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(filepath.Join(u.stageDir, "lock"), os.O_RDWR|os.O_CREATE, 0o600)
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
	root string
	Release
	FromVersion string
	Dir         string
	ETag        string
	Size        int64
	SHA256      string
}

func (s stagedUpdate) path() string {
	return filepath.Join(s.root, s.Dir, installerName)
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
	f, err := os.CreateTemp(s.root, "ready-*.partial")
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
	return os.Rename(f.Name(), filepath.Join(s.root, "ready.json"))
}

func stageDirectory(name string) bool {
	id, ok := strings.CutPrefix(name, "update-")
	_, err := strconv.ParseUint(id, 10, 64)
	return ok && err == nil
}

func (u *Updater) readPending() (*stagedUpdate, error) {
	data, err := os.ReadFile(filepath.Join(u.stageDir, "ready.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	s := stagedUpdate{root: u.stageDir}
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("%w: %w", errInvalidStage, err)
	}
	digest, err := hex.DecodeString(s.SHA256)
	if !stageDirectory(s.Dir) || s.Size <= 0 || err != nil || len(digest) != sha256.Size || s.URL == "" {
		return nil, fmt.Errorf("%w: invalid record", errInvalidStage)
	}
	// A manual install may have superseded this download. Only the build
	// that staged it may offer or install it. Startup cleanup holds the
	// lock when removing obsolete records and their files.
	if s.FromVersion == "" || s.FromVersion != u.version {
		return nil, nil
	}
	dir, err := os.Lstat(filepath.Join(u.stageDir, s.Dir))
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

// Pending returns the last published release without hashing a large file
// on the startup path. Installation verifies both the bytes and signature.
func (u *Updater) Pending() (*Release, error) {
	s, err := u.readPending()
	if err != nil || s == nil {
		return nil, err
	}
	return &s.Release, nil
}

// Call only while holding the stage lock.
func (s stagedUpdate) discard() {
	if err := os.Remove(filepath.Join(s.root, "ready.json")); err != nil {
		slog.Warn("remove update record", "error", err)
	}
	if err := os.RemoveAll(filepath.Join(s.root, s.Dir)); err != nil {
		slog.Warn("remove update", "error", err)
	}
}

// InstallOptions configures a manual update installation.
type InstallOptions struct {
	// ProgressShown is called on Windows once the update's progress window is
	// on screen, and not at all if it couldn't open.
	ProgressShown func()
	// RestoreWindow holds opaque window state passed to the replacement app
	// when the platform helper handles relaunch (Windows). An empty value
	// requests a background launch.
	RestoreWindow string
}

// Install checks for a pending update before interrupting another download.
func (u *Updater) Install(opts InstallOptions) error {
	pending, err := u.Pending()
	if err != nil {
		return err
	}
	if pending == nil {
		return errors.New("no pending update")
	}
	return u.install(true, opts)
}

// Both manual and eligible startup installs take priority over a download.
// Recheck the pending file under the stage lock after the download stops.
func (u *Updater) install(interactive bool, opts InstallOptions) error {
	u.mu.Lock()
	if u.installing {
		u.mu.Unlock()
		return errUpdateBusy
	}
	u.installing = true
	if u.cancelDownload != nil {
		u.cancelDownload()
	}
	done := u.downloadDone
	u.mu.Unlock()
	defer func() {
		u.mu.Lock()
		u.installing = false
		u.mu.Unlock()
	}()
	if done != nil {
		<-done
	}
	// On hidden launch the tray and the check loop can start together.
	// Finish startup cleanup before either process tries to install.
	u.startupCleanup.Do(u.cleanupPartialDownloads)
	return u.startInstall(interactive, opts)
}

func (u *Updater) installPending(req *installRequest) error {
	lock, err := u.lockStage()
	if err != nil {
		return err
	}
	defer lock.Close()
	s, err := u.readPending()
	if err != nil {
		if errors.Is(err, errInvalidStage) {
			u.cleanupStage(nil)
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
	return u.installPlatform(s, req)
}

func (u *Updater) cleanupPartialDownloads() {
	lock, err := u.lockStage()
	if err != nil {
		return
	}
	defer lock.Close()
	pending, err := u.readPending()
	if err != nil {
		slog.Warn("read pending update", "error", err)
		if !errors.Is(err, errInvalidStage) {
			return
		}
	}
	u.cleanupStage(pending)
}

// Called under the stage lock. Older clients used an ETag directory or
// placed the installer directly in the cache.
func (u *Updater) cleanupStage(keep *stagedUpdate) {
	if keep == nil {
		if err := os.Remove(filepath.Join(u.stageDir, "ready.json")); err != nil && !errors.Is(err, os.ErrNotExist) {
			slog.Warn("remove obsolete update record", "error", err)
		}
	}
	files, err := os.ReadDir(u.stageDir)
	if err != nil {
		slog.Warn("read update stage", "error", err)
		return
	}
	for _, file := range files {
		name := file.Name()
		if keep != nil && name == keep.Dir {
			continue
		}
		path := filepath.Join(u.stageDir, name)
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
	return strings.EqualFold(name, installerName) || strings.HasSuffix(name, ".partial")
}
