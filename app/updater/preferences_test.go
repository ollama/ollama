//go:build windows || darwin

package updater

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/app/store"
)

func preferenceUpdater(t *testing.T, enabled bool) *Updater {
	t.Helper()
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "test.db")}
	t.Cleanup(func() { st.Close() })
	u := &Updater{Store: st, checkNow: make(chan struct{}, 1)}
	setAutomatic(t, u, enabled)
	return u
}

func setAutomatic(t *testing.T, u *Updater, enabled bool) {
	t.Helper()
	settings, err := u.Store.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.AutoUpdateEnabled = enabled
	if err := u.Store.SetSettings(settings); err != nil {
		t.Fatal(err)
	}
}

func TestWindowAndStartupRestart(t *testing.T) {
	u := new(Updater)
	if !u.WindowOpening() {
		t.Fatal("could not open the window during startup")
	}
	if !u.WindowOpening() {
		t.Fatal("could not reopen the window")
	}
	if u.beginStartupRestart() {
		t.Fatal("opening the window must defer automatic restart for the session")
	}
	u = new(Updater)
	if !u.beginStartupRestart() || u.WindowOpening() {
		t.Fatal("opened a chat after restart committed")
	}
}

func TestPreferenceChangeCancelsActiveDownload(t *testing.T) {
	setupUpdateTest(t)
	u := preferenceUpdater(t, true)
	started := make(chan struct{})
	u.client = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		close(started)
		<-req.Context().Done()
		return nil, req.Context().Err()
	})}
	done := make(chan error, 1)
	go func() {
		done <- u.download(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/download"}, true)
	}()
	<-started
	setAutomatic(t, u, false)
	u.PreferencesChanged(nil)
	if err := <-done; !errors.Is(err, context.Canceled) || IsUpdatePending() {
		t.Fatalf("cancellation returned %v, pending = %v", err, IsUpdatePending())
	}

	setAutomatic(t, u, true)
	u.PreferencesChanged(nil)
	select {
	case <-u.checkNow:
	default:
		t.Fatal("re-enabling should request a check")
	}
}

func TestAutomaticUpdatePolicy(t *testing.T) {
	for _, tc := range []string{"disabled", "unreadable", "fast", "window"} {
		t.Run(tc, func(t *testing.T) {
			setupUpdateTest(t)
			u := preferenceUpdater(t, tc == "fast" || tc == "window")
			if tc == "window" {
				u.WindowOpening()
			}
			if tc == "unreadable" {
				u.Store = &store.Store{DBPath: t.TempDir()} // A directory cannot be a database.
				defer u.Store.Close()
			}
			if tc == "disabled" || tc == "unreadable" {
				if err := u.download(t.Context(), UpdateResponse{}, true); !errors.Is(err, errAutomaticUpdatesDisabled) {
					t.Fatalf("automatic download returned %v", err)
				}
			}
			path := filepath.Join(UpdateStageDir, "update-1", Installer)
			if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte("original"), 0o600); err != nil {
				t.Fatal(err)
			}
			publishFixture(t, path)
			if tc == "disabled" {
				setAutomatic(t, u, true)
				notified := false
				u.PreferencesChanged(func(string) error { notified = true; return nil })
				if !notified {
					t.Fatal("re-enabling skipped the pending notification")
				}
				setAutomatic(t, u, false)
			}
			// Same-size edit detects whether installation was attempted without
			// needing a signed payload or launching the installer.
			if err := os.WriteFile(path, []byte("modified"), 0o600); err != nil {
				t.Fatal(err)
			}
			if installed, err := u.InstallAtStartup(tc == "fast"); installed || err != nil || !IsUpdatePending() {
				t.Fatalf("hidden startup installed = %v, err = %v", installed, err)
			}
			if err := u.installPending(&installRequest{interactive: true}); err == nil || IsUpdatePending() {
				t.Fatalf("manual installation did not reach verification: %v", err)
			}
		})
	}
}

// A click on a stale tray item must leave a download in progress alone.
func TestInstallWithoutPendingUpdate(t *testing.T) {
	setupUpdateTest(t)
	VerifyDownload = func(string) error { return nil }
	u := preferenceUpdater(t, true)
	started := make(chan struct{})
	finish := make(chan struct{})
	u.client = &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodGet {
			close(started)
			select {
			case <-r.Context().Done():
				return nil, r.Context().Err()
			case <-finish:
			}
		}
		return response(200, "payload"), nil
	})}
	done := make(chan error, 1)
	go func() {
		done <- u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/new"})
	}()
	<-started
	if ok, err := u.InstallAtStartup(false); ok || err != nil {
		t.Errorf("unexpected startup result: started=%v err=%v", ok, err)
	}
	if err := u.Install(); err == nil {
		t.Error("install succeeded with no ready update")
	}
	close(finish)
	if err := <-done; err != nil || !IsUpdatePending() {
		t.Fatalf("download did not complete: %v", err)
	}
}
