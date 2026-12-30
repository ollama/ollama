//go:build windows || darwin

package updater

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
)

func TestWindowAndStartupRestart(t *testing.T) {
	u := new(Updater)
	if !u.WindowOpening() || !u.WindowOpening() || u.beginStartupRestart() {
		t.Fatal("opening the window must defer automatic restart for the session")
	}
	u = new(Updater)
	if !u.beginStartupRestart() || u.WindowOpening() {
		t.Fatal("opened a chat after restart committed")
	}
}

func TestPreferenceChangeCancelsActiveDownload(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		var started bool
		u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
			started = true
			<-req.Context().Done()
			return nil, req.Context().Err()
		})
		done := make(chan error, 1)
		go func() { done <- u.Download(t.Context(), testRelease()) }()
		synctest.Wait()
		if !started {
			t.Fatal("download did not start")
		}
		u.store = testStore{enabled: false}
		u.PreferencesChanged()
		if err := <-done; !errors.Is(err, context.Canceled) || hasPending(t, u) {
			t.Fatalf("cancelled download: %v", err)
		}
	})
}

// The canceled request may still own the stage when the user turns updates
// back on. The new check must wait for that request to finish.
func TestReenableWhileDownloadStops(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.verify = func(string) error { return nil }
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		release := make(chan struct{})
		var checks, gets, notifications int
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/api/update" {
				checks++
				return response(200, `{"url":"https://example.invalid/v2/update"}`), nil
			}
			if r.Method == http.MethodGet {
				gets++
				if gets == 1 {
					<-r.Context().Done()
					select {
					case <-release:
					case <-ctx.Done():
					}
					return nil, r.Context().Err()
				}
			}
			return response(200, "complete"), nil
		})
		go u.Run(ctx, func(string) error { notifications++; return nil })
		u.PreferencesChanged()
		synctest.Wait()
		u.store = testStore{enabled: false}
		u.PreferencesChanged()
		u.store = testStore{enabled: true}
		u.PreferencesChanged()
		synctest.Wait()
		if checks != 1 || gets != 1 || notifications != 0 {
			t.Fatalf("while stopping: checks=%d gets=%d notifications=%d", checks, gets, notifications)
		}
		close(release)
		synctest.Wait()
		if checks != 2 || gets != 2 || notifications != 1 || !hasPending(t, u) {
			t.Fatalf("after re-enabling: checks=%d gets=%d notifications=%d", checks, gets, notifications)
		}
	})
}

func TestAutomaticUpdatePolicy(t *testing.T) {
	for _, tc := range []struct {
		name  string
		store testStore
		fast  bool
	}{
		{"disabled", testStore{}, false},
		{"unreadable", testStore{enabled: true, err: errors.New("read settings")}, false},
		{"fast", testStore{enabled: true}, true},
		{"window", testStore{enabled: true}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			u := testUpdater(t)
			u.store = tc.store
			if tc.name == "window" {
				u.WindowOpening()
			} else if !tc.fast {
				if err := u.Download(t.Context(), testRelease()); !errors.Is(err, errAutomaticUpdatesDisabled) {
					t.Fatalf("automatic download returned %v", err)
				}
			}
			path := filepath.Join(u.stageDir, "update-1", installerName)
			if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte("original"), 0o600); err != nil {
				t.Fatal(err)
			}
			publishFixture(t, u, path)
			// A same-size edit reaches the digest check only if installation
			// was actually attempted, without ever running an installer.
			if err := os.WriteFile(path, []byte("modified"), 0o600); err != nil {
				t.Fatal(err)
			}
			if started, err := u.InstallAtStartup(tc.fast); started || err != nil || !hasPending(t, u) {
				t.Fatalf("hidden startup started = %v, err = %v", started, err)
			}
			if err := u.installPending(true); err == nil || hasPending(t, u) {
				t.Fatalf("manual installation did not reach verification: %v", err)
			}
		})
	}
}

func TestChangeChannelDuringDownload(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.store = testStore{enabled: true, preview: true}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var checks []string
		var downloading, canceled bool
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/api/update" {
				checks = append(checks, r.URL.Query().Get("channel"))
				if len(checks) == 1 {
					return response(200, `{"url":"https://example.invalid/v2-rc1/update"}`), nil
				}
				return response(204, ""), nil
			}
			if r.Method == http.MethodGet {
				downloading = true
				<-r.Context().Done()
				canceled = true
				return nil, r.Context().Err()
			}
			return response(200, ""), nil
		})
		go u.Run(ctx, func(string) error { t.Error("offered stale preview"); return nil })
		u.PreferencesChanged()
		synctest.Wait()
		if !downloading {
			t.Fatal("preview did not start")
		}
		u.store = testStore{enabled: true}
		u.PreferencesChanged()
		synctest.Wait()
		if !canceled || len(checks) != 2 || checks[0] != "preview" || checks[1] != "stable" {
			t.Fatalf("cancelled=%v checks=%v", canceled, checks)
		}
	})
}

func TestPreviewOptOut(t *testing.T) {
	u := testUpdater(t)
	preview := testStore{enabled: true, preview: true}
	stable := testStore{enabled: true}
	r := testRelease()
	r.Preview = true
	// An old check can finish after the channel change.
	if err := u.Download(t.Context(), r); !errors.Is(err, errAutomaticUpdatesDisabled) {
		t.Fatalf("accepted stale check: %v", err)
	}
	u.store = preview
	u.client.Transport = roundTripFunc(func(*http.Request) (*http.Response, error) {
		return response(200, "preview"), nil
	})
	u.verify = func(string) error {
		u.store = stable
		u.PreferencesChanged()
		return nil
	}
	if err := u.Download(t.Context(), r); !errors.Is(err, context.Canceled) || hasPending(t, u) {
		t.Fatalf("opted out during verification: %v", err)
	}

	u.store = preview
	u.verify = func(string) error { return nil }
	if err := u.Download(t.Context(), r); err != nil || !hasPending(t, u) {
		t.Fatalf("staging preview: %v", err)
	}
	// Simulate an exit after saving the preference but before cleanup.
	restarted := testUpdater(t)
	restarted.stageDir = u.stageDir
	if started, err := restarted.InstallAtStartup(false); started || err != nil || hasPending(t, restarted) {
		t.Fatalf("stale preview on hidden startup: %v, %v", started, err)
	}
	if err := restarted.Install(); err == nil {
		t.Fatal("stale preview available for manual install")
	}
	restarted.PreferencesChanged()
	restarted.store = preview
	restarted.PreferencesChanged()
	if hasPending(t, restarted) {
		t.Fatal("opting back in reused an obsolete offer")
	}
}

func TestDisableDuringVerification(t *testing.T) {
	u := testUpdater(t)
	u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return response(200, "payload"), nil
	})
	u.verify = func(string) error {
		u.store = testStore{}
		u.PreferencesChanged()
		return nil
	}
	if err := u.Download(t.Context(), testRelease()); !errors.Is(err, context.Canceled) || hasPending(t, u) {
		t.Fatalf("download after disabling: %v", err)
	}
}

// A click on a stale tray item must leave a download in progress alone.
func TestInstallWithoutPendingUpdate(t *testing.T) {
	u := testUpdater(t)
	u.verify = func(string) error { return nil }
	started := make(chan struct{})
	finish := make(chan struct{})
	u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodGet {
			close(started)
			select {
			case <-r.Context().Done():
				return nil, r.Context().Err()
			case <-finish:
			}
		}
		return response(200, "payload"), nil
	})
	done := make(chan error, 1)
	go func() {
		done <- u.Download(t.Context(), testRelease())
	}()
	<-started
	if ok, err := u.InstallAtStartup(false); ok || err != nil {
		t.Errorf("unexpected startup result: started=%v err=%v", ok, err)
	}
	if err := u.Install(); err == nil {
		t.Error("install succeeded with no ready update")
	}
	close(finish)
	if err := <-done; err != nil || !hasPending(t, u) {
		t.Fatalf("download did not complete: %v", err)
	}
}
