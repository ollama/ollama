//go:build windows || darwin

package updater

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/app/store"
)

func TestInstallerChannel(t *testing.T) {
	t.Setenv("OLLAMA_CHANNEL", "")
	dir := t.TempDir()
	marker := filepath.Join(dir, "install-preview")
	db := filepath.Join(dir, "db.sqlite")
	launch := func(want string, optOut bool) {
		t.Helper()
		st := &store.Store{DBPath: db}
		defer st.Close()
		u := testUpdater(t)
		u.store = st
		u.version = "1.0.0-rc1"
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if got := r.URL.Query().Get("channel"); got != want {
				t.Fatalf("first check sent %q, want %q", got, want)
			}
			return response(204, ""), nil
		})
		if _, err := u.Check(t.Context()); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("installer marker was not consumed: %v", err)
		}
		if optOut {
			settings, err := st.Settings()
			if err != nil {
				t.Fatal(err)
			}
			settings.PreviewUpdates = false
			if err := st.SetSettings(settings); err != nil {
				t.Fatal(err)
			}
		}
	}

	if err := os.WriteFile(marker, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	launch("preview", false)
	launch("preview", true) // Restart without an installer or environment.
	if err := os.WriteFile(marker, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	launch("stable", false) // A reinstall cannot undo the opt-out.

	// Launching a downloaded RC directly does not enroll a new profile.
	t.Setenv("OLLAMA_CHANNEL", "preview")
	dir = t.TempDir()
	db, marker = filepath.Join(dir, "db.sqlite"), filepath.Join(dir, "install-preview")
	launch("stable", false)
}

// Exercise the check loop and the on-disk handoff across launches. All
// timer waits in these lifecycle tests use synctest's virtual clock.
func TestUpdateAcrossRestarts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		var checks, gets, verified int
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Path {
			case "/api/update":
				checks++
				if checks == 1 {
					return response(200, fmt.Sprintf(`{"url":%q,"version":"v2"}`, testRelease().URL)), nil
				}
				// The server rolled back to URL-only responses. Reuse the
				// staged file when the derived tag and ETag still match.
				return response(200, fmt.Sprintf(`{"url":%q}`, testRelease().URL)), nil
			case "/v2/" + installerName:
				redirect := response(307, "")
				redirect.Header.Set("Location", "https://cdn.invalid/file")
				return redirect, nil
			case "/file":
				if r.Method == http.MethodGet {
					gets++
					if gets == 1 {
						return response(503, ""), nil
					}
				}
				resp := response(200, "installer")
				resp.Header.Set("ETag", `"release-2"`)
				return resp, nil
			default:
				return nil, fmt.Errorf("unexpected request to %s", r.URL)
			}
		})
		u.verify = func(string) error { verified++; return nil }
		notified := make(chan string, 3)
		notify := func(version string) error {
			notified <- version
			return nil
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go u.Run(ctx, notify)
		time.Sleep(3 * time.Second)
		synctest.Wait()
		if hasPending(t, u) || len(notified) != 0 {
			t.Fatal("unsuccessful download became ready")
		}
		time.Sleep(time.Second)
		synctest.Wait()
		if len(notified) != 1 || <-notified != "v2" {
			t.Fatal("expected one notification for v2 after retry")
		}
		ready := mustPending(t, u)
		time.Sleep(time.Hour)
		synctest.Wait()
		cancel()
		synctest.Wait()
		if checks != 2 || gets != 2 || verified != 1 {
			t.Fatalf("checks=%d downloads=%d verifications=%d", checks, gets, verified)
		}

		restarted := testUpdater(t)
		restarted.stageDir = u.stageDir
		if started, err := restarted.InstallAtStartup(true); started || err != nil {
			t.Fatalf("fast startup: started=%v err=%v", started, err)
		}
		var version string
		if !restarted.NotifyPending(func(v string) error { version = v; return nil }) || version != "v2" {
			t.Fatalf("notification on restart = %q", version)
		}
		if got := mustPending(t, restarted); *got != *ready {
			t.Fatalf("ready record changed: %+v", got)
		}
	})
}

func TestStalledReplacementRetriesOnNextCheck(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.verify = func(string) error { return nil }
		var attempts int
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/api/update" {
				return response(200, `{"url":"https://example.invalid/v3/update"}`), nil
			}
			if r.URL.Path == "/v3/update" && r.Method == http.MethodGet {
				attempts++
				if attempts == 1 {
					resp := response(200, "")
					resp.Body = io.NopCloser(io.MultiReader(strings.NewReader("part"), stalledBody(r.Context().Done())))
					return resp, nil
				}
			}
			return response(200, r.URL.Path), nil
		})
		if err := u.Download(t.Context(), testRelease()); err != nil {
			t.Fatal(err)
		}
		original := mustPending(t, u)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		notifications := make(chan string, 2)
		go u.Run(ctx, func(version string) error { notifications <- version; return nil })
		time.Sleep(3*time.Second + downloadIdleTimeout + time.Second)
		synctest.Wait()
		if len(notifications) != 0 || *mustPending(t, u) != *original || original.unchanged() != nil {
			t.Fatal("stalled transfer displaced the previous update or triggered a notification")
		}
		time.Sleep(time.Hour)
		synctest.Wait()
		if attempts != 2 || len(notifications) != 1 || <-notifications != "v3" || mustPending(t, u).Version != "v3" {
			t.Fatalf("expected one successful replacement after the stall, attempts=%d", attempts)
		}
		if _, err := os.Stat(original.path()); !os.IsNotExist(err) {
			t.Fatalf("old installer after replacement: %v", err)
		}
	})
}

func TestRestartAfterInterruptedStaging(t *testing.T) {
	u := testUpdater(t)
	u.verify = func(string) error { return nil }
	u.client.Transport = roundTripFunc(func(*http.Request) (*http.Response, error) {
		return response(200, "verified"), nil
	})
	if err := u.Download(t.Context(), testRelease()); err != nil {
		t.Fatal(err)
	}
	ready := mustPending(t, u)
	// Simulate another process exiting before it can publish its ready record.
	lock, err := u.lockStage()
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Close()
	dir := filepath.Join(u.stageDir, "update-0001")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	files := []string{filepath.Join(dir, installerName+".partial"), filepath.Join(u.stageDir, "ready-1.partial")}
	for _, file := range files {
		if err := os.WriteFile(file, []byte("partial"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	restarted := testUpdater(t)
	restarted.stageDir = u.stageDir
	restarted.cleanupPartialDownloads()
	for _, file := range files {
		if _, err := os.Stat(file); err != nil {
			t.Fatalf("removed an active download: %v", err)
		}
	}
	if err := lock.Close(); err != nil {
		t.Fatal(err)
	}
	restarted.cleanupPartialDownloads()
	for _, file := range files {
		if _, err := os.Stat(file); !os.IsNotExist(err) {
			t.Fatalf("abandoned file %s: %v", file, err)
		}
	}
	if got := mustPending(t, restarted); *got != *ready || got.unchanged() != nil {
		t.Fatal("interruption displaced the verified download")
	}
}

func TestUpgradeMarkerConsumedOnce(t *testing.T) {
	u := testUpdater(t)
	if u.AfterUpgrade() {
		t.Fatal("ordinary launch treated as an upgrade")
	}
	u.markUpgraded()
	restarted := testUpdater(t)
	restarted.stageDir = u.stageDir
	if !restarted.AfterUpgrade() || u.AfterUpgrade() {
		t.Fatal("expected exactly one post-upgrade launch")
	}
}
