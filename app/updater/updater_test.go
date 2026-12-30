//go:build windows || darwin

package updater

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/app/store"
)

type testStore struct {
	enabled bool
	preview bool
	err     error
}

func (s testStore) Settings() (store.Settings, error) {
	return store.Settings{AutoUpdateEnabled: s.enabled, PreviewUpdates: s.preview}, s.err
}
func (s testStore) ID() (string, error) { return "test-device", nil }

func testUpdater(t *testing.T) *Updater {
	t.Helper()
	u := New(testStore{enabled: true})
	u.stageDir = filepath.Join(t.TempDir(), "updates")
	if err := os.Mkdir(u.stageDir, 0o700); err != nil {
		t.Fatal(err)
	}
	u.checkURL = "https://example.invalid/api/update"
	u.version = "1.0.0"
	u.sign = func(context.Context, []byte) (string, error) { return "test-signature", nil }
	u.client = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return nil, fmt.Errorf("unexpected request to %s", req.URL)
	})}
	return u
}

func testRelease() Release {
	return Release{URL: "https://example.invalid/v2/" + installerName, Version: "v2"}
}

func hasPending(t *testing.T, u *Updater) bool {
	t.Helper()
	r, err := u.Pending()
	if err != nil {
		t.Fatal(err)
	}
	return r != nil
}

func TestCheck(t *testing.T) {
	t.Parallel()
	u := testUpdater(t)
	var signed string
	u.sign = func(ctx context.Context, data []byte) (string, error) {
		signed = string(data)
		return "test-signature", nil
	}
	u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		q := r.URL.Query()
		if r.Method != "GET" || r.URL.Path != "/api/update" || q.Get("nonce") == "" || q.Get("ts") == "" ||
			q.Get("os") != runtime.GOOS || q.Get("arch") != runtime.GOARCH || q.Get("version") != u.version || q.Get("channel") != "stable" {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL)
		}
		if (q.Get("id") == "test-device") != (runtime.GOOS == "darwin") {
			t.Fatalf("unexpected device ID: %s", q.Get("id"))
		}
		if r.Header.Get("Authorization") != "test-signature" || signed != "GET,"+r.URL.RequestURI() ||
			r.UserAgent() != fmt.Sprintf("ollama/%s %s Go/%s %s", u.version, runtime.GOARCH, runtime.Version(), UserAgentOS()) {
			t.Fatalf("signed %q, headers: %v", signed, r.Header)
		}
		return response(200, fmt.Sprintf(`{"url":%q}`, testRelease().URL)), nil
	})
	if got, err := u.Check(t.Context()); err != nil || got == nil || *got != testRelease() {
		t.Fatalf("release = %v, err = %v", got, err)
	}
}

func TestCheckChannel(t *testing.T) {
	u := testUpdater(t)
	for _, tc := range []struct {
		store   testStore
		channel string
	}{
		{testStore{enabled: true, preview: true}, "preview"},
		{testStore{enabled: true}, "stable"},
		{testStore{preview: true}, "preview"}, // Heartbeat with downloads off.
		{testStore{enabled: true, preview: true, err: errors.New("unreadable")}, "stable"},
	} {
		u.store = tc.store
		var signed string
		u.sign = func(_ context.Context, data []byte) (string, error) {
			signed = string(data)
			return "test-signature", nil
		}
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Query().Get("channel") != tc.channel || signed != "GET,"+r.URL.RequestURI() {
				t.Fatalf("wanted signed %s check, got %q", tc.channel, signed)
			}
			return response(200, `{"url":"https://example.invalid/v2/update","preview":true}`), nil
		})
		got, err := u.Check(t.Context())
		if err != nil || got == nil || got.Preview != (tc.channel == "preview") {
			t.Fatalf("%s check = %+v, %v", tc.channel, got, err)
		}
		if !tc.store.enabled || tc.store.err != nil {
			if err := u.Download(t.Context(), *got); !errors.Is(err, errAutomaticUpdatesDisabled) {
				t.Fatalf("unexpected download: %v", err)
			}
		}
	}
}

func TestCheckPrefersServerVersion(t *testing.T) {
	u := testUpdater(t)
	u.client.Transport = roundTripFunc(func(*http.Request) (*http.Response, error) {
		return response(200, `{"version":"0.42.0","url":"https://example.invalid/latest/download.zip"}`), nil
	})
	if r, err := u.Check(t.Context()); err != nil || r == nil || r.Version != "0.42.0" {
		t.Fatalf("release = %v, err = %v", r, err)
	}
}

func TestCheckServerResponses(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
	}{
		{204, ""}, {503, "unavailable"}, {200, "{"}, {200, "{}"}, {200, `{"url":"relative"}`},
	} {
		u := testUpdater(t)
		u.sign = func(context.Context, []byte) (string, error) { return "", errors.New("key not created yet") }
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.Header.Get("Authorization") != "" || r.URL.Query().Get("nonce") == "" {
				t.Fatal("unexpected unsigned check")
			}
			return response(tc.status, tc.body), nil
		})
		if r, err := u.Check(t.Context()); r != nil || (err == nil) != (tc.status == 204) {
			t.Errorf("%+v: release=%v, err=%v", tc, r, err)
		}
	}
}

func TestRejectUnsafeFilename(t *testing.T) {
	for _, name := range []string{"", ".", "..", "../OllamaSetup.exe", `..\OllamaSetup.exe`, "/tmp/Setup.exe", `C:\Users\Public\Setup.exe`, "Ollama:Setup.exe"} {
		if err := validateFilename(name); err == nil {
			t.Errorf("accepted %q", name)
		}
	}
	u := testUpdater(t)
	u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method != http.MethodHead {
			t.Fatal("requested unsafe download")
		}
		resp := response(200, "")
		resp.Header.Set("Content-Disposition", `attachment; filename="../OllamaSetup.exe"`)
		return resp, nil
	})
	if err := u.Download(t.Context(), testRelease()); err == nil || !strings.Contains(err.Error(), "unsafe update filename") {
		t.Fatalf("download returned %v", err)
	}
}

func TestDownloadReusesMatchingETagAndSize(t *testing.T) {
	t.Parallel()
	u := testUpdater(t)
	gets, verified := 0, 0
	u.verify = func(path string) error {
		verified++
		return nil
	}
	u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		res := response(200, "payload")
		if r.Method == http.MethodGet {
			gets++
		}
		if gets == 0 {
			res.Header.Set("ETag", "original")
		} else {
			res.Header.Set("ETag", `"../escaped"`)
		}
		return res, nil
	})
	for i, want := range []int{1, 1, 2} {
		if err := u.Download(t.Context(), testRelease()); err != nil {
			t.Fatal(err)
		}
		s := mustPending(t, u)
		if gets != want || verified != want || s.ETag != `"../escaped"` || filepath.Dir(filepath.Dir(s.path())) != u.stageDir {
			t.Fatalf("gets=%d, verified=%d, stage=%+v", gets, verified, s)
		}
		if err := s.unchanged(); err != nil {
			t.Fatal(err)
		}
		if i == 1 {
			if err := os.WriteFile(s.path(), []byte("short"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestCancelHTTPDownload(t *testing.T) {
	t.Parallel()
	u := testUpdater(t)
	started := make(chan struct{})
	cancelled := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			return
		}
		w.Header().Set("Content-Length", "4096")
		_, _ = io.WriteString(w, "incomplete")
		w.(http.Flusher).Flush()
		close(started)
		<-r.Context().Done()
		close(cancelled)
	}))
	defer server.Close()
	u.client = server.Client()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- u.Download(ctx, Release{URL: server.URL}) }()
	<-started
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) || hasPending(t, u) {
		t.Fatalf("download returned %v", err)
	}
	<-cancelled
}

func TestRunDisabledAndReenabled(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.store = testStore{}
		var checks, gets int
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/api/update" {
				checks++
				return response(200, fmt.Sprintf(`{"url":%q}`, testRelease().URL)), nil
			}
			if r.Method == http.MethodGet {
				gets++
			}
			return response(200, "payload"), nil
		})
		u.verify = func(string) error { return nil }
		var notifications []string
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go u.Run(ctx, func(version string) error { notifications = append(notifications, version); return nil })
		<-time.After(time.Hour + 3*time.Second)
		synctest.Wait()
		if checks != 2 || gets != 0 || len(notifications) != 0 {
			t.Fatalf("checks=%d gets=%d notifications=%v", checks, gets, notifications)
		}
		u.store = testStore{enabled: true}
		u.PreferencesChanged()
		synctest.Wait()
		if checks != 3 || gets != 1 || len(notifications) != 1 || notifications[0] != "v2" {
			t.Fatalf("checks=%d gets=%d notifications=%v", checks, gets, notifications)
		}
		u.store = testStore{}
		u.PreferencesChanged()
		u.store = testStore{enabled: true}
		u.PreferencesChanged()
		synctest.Wait()
		if checks != 3 || gets != 1 || len(notifications) != 2 {
			t.Fatalf("checks=%d gets=%d notifications=%v", checks, gets, notifications)
		}
	})
}

func TestLongDownloadKeepsChecking(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.verify = func(string) error { return nil }
		var checks, gets int
		u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.URL.Path == "/api/update" {
				if req.Header.Get("Authorization") != "test-signature" {
					t.Error("unsigned heartbeat")
				}
				checks++
				return response(200, fmt.Sprintf(`{"url":%q}`, testRelease().URL)), nil
			}
			if req.Method == http.MethodHead {
				return response(200, ""), nil
			}
			gets++
			resp := response(200, "")
			reader, writer := io.Pipe()
			resp.Body = reader
			resp.ContentLength = 361
			go func() {
				defer writer.Close()
				for range 361 {
					<-time.After(time.Minute)
					if _, err := io.WriteString(writer, "a"); err != nil {
						return
					}
				}
			}()
			return resp, nil
		})
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan struct{})
		go func() {
			defer close(done)
			u.Run(ctx, func(string) error { cancel(); return nil })
		}()
		<-time.After(362 * time.Minute)
		synctest.Wait()
		select {
		case <-done:
		default:
			t.Fatal("download did not finish")
		}
		if checks != 7 || gets != 1 || !hasPending(t, u) {
			t.Fatalf("checks=%d, gets=%d", checks, gets)
		}
	})
}

func TestRunJoinsDownloadAndCleansAbandonedFiles(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		old := filepath.Join(u.stageDir, "old", installerName)
		if err := os.MkdirAll(filepath.Dir(old), 0o700); err != nil {
			t.Fatal(err)
		}
		for _, path := range []string{old, old + ".partial"} {
			if err := os.WriteFile(path, []byte("legacy"), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		started, stopped := false, false
		u.client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/api/update" {
				return response(200, fmt.Sprintf(`{"url":%q}`, testRelease().URL)), nil
			}
			started = true
			<-r.Context().Done()
			stopped = true
			return nil, r.Context().Err()
		})
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan struct{})
		go func() {
			defer close(done)
			u.Run(ctx, func(string) error { t.Error("unexpected notification"); return nil })
		}()
		<-time.After(3 * time.Second)
		synctest.Wait()
		cancel()
		<-done
		if !started || !stopped {
			t.Fatal("background download was not joined")
		}
		if _, err := os.Stat(old + ".partial"); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("partial file: %v", err)
		}
		if _, err := os.Stat(old); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("legacy installer still present: %v", err)
		}
	})
}

func TestCheckDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
			<-req.Context().Done()
			return nil, req.Context().Err()
		})
		if _, err := u.Check(t.Context()); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("stalled check: %v", err)
		}
	})
}
