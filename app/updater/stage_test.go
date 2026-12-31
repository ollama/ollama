//go:build windows || darwin

package updater

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"
)

func mustPending(t *testing.T, u *Updater) *stagedUpdate {
	t.Helper()
	s, err := u.readPending()
	if err != nil || s == nil {
		t.Fatalf("missing pending update: %v", err)
	}
	return s
}

func publishFixture(t *testing.T, u *Updater, path string) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	s := stagedUpdate{
		root:        u.stageDir,
		FromVersion: u.version,
		Release:     Release{URL: "https://example.invalid/download"},
		Dir:         filepath.Base(filepath.Dir(path)),
		Size:        int64(len(b)),
		SHA256:      fmt.Sprintf("%x", sha256.Sum256(b)),
	}
	if err := s.publish(); err != nil {
		t.Fatal(err)
	}
}

func TestDiscardUpdateFromPreviousInstallation(t *testing.T) {
	u := testUpdater(t)
	u.verify = func(context.Context, string) error { return nil }
	u.client.Transport = roundTripFunc(func(*http.Request) (*http.Response, error) {
		return response(200, "installer"), nil
	})
	if err := u.Download(t.Context(), Release{URL: "https://example.invalid/update", Version: "0.40.25-rc0"}); err != nil {
		t.Fatal(err)
	}
	path := mustPending(t, u).path()
	restarted := testUpdater(t)
	restarted.stageDir = u.stageDir
	restarted.version = "99.0.0"
	if hasPending(t, restarted) {
		t.Fatal("offered an update downloaded by a previous installation")
	}
	if started, err := restarted.InstallAtStartup(false); err != nil || started {
		t.Fatalf("unexpected startup install result: started=%t err=%v", started, err)
	}
	restarted.cleanupPartialDownloads()
	for _, name := range []string{path, filepath.Join(u.stageDir, "ready.json")} {
		if _, err := os.Stat(name); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("stale file %s: %v", name, err)
		}
	}
}

func TestOnlyVerifiedDownloadsBecomePending(t *testing.T) {
	u := testUpdater(t)
	etag := "same"
	tr := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		resp := response(200, r.URL.Path)
		resp.Header.Set("ETag", etag)
		return resp, nil
	})
	u.client.Transport = tr
	other := testUpdater(t)
	other.stageDir = u.stageDir
	download := func(version string) error {
		return u.Download(t.Context(), Release{URL: "https://example.invalid/" + version, Version: version})
	}
	var previous string
	reject := false
	u.verify = func(_ context.Context, path string) error {
		if hasPending(t, u) != (previous != "") {
			t.Fatal("unverified update was published")
		}
		if previous != "" && mustPending(t, u).path() != previous {
			t.Fatal("replaced the ready update during verification")
		}
		if err := other.installPending(&installRequest{interactive: true}); !errors.Is(err, errUpdateBusy) {
			t.Fatalf("competing install returned %v", err)
		}
		if err := other.Download(t.Context(), Release{}); !errors.Is(err, errUpdateBusy) {
			t.Fatalf("competing download returned %v", err)
		}
		other.cleanupPartialDownloads()
		if _, err := os.Stat(path); err != nil {
			t.Fatal(err)
		}
		if reject {
			return errors.New("invalid signature")
		}
		return nil
	}
	if err := download("v1"); err != nil {
		t.Fatal(err)
	}
	previous = mustPending(t, u).path()
	reject = true
	if err := download("v2"); err == nil || mustPending(t, u).path() != previous {
		t.Fatalf("failed download displaced prior update: %v", err)
	}
	reject = false
	etag = "corrected"
	if err := download("v2"); err != nil {
		t.Fatal(err)
	}
	ready := mustPending(t, u)
	if ready.Version != "v2" || ready.path() == previous {
		t.Fatalf("selected wrong release: %+v", ready)
	}
	if _, err := os.Stat(previous); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("previous download still present: %v", err)
	}
}

func TestRejectedDownload(t *testing.T) {
	u := testUpdater(t)
	var rejected error = errors.New("invalid signature")
	u.verify = func(context.Context, string) error { return rejected }
	gets := 0
	etag := "original"
	u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		resp := response(200, "payload")
		resp.Header.Set("ETag", etag)
		return resp, nil
	})
	release := testRelease()
	check := func(want int) {
		t.Helper()
		if err := u.Download(t.Context(), release); !errors.Is(err, rejected) || hasPending(t, u) {
			t.Fatalf("unexpected verification result: %v", err)
		}
		if gets != want {
			t.Fatalf("GET count = %d, want %d", gets, want)
		}
	}
	for range 5 {
		check(1)
	}
	release.Version += "-next"
	check(2)
	release.URL += "-other"
	check(3)
	etag = "changed"
	check(4)
	check(4)
	etag = ""
	check(5)
	check(6)
	etag = "valid"
	rejected = &os.PathError{Op: "open", Path: "update", Err: os.ErrPermission}
	check(7)
	check(8)
	rejected = fmt.Errorf("%w: offline revocation check", errTransientVerify)
	check(9)
	check(10)
}

func TestRejectedDownloadExpires(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := testUpdater(t)
		u.verify = func(context.Context, string) error { return errors.New("invalid signature") }
		gets := 0
		u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Method == http.MethodGet {
				gets++
			}
			resp := response(200, "payload")
			resp.Header.Set("ETag", `"same"`)
			return resp, nil
		})
		release := testRelease()
		if err := u.Download(t.Context(), release); err == nil || gets != 1 {
			t.Fatalf("first attempt: gets=%d err=%v", gets, err)
		}
		if err := u.Download(t.Context(), release); err == nil || gets != 1 {
			t.Fatalf("cached attempt: gets=%d err=%v", gets, err)
		}
		time.Sleep(rejectedDownloadTTL)
		if err := u.Download(t.Context(), release); err == nil || gets != 2 {
			t.Fatalf("expired attempt: gets=%d err=%v", gets, err)
		}
	})
}

func TestUntaggedVersionedReleaseSkipsRedownload(t *testing.T) {
	u := testUpdater(t)
	u.verify = func(context.Context, string) error { return nil }
	gets := 0
	u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		return response(200, "payload"), nil
	})
	release := testRelease()
	if err := u.Download(t.Context(), release); err != nil || gets != 1 {
		t.Fatalf("first download: gets=%d err=%v", gets, err)
	}
	if err := u.Download(t.Context(), release); err != nil || gets != 1 {
		t.Fatalf("second download without ETag: gets=%d err=%v", gets, err)
	}
}

func TestCorruptOrMissingStageSelfHeals(t *testing.T) {
	for _, tc := range []struct {
		name string
		heal func(t *testing.T, u *Updater)
	}{
		{"startup cleanup", func(t *testing.T, u *Updater) { u.cleanupPartialDownloads() }},
		{"install", func(t *testing.T, u *Updater) {
			if err := u.installPending(&installRequest{}); !errors.Is(err, errInvalidStage) {
				t.Fatalf("installPending returned %v, want errInvalidStage", err)
			}
		}},
	} {
		for _, mode := range []string{"corrupt record", "missing installer", "truncated installer"} {
			t.Run(tc.name+"/"+mode, func(t *testing.T) {
				u := testUpdater(t)
				staged := filepath.Join(u.stageDir, "update-1", installerName)
				if err := os.MkdirAll(filepath.Dir(staged), 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(staged, []byte("installer"), 0o600); err != nil {
					t.Fatal(err)
				}
				publishFixture(t, u, staged)
				switch mode {
				case "corrupt record":
					if err := os.WriteFile(filepath.Join(u.stageDir, "ready.json"), []byte("{"), 0o600); err != nil {
						t.Fatal(err)
					}
				case "missing installer":
					if err := os.Remove(staged); err != nil {
						t.Fatal(err)
					}
				case "truncated installer":
					if err := os.WriteFile(staged, []byte("x"), 0o600); err != nil {
						t.Fatal(err)
					}
				}
				tc.heal(t, u)
				for _, path := range []string{filepath.Join(u.stageDir, "ready.json"), filepath.Dir(staged)} {
					if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
						t.Fatalf("broken stage artifact %s still present: %v", path, err)
					}
				}
			})
		}
	}
}

func TestPendingSurvivesRestartAndRejectsChanges(t *testing.T) {
	u := testUpdater(t)
	for _, dir := range []string{"update-1", "update-2", "old"} {
		path := filepath.Join(u.stageDir, dir, installerName)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(dir), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if hasPending(t, u) {
		t.Fatal("accepted an untracked installer")
	}
	want := filepath.Join(u.stageDir, "update-2", installerName)
	unrelated := filepath.Join(u.stageDir, "old", "keep.txt")
	if err := os.WriteFile(unrelated, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	loose := filepath.Join(u.stageDir, installerName)
	if err := os.WriteFile(loose, []byte("obsolete"), 0o600); err != nil {
		t.Fatal(err)
	}
	publishFixture(t, u, want)
	restarted := testUpdater(t)
	restarted.stageDir = u.stageDir
	restarted.cleanupPartialDownloads()
	u = restarted
	for _, path := range []string{loose, filepath.Join(u.stageDir, "old", installerName)} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("obsolete download %s: %v", path, err)
		}
	}
	if _, err := os.Stat(unrelated); err != nil {
		t.Fatalf("removed unrelated file: %v", err)
	}
	if got := mustPending(t, u).path(); got != want {
		t.Fatalf("got %s, want %s", got, want)
	}
	if _, err := os.Stat(filepath.Join(u.stageDir, "update-1")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("interrupted staging left behind: %v", err)
	}
	if err := os.WriteFile(want, []byte("modified"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := u.installPending(&installRequest{interactive: true}); err == nil || hasPending(t, u) {
		t.Fatalf("modified installer should be rejected and removed: %v", err)
	}
}

func TestInvalidStageRecord(t *testing.T) {
	u := testUpdater(t)
	for _, dir := range []string{"../update-1", "update-1/..", "update-123"} {
		record := stagedUpdate{root: u.stageDir, Dir: dir, FromVersion: u.version, Release: Release{URL: "https://example.invalid/file"}, Size: 1, SHA256: fmt.Sprintf("%064d", 1)}
		if err := record.publish(); err != nil {
			t.Fatal(err)
		}
		if s, err := u.readPending(); s != nil || err == nil {
			t.Fatalf("accepted %q", dir)
		}
	}
}

// A same-size edit is detected at install time. The hourly ETag check
// should reuse the ready record without hashing a multi-gigabyte file.
func TestMatchingETagDefersHashUntilInstall(t *testing.T) {
	u := testUpdater(t)
	u.verify = func(context.Context, string) error { return nil }
	gets := 0
	u.client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		resp := response(200, "payload")
		resp.Header.Set("ETag", "same")
		return resp, nil
	})
	release := testRelease()
	if err := u.Download(t.Context(), release); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mustPending(t, u).path(), []byte("changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := u.Download(t.Context(), release); err != nil || gets != 1 {
		t.Fatalf("matching update: gets=%d err=%v", gets, err)
	}
	if err := u.installPending(&installRequest{interactive: true}); err == nil || hasPending(t, u) {
		t.Fatalf("installation did not discard changed file: %v", err)
	}
	if err := u.Download(t.Context(), release); err != nil || gets != 2 {
		t.Fatalf("replacement update: gets=%d err=%v", gets, err)
	}
}
