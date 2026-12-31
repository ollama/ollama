//go:build windows || darwin

package updater

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/app/version"
)

func mustPending(t *testing.T) *stagedUpdate {
	t.Helper()
	s, err := readPending()
	if err != nil || s == nil {
		t.Fatalf("missing pending update: %v", err)
	}
	return s
}

func publishFixture(t *testing.T, path string) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	s := stagedUpdate{
		FromVersion:    version.Version,
		UpdateResponse: UpdateResponse{UpdateURL: "https://example.invalid/download"},
		Dir:            filepath.Base(filepath.Dir(path)), Size: int64(len(b)), SHA256: fmt.Sprintf("%x", sha256.Sum256(b)),
	}
	if err := s.publish(); err != nil {
		t.Fatal(err)
	}
}

func TestDiscardUpdateFromPreviousInstallation(t *testing.T) {
	setupUpdateTest(t)
	VerifyDownload = func(string) error { return nil }
	u := &Updater{client: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return response(200, "installer"), nil
	})}}
	if err := u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/update", UpdateVersion: "0.40.25-rc0"}); err != nil {
		t.Fatal(err)
	}
	path := mustPending(t).path()
	original := version.Version
	t.Cleanup(func() { version.Version = original })
	version.Version = "99.0.0"
	if IsUpdatePending() {
		t.Fatal("offered an update downloaded by a previous installation")
	}
	if started, err := u.InstallAtStartup(false); err != nil || started {
		t.Fatalf("unexpected startup install result: %v", err)
	}
	cleanupPartialDownloads()
	for _, name := range []string{path, filepath.Join(UpdateStageDir, "ready.json")} {
		if _, err := os.Stat(name); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("stale file %s: %v", name, err)
		}
	}
}

func TestOnlyVerifiedDownloadsBecomePending(t *testing.T) {
	setupUpdateTest(t)
	etag := "same"
	tr := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		resp := response(200, r.URL.Path)
		resp.Header.Set("ETag", etag)
		return resp, nil
	})
	u := &Updater{client: &http.Client{Transport: tr}}
	download := func(version string) error {
		return u.DownloadNewRelease(t.Context(), UpdateResponse{UpdateURL: "https://example.invalid/" + version, UpdateVersion: version})
	}
	var previous string
	reject := false
	VerifyDownload = func(path string) error {
		if IsUpdatePending() != (previous != "") {
			t.Fatal("unverified update was published")
		}
		if previous != "" && mustPending(t).path() != previous {
			t.Fatal("replaced the ready update during verification")
		}
		if err := (&Updater{}).installPending(&installRequest{interactive: true}); !errors.Is(err, errUpdateBusy) {
			t.Fatalf("competing install returned %v", err)
		}
		if err := (&Updater{}).DownloadNewRelease(t.Context(), UpdateResponse{}); !errors.Is(err, errUpdateBusy) {
			t.Fatalf("competing download returned %v", err)
		}
		cleanupPartialDownloads()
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
	previous = mustPending(t).path()
	reject = true
	if err := download("v2"); err == nil || mustPending(t).path() != previous {
		t.Fatalf("failed download displaced prior update: %v", err)
	}
	reject = false
	etag = "corrected"
	if err := download("v2"); err != nil {
		t.Fatal(err)
	}
	ready := mustPending(t)
	if ready.UpdateVersion != "v2" || ready.path() == previous {
		t.Fatalf("selected wrong release: %+v", ready)
	}
	if _, err := os.Stat(previous); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("previous download still present: %v", err)
	}
}

func TestRejectedDownload(t *testing.T) {
	setupUpdateTest(t)
	var rejected error = errors.New("invalid signature")
	VerifyDownload = func(string) error { return rejected }
	gets := 0
	etag := "original"
	u := &Updater{client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		resp := response(200, "payload")
		resp.Header.Set("ETag", etag)
		return resp, nil
	})}}
	release := UpdateResponse{UpdateURL: "https://example.invalid/download", UpdateVersion: "1.0"}
	check := func(want int) {
		t.Helper()
		if err := u.DownloadNewRelease(t.Context(), release); !errors.Is(err, rejected) || IsUpdatePending() {
			t.Fatalf("unexpected verification result: %v", err)
		}
		if gets != want {
			t.Fatalf("GET count = %d, want %d", gets, want)
		}
	}
	for range 5 {
		check(1)
	}
	release.UpdateVersion = "2.0"
	check(2)
	release.UpdateURL += "-other"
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
	setupUpdateTest(t)
	synctest.Test(t, func(t *testing.T) {
		VerifyDownload = func(string) error { return errors.New("invalid signature") }
		gets := 0
		u := &Updater{client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Method == http.MethodGet {
				gets++
			}
			resp := response(200, "payload")
			resp.Header.Set("ETag", `"same"`)
			return resp, nil
		})}}
		release := UpdateResponse{UpdateURL: "https://example.invalid/download", UpdateVersion: "1.0"}
		if err := u.DownloadNewRelease(t.Context(), release); err == nil || gets != 1 {
			t.Fatalf("first attempt: gets=%d err=%v", gets, err)
		}
		if err := u.DownloadNewRelease(t.Context(), release); err == nil || gets != 1 {
			t.Fatalf("cached attempt: gets=%d err=%v", gets, err)
		}
		time.Sleep(rejectedDownloadTTL)
		if err := u.DownloadNewRelease(t.Context(), release); err == nil || gets != 2 {
			t.Fatalf("expired attempt: gets=%d err=%v", gets, err)
		}
	})
}

func TestUntaggedVersionedReleaseSkipsRedownload(t *testing.T) {
	setupUpdateTest(t)
	VerifyDownload = func(string) error { return nil }
	gets := 0
	u := &Updater{client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		return response(200, "payload"), nil
	})}}
	release := UpdateResponse{UpdateURL: "https://example.invalid/v2/file", UpdateVersion: "2.0.0"}
	if err := u.DownloadNewRelease(t.Context(), release); err != nil || gets != 1 {
		t.Fatalf("first download: gets=%d err=%v", gets, err)
	}
	if err := u.DownloadNewRelease(t.Context(), release); err != nil || gets != 1 {
		t.Fatalf("second download without ETag: gets=%d err=%v", gets, err)
	}
}

func TestCorruptOrMissingStageSelfHeals(t *testing.T) {
	for _, tc := range []struct {
		name string
		heal func(t *testing.T)
	}{
		{"startup cleanup", func(t *testing.T) { cleanupPartialDownloads() }},
		{"install", func(t *testing.T) {
			if err := (&Updater{}).installPending(&installRequest{}); !errors.Is(err, errInvalidStage) {
				t.Fatalf("installPending returned %v, want errInvalidStage", err)
			}
		}},
	} {
		for _, mode := range []string{"corrupt record", "missing installer", "truncated installer"} {
			t.Run(tc.name+"/"+mode, func(t *testing.T) {
				setupUpdateTest(t)
				staged := filepath.Join(UpdateStageDir, "update-1", Installer)
				if err := os.MkdirAll(filepath.Dir(staged), 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(staged, []byte("installer"), 0o600); err != nil {
					t.Fatal(err)
				}
				publishFixture(t, staged)
				switch mode {
				case "corrupt record":
					if err := os.WriteFile(filepath.Join(UpdateStageDir, "ready.json"), []byte("{"), 0o600); err != nil {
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
				tc.heal(t)
				for _, path := range []string{filepath.Join(UpdateStageDir, "ready.json"), filepath.Dir(staged)} {
					if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
						t.Fatalf("broken stage artifact %s still present: %v", path, err)
					}
				}
			})
		}
	}
}

func TestPendingSurvivesRestartAndRejectsChanges(t *testing.T) {
	setupUpdateTest(t)
	for _, dir := range []string{"update-1", "update-2", "old"} {
		path := filepath.Join(UpdateStageDir, dir, Installer)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(dir), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if IsUpdatePending() {
		t.Fatal("accepted an untracked installer")
	}
	want := filepath.Join(UpdateStageDir, "update-2", Installer)
	unrelated := filepath.Join(UpdateStageDir, "old", "keep.txt")
	if err := os.WriteFile(unrelated, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	loose := filepath.Join(UpdateStageDir, Installer)
	if err := os.WriteFile(loose, []byte("obsolete"), 0o600); err != nil {
		t.Fatal(err)
	}
	publishFixture(t, want)
	cleanupPartialDownloads()
	for _, path := range []string{loose, filepath.Join(UpdateStageDir, "old", Installer)} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("obsolete download %s: %v", path, err)
		}
	}
	if _, err := os.Stat(unrelated); err != nil {
		t.Fatalf("removed unrelated file: %v", err)
	}
	if got := mustPending(t).path(); got != want {
		t.Fatalf("got %s, want %s", got, want)
	}
	if _, err := os.Stat(filepath.Join(UpdateStageDir, "update-1")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("interrupted staging left behind: %v", err)
	}
	if err := os.WriteFile(want, []byte("modified"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := (&Updater{}).installPending(&installRequest{interactive: true}); err == nil || IsUpdatePending() {
		t.Fatalf("modified installer should be rejected and removed: %v", err)
	}
}

func TestInvalidStageRecord(t *testing.T) {
	setupUpdateTest(t)
	for _, dir := range []string{"../update-1", "update-1/..", "update-123"} {
		record := stagedUpdate{Dir: dir, FromVersion: version.Version, UpdateResponse: UpdateResponse{UpdateURL: "https://example.invalid/file"}, Size: 1, SHA256: fmt.Sprintf("%064d", 1)}
		if err := record.publish(); err != nil {
			t.Fatal(err)
		}
		if s, err := readPending(); s != nil || err == nil {
			t.Fatalf("accepted %q", dir)
		}
	}
}

// A same-size edit is detected at install time. The hourly ETag check
// should reuse the ready record without hashing a multi-gigabyte file.
func TestMatchingETagDefersHashUntilInstall(t *testing.T) {
	setupUpdateTest(t)
	VerifyDownload = func(string) error { return nil }
	gets := 0
	u := &Updater{client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == http.MethodGet {
			gets++
		}
		resp := response(200, "payload")
		resp.Header.Set("ETag", "same")
		return resp, nil
	})}}
	release := UpdateResponse{UpdateURL: "https://example.invalid/v2"}
	if err := u.DownloadNewRelease(t.Context(), release); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mustPending(t).path(), []byte("changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := u.DownloadNewRelease(t.Context(), release); err != nil || gets != 1 {
		t.Fatalf("matching update: gets=%d err=%v", gets, err)
	}
	if err := u.installPending(&installRequest{interactive: true}); err == nil || IsUpdatePending() {
		t.Fatalf("installation did not discard changed file: %v", err)
	}
	if err := u.DownloadNewRelease(t.Context(), release); err != nil || gets != 2 {
		t.Fatalf("replacement update: gets=%d err=%v", gets, err)
	}
}
