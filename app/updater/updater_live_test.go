//go:build (windows || darwin) && updater_live

package updater

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
)

// TestLiveAppUpdate exercises the production update endpoint and downloads the
// current OS update artifact. It is intentionally excluded from normal test
// runs because it depends on ollama.com and downloads a release artifact.
//
// Run with:
//
//	go test -tags updater_live -run TestLiveAppUpdate ./app/updater
func TestLiveAppUpdate(t *testing.T) {
	const spoofedVersion = "0.20.0"

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	expectedFilename := ""
	switch runtime.GOOS {
	case "windows":
		expectedFilename = "OllamaSetup.exe"
	case "darwin":
		expectedFilename = "Ollama-darwin.zip"
	default:
		t.Fatalf("unsupported updater live test OS %q", runtime.GOOS)
	}

	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	if err := st.SetSettings(store.Settings{AutoUpdateEnabled: true}); err != nil {
		t.Fatal(err)
	}
	u := New(st)
	u.stageDir = filepath.Join(t.TempDir(), "updates")
	u.version = spoofedVersion
	verifyCalled := false
	u.verify = func(ctx context.Context, path string) error {
		verifyCalled = true
		return u.verifyDownload(ctx, path)
	}
	updateResp, err := u.Check(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if updateResp == nil {
		t.Fatalf("expected production update check to offer an update for spoofed version %s", spoofedVersion)
	}
	if updateResp.URL == "" {
		t.Fatal("production update response did not include a download URL")
	}
	t.Logf("production update version=%q url=%q", updateResp.Version, updateResp.URL)

	if err := u.Download(ctx, *updateResp); err != nil {
		t.Fatalf("download production update: %v", err)
	}

	staged := mustPending(t, u).path()
	if staged == "" {
		t.Fatal("production update was not staged")
	}
	t.Logf("staged production update at %s", staged)

	assertPathInsideDir(t, u.stageDir, staged)
	if filepath.Base(staged) != expectedFilename {
		t.Fatalf("expected staged %s update filename to be %q, got %q", runtime.GOOS, expectedFilename, filepath.Base(staged))
	}
	expectedExt := filepath.Ext(expectedFilename)
	if filepath.Ext(staged) != expectedExt {
		t.Fatalf("expected staged %s update to be a %s artifact, got %s", runtime.GOOS, expectedExt, staged)
	}

	info, err := os.Stat(staged)
	if err != nil {
		t.Fatalf("stat staged update: %v", err)
	}
	if info.Size() == 0 {
		t.Fatal("staged production update is empty")
	}

	if !verifyCalled {
		t.Fatal("download skipped verification")
	}
	t.Logf("production updater download path verified staged %s update", runtime.GOOS)
}

func assertPathInsideDir(t *testing.T, dir, name string) {
	t.Helper()

	dir, err := filepath.Abs(dir)
	if err != nil {
		t.Fatal(err)
	}
	name, err = filepath.Abs(name)
	if err != nil {
		t.Fatal(err)
	}

	rel, err := filepath.Rel(dir, name)
	if err != nil {
		t.Fatal(err)
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		t.Fatalf("staged update escaped update stage dir: %s", name)
	}
}
