package launch

import (
	"context"
	"database/sql"
	"errors"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestOpenCodeProfileLaunch(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses shell script stand-ins for OpenCode")
	}
	for _, tc := range []struct {
		name, schema, primaryVersion, alternative, want string
	}{
		{"migrated with both versions", "session_v2", "1.19.6", "matching", "2.5.1 --standalone"},
		{"migrated with V1 only", "session_v2", "1.19.6", "", ""},
		{"migrated with V2 using another database", "session_v2", "1.19.6", "different", ""},
		{"migrated with no CLI installed", "session_v2", "", "", ""},
		{"V1 profile with both versions", "session", "1.19.6", "matching", "1.19.6"},
		{"V2 first keeps its alternate profile", "session_v2", "2.5.1", "different", "2.5.1"},
		{"unknown version keeps the original CLI", "session_v2", "dev", "matching", "dev"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			setTestHome(t, home)
			t.Setenv("XDG_DATA_HOME", filepath.Join(home, "custom", "data"))
			t.Setenv("OPENCODE_DB", "sessions ?#.db")
			dbPath := filepath.Join(home, "custom", "data", "opencode", "sessions ?#.db")
			if err := os.MkdirAll(filepath.Dir(dbPath), 0o755); err != nil {
				t.Fatal(err)
			}
			dsn := url.URL{Scheme: "file", Path: dbPath}
			db, err := sql.Open("sqlite3", dsn.String())
			if err != nil {
				t.Fatal(err)
			}
			_, err = db.Exec("CREATE TABLE " + tc.schema + " (id TEXT)")
			db.Close()
			if err != nil {
				t.Fatal(err)
			}
			primaryDir := filepath.Join(home, "bin")
			v2Dir := filepath.Join(home, ".opencode", "bin")
			t.Setenv("PATH", primaryDir)
			marker := filepath.Join(home, "launched")
			t.Setenv("OPENCODE_TEST_MARKER", marker)
			writeCLI := func(dir, version string) {
				t.Helper()
				if err := os.MkdirAll(dir, 0o755); err != nil {
					t.Fatal(err)
				}
				script := "#!/bin/sh\n" +
					"case \"$1\" in\n" +
					"--version) echo " + version + " ;;\n" +
					"debug) case \"$2\" in\n" +
					"paths) printf '%s\\n' \"$OPENCODE_TEST_DATABASE\" ;;\n" +
					"config) [ \"$3\" = --standalone ] && [ \"$OPENCODE_DB\" = :memory: ] || exit 1; echo '[]' ;;\n" +
					"esac ;;\n" +
					"*) [ \"$OPENCODE_DB\" = 'sessions ?#.db' ] || exit 1; echo " + version + " \"$@\" > \"$OPENCODE_TEST_MARKER\" ;;\n" +
					"esac\n"
				if err := os.WriteFile(filepath.Join(dir, "opencode"), []byte(script), 0o755); err != nil {
					t.Fatal(err)
				}
			}
			if tc.primaryVersion != "" {
				writeCLI(primaryDir, tc.primaryVersion)
			}
			if tc.alternative != "" {
				reportedDB := dbPath
				if tc.alternative == "different" {
					reportedDB = filepath.Join(home, "other.db")
				}
				t.Setenv("OPENCODE_TEST_DATABASE", reportedDB)
				writeCLI(v2Dir, "2.5.1")
			}

			if tc.want == "" {
				recovery := "set XDG_DATA_HOME to a separate directory for V1"
				if tc.primaryVersion == "" {
					recovery = "then rerun `ollama launch opencode`"
				}
				err := LaunchIntegration(context.Background(), IntegrationLaunchRequest{Name: "opencode"})
				if err == nil || !strings.Contains(err.Error(), "V2 database") || !strings.Contains(err.Error(), recovery) {
					t.Fatalf("expected V2 profile recovery message containing %q, got %v", recovery, err)
				}
				if !strings.Contains(err.Error(), "https://opencode.ai/terminal") {
					t.Fatalf("expected OpenCode V2 install link, got %v", err)
				}
				if strings.Contains(err.Error(), "\n") {
					t.Fatalf("expected the install link inline, got %q", err)
				}
				if _, err := os.Stat(marker); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("expected no CLI to start, marker stat error: %v", err)
				}
				return
			}
			var model string
			var models []LaunchModel
			wantNotices := 0
			if tc.want == "2.5.1 --standalone" {
				oldLoad := openCodeLoadedContextLength
				openCodeLoadedContextLength = func(string) (int, error) { return 8192, nil }
				t.Cleanup(func() { openCodeLoadedContextLength = oldLoad })
				model = "local-model"
				models = []LaunchModel{{Name: model}}
				wantNotices = 1
			}
			var runErr error
			stderr := captureStderr(t, func() {
				runErr = (&OpenCode{}).Run(model, models, nil)
			})
			if runErr != nil {
				t.Fatal(runErr)
			}
			if notices := strings.Count(stderr, "Opening the shared profile in OpenCode V2."); notices != wantNotices {
				t.Fatalf("V2 fallback notices = %d, want %d, stderr: %q", notices, wantNotices, stderr)
			}
			data, err := os.ReadFile(marker)
			if err != nil || strings.TrimSpace(string(data)) != tc.want {
				t.Fatalf("launch marker = %q, %v, want %q", data, err, tc.want)
			}
		})
	}
}

func TestOpenCodeV2InstallLink(t *testing.T) {
	const url = "https://opencode.ai/terminal"
	if got := openCodeV2InstallLink(true); got != "\x1b[4m\x1b]8;;"+url+"\x1b\\OpenCode V2 CLI\x1b]8;;\x1b\\\x1b[24m" {
		t.Errorf("terminal install link = %q", got)
	}
	if got := openCodeV2InstallLink(false); got != "OpenCode V2 CLI ("+url+")" {
		t.Errorf("plain install link = %q", got)
	}
}
