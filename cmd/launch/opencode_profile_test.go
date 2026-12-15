package launch

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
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
		args                                            []string
	}{
		{"migrated with both versions", "session_v2", "1.19.6", "matching", "2.5.1 --standalone", nil},
		{"migrated with V1 only", "session_v2", "1.19.6", "", "", nil},
		{"migrated with V2 using another database", "session_v2", "1.19.6", "different", "", nil},
		{"V1 profile with both versions", "session", "1.19.6", "matching", "1.19.6 --model ollama/local-model", nil},
		{"V2 first keeps its alternate profile", "session_v2", "2.5.1", "different", "2.5.1 --standalone", nil},
		{"unknown version keeps the original CLI", "session_v2", "dev", "matching", "dev", nil},
		{"migrated profile keeps V1 help", "session_v2", "1.19.6", "", "1.19.6 --help", []string{"--help"}},
		{"migrated profile keeps V1 attach", "session_v2", "1.19.6", "", "1.19.6 --pure attach http://localhost:4096", []string{"--pure", "attach", "http://localhost:4096"}},
		{"migrated profile keeps V1 attached run", "session_v2", "1.19.6", "", "1.19.6 --pure run --attach=http://localhost:4096 status", []string{"--pure", "run", "--attach=http://localhost:4096", "status"}},
		{"migrated profile keeps V1 completions", "session_v2", "1.19.6", "", "1.19.6 completion", []string{"completion"}},
		{"migrated profile keeps V1 debug paths", "session_v2", "1.19.6", "", "1.19.6 debug paths", []string{"debug", "paths"}},
		{"migrated profile reads debug config with V2", "session_v2", "1.19.6", "matching", "2.5.1 --standalone debug config", []string{"debug", "config"}},
		{"migrated profile lists models with V2", "session_v2", "1.19.6", "matching", "2.5.1 --standalone models", []string{"models"}},
		{"migrated profile guards local resume", "session_v2", "1.19.6", "", "", []string{"--session", "local-session"}},
		{"migrated profile guards local run with an option in the prompt", "session_v2", "1.19.6", "", "", []string{"run", "--", "--attach=http://localhost:4096"}},
		{"migrated profile resumes with a private V2 server", "session_v2", "1.19.6", "matching", "2.5.1 --standalone --session local-session", []string{"--session", "local-session"}},
		{"migrated profile lists sessions with a private V2 server", "session_v2", "1.19.6", "matching", "2.5.1 --standalone session list", []string{"session", "list"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			setTestHome(t, home)
			t.Setenv("XDG_DATA_HOME", filepath.Join(home, "custom", "data"))
			const dbName = "sessions ?#.db "
			t.Setenv("OPENCODE_DB", dbName)
			dbPath := filepath.Join(home, "custom", "data", "opencode", dbName)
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
					"debug) case \"$2 $3\" in\n" +
					"'paths db') printf '%s\\n' \"$OPENCODE_TEST_DATABASE\" ;;\n" +
					"'config --standalone') [ \"$OPENCODE_DB\" = :memory: ] || exit 1; echo '[]' ;;\n" +
					"'paths ') echo " + version + " \"$@\" > \"$OPENCODE_TEST_MARKER\" ;;\n" +
					"esac ;;\n" +
					"*) [ \"$OPENCODE_DB\" = '" + dbName + "' ] || exit 1; echo " + version + " \"$@\" > \"$OPENCODE_TEST_MARKER\" ;;\n" +
					"esac\n"
				if err := os.WriteFile(filepath.Join(dir, "opencode"), []byte(script), 0o755); err != nil {
					t.Fatal(err)
				}
			}
			writeCLI(primaryDir, tc.primaryVersion)
			if tc.alternative != "" {
				reportedDB := dbPath
				if tc.alternative == "different" {
					reportedDB = filepath.Join(home, "other.db")
				}
				t.Setenv("OPENCODE_TEST_DATABASE", reportedDB)
				writeCLI(v2Dir, "2.5.1")
			}

			if err := SaveIntegration("opencode", []string{"local-model"}); err != nil {
				t.Fatal(err)
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/show":
					fmt.Fprint(w, `{"capabilities":["completion"],"details":{"format":"gguf"}}`)
				case "/api/tags":
					fmt.Fprint(w, `{"models":[{"name":"local-model"}]}`)
				case "/api/experimental/model-recommendations":
					fmt.Fprint(w, `{"recommendations":[]}`)
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			t.Setenv("OLLAMA_HOST", srv.URL)

			oldLoad := openCodeLoadedContextLength
			openCodeLoadedContextLength = func(string) (int, error) { return 8192, nil }
			t.Cleanup(func() { openCodeLoadedContextLength = oldLoad })

			err = LaunchIntegration(context.Background(), IntegrationLaunchRequest{Name: "opencode", ExtraArgs: tc.args})
			if tc.want == "" {
				if err == nil || !strings.Contains(err.Error(), "V2 database") || !strings.Contains(err.Error(), "XDG_DATA_HOME") {
					t.Fatalf("expected V2 profile recovery message, got %v", err)
				}
				if _, err := os.Stat(marker); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("expected no CLI to start, marker stat error: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(marker)
			if err != nil || strings.TrimSpace(string(data)) != tc.want {
				t.Fatalf("launch marker = %q, %v, want %q", data, err, tc.want)
			}
		})
	}
}
