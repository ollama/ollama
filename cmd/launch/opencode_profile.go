package launch

import (
	"context"
	"database/sql"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"golang.org/x/mod/semver"
)

type openCodeProfileBinary struct {
	path, version string
}

func selectOpenCodeProfileBinary(ctx context.Context, args []string) (openCodeProfileBinary, error) {
	if !openCodeUsesLocalProfile(args) {
		return openCodeProfileBinary{}, nil
	}
	dbPath := openCodeDatabasePath()
	info, err := os.Stat(dbPath)
	if err != nil || !info.Mode().IsRegular() || !openCodeHasV2Schema(ctx, dbPath) {
		return openCodeProfileBinary{}, nil
	}
	canonicalDB, err := filepath.EvalSymlinks(dbPath)
	if err != nil {
		return openCodeProfileBinary{}, nil
	}

	// Bound all probes together, including when several PATH entries contain OpenCode.
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	primary, _ := findOpenCode()
	if primary != "" && semver.Major(openCodeVersionContext(ctx, primary)) != "v1" {
		// The V1 database path above is only for a V1 replacement. Other
		// CLIs and unversioned wrappers may use their own profiles.
		return openCodeProfileBinary{}, nil
	}
	seen := map[string]bool{primary: true}
	for _, candidate := range openCodeAlternativePaths() {
		path, err := exec.LookPath(candidate)
		if err != nil || seen[path] {
			continue
		}
		seen[path] = true
		version := openCodeVersionContext(ctx, path)
		if semver.Major(version) != "v2" {
			continue
		}
		// Release channels and wrappers can select a different database.
		data, err := openCodeProbe(ctx, path, "debug", "paths", "db")
		if err != nil {
			continue
		}
		reportedPath := strings.TrimSuffix(string(data), "\n")
		if openCodeGOOS == "windows" {
			reportedPath = strings.TrimSuffix(reportedPath, "\r")
		}
		reported, err := filepath.Abs(reportedPath)
		if err != nil {
			continue
		}
		reported, err = filepath.EvalSymlinks(reported)
		if err == nil && reported == canonicalDB {
			return openCodeProfileBinary{path: path, version: version}, nil
		}
	}
	return openCodeProfileBinary{}, fmt.Errorf("this OpenCode profile uses a V2 database. Use a compatible OpenCode V2 CLI with this profile, or set XDG_DATA_HOME to a separate directory for V1 (unset OPENCODE_DB if set)")
}

// Preserve the user's CLI for commands that do not use the local session
// database and commands that manage the CLI itself.
func openCodeUsesLocalProfile(args []string) bool {
	var command, subcommand string
	for i := 0; i < len(args); i++ {
		if args[i] == "--" {
			break
		}
		option, value, assigned := strings.Cut(args[i], "=")
		switch option {
		case "--attach", "--server", "--completions", "--wizard":
			return false
		case "-h", "--help", "-v", "--version":
			if !assigned || value == "true" {
				return false
			}
		case "--standalone":
			if assigned && value == "false" {
				return false
			}
		case "--log-level", "-m", "--model", "-s", "--session", "--prompt",
			"--agent", "--port", "--hostname", "--mdns-domain", "--cors", "--replay-limit":
			if !assigned && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
			}
		default:
			if !strings.HasPrefix(option, "-") {
				if command == "" {
					command = args[i]
				} else if subcommand == "" {
					subcommand = args[i]
				}
			}
		}
	}
	switch command {
	case "attach", "completion", "service", "uninstall", "update", "upgrade":
		return false
	case "debug":
		return subcommand != "paths"
	default:
		return true
	}
}

func openCodeAlternativePaths() []string {
	var paths []string
	for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
		if filepath.IsAbs(dir) {
			paths = append(paths, filepath.Join(dir, "opencode"))
		}
	}
	return append(paths, openCodeInstallerPath())
}

func openCodeDatabasePath() string {
	name := os.Getenv("OPENCODE_DB")
	if name == ":memory:" {
		return ""
	}
	if filepath.IsAbs(name) {
		return name
	}
	if name == "" {
		name = "opencode.db"
	}
	data := os.Getenv("XDG_DATA_HOME")
	if data == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		data = filepath.Join(home, ".local", "share")
	}
	path, err := filepath.Abs(filepath.Join(data, "opencode", name))
	if err != nil {
		return ""
	}
	return path
}

func openCodeHasV2Schema(ctx context.Context, path string) bool {
	if !filepath.IsAbs(path) {
		return false
	}
	path = filepath.ToSlash(path)
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	dsn := url.URL{Scheme: "file", Path: path, RawQuery: "mode=ro&_busy_timeout=250"}
	db, err := sql.Open("sqlite3", dsn.String())
	if err != nil {
		return false
	}
	defer db.Close()
	var migrated bool
	err = db.QueryRowContext(ctx, `SELECT
		EXISTS (SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'session_v2')
		AND NOT EXISTS (SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'session')`).Scan(&migrated)
	return err == nil && migrated
}
