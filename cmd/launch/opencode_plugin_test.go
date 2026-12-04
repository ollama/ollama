package launch

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/spf13/cobra"
)

func TestLaunchCmdOpenCode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
	setTestHome(t, t.TempDir())
	bin := t.TempDir()
	t.Setenv("PATH", bin)
	t.Setenv("OLLAMA_HOST", "")
	t.Setenv(openCodeStartupEnv, "")
	t.Setenv(openCodeDefaultEnv, "")
	t.Setenv("OPENCODE_CONFIG_CONTENT", "")
	executable := `#!/bin/sh
printf '%s\n' "$*" >> "$OLLAMA_OPENCODE_TEST_CALLS"
if [ "$1" = "serve" ]; then
  printf '%s\n' '{"url":"http://127.0.0.1:51020"}'
  read unused
  exit 0
fi
if [ "$1" = "--server" ]; then
  temporary=1
  shift 2
fi
if [ "$1" = "--version" ]; then
  printf '%s\n' "$OLLAMA_OPENCODE_TEST_VERSION"
  exit 0
fi
if [ "$1" = "service" ]; then
  [ "$2" = "get" ] || exit 1
  printf '%s\n' '{"port":49375}'
  exit 0
fi
if [ "$1 $2" = "debug config" ]; then
  printf '%s\n' "${OLLAMA_OPENCODE_TEST_CONFIG:-[]}"
  exit 0
fi
if [ "$1" = "plugin" ]; then
  [ "$2" = "list" ] || exit 1
  printf '%s\n' 'ollama.integration  0.1.1  test-installed-plugin'
  exit 0
fi
if [ "$1" = "api" ]; then
  case "$2 $3" in
    GET\ /api/config\?*) printf '%s\n' "${OLLAMA_OPENCODE_TEST_CONFIG:-[]}" ;;
    POST\ /api/rpc/ollama.setup/defaultModel\?*)
      if [ -n "$OLLAMA_OPENCODE_TEST_PREFERRED" ]; then
        printf '%s\n' "$OLLAMA_OPENCODE_TEST_PREFERRED"
      else
        printf '%s\n' '{"output":{"state":"missing"}}'
      fi
      ;;
    GET\ /api/model\?*)
      printf '{"location":{"directory":"%s"},"data":[{"providerID":"ollama","id":"example-model:latest","enabled":true}]}\n' "$(pwd -P)"
      ;;
    session.create\ --data)
      printf '{"data":{"id":"ses_example","location":{"directory":"%s"},"model":{"providerID":"ollama","id":"example-model:latest"}}}\n' "$(pwd -P)"
      ;;
    *) exit 2 ;;
  esac
  exit 0
fi
if [ "$1" = "models" ]; then
  if [ -f "$OLLAMA_OPENCODE_TEST_OUTPUT.pulled" ] && { [ -n "$temporary" ] || [ -z "$OLLAMA_OPENCODE_TEST_STALE" ]; }; then
    printf '%s\n' 'ollama/example-model:cloud'
  fi
  exit 0
fi
[ -z "$OPENCODE_CONFIG_CONTENT" ] || exit 3
if [ -n "$OLLAMA_OPENCODE_READY" ]; then
  case "$OLLAMA_OPENCODE_TEST_PLUGIN" in
    server-failed)
      printf server-failed > "$OLLAMA_OPENCODE_READY"
      exec /bin/sleep 30
      exit 0
      ;;
    tui-failed) exit 2 ;;
  esac
  if [ -z "$OLLAMA_OPENCODE_STARTUP$OLLAMA_OPENCODE_SELECT_DEFAULT" ]; then
    printf ready > "$OLLAMA_OPENCODE_READY"
    exec /bin/sleep 30
    exit 0
  fi
fi
printf '%s' "$OLLAMA_OPENCODE_STARTUP" > "$OLLAMA_OPENCODE_TEST_OUTPUT"
printf '%s' "$OLLAMA_OPENCODE_SELECT_DEFAULT" > "$OLLAMA_OPENCODE_TEST_OUTPUT.default"
printf '%s\n' "$@" > "$OLLAMA_OPENCODE_TEST_OUTPUT.args"
if [ -n "$OLLAMA_OPENCODE_READY" ]; then printf ready > "$OLLAMA_OPENCODE_READY"; fi
`
	if err := os.WriteFile(filepath.Join(bin, "opencode"), []byte(executable), 0o755); err != nil {
		t.Fatal(err)
	}
	offline := errors.New("Ollama is offline")
	const installedModel = `{"output":{"state":"installed","model":"example-model:latest"}}`
	for _, tc := range []struct {
		name, version, payload, wantArgs, wantErr                   string
		selectDefault, preferredModel, savedProvider, projectConfig string
		args                                                        []string
		heartbeatErr                                                error
		setupOnly, headless                                         bool
		unpulled, mismatchedHost                                    bool
		staleCatalog                                                bool
		skipSetup                                                   bool
		pluginState                                                 string
	}{
		{name: "plain without a local model", selectDefault: "1"},
		{name: "fresh profile opens a preselected session", preferredModel: installedModel, selectDefault: "1", wantArgs: "--session\nses_example"},
		{name: "saved Ollama choice skips preselection", preferredModel: installedModel, savedProvider: "ollama", selectDefault: "1"},
		{name: "saved choice from another provider skips preselection", preferredModel: installedModel, savedProvider: "opencode", selectDefault: "1"},
		{name: "project model skips preselection", preferredModel: installedModel, projectConfig: `[{"type":"document","info":{"model":"opencode/example"}}]`, selectDefault: "1"},
		{name: "selected model", preferredModel: installedModel, savedProvider: "opencode", args: []string{"--model", "example-model"}, payload: `{"model":"example-model:latest"}`},
		{name: "selected cloud model", args: []string{"--model", "example-model:cloud"}, payload: `{"model":"example-model:cloud","checkModelAccess":true}`},
		{name: "auto approve", args: []string{"--yes", "--model", "example-model"}, payload: `{"model":"example-model:latest","autoApprove":true}`},
		{name: "resume", args: []string{"--", "--continue"}, wantArgs: "--continue"},
		{name: "headless with model", args: []string{"--yes", "--model", "example-model", "--", "run", "hello"}, wantArgs: "run\n--model\nollama/example-model:latest\nhello", headless: true},
		{name: "headless with unpulled cloud model", args: []string{"--model", "example-model:cloud", "--", "run", "hello"}, wantArgs: "run\n--model\nollama/example-model:cloud\nhello", headless: true, unpulled: true},
		{name: "headless cloud run with stale model catalog", args: []string{"--model", "example-model:cloud", "--", "run", "hello"}, wantArgs: "run\n--model\nollama/example-model:cloud\nhello", headless: true, unpulled: true, staleCatalog: true},
		{name: "cloud run help skips setup", args: []string{"--model", "example-model:cloud", "--", "run", "--help"}, wantArgs: "run\n--help", headless: true, mismatchedHost: true, skipSetup: true},
		{name: "worktree cannot bypass Ollama host check", args: []string{"--", "run", "--worktree=smoke", "hello"}, mismatchedHost: true, skipSetup: true, wantErr: "cannot verify OLLAMA_HOST for OpenCode run --worktree"},
		{name: "worktree after global flags", args: []string{"--", "--standalone", "run", "--worktree", "hello"}, mismatchedHost: true, skipSetup: true, wantErr: "cannot verify OLLAMA_HOST for OpenCode run --worktree"},
		{name: "cloud run with short worktree flag", args: []string{"--model", "example-model:cloud", "--", "run", "-w", "hello"}, skipSetup: true, wantErr: "cannot verify OLLAMA_HOST for OpenCode run --worktree"},
		{name: "mismatched Ollama host", mismatchedHost: true, wantErr: "providers.ollama.settings.baseURL"},
		{name: "configure only", args: []string{"--config"}, setupOnly: true},
		{name: "configure only with a failed plugin", args: []string{"--config"}, setupOnly: true, pluginState: "server-failed", wantErr: "Ollama plugin did not load"},
		{name: "plain launch with a failed plugin", pluginState: "server-failed", wantErr: "Ollama plugin did not load"},
		{name: "configure only with a failed TUI", args: []string{"--config"}, setupOnly: true, pluginState: "tui-failed", wantErr: "Ollama TUI plugin did not load"},
		{name: "plain launch with a failed TUI", pluginState: "tui-failed", wantErr: "Ollama TUI plugin did not load"},
		{name: "configure with model", args: []string{"--config", "--model", "example-model"}, wantErr: "--config installs"},
		{name: "older V2 version", version: "2.4.0", wantErr: "requires OpenCode 2.4.1 or newer in the 2.x series (found 2.4.0). Run `opencode upgrade` and try again"},
		{name: "offline", heartbeatErr: offline},
		{name: "selected model offline", args: []string{"--model", "example-model"}, heartbeatErr: offline},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withInteractiveSession(t, !tc.headless)
			dir := t.TempDir()
			t.Setenv("XDG_STATE_HOME", dir)
			if tc.savedProvider != "" {
				state := filepath.Join(dir, "opencode")
				if err := os.Mkdir(state, 0o700); err != nil {
					t.Fatal(err)
				}
				saved := fmt.Sprintf(`{"recent":[{"providerID":%q,"modelID":"example"}]}`, tc.savedProvider)
				if err := os.WriteFile(filepath.Join(state, "model.json"), []byte(saved), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			if tc.preferredModel != "" {
				t.Setenv("OLLAMA_OPENCODE_TEST_PREFERRED", tc.preferredModel)
			}
			if tc.projectConfig != "" {
				t.Setenv("OLLAMA_OPENCODE_TEST_CONFIG", tc.projectConfig)
			}
			t.Setenv("OLLAMA_OPENCODE_TEST_PLUGIN", tc.pluginState)
			output := filepath.Join(dir, "startup")
			calls := filepath.Join(dir, "calls")
			t.Setenv("OLLAMA_OPENCODE_TEST_OUTPUT", output)
			t.Setenv("OLLAMA_OPENCODE_TEST_CALLS", calls)
			if tc.staleCatalog {
				t.Setenv("OLLAMA_OPENCODE_TEST_STALE", "1")
			}
			if tc.mismatchedHost {
				t.Setenv("OLLAMA_HOST", "http://127.0.0.1:11435")
			}
			if tc.unpulled {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch r.URL.Path {
					case "/api/tags":
						w.Write([]byte(`{"models":[]}`))
					case "/api/pull":
						if err := os.WriteFile(output+".pulled", nil, 0o600); err != nil {
							t.Error(err)
							http.Error(w, err.Error(), http.StatusInternalServerError)
							return
						}
						w.Write([]byte("{\"status\":\"success\"}\n"))
					default:
						http.NotFound(w, r)
					}
				}))
				t.Cleanup(server.Close)
				t.Setenv("OLLAMA_HOST", server.URL)
				t.Setenv("OLLAMA_OPENCODE_TEST_CONFIG", `[{"info":{"providers":{"ollama":{"settings":{"baseURL":"`+server.URL+`/v1"}}}}}]`)
			}
			version := tc.version
			if version == "" {
				version = "2.4.1"
			}
			t.Setenv("OLLAMA_OPENCODE_TEST_VERSION", version)
			checked := false
			cmd := LaunchCmd(func(*cobra.Command, []string) error {
				checked = true
				return tc.heartbeatErr
			}, nil)
			cmd.SetArgs(append([]string{"opencode"}, tc.args...))
			err := cmd.Execute()
			if !checked {
				t.Fatal("launcher skipped the Ollama server check")
			}
			if tc.heartbeatErr != nil {
				if !errors.Is(err, tc.heartbeatErr) {
					t.Fatalf("launch error = %v, want %v", err, tc.heartbeatErr)
				}
				if _, err := os.Stat(calls); !os.IsNotExist(err) {
					t.Fatalf("launcher invoked OpenCode after the server check failed: %v", err)
				}
				return
			}
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("launch error = %v, want %q", err, tc.wantErr)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			if tc.skipSetup {
				data, err := os.ReadFile(calls)
				want := "--version\n"
				if tc.wantErr == "" {
					want += "run --help\n"
				}
				if err != nil || string(data) != want {
					t.Fatalf("OpenCode calls = %q, %v, want %q", data, err, want)
				}
			}
			payload, err := os.ReadFile(output)
			if tc.setupOnly || tc.wantErr != "" {
				if !os.IsNotExist(err) {
					t.Fatalf("OpenCode started unexpectedly: %v", err)
				}
				if tc.setupOnly {
					if data, err := os.ReadFile(calls); err != nil || !strings.Contains(string(data), "plugin list") {
						t.Fatalf("setup did not check for the OpenCode plugin: %q, %v", data, err)
					}
				}
				return
			}
			if err != nil || string(payload) != tc.payload {
				t.Fatalf("OpenCode startup payload = %q, %v, want %q", payload, err, tc.payload)
			}
			if hint, err := os.ReadFile(output + ".default"); err != nil || string(hint) != tc.selectDefault {
				t.Fatalf("OpenCode default model hint = %q, %v, want %q", hint, err, tc.selectDefault)
			}
			if args, err := os.ReadFile(output + ".args"); err != nil || strings.TrimSpace(string(args)) != tc.wantArgs {
				t.Fatalf("OpenCode arguments = %q, %v, want %q", args, err, tc.wantArgs)
			}
			if tc.unpulled {
				if _, err := os.Stat(output + ".pulled"); err != nil {
					t.Fatalf("missing cloud pull: %v", err)
				}
				want := "models\nrun --model ollama/example-model:cloud hello\n"
				if tc.staleCatalog {
					want = "models\nservice get\nserve --stdio --hostname 127.0.0.1 --port 0\n--server http://127.0.0.1:51020 debug config\n--server http://127.0.0.1:51020 models\n--server http://127.0.0.1:51020 run --model ollama/example-model:cloud hello\n"
				}
				if data, err := os.ReadFile(calls); err != nil || !strings.Contains(string(data), want) {
					t.Fatalf("launcher did not check model readiness before run: %q, %v", data, err)
				}
			}
		})
	}
}

func TestOpenCodeRunFlags(t *testing.T) {
	for _, tc := range []struct {
		name           string
		args           []string
		help, worktree bool
	}{
		{name: "grouped worktree alias", args: []string{"run", "-cw"}, worktree: true},
		{name: "short alias with a name", args: []string{"run", "-w=shadow"}, worktree: true},
		{name: "help with worktree", args: []string{"run", "-wh"}, help: true, worktree: true},
		{name: "literal prompt flags", args: []string{"run", "--", "--help", "--worktree"}},
		{name: "other command", args: []string{"debug", "--help", "--worktree"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			help, worktree := openCodeRunFlags(tc.args)
			if help != tc.help || worktree != tc.worktree {
				t.Fatalf("help, worktree = %v, %v, want %v, %v", help, worktree, tc.help, tc.worktree)
			}
		})
	}
}

func TestEnsureOpenCodePlugin(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
	t.Setenv("OLLAMA_HOST", "")
	bin := filepath.Join(t.TempDir(), "opencode")
	executable := `#!/bin/sh
case "$1 $2" in
  'plugin list') printf '%s\n' "$OLLAMA_OPENCODE_TEST_LIST" ;;
  'debug config')
    if [ -f "$OLLAMA_OPENCODE_TEST_REMOVED.refreshed" ]; then
      printf '%s\n' "$OLLAMA_OPENCODE_TEST_REMAINING"
    else
      printf '%s\n' "$OLLAMA_OPENCODE_TEST_CONFIG"
      if [ -f "$OLLAMA_OPENCODE_TEST_REMOVED" ]; then : > "$OLLAMA_OPENCODE_TEST_REMOVED.refreshed"; fi
    fi
    ;;
  'plugin remove') printf '%s\n' "$3" >> "$OLLAMA_OPENCODE_TEST_REMOVED" ;;
  'plugin update') printf '%s' "$3" > "$OLLAMA_OPENCODE_TEST_UPDATED" ;;
  'plugin add')
    printf '%s' "$3" > "$OLLAMA_OPENCODE_TEST_OUTPUT"
    exit "$OLLAMA_OPENCODE_TEST_ADD_STATUS"
    ;;
  *) exit 2 ;;
esac
`
	if err := os.WriteFile(bin, []byte(executable), 0o755); err != nil {
		t.Fatal(err)
	}

	document := func(plugins string) string {
		return `[{"type":"document","info":{"plugins":[` + plugins + `]}}]`
	}
	prototype := "github:hoyyeva/opencode-ollama#main"
	keepOfficial := document(`"` + openCodePluginSource + `","some-other-plugin"`)
	both := document(`"` + prototype + `","` + openCodePluginSource + `","some-other-plugin"`)
	for _, tc := range []struct {
		name, listing, addStatus, configured, remaining, wantRemove string
		wantAdd, wantErr, wantUpdate                                bool
	}{
		{name: "installs missing package", listing: "ollama.integration.extra  1  another-package", addStatus: "0", wantAdd: true},
		{name: "reuses installed package", listing: "ollama.integration  0.1.0  " + openCodePluginSource},
		{name: "reuses resolved package on startup", listing: "-  1234567  " + openCodePluginSource},
		{name: "updates the cached pre-readiness package", listing: "ollama.integration  07c3ea0  " + openCodePluginSource, wantUpdate: true},
		{name: "reuses local package", listing: "ollama.integration  local  /config/plugins/ollama.integration"},
		{name: "surfaces install failure", listing: "No plugins found", addStatus: "1", wantAdd: true, wantErr: true},
		{
			name: "reuses configured official source before loading", listing: "No plugins found",
			configured: document(`"github:ollama/opencode-ollama#release"`),
		},
		{
			name: "reuses the configured prototype before loading", listing: "No plugins found",
			configured: document(`{"package":"` + prototype + `","options":{"example":true}}`),
		},
		{
			name: "keeps official and removes the prototype", listing: "No plugins found",
			configured: both, remaining: keepOfficial, wantRemove: prototype,
		},
		{
			name: "reports duplicates outside the global profile", listing: "No plugins found",
			configured: both, remaining: both, wantRemove: prototype, wantErr: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			output := filepath.Join(t.TempDir(), "install-argument")
			removed := filepath.Join(t.TempDir(), "removed-source")
			updated := filepath.Join(t.TempDir(), "updated-source")
			t.Setenv("OLLAMA_OPENCODE_TEST_LIST", tc.listing)
			t.Setenv("OLLAMA_OPENCODE_TEST_OUTPUT", output)
			t.Setenv("OLLAMA_OPENCODE_TEST_ADD_STATUS", tc.addStatus)
			t.Setenv("OLLAMA_OPENCODE_TEST_REMOVED", removed)
			t.Setenv("OLLAMA_OPENCODE_TEST_UPDATED", updated)
			t.Setenv("OLLAMA_OPENCODE_TEST_REMAINING", tc.remaining)
			configured := tc.configured
			if configured == "" {
				configured = "[]"
			}
			t.Setenv("OLLAMA_OPENCODE_TEST_CONFIG", configured)

			if err := ensureOpenCodePlugin(context.Background(), &openCodeCommands{path: bin}, 0, false); (err != nil) != tc.wantErr {
				t.Fatalf("ensure plugin returned %v", err)
			}
			argument, err := os.ReadFile(output)
			if tc.wantAdd {
				if err != nil || string(argument) != openCodePluginSource {
					t.Fatalf("installed source = %q, %v, want %q", argument, err, openCodePluginSource)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("plugin add was called despite the installed plugin: %v", err)
			}
			target, err := os.ReadFile(removed)
			if tc.wantRemove != "" {
				if err != nil || strings.TrimSpace(string(target)) != tc.wantRemove {
					t.Fatalf("removed plugin = %q, %v, want %q", target, err, tc.wantRemove)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("removed a plugin unexpectedly: %q, %v", target, err)
			}
			target, err = os.ReadFile(updated)
			if tc.wantUpdate {
				if err != nil || string(target) != openCodePluginSource {
					t.Fatalf("updated plugin = %q, %v, want %s", target, err, openCodePluginSource)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("plugin update was called for a current plugin: %v", err)
			}
		})
	}
}

func TestEnsureOpenCodePluginPortConflict(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
	t.Setenv("OLLAMA_HOST", "")
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	occupiedPort := listener.Addr().(*net.TCPAddr).Port

	bin := filepath.Join(t.TempDir(), "opencode")
	program := `#!/bin/sh
if [ "$1" = "serve" ]; then
  if [ -n "$TEST_OPENCODE_EXPECT_SETTINGS" ]; then
    [ "$TEST_OPENCODE_SAVED_SETTING" = "from service" ] || exit 3
    [ "$XDG_STATE_HOME" = "/launcher-state" ] || exit 4
    [ -n "$OPENCODE_PASSWORD" ] && [ "$OPENCODE_PASSWORD" != "saved-password" ] || exit 5
    [ "$*" = 'serve --stdio --hostname 127.0.0.1 --port 0 --cors http://127.0.0.1:51021' ] || exit 6
  fi
  printf '%s\n' '{"url":"http://127.0.0.1:51020"}'
  read unused
  exit 0
fi
if [ "$1" = "--server" ]; then
  printf '%s\n' "$2" >> "$TEST_OPENCODE_TEMPORARY"
  : "${OPENCODE_PASSWORD:?temporary server must be authenticated}"
  temporary=1
  shift 2
fi
case "$1 $2" in
  'plugin list')
    if [ -n "$temporary" ]; then
      if [ -z "$TEST_OPENCODE_RETRY_ERROR" ]; then
        echo 'No plugins found'
        exit 0
      fi
      echo "$TEST_OPENCODE_RETRY_ERROR" >&2
    elif [ -z "$TEST_OPENCODE_LIST_ERROR" ]; then
      echo 'ollama.integration  0.1.1  test-installed-plugin'
      exit 0
    else
      echo "$TEST_OPENCODE_LIST_ERROR" >&2
    fi
    exit 1
    ;;
  'plugin add') printf '%s' "$3" > "$TEST_OPENCODE_INSTALL" ;;
  'debug config') echo '[]' ;;
  'service get') printf '%s\n' "$TEST_OPENCODE_SERVICE_CONFIG" ;;
  'service status') echo "${TEST_OPENCODE_SERVICE_STATUS:-stopped}" ;;
  'service set'|'service unset') echo 'service port was changed' >> "$TEST_OPENCODE_PORT"; exit 2 ;;
  *) exit 2 ;;
esac
`
	if err := os.WriteFile(bin, []byte(program), 0o755); err != nil {
		t.Fatal(err)
	}

	conflict := "Error: Managed service port 49374 on 127.0.0.1 is already in use by PID 2123 (Code Helper)"
	for _, tc := range []struct {
		name, config, listError, retryError, wantError, serviceStatus string
		probeDefault, wantTemporary, savedSettings                    bool
	}{
		{name: "reported port conflict", listError: conflict, wantTemporary: true},
		{name: "skips an occupied default port", probeDefault: true, listError: "default port was attempted", wantTemporary: true},
		{
			name: "reuses saved environment and CORS", probeDefault: true, wantTemporary: true, savedSettings: true,
			config: `{"env":{"TEST_OPENCODE_SAVED_SETTING":"from service","XDG_STATE_HOME":"/saved-state","OPENCODE_PASSWORD":"saved-password"},"cors":["http://127.0.0.1:51021"]}`,
		},
		{name: "reuses registered service", probeDefault: true, serviceStatus: "http://127.0.0.1:49374"},
		{name: "configured port in use", probeDefault: true, config: `{"port":49374}`, listError: conflict, wantError: conflict},
		{name: "unrelated error", listError: "Error: plugin registry is unavailable", wantError: "plugin registry is unavailable"},
		{name: "retry failed", listError: conflict, retryError: "Error: service failed to start", wantError: "service failed to start", wantTemporary: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			temporaryFile := filepath.Join(dir, "temporary")
			portFile := filepath.Join(dir, "port")
			installFile := filepath.Join(dir, "install")
			t.Setenv("TEST_OPENCODE_TEMPORARY", temporaryFile)
			t.Setenv("TEST_OPENCODE_PORT", portFile)
			t.Setenv("TEST_OPENCODE_INSTALL", installFile)
			t.Setenv("TEST_OPENCODE_LIST_ERROR", tc.listError)
			t.Setenv("TEST_OPENCODE_RETRY_ERROR", tc.retryError)
			t.Setenv("TEST_OPENCODE_SERVICE_STATUS", tc.serviceStatus)
			t.Setenv("XDG_STATE_HOME", "/launcher-state")
			t.Setenv("TEST_OPENCODE_SAVED_SETTING", "from launcher")
			if tc.savedSettings {
				t.Setenv("TEST_OPENCODE_EXPECT_SETTINGS", "1")
			}
			config := tc.config
			if config == "" {
				config = "{}"
			}
			t.Setenv("TEST_OPENCODE_SERVICE_CONFIG", config)

			defaultPort := 0
			if tc.probeDefault {
				defaultPort = occupiedPort
			}
			oc := &openCodeCommands{path: bin}
			t.Cleanup(oc.closeTemporary)
			err := ensureOpenCodePlugin(context.Background(), oc, defaultPort, false)
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("ensure plugin returned %v, want %q", err, tc.wantError)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(portFile); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("OpenCode service port was changed: %v", err)
			}
			if _, err := os.Stat(temporaryFile); (err == nil) != tc.wantTemporary {
				t.Fatalf("temporary server connection written = %v, want %v", err == nil, tc.wantTemporary)
			}
			installed, err := os.ReadFile(installFile)
			if tc.wantTemporary && tc.wantError == "" {
				if err != nil || string(installed) != openCodePluginSource {
					t.Fatalf("installed source = %q, %v, want %q", installed, err, openCodePluginSource)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("unexpected plugin install: %q, %v", installed, err)
			}
		})
	}
}
