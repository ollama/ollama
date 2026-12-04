package launch

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/spf13/cobra"
	"github.com/stretchr/testify/require"
)

const openCodeTestTemporaryService = `
if [ "$1" = "serve" ]; then
  if [ "$TEST_OPENCODE_EXPECT_SETTINGS" = true ]; then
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
  : "${OPENCODE_PASSWORD:?temporary server must be authenticated}"
  printf '%s\n' "$2" >> "$log/temporary"
  temporary=1
  shift 2
fi
`

func TestLaunchCmdOpenCode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
	setTestHome(t, t.TempDir())
	bin := filepath.Join(t.TempDir(), "opencode")
	t.Setenv("PATH", filepath.Dir(bin))
	t.Setenv("OLLAMA_HOST", "")
	t.Setenv(openCodeStartupEnv, "")
	t.Setenv(openCodeDefaultEnv, "")
	t.Setenv("OPENCODE_CONFIG_CONTENT", "")
	t.Setenv("TEST_OPENCODE_EXPECT_SETTINGS", "false")
	executable := `#!/bin/sh
log="$OLLAMA_OPENCODE_TEST_DIR"
printf '%s\n' "$*" >> "$log/calls"
` + openCodeTestTemporaryService + `
case "$1 $2 $3" in
  '--version  ') printf '%s\n' "$OLLAMA_OPENCODE_TEST_VERSION" ;;
  'service get ') printf '%s\n' '{"port":49375}' ;;
  'plugin list ') printf '%s\n' 'ollama.integration  0.1.1  test-installed-plugin' ;;
  'debug config '|'api GET /api/config?'*) printf '%s\n' "$OLLAMA_OPENCODE_TEST_CONFIG" ;;
  'api POST /api/rpc/ollama.setup/defaultModel?'*) printf '%s\n' "$OLLAMA_OPENCODE_TEST_PREFERRED" ;;
  'api GET /api/model?'*)
    printf '{"location":{"directory":"%s"},"data":[{"providerID":"ollama","id":"example-model:latest","enabled":true}]}\n' "$(pwd -P)" ;;
  'api session.create --data')
    printf '{"data":{"id":"ses_example","location":{"directory":"%s"},"model":{"providerID":"ollama","id":"example-model:latest"}}}\n' "$(pwd -P)" ;;
  'models  ')
    if [ -f "$log/pulled" ] && { [ -n "$temporary" ] || [ "$OLLAMA_OPENCODE_TEST_STALE" = false ]; }; then
      printf '%s\n' 'ollama/example-model:cloud'
    fi ;;
  *)
    [ -z "$OPENCODE_CONFIG_CONTENT" ] || exit 3
    if [ -n "$OLLAMA_OPENCODE_READY" ]; then
      case "$OLLAMA_OPENCODE_TEST_PLUGIN" in
        server-failed) printf server-failed > "$OLLAMA_OPENCODE_READY"; exec /bin/sleep 30 ;;
        tui-failed) exit 2 ;;
      esac
      printf ready > "$OLLAMA_OPENCODE_READY"
      [ -n "$OLLAMA_OPENCODE_STARTUP$OLLAMA_OPENCODE_SELECT_DEFAULT" ] || exec /bin/sleep 30
    fi
    printf '%s' "$OLLAMA_OPENCODE_STARTUP" > "$log/startup"
    printf '%s' "$OLLAMA_OPENCODE_SELECT_DEFAULT" > "$log/default"
    printf '%s\n' "$@" > "$log/args" ;;
esac
`
	require.NoError(t, os.WriteFile(bin, []byte(executable), 0o755))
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
		{name: "older V2 version", version: "2.4.0", wantErr: "opencode upgrade"},
		{name: "offline", heartbeatErr: offline},
		{name: "selected model offline", args: []string{"--model", "example-model"}, heartbeatErr: offline},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withInteractiveSession(t, !tc.headless)
			dir := t.TempDir()
			t.Setenv("XDG_STATE_HOME", dir)
			t.Setenv("OLLAMA_OPENCODE_TEST_DIR", dir)
			if tc.savedProvider != "" {
				state := filepath.Join(dir, "opencode")
				require.NoError(t, os.Mkdir(state, 0o700))
				saved := fmt.Sprintf(`{"recent":[{"providerID":%q,"modelID":"example"}]}`, tc.savedProvider)
				require.NoError(t, os.WriteFile(filepath.Join(state, "model.json"), []byte(saved), 0o600))
			}
			t.Setenv("OLLAMA_OPENCODE_TEST_PREFERRED", cmp.Or(tc.preferredModel, `{"output":{"state":"missing"}}`))
			t.Setenv("OLLAMA_OPENCODE_TEST_CONFIG", cmp.Or(tc.projectConfig, "[]"))
			t.Setenv("OLLAMA_OPENCODE_TEST_PLUGIN", tc.pluginState)
			t.Setenv("OLLAMA_OPENCODE_TEST_STALE", strconv.FormatBool(tc.staleCatalog))
			if tc.mismatchedHost {
				t.Setenv("OLLAMA_HOST", "http://127.0.0.1:11435")
			}
			if tc.unpulled {
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch r.URL.Path {
					case "/api/tags":
						w.Write([]byte(`{"models":[]}`))
					case "/api/pull":
						if err := os.WriteFile(filepath.Join(dir, "pulled"), nil, 0o600); err != nil {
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
			t.Setenv("OLLAMA_OPENCODE_TEST_VERSION", cmp.Or(tc.version, "2.4.1"))
			checked := false
			cmd := LaunchCmd(func(*cobra.Command, []string) error {
				checked = true
				return tc.heartbeatErr
			}, nil)
			cmd.SetArgs(append([]string{"opencode"}, tc.args...))
			err := cmd.Execute()
			require.True(t, checked, "launcher skipped the Ollama server check")
			if tc.heartbeatErr != nil {
				require.ErrorIs(t, err, tc.heartbeatErr)
				checkOpenCodeTestFile(t, dir, "calls", "")
				return
			}
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				if tc.version == "2.4.0" {
					require.ErrorContains(t, err, "2.4.1")
					require.ErrorContains(t, err, tc.version)
				}
			} else {
				require.NoError(t, err)
			}
			if tc.skipSetup {
				want := "--version\n"
				if tc.wantErr == "" {
					want += "run --help\n"
				}
				require.Equal(t, want, readOpenCodeTestFile(t, dir, "calls"))
			}
			if tc.setupOnly || tc.wantErr != "" {
				checkOpenCodeTestFile(t, dir, "startup", "")
				return
			}
			require.Equal(t, tc.payload, readOpenCodeTestFile(t, dir, "startup"))
			require.Equal(t, tc.selectDefault, readOpenCodeTestFile(t, dir, "default"))
			require.Equal(t, tc.wantArgs, strings.TrimSpace(readOpenCodeTestFile(t, dir, "args")))
			if tc.unpulled {
				require.FileExists(t, filepath.Join(dir, "pulled"))
				want := "models\nrun --model ollama/example-model:cloud hello\n"
				if tc.staleCatalog {
					want = "models\nservice get\nserve --stdio --hostname 127.0.0.1 --port 0\n--server http://127.0.0.1:51020 debug config\n--server http://127.0.0.1:51020 models\n--server http://127.0.0.1:51020 run --model ollama/example-model:cloud hello\n"
				}
				require.Contains(t, readOpenCodeTestFile(t, dir, "calls"), want)
			}
		})
	}
}

func readOpenCodeTestFile(t *testing.T, dir, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, name))
	require.NoError(t, err)
	return string(data)
}

func checkOpenCodeTestFile(t *testing.T, dir, name, want string) {
	t.Helper()
	if want == "" {
		_, err := os.Stat(filepath.Join(dir, name))
		require.ErrorIs(t, err, os.ErrNotExist, "%s should be absent", name)
		return
	}
	require.Equal(t, want, strings.TrimSuffix(readOpenCodeTestFile(t, dir, name), "\n"))
}

func TestOpenCodeArgs(t *testing.T) {
	for _, tc := range []struct {
		name           string
		args, connect  []string
		help, worktree bool
	}{
		{name: "grouped worktree alias", args: []string{"run", "-cw"}, worktree: true},
		{name: "short alias with a name", args: []string{"run", "-w=shadow"}, worktree: true},
		{name: "help with worktree", args: []string{"run", "-wh"}, help: true, worktree: true},
		{name: "literal prompt flags", args: []string{"run", "--", "--help", "--worktree"}},
		{name: "other command", args: []string{"debug", "--help", "--worktree"}},
		{name: "help after a missing server URL", args: []string{"run", "--server", "--help"}, connect: []string{"--server", "--help"}, help: true},
		{name: "connection and logging flags", args: []string{"--server", "http://localhost:49374", "--log-level=debug", "run", "--standalone", "-cw", "--", "--server=literal"}, connect: []string{"--server", "http://localhost:49374", "--standalone"}, worktree: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			help, worktree, connection := openCodeArgs(tc.args)
			require.Equal(t, tc.help, help)
			require.Equal(t, tc.worktree, worktree)
			require.Equal(t, tc.connect, connection)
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
log="$OLLAMA_OPENCODE_TEST_DIR"
case "$1 $2" in
  'plugin list') printf '%s\n' "$OLLAMA_OPENCODE_TEST_LIST" ;;
  'debug config')
    if [ -f "$log/refreshed" ]; then
      printf '%s\n' "$OLLAMA_OPENCODE_TEST_REMAINING"
    else
      printf '%s\n' "$OLLAMA_OPENCODE_TEST_CONFIG"
      if [ -f "$log/removed" ]; then : > "$log/refreshed"; fi
    fi
    ;;
  'plugin remove') printf '%s\n' "$3" >> "$log/removed" ;;
  'plugin update') printf '%s' "$3" > "$log/updated" ;;
  'plugin add')
    printf '%s' "$3" > "$log/installed"
    exit "${OLLAMA_OPENCODE_TEST_ADD_STATUS:-0}"
    ;;
  *) exit 2 ;;
esac
`
	require.NoError(t, os.WriteFile(bin, []byte(executable), 0o755))

	document := func(plugins string) string {
		return `[{"type":"document","info":{"plugins":[` + plugins + `]}}]`
	}
	prototype := "github:hoyyeva/opencode-ollama#main"
	keepOfficial := document(`"` + openCodePluginSource + `","some-other-plugin"`)
	both := document(`"` + prototype + `","` + openCodePluginSource + `","some-other-plugin"`)
	for _, tc := range []struct {
		name, listing, addStatus, configured, remaining string
		installed, removed, updated                     string
		wantErr                                         bool
	}{
		{name: "installs missing package", listing: "ollama.integration.extra  1  another-package", installed: openCodePluginSource},
		{name: "reuses installed package", listing: "ollama.integration  0.1.0  " + openCodePluginSource},
		{name: "reuses resolved package on startup", listing: "-  1234567  " + openCodePluginSource},
		{name: "updates the cached pre-readiness package", listing: "ollama.integration  07c3ea0  " + openCodePluginSource, updated: openCodePluginSource},
		{name: "reuses local package", listing: "ollama.integration  local  /config/plugins/ollama.integration"},
		{name: "surfaces install failure", listing: "No plugins found", addStatus: "1", installed: openCodePluginSource, wantErr: true},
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
			configured: both, remaining: keepOfficial, removed: prototype,
		},
		{
			name: "reports duplicates outside the global profile", listing: "No plugins found",
			configured: both, remaining: both, removed: prototype, wantErr: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("OLLAMA_OPENCODE_TEST_DIR", dir)
			t.Setenv("OLLAMA_OPENCODE_TEST_LIST", tc.listing)
			t.Setenv("OLLAMA_OPENCODE_TEST_ADD_STATUS", tc.addStatus)
			t.Setenv("OLLAMA_OPENCODE_TEST_REMAINING", tc.remaining)
			t.Setenv("OLLAMA_OPENCODE_TEST_CONFIG", cmp.Or(tc.configured, "[]"))

			err := ensureOpenCodePlugin(context.Background(), &openCodeCommands{path: bin}, 0, false)
			require.Equal(t, tc.wantErr, err != nil, "ensure plugin returned %v", err)
			checkOpenCodeTestFile(t, dir, "installed", tc.installed)
			checkOpenCodeTestFile(t, dir, "removed", tc.removed)
			checkOpenCodeTestFile(t, dir, "updated", tc.updated)
		})
	}
}

func TestEnsureOpenCodePluginPortConflict(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
	t.Setenv("OLLAMA_HOST", "")
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()
	occupiedPort := listener.Addr().(*net.TCPAddr).Port

	bin := filepath.Join(t.TempDir(), "opencode")
	program := `#!/bin/sh
log="$TEST_OPENCODE_DIR"
` + openCodeTestTemporaryService + `
case "$1 $2" in
  'plugin list')
    error="$TEST_OPENCODE_LIST_ERROR"
    listing='ollama.integration  0.1.1  test-installed-plugin'
    if [ -n "$temporary" ]; then
      error="$TEST_OPENCODE_RETRY_ERROR"
      listing='No plugins found'
    fi
    [ -z "$error" ] || { echo "$error" >&2; exit 1; }
    echo "$listing" ;;
  'plugin add') printf '%s' "$3" > "$log/install" ;;
  'debug config') echo '[]' ;;
  'service get') printf '%s\n' "$TEST_OPENCODE_SERVICE_CONFIG" ;;
  'service status') echo "${TEST_OPENCODE_SERVICE_STATUS:-stopped}" ;;
  'service set'|'service unset') : > "$log/port"; exit 2 ;;
  *) exit 2 ;;
esac
`
	require.NoError(t, os.WriteFile(bin, []byte(program), 0o755))

	conflict := "Error: Managed service port 49374 on 127.0.0.1 is already in use by PID 2123 (Code Helper)"
	for _, tc := range []struct {
		name, config, listError, retryError, wantError, serviceStatus string
		defaultPort                                                   int
		wantTemporary, savedSettings                                  bool
	}{
		{name: "reported port conflict", listError: conflict, wantTemporary: true},
		{name: "skips an occupied default port", defaultPort: occupiedPort, listError: "default port was attempted", wantTemporary: true},
		{
			name: "reuses saved environment and CORS", defaultPort: occupiedPort, wantTemporary: true, savedSettings: true,
			config: `{"env":{"TEST_OPENCODE_SAVED_SETTING":"from service","XDG_STATE_HOME":"/saved-state","OPENCODE_PASSWORD":"saved-password"},"cors":["http://127.0.0.1:51021"]}`,
		},
		{name: "reuses registered service", defaultPort: occupiedPort, serviceStatus: "http://127.0.0.1:49374"},
		{name: "configured port in use", defaultPort: occupiedPort, config: `{"port":49374}`, listError: conflict, wantError: conflict},
		{name: "unrelated error", listError: "Error: plugin registry is unavailable", wantError: "plugin registry is unavailable"},
		{name: "retry failed", listError: conflict, retryError: "Error: service failed to start", wantError: "service failed to start", wantTemporary: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("TEST_OPENCODE_DIR", dir)
			t.Setenv("TEST_OPENCODE_LIST_ERROR", tc.listError)
			t.Setenv("TEST_OPENCODE_RETRY_ERROR", tc.retryError)
			t.Setenv("TEST_OPENCODE_SERVICE_STATUS", tc.serviceStatus)
			t.Setenv("XDG_STATE_HOME", "/launcher-state")
			t.Setenv("TEST_OPENCODE_SAVED_SETTING", "from launcher")
			t.Setenv("TEST_OPENCODE_EXPECT_SETTINGS", strconv.FormatBool(tc.savedSettings))
			t.Setenv("TEST_OPENCODE_SERVICE_CONFIG", cmp.Or(tc.config, "{}"))

			oc := &openCodeCommands{path: bin}
			t.Cleanup(oc.closeTemporary)
			err := ensureOpenCodePlugin(context.Background(), oc, tc.defaultPort, false)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
			} else {
				require.NoError(t, err)
			}
			checkOpenCodeTestFile(t, dir, "port", "")
			_, err = os.Stat(filepath.Join(dir, "temporary"))
			require.Equal(t, tc.wantTemporary, err == nil, "temporary server connection: %v", err)
			var installed string
			if tc.wantTemporary && tc.wantError == "" {
				installed = openCodePluginSource
			}
			checkOpenCodeTestFile(t, dir, "install", installed)
		})
	}
}
