package launch

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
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
  echo '[]'
  exit 0
fi
if [ "$1" = "plugin" ]; then
  [ "$2" = "list" ] || exit 1
  printf '%s\n' 'ollama.integration  0.1.1  test-installed-plugin'
  exit 0
fi
[ -z "$OPENCODE_CONFIG_CONTENT" ] || exit 3
printf '%s' "$OLLAMA_OPENCODE_STARTUP" > "$OLLAMA_OPENCODE_TEST_OUTPUT"
printf '%s' "$OLLAMA_OPENCODE_SELECT_DEFAULT" > "$OLLAMA_OPENCODE_TEST_OUTPUT.default"
printf '%s\n' "$@" > "$OLLAMA_OPENCODE_TEST_OUTPUT.args"
`
	if err := os.WriteFile(filepath.Join(bin, "opencode"), []byte(executable), 0o755); err != nil {
		t.Fatal(err)
	}
	offline := errors.New("Ollama is offline")
	for _, tc := range []struct {
		name, version, payload, wantArgs, wantErr string
		selectDefault                             string
		args                                      []string
		heartbeatErr                              error
		setupOnly, headless                       bool
	}{
		{name: "plain", selectDefault: "1"},
		{name: "selected model", args: []string{"--model", "example-model"}, payload: `{"model":"example-model:latest"}`},
		{name: "selected cloud model", args: []string{"--model", "example-model:cloud"}, payload: `{"model":"example-model:cloud","checkModelAccess":true}`},
		{name: "auto approve", args: []string{"--yes", "--model", "example-model"}, payload: `{"model":"example-model:latest","autoApprove":true}`},
		{name: "resume", args: []string{"--", "--continue"}, wantArgs: "--continue"},
		{name: "headless with model", args: []string{"--yes", "--model", "example-model", "--", "run", "hello"}, wantArgs: "run\n--model\nollama/example-model:latest\nhello", headless: true},
		{name: "configure only", args: []string{"--config"}, setupOnly: true},
		{name: "configure with model", args: []string{"--config", "--model", "example-model"}, wantErr: "--config installs"},
		{name: "older V2 version", version: "2.4.0", wantErr: "requires OpenCode 2.4.1"},
		{name: "offline", heartbeatErr: offline},
		{name: "selected model offline", args: []string{"--model", "example-model"}, heartbeatErr: offline},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withInteractiveSession(t, !tc.headless)
			dir := t.TempDir()
			output := filepath.Join(dir, "startup")
			calls := filepath.Join(dir, "calls")
			t.Setenv("OLLAMA_OPENCODE_TEST_OUTPUT", output)
			t.Setenv("OLLAMA_OPENCODE_TEST_CALLS", calls)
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
		})
	}
}

func TestEnsureOpenCodePlugin(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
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
		wantAdd, wantErr                                            bool
	}{
		{name: "installs missing package", listing: "ollama.integration.extra  1  another-package", addStatus: "0", wantAdd: true},
		{name: "reuses installed package", listing: "ollama.integration  0.1.0  " + openCodePluginSource},
		{name: "reuses resolved package on startup", listing: "-  4012112  " + openCodePluginSource},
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
			t.Setenv("OLLAMA_OPENCODE_TEST_LIST", tc.listing)
			t.Setenv("OLLAMA_OPENCODE_TEST_OUTPUT", output)
			t.Setenv("OLLAMA_OPENCODE_TEST_ADD_STATUS", tc.addStatus)
			t.Setenv("OLLAMA_OPENCODE_TEST_REMOVED", removed)
			t.Setenv("OLLAMA_OPENCODE_TEST_REMAINING", tc.remaining)
			configured := tc.configured
			if configured == "" {
				configured = "[]"
			}
			t.Setenv("OLLAMA_OPENCODE_TEST_CONFIG", configured)

			if err := ensureOpenCodePlugin(context.Background(), bin, 0); (err != nil) != tc.wantErr {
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
		})
	}
}

func TestEnsureOpenCodePluginPortConflict(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell fake executable")
	}
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	occupiedPort := listener.Addr().(*net.TCPAddr).Port

	bin := filepath.Join(t.TempDir(), "opencode")
	program := `#!/bin/sh
case "$1 $2" in
  'plugin list')
    if [ -s "$TEST_OPENCODE_PORT" ]; then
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
  'service get')
	    if [ "$3" = port ]; then
	      if [ -s "$TEST_OPENCODE_PORT" ]; then /bin/cat "$TEST_OPENCODE_PORT"; fi
	    elif [ -s "$TEST_OPENCODE_PORT" ]; then
	      printf '{"port":%s}\n' "$(/bin/cat "$TEST_OPENCODE_PORT")"
	    else
	      echo '{}'
	    fi
    ;;
	  'service status') echo "${TEST_OPENCODE_SERVICE_STATUS:-stopped}" ;;
  'service set') printf '%s' "$4" > "$TEST_OPENCODE_PORT" ;;
  'service unset') /bin/rm -f "$TEST_OPENCODE_PORT" ;;
  *) exit 2 ;;
esac
`
	if err := os.WriteFile(bin, []byte(program), 0o755); err != nil {
		t.Fatal(err)
	}

	conflict := "Error: Managed service port 49374 on 127.0.0.1 is already in use by PID 2123 (Code Helper)"
	for _, tc := range []struct {
		name, configuredPort, listError, retryError, wantError, serviceStatus string
		probeDefault, wantReuse                                               bool
	}{
		{name: "reported port conflict", listError: conflict},
		{name: "skips an occupied default port", probeDefault: true, listError: "default port was attempted"},
		{name: "reuses registered service", probeDefault: true, serviceStatus: "http://127.0.0.1:49374", wantReuse: true},
		{name: "configured port in use", probeDefault: true, configuredPort: "49374", retryError: conflict, wantError: conflict},
		{name: "unrelated error", listError: "Error: plugin registry is unavailable", wantError: "plugin registry is unavailable"},
		{name: "retry failed", listError: conflict, retryError: "Error: service failed to start", wantError: "service failed to start"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			portFile := filepath.Join(dir, "port")
			installFile := filepath.Join(dir, "install")
			t.Setenv("TEST_OPENCODE_PORT", portFile)
			t.Setenv("TEST_OPENCODE_INSTALL", installFile)
			t.Setenv("TEST_OPENCODE_LIST_ERROR", tc.listError)
			t.Setenv("TEST_OPENCODE_RETRY_ERROR", tc.retryError)
			t.Setenv("TEST_OPENCODE_SERVICE_STATUS", tc.serviceStatus)
			if tc.configuredPort != "" {
				if err := os.WriteFile(portFile, []byte(tc.configuredPort), 0o600); err != nil {
					t.Fatal(err)
				}
			}

			defaultPort := 0
			if tc.probeDefault {
				defaultPort = occupiedPort
			}
			err := ensureOpenCodePlugin(context.Background(), bin, defaultPort)
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("ensure plugin returned %v, want %q", err, tc.wantError)
				}
				if _, err := os.Stat(installFile); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("plugin add ran after list failed: %v", err)
				}
				port, err := os.ReadFile(portFile)
				if tc.configuredPort == "" {
					if !errors.Is(err, os.ErrNotExist) {
						t.Fatalf("port remains configured after error: %q, %v", port, err)
					}
				} else if err != nil || string(port) != tc.configuredPort {
					t.Fatalf("configured port = %q, %v, want %q", port, err, tc.configuredPort)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tc.wantReuse {
				if _, err := os.Stat(portFile); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("service port changed while reusing the running service: %v", err)
				}
				if _, err := os.Stat(installFile); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("plugin was reinstalled while reusing the running service: %v", err)
				}
				return
			}
			data, err := os.ReadFile(portFile)
			if err != nil {
				t.Fatal(err)
			}
			port, err := strconv.Atoi(string(data))
			if err != nil || port <= 0 || port > 65535 {
				t.Fatalf("invalid alternate port: %q", data)
			}
			installed, err := os.ReadFile(installFile)
			if err != nil || string(installed) != openCodePluginSource {
				t.Fatalf("installed source = %q, %v, want %q", installed, err, openCodePluginSource)
			}
		})
	}
}
