package launch

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/cmd/config"
	"github.com/spf13/cobra"
)

func TestPiLaunchArgsPreserveExplicitAndResumeArguments(t *testing.T) {
	for _, tc := range []struct {
		model string
		args  []string
		want  []string
	}{
		{"", nil, nil},
		{"qwen3.6:latest", []string{"-p", "Explain this project"}, []string{"--provider", "ollama", "--model", "ollama/qwen3.6:latest", "-p", "Explain this project"}},
		{"cloud/glm-5.3-flash", nil, []string{"--provider", "ollama", "--model", "ollama/cloud/glm-5.3-flash"}},
		{"ollama/local:latest", []string{"--continue"}, []string{"--provider", "ollama", "--model", "ollama/local:latest", "--continue"}},
		{"", []string{"--continue", "--session", "a path/session.jsonl"}, []string{"--continue", "--session", "a path/session.jsonl"}},
		{"", []string{"--model", "other/model"}, []string{"--model", "other/model"}},
		{"one", []string{"--model=two"}, []string{"--provider", "ollama", "--model", "ollama/one", "--model=two"}},
		{"one", []string{"--model", "two"}, []string{"--model", "two"}},
		{"one", []string{"-m", "two"}, []string{"--provider", "ollama", "--model", "ollama/one", "-m", "two"}},
		{"one", []string{"--model", "other/two"}, []string{"--model", "other/two"}},
		{"one", []string{"--provider", "other"}, []string{"--provider", "ollama", "--model", "ollama/one", "--provider", "other"}},
		{"one", []string{"--provider", "other", "--model", "two"}, []string{"--provider", "other", "--model", "two"}},
		{"one", []string{"--", "--model", "two"}, []string{"--provider", "ollama", "--model", "ollama/one", "--", "--model", "two"}},
	} {
		if got := piLaunchArgs(tc.model, tc.args); !slices.Equal(got, tc.want) {
			t.Fatalf("piLaunchArgs(%q, %q) = %q; want %q", tc.model, tc.args, got, tc.want)
		}
	}
}

func TestPiLaunchPreservesDefaultsAndSessionOutput(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX fake Pi executable")
	}
	root := t.TempDir()
	setTestHome(t, root)
	logPath := filepath.Join(root, "pi.log")
	script := fmt.Sprintf(`#!/bin/sh
echo "$@" >> %q
if [ "$1" = "--version" ]; then echo 1.5.2; exit 0; fi
if [ "$1" = "--no-extensions" ]; then echo "unexpected setup" >&2; exit 1; fi
echo "color=$FORCE_COLOR" >> %q
if [ "$#" = 0 ]; then echo launched >> %q; echo "launch=$OLLAMA_LAUNCH_PI" >> %q; echo session-output; exit 0; fi
if [ "$1 $2 $3 $4" = "--provider ollama --model ollama/cloud/fixture" ]; then echo "launch=$OLLAMA_LAUNCH_PI" >> %q; exit 0; fi
exit 1
`, logPath, logPath, logPath, logPath, logPath)
	linkScript(t, filepath.Join(root, "pi"), script)
	linkScript(t, filepath.Join(root, "npm"), "#!/bin/sh\necho '{}'\n")
	t.Setenv("PATH", root)
	t.Setenv("OLLAMA_LAUNCH_PI", "0")
	t.Setenv("FORCE_COLOR", "1")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("Pi launch must not contact the Ollama daemon: %s", r.URL.Path)
		http.NotFound(w, r)
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	agent := filepath.Join(root, ".pi", "agent")
	if err := os.MkdirAll(filepath.Join(agent, "sessions"), 0o755); err != nil {
		t.Fatal(err)
	}
	settings := `{"defaultProvider":"other","defaultModel":"keep","packages":["git:github.com/ollama/pi-ollama@pinned"]}`
	models := `{"providers":{"ollama":{"baseUrl":"http://old-server/v1","apiKey":"ollama","models":[{"id":"generated","_launch":true},{"id":"manual","contextWindow":8192}]},"other":{"baseUrl":"http://custom","models":[{"id":"keep"}]}}}`
	files := map[string]string{
		"settings.json":          settings,
		"models.json":            models,
		"auth.json":              `{"other":{"type":"api_key","key":"fixture"}}`,
		"sessions/fixture.jsonl": "existing conversation\n",
	}
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(agent, name), []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	stdout, err := os.CreateTemp(root, "stdout")
	if err != nil {
		t.Fatal(err)
	}
	previousStdout := os.Stdout
	os.Stdout = stdout
	t.Cleanup(func() {
		os.Stdout = previousStdout
		stdout.Close()
	})
	for range 2 {
		if err := LaunchIntegration(context.Background(), IntegrationLaunchRequest{Name: "pi"}); err != nil {
			t.Fatal(err)
		}
	}
	if output, err := os.ReadFile(stdout.Name()); err != nil || string(output) != "session-output\nsession-output\n" {
		t.Fatalf("unexpected session stdout: %q (%v)", output, err)
	}
	log, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(log), "launched\n") != 2 {
		t.Fatalf("ordinary Pi was not launched twice:\n%s", log)
	}
	if strings.Count(string(log), "launch=1\n") != 2 {
		t.Fatalf("Pi must receive the Launch handoff:\n%s", log)
	}
	if strings.Count(string(log), "color=1\n") != 2 {
		t.Fatalf("interactive Pi must keep the user's color setting:\n%s", log)
	}
	for name, want := range files {
		got, err := os.ReadFile(filepath.Join(agent, name))
		if err != nil || string(got) != want {
			t.Fatalf("%s changed: %s (%v)", name, got, err)
		}
	}
	// The CLI's Pi path must not start or require the Ollama daemon.
	cmd := LaunchCmd(func(_ *cobra.Command, _ []string) error {
		t.Fatal("Pi must not require the daemon preflight")
		return nil
	}, func(_ *cobra.Command) {})
	cmd.SetArgs([]string{"pi", "--yes", "--model", "cloud/fixture", "--", "-p", "Reply READY"})
	if err := cmd.Execute(); err != nil {
		t.Fatal(err)
	}
	log, err = os.ReadFile(logPath)
	if err != nil || strings.Count(string(log), "launch=1\n") != 3 {
		t.Fatalf("explicit models must use the same Launch handoff: %s (%v)", log, err)
	}
}

func TestPiLaunchExplicitModelDownload(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX fake Pi executable")
	}
	const model = "fixture:1b"
	for _, tt := range []struct {
		name       string
		args       []string
		showStatus int
		wantLaunch string
		wantPull   bool
		wantErr    string
	}{
		{
			name: "installed model", args: []string{"--model", model},
			showStatus: http.StatusOK, wantLaunch: "--provider ollama --model ollama/" + model,
		},
		{
			name: "approved download", args: []string{"--yes", "--model", "ollama/" + model},
			showStatus: http.StatusNotFound, wantPull: true, wantLaunch: "--provider ollama --model ollama/" + model,
		},
		{
			name: "headless requires approval", args: []string{"--model", model},
			showStatus: http.StatusNotFound, wantErr: "ollama pull " + model,
		},
		{
			name: "offline skips download even with approval", args: []string{"--yes", "--model", model, "--", "--offline"},
			showStatus: http.StatusNotFound, wantErr: "cannot be downloaded offline",
		},
		{
			name: "unavailable server", args: []string{"--model", model},
			showStatus: http.StatusServiceUnavailable, wantLaunch: "--provider ollama --model ollama/" + model,
		},
		{
			name: "native model takes precedence", args: []string{"--yes", "--model", model, "--", "--model", "other/native"},
			wantLaunch: "--model other/native",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			root := t.TempDir()
			setTestHome(t, root)
			t.Setenv("PATH", root)
			t.Setenv("PI_OFFLINE", "")
			t.Setenv("PI_CODING_AGENT_DIR", root)
			const settings = `{"defaultProvider":"other","defaultModel":"keep","packages":["npm:@ollama/pi"]}`
			if err := os.WriteFile(filepath.Join(root, "settings.json"), []byte(settings), 0o600); err != nil {
				t.Fatal(err)
			}
			logPath := filepath.Join(root, "launch")
			linkScript(t, filepath.Join(root, "pi"), fmt.Sprintf(`#!/bin/sh
case "$1" in
  --version) echo 1.5.2; exit 0 ;;
  --no-extensions) echo ollama-pi-ready; exit 0 ;;
esac
echo "$@" > %q
`, logPath))
			var pulled atomic.Bool
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct{ Model, Name string }
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil || cmp.Or(req.Model, req.Name) != model {
					t.Errorf("%s got model %q (%v)", r.URL.Path, cmp.Or(req.Model, req.Name), err)
				}
				switch r.URL.Path {
				case "/api/show":
					if tt.showStatus == 0 {
						t.Errorf("unexpected model lookup")
						w.WriteHeader(http.StatusInternalServerError)
						return
					}
					w.WriteHeader(tt.showStatus)
					fmt.Fprintln(w, `{}`)
				case "/api/pull":
					pulled.Store(true)
					fmt.Fprintln(w, `{"status":"success"}`)
				default:
					t.Errorf("unexpected request: %s", r.URL.Path)
					w.WriteHeader(http.StatusInternalServerError)
				}
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)
			oldInteractive := isInteractiveSession
			isInteractiveSession = func() bool { return false }
			t.Cleanup(func() { isInteractiveSession = oldInteractive })

			cmd := LaunchCmd(func(_ *cobra.Command, _ []string) error {
				t.Fatal("Pi must not require the daemon preflight")
				return nil
			}, func(_ *cobra.Command) {})
			cmd.SetArgs(append([]string{"pi"}, tt.args...))
			err := cmd.Execute()
			if tt.wantErr == "" && err != nil || tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)) {
				t.Fatalf("launch error = %v, want %q", err, tt.wantErr)
			}
			if pulled.Load() != tt.wantPull {
				t.Fatalf("downloaded model = %v, want %v", pulled.Load(), tt.wantPull)
			}
			log, err := os.ReadFile(logPath)
			if tt.wantLaunch == "" {
				if !os.IsNotExist(err) {
					t.Fatalf("Pi launch log = %q (%v), want no launch", log, err)
				}
			} else if err != nil || strings.TrimSpace(string(log)) != tt.wantLaunch {
				t.Fatalf("Pi launch = %q (%v), want %q", log, err, tt.wantLaunch)
			}
			if got, err := os.ReadFile(filepath.Join(root, "settings.json")); err != nil || string(got) != settings {
				t.Fatalf("Pi settings changed: %q (%v)", got, err)
			}
		})
	}
}

func TestPiLauncherStateLeavesModelsToPi(t *testing.T) {
	root := t.TempDir()
	setTestHome(t, root)
	writeFakeBinary(t, root, "droid")
	t.Setenv("PATH", root)
	if err := config.SaveIntegration("pi", []string{"stale-model"}); err != nil {
		t.Fatal(err)
	}
	if err := config.SaveIntegration("droid", []string{"existing-model"}); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/status" {
			t.Errorf("unexpected request: %s", r.URL.Path)
		}
		fmt.Fprint(w, `{"cloud":{"disabled":false}}`)
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	client, err := newLauncherClient(defaultLaunchPolicy(false, false))
	if err != nil {
		t.Fatal(err)
	}
	state, err := client.buildLauncherIntegrationState(t.Context(), IntegrationInfo{Name: "pi"})
	if err != nil {
		t.Fatal(err)
	}
	if !state.Selectable || state.Changeable || state.CurrentModel != "" || state.ModelUsable || state.Editor {
		t.Fatalf("Pi must launch without advertising launcher-owned model configuration: %+v", state)
	}
	if models := config.IntegrationModels("pi"); !slices.Equal(models, []string{"stale-model"}) {
		t.Fatalf("legacy settings must be preserved: %v", models)
	}
	state, err = client.buildLauncherIntegrationState(t.Context(), IntegrationInfo{Name: "droid"})
	if err != nil {
		t.Fatal(err)
	}
	if !state.Changeable || state.CurrentModel != "existing-model" || !state.ModelUsable || !state.Editor {
		t.Fatalf("other editor integrations must keep their configuration state: %+v", state)
	}
}

func TestPiOfflineSetup(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX fake Pi executable")
	}
	root := t.TempDir()
	t.Setenv("PATH", root)
	t.Setenv("PI_OFFLINE", "")
	if _, err := preparePi(IntegrationLaunchRequest{ExtraArgs: []string{"--offline"}}); err == nil || !strings.Contains(err.Error(), "Pi is missing") {
		t.Fatalf("expected an offline prerequisite error, got %v", err)
	}
}

func TestPiNativePluginSetup(t *testing.T) {
	bin, err := exec.LookPath("pi")
	if err != nil || checkPiVersion(bin) != nil {
		t.Skip("requires an installed Pi 1.5.2+")
	}
	root := t.TempDir()
	setTestHome(t, root)
	t.Chdir(root)
	agent := filepath.Join(root, "agent")
	t.Setenv("PI_CODING_AGENT_DIR", agent)
	plugin := filepath.Join(root, "plugin")
	for _, dir := range []string{agent, plugin, filepath.Join(root, ".pi")} {
		if err := os.Mkdir(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	entry := filepath.Join(plugin, "index.ts")
	for name, data := range map[string]string{
		entry:                                 "throw new Error('inventory must not execute user extensions')",
		filepath.Join(plugin, "package.json"): `{"name":"@ollama/pi","pi":{"extensions":["./index.ts"]}}`,
	} {
		if err := os.WriteFile(name, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		name     string
		settings any
		args     []string
	}{
		{"manual entry", map[string]any{"extensions": []string{entry}}, nil},
		{"local file package", map[string]any{"packages": []string{entry}}, nil},
		{"disabled package", map[string]any{"packages": []any{map[string]any{"source": plugin, "extensions": []string{}}}}, nil},
		{"disabled missing checkout", map[string]any{"packages": []any{map[string]any{"source": "git:github:ollama/pi-ollama@release", "autoload": false}}}, nil},
		{"existing unpinned Git", map[string]any{"packages": []string{piPluginGit}}, nil},
		{"existing pinned npm", map[string]any{"packages": []string{piPluginNPM + "@0.2.0"}}, nil},
		{"existing unpinned npm", map[string]any{"packages": []string{piPluginNPM}}, nil},
		{"explicit extension", map[string]any{}, []string{"-e", entry}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data, err := json.Marshal(tc.settings)
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(agent, "settings.json")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			// A redundant install must fail, even when a configured copy is not on disk.
			t.Setenv("npm_config_offline", "true")
			t.Setenv("npm_config_cache", t.TempDir())
			t.Setenv("GIT_ALLOW_PROTOCOL", "file")
			if err := configurePi(bin, IntegrationLaunchRequest{ConfigureOnly: true, ExtraArgs: tc.args}, false); err != nil {
				t.Fatal(err)
			}
			if after, err := os.ReadFile(path); err != nil || string(after) != string(data) {
				t.Fatalf("Pi settings changed: %s (%v)", after, err)
			}
		})
	}
	path := filepath.Join(agent, "settings.json")
	t.Run("Pi installed without npm or Git", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("uses a POSIX PATH with only Node")
		}
		node, err := exec.LookPath("node")
		if err != nil {
			t.Skip("requires Node to run Pi without Git")
		}
		binDir := t.TempDir()
		if err := os.Symlink(node, filepath.Join(binDir, "node")); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", binDir)
		const original = `{"defaultProvider":"other","defaultModel":"some-model"}`
		if err := os.WriteFile(path, []byte(original), 0o600); err != nil {
			t.Fatal(err)
		}
		const want = "Pi setup failed: npm was not found on PATH. Install Node.js LTS (includes npm) from https://nodejs.org/, then rerun `ollama launch pi`."
		if err := configurePi(bin, IntegrationLaunchRequest{}, false); err == nil || err.Error() != want {
			t.Fatalf("expected Node.js installation guidance, got %v", err)
		}
		if after, err := os.ReadFile(path); err != nil || string(after) != original {
			t.Fatalf("Pi settings changed: %s (%v)", after, err)
		}
	})
	t.Run("offline launch requires an installed extension", func(t *testing.T) {
		const missing = `{"packages":["git:github.com/ollama/pi-ollama@release"]}`
		if err := os.WriteFile(path, []byte(missing), 0o600); err != nil {
			t.Fatal(err)
		}
		req := IntegrationLaunchRequest{ExtraArgs: []string{"--offline"}}
		if _, err := preparePi(req); err == nil || !strings.Contains(err.Error(), "Run `ollama launch pi` online first") {
			t.Fatalf("expected offline setup guidance, got %v", err)
		}
		if after, err := os.ReadFile(path); err != nil || string(after) != missing {
			t.Fatalf("Pi settings changed: %s (%v)", after, err)
		}
		req.ExtraArgs = append(req.ExtraArgs, "-e", entry)
		if _, err := preparePi(req); err != nil {
			t.Fatalf("offline setup could not find an installed extension: %v", err)
		}
	})
	t.Run("offline launch checks extensions explicitly enabled with -e", func(t *testing.T) {
		data, err := json.Marshal(map[string]any{"packages": []string{plugin}})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		req := IntegrationLaunchRequest{ExtraArgs: []string{"--offline", "--no-extensions"}}
		if _, err := preparePi(req); err == nil || !strings.Contains(err.Error(), "Remove --no-extensions") {
			t.Fatalf("expected guidance to enable the Ollama extension, got %v", err)
		}
		req.ExtraArgs = append(req.ExtraArgs, "-e", entry)
		if _, err := preparePi(req); err != nil {
			t.Fatalf("offline setup could not find the explicit extension: %v", err)
		}
	})
	t.Run("configure saves the user default", func(t *testing.T) {
		const initial = `{"packages":["git:github.com/ollama/pi-ollama@release"],"defaultProvider":"other","defaultModel":"old","theme":"light","enabledModels":["other/old"]}`
		if err := os.WriteFile(path, []byte(initial), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd := LaunchCmd(func(_ *cobra.Command, _ []string) error {
			t.Fatal("saving a Pi default must not require the Ollama daemon")
			return nil
		}, func(_ *cobra.Command) {})
		cmd.SetArgs([]string{"pi", "--config", "--model", "ollama/cloud/fixture", "--", "--offline"})
		for range 2 {
			if err := cmd.Execute(); err != nil {
				t.Fatal(err)
			}
		}
		var settings struct {
			DefaultProvider string
			DefaultModel    string
			Theme           string
			Packages        []string
			EnabledModels   []string
		}
		data, err := os.ReadFile(path)
		if err != nil || json.Unmarshal(data, &settings) != nil {
			t.Fatalf("read settings: %s (%v)", data, err)
		}
		if settings.DefaultProvider != "ollama" || settings.DefaultModel != "cloud/fixture" || settings.Theme != "light" ||
			!slices.Equal(settings.Packages, []string{piPluginGit + "@release"}) ||
			!slices.Equal(settings.EnabledModels, []string{"other/old", "ollama/cloud/fixture"}) {
			t.Fatalf("unexpected saved settings: %s", data)
		}
	})
	t.Run("offline configuration defers installing a missing plugin", func(t *testing.T) {
		if err := os.WriteFile(path, []byte(`{"theme":"light"}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := configurePi(bin, IntegrationLaunchRequest{ConfigureOnly: true, ModelOverride: "local:latest"}, true); err != nil {
			t.Fatal(err)
		}
		var settings struct {
			DefaultModel string
			Packages     []string
		}
		data, err := os.ReadFile(path)
		if err != nil || json.Unmarshal(data, &settings) != nil ||
			settings.DefaultModel != "local:latest" || len(settings.Packages) != 0 {
			t.Fatalf("offline setup should save the model and leave package setup to the next online launch: %s (%v)", data, err)
		}
	})
	t.Run("malformed settings are preserved", func(t *testing.T) {
		const malformed = `{"theme":`
		if err := os.WriteFile(path, []byte(malformed), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := configurePi(bin, IntegrationLaunchRequest{ConfigureOnly: true, ModelOverride: "local:latest"}, true); err == nil {
			t.Fatal("saved a model to invalid Pi settings")
		}
		if after, err := os.ReadFile(path); err != nil || string(after) != malformed {
			t.Fatalf("malformed settings changed: %s (%v)", after, err)
		}
	})
	for _, tc := range []struct {
		name, enabled, models, model, diagnostic string
	}{
		{"string enabledModels", `"other/*"`, `{}`, "local:latest", "enabledModels"},
		{"non-string enabledModels entry", `["other/*", 42]`, `{}`, "local:latest", "enabledModels"},
		{"malformed models catalog", `["other/*"]`, `{"providers":`, "manual", "models.json"},
		{"malformed models catalog with tagged model", `["other/*"]`, `{"providers":`, "local:latest", "models.json"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			files := map[string]string{
				path:                                `{"defaultProvider":"other","defaultModel":"old","theme":"light","enabledModels":` + tc.enabled + `}`,
				filepath.Join(agent, "models.json"): tc.models,
			}
			for file, data := range files {
				if err := os.WriteFile(file, []byte(data), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			cmd := LaunchCmd(func(_ *cobra.Command, _ []string) error {
				t.Fatal("saving a Pi default must not require the Ollama daemon")
				return nil
			}, func(_ *cobra.Command) {})
			cmd.SetArgs([]string{"pi", "--config", "--model", tc.model, "--", "--offline"})
			err := cmd.Execute()
			if err == nil || !strings.Contains(err.Error(), tc.diagnostic) {
				t.Errorf("expected %s diagnostic, got %v", tc.diagnostic, err)
			}
			for file, before := range files {
				if after, err := os.ReadFile(file); err != nil || string(after) != before {
					t.Errorf("%s changed: %s (%v)", filepath.Base(file), after, err)
				}
			}
		})
	}
	t.Run("local and custom model IDs", func(t *testing.T) {
		const models = `{"providers":{"ollama":{"baseUrl":"http://localhost:11434/v1","api":"openai-completions","apiKey":"ollama","models":[{"id":"manual"}]}}}`
		if err := os.WriteFile(filepath.Join(agent, "models.json"), []byte(models), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(`{"packages":["git:github.com/ollama/pi-ollama"]}`), 0o600); err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct{ model, want string }{
			{"ollama/local", "local:latest"},
			{"local:7b", "local:7b"},
			{"manual", "manual"},
		} {
			if err := configurePi(bin, IntegrationLaunchRequest{ConfigureOnly: true, ModelOverride: tc.model}, true); err != nil {
				t.Fatal(err)
			}
			var settings struct{ DefaultModel string }
			data, err := os.ReadFile(path)
			if err != nil || json.Unmarshal(data, &settings) != nil || settings.DefaultModel != tc.want {
				t.Fatalf("model %q: expected %q in settings: %s (%v)", tc.model, tc.want, data, err)
			}
		}
	})
	t.Run("npm exits successfully without installing the plugin", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("uses a POSIX Git wrapper")
		}
		git, err := exec.LookPath("git")
		if err != nil {
			t.Skip("requires Git")
		}
		for _, args := range [][]string{
			{"init", "-b", "release"},
			{"add", "package.json", "index.ts"},
			{"-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-m", "fixture"},
		} {
			cmd := exec.Command("git", args...)
			cmd.Dir = plugin
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("git %s: %s (%v)", args[0], out, err)
			}
		}
		// Check that setup requests the production pin, then use the fixture commit.
		binDir := t.TempDir()
		_, pin, _ := strings.Cut(piPluginGitFallback, "@")
		npm, err := exec.LookPath("npm")
		if err != nil {
			t.Skip("requires npm")
		}
		npmLog := filepath.Join(binDir, "npm-install.log")
		npmWrapper := fmt.Sprintf(`#!/bin/sh
case "$1:$2" in
  install:@ollama/pi|install:@ollama/pi@*)
    echo "npm plugin install" >> %q
    exit 0
    ;;
esac
exec %q "$@"
`, npmLog, npm)
		if err := os.WriteFile(filepath.Join(binDir, "npm"), []byte(npmWrapper), 0o755); err != nil {
			t.Fatal(err)
		}
		wrapper := fmt.Sprintf(`#!/bin/sh
if [ "$1" = "checkout" ] && [ "$2" = %q ]; then
    exec %q checkout release
fi
exec %q "$@"
`, pin, git, git)
		if err := os.WriteFile(filepath.Join(binDir, "git"), []byte(wrapper), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
		t.Setenv("GIT_CONFIG_COUNT", "1")
		t.Setenv("GIT_CONFIG_KEY_0", "url."+filepath.ToSlash(plugin)+".insteadOf")
		t.Setenv("GIT_CONFIG_VALUE_0", "https://github.com/ollama/pi-ollama")
		t.Setenv("GIT_ALLOW_PROTOCOL", "file")
		t.Setenv("npm_config_offline", "true")
		t.Setenv("npm_config_cache", t.TempDir())
		const custom = `{"theme":"light","extensions":["./my-extension.ts"]}`
		if err := os.WriteFile(path, []byte(custom), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := preparePi(IntegrationLaunchRequest{}); err != nil {
			t.Fatal(err)
		}
		if !piPluginDeclared() {
			t.Fatal("Pi did not register the plugin")
		}
		cached := filepath.Join(agent, "git", "github.com", "ollama", "pi-ollama", "index.ts")
		if _, err := os.Stat(cached); err != nil {
			t.Fatalf("Pi did not install the plugin: %v", err)
		}
		if _, err := preparePi(IntegrationLaunchRequest{}); err != nil {
			t.Fatal(err)
		}
		var settings struct {
			Theme                string
			Extensions, Packages []string
		}
		data, err := os.ReadFile(path)
		if err != nil || json.Unmarshal(data, &settings) != nil || settings.Theme != "light" ||
			!slices.Equal(settings.Extensions, []string{"./my-extension.ts"}) ||
			!slices.Equal(settings.Packages, []string{piPluginGitFallback}) {
			t.Fatalf("unexpected settings after fallback and relaunch: %s (%v)", data, err)
		}
		if calls, err := os.ReadFile(npmLog); err != nil || string(calls) != "npm plugin install\n" {
			t.Fatalf("expected one npm install attempt, got %q (%v)", calls, err)
		}
	})
	t.Run("Git fallback does not prompt on HTTP 401", func(t *testing.T) {
		if runtime.GOOS == "windows" {
			t.Skip("uses POSIX npm and askpass wrappers")
		}
		if _, err := exec.LookPath("git"); err != nil {
			t.Skip("requires Git")
		}
		requests := make(chan struct{}, 1)
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case requests <- struct{}{}:
			default:
			}
			w.Header().Set("WWW-Authenticate", `Basic realm="fixture"`)
			http.Error(w, "authorization required", http.StatusUnauthorized)
		}))
		defer server.Close()
		binDir := t.TempDir()
		askpassLog := filepath.Join(binDir, "askpass.log")
		askpass := fmt.Sprintf("#!/bin/sh\necho asked > %q\nexit 1\n", askpassLog)
		askpassPath := filepath.Join(binDir, "askpass")
		for name, script := range map[string]string{
			askpassPath:                  askpass,
			filepath.Join(binDir, "npm"): "#!/bin/sh\necho fixture npm install failed >&2\nexit 1\n",
		} {
			if err := os.WriteFile(name, []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
		t.Setenv("GIT_CONFIG_NOSYSTEM", "1")
		t.Setenv("GIT_CONFIG_GLOBAL", os.DevNull)
		t.Setenv("GIT_CONFIG_COUNT", "1")
		t.Setenv("GIT_CONFIG_KEY_0", "url."+server.URL+"/pi-ollama.insteadOf")
		t.Setenv("GIT_CONFIG_VALUE_0", "https://github.com/ollama/pi-ollama")
		t.Setenv("GIT_ALLOW_PROTOCOL", "http")
		t.Setenv("GIT_TERMINAL_PROMPT", "1")
		t.Setenv("GIT_ASKPASS", askpassPath)
		freshAgent := t.TempDir()
		t.Setenv("PI_CODING_AGENT_DIR", freshAgent)
		path := filepath.Join(freshAgent, "settings.json")
		const original = `{"theme":"light"}`
		if err := os.WriteFile(path, []byte(original), 0o600); err != nil {
			t.Fatal(err)
		}
		err := configurePi(bin, IntegrationLaunchRequest{}, false)
		select {
		case <-requests:
		default:
			t.Fatal("Git did not reach the HTTP 401 fixture")
		}
		if _, statErr := os.Stat(askpassLog); !os.IsNotExist(statErr) {
			t.Fatalf("Git unexpectedly ran the askpass program: %v", statErr)
		}
		if err == nil || !strings.Contains(err.Error(), "fixture npm install failed") ||
			!strings.Contains(err.Error(), "Git fallback failed") ||
			!strings.Contains(err.Error(), "terminal prompts disabled") {
			t.Fatalf("expected both install errors and no prompt, got %v", err)
		}
		if after, err := os.ReadFile(path); err != nil || string(after) != original {
			t.Fatalf("Pi settings changed: %s (%v)", after, err)
		}
	})
}
