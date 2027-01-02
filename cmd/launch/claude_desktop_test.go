package launch

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/cmd/config"
	"github.com/ollama/ollama/envconfig"
)

func withClaudeDesktopPlatform(t *testing.T, goos string) {
	t.Helper()
	oldGOOS := claudeDesktopGOOS
	oldRecommended := claudeDesktopRecommended
	oldRunning := claudeDesktopIsRunning
	claudeDesktopGOOS = goos
	claudeDesktopRecommended = "http://127.0.0.1:1"
	claudeDesktopIsRunning = func(context.Context) (bool, error) { return false, nil }
	t.Cleanup(func() {
		claudeDesktopGOOS = oldGOOS
		claudeDesktopRecommended = oldRecommended
		claudeDesktopIsRunning = oldRunning
	})
}

func withClaudeDesktopProcessHooks(t *testing.T, running func() bool, quit func() error, open func() error) {
	t.Helper()
	oldRunning := claudeDesktopIsRunning
	oldQuit := claudeDesktopQuitApp
	oldOpen := claudeDesktopOpenApp
	oldOpenPath := claudeDesktopOpenAppPath
	oldRunningPath := claudeDesktopRunningAppPath
	claudeDesktopIsRunning = func(context.Context) (bool, error) { return running(), nil }
	claudeDesktopQuitApp = func(context.Context) error { return quit() }
	claudeDesktopOpenApp = open
	claudeDesktopOpenAppPath = oldOpenPath
	claudeDesktopRunningAppPath = oldRunningPath
	t.Cleanup(func() {
		claudeDesktopIsRunning = oldRunning
		claudeDesktopQuitApp = oldQuit
		claudeDesktopOpenApp = oldOpen
		claudeDesktopOpenAppPath = oldOpenPath
		claudeDesktopRunningAppPath = oldRunningPath
	})
}

func claudeDesktopReadJSON(t *testing.T, path string) map[string]any {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	return cfg
}

func claudeDesktopReadStringSlice(t *testing.T, value any) []string {
	t.Helper()
	items, ok := value.([]any)
	if !ok {
		t.Fatalf("value = %T, want JSON array", value)
	}
	result := make([]string, len(items))
	for i, item := range items {
		result[i], ok = item.(string)
		if !ok {
			t.Fatalf("value[%d] = %T, want string", i, item)
		}
	}
	return result
}

func assertClaudeDesktopEgressHosts(t *testing.T, profile map[string]any) {
	t.Helper()
	got := claudeDesktopReadStringSlice(t, profile["coworkEgressAllowedHosts"])
	if len(got) != len(claudeDesktopEgressHosts) {
		t.Fatalf("coworkEgressAllowedHosts = %v, want %v", got, claudeDesktopEgressHosts)
	}
	for i := range got {
		if got[i] != claudeDesktopEgressHosts[i] {
			t.Fatalf("coworkEgressAllowedHosts = %v, want %v", got, claudeDesktopEgressHosts)
		}
	}
}

func TestClaudeDesktopIntegration(t *testing.T) {
	c := &ClaudeDesktop{}

	t.Run("implements Runner", func(t *testing.T) {
		var _ Runner = c
	})
	t.Run("implements managed autodiscovery integration", func(t *testing.T) {
		var _ ManagedAutodiscoveryIntegration = c
	})
	t.Run("implements restore", func(t *testing.T) {
		var _ RestorableIntegration = c
	})
	t.Run("has restore hint", func(t *testing.T) {
		var _ RestoreHintIntegration = c
		if !strings.Contains(c.RestoreHint(), "--restore") {
			t.Fatalf("expected restore hint to mention --restore, got %q", c.RestoreHint())
		}
		if strings.Contains(c.RestoreHint(), "Tip:") {
			t.Fatalf("restore hint should not use Tip wording, got %q", c.RestoreHint())
		}
	})
	t.Run("has success messages", func(t *testing.T) {
		var _ ConfigurationSuccessIntegration = c
		var _ RestoreSuccessIntegration = c
		if got := c.ConfigurationSuccessMessage(); got != "Claude Desktop profile changed to Ollama. Keep Ollama open while you use it.\nTo restore the usual Claude profile, run: ollama launch claude-desktop --restore" {
			t.Fatalf("configuration success message = %q", got)
		}
		if got := c.RestoreSuccessMessage(); got != "Claude Desktop restored to the usual Claude profile." {
			t.Fatalf("restore success message = %q", got)
		}
	})
	t.Run("skips local model readiness", func(t *testing.T) {
		var _ ManagedModelReadinessSkipper = c
		if !c.SkipModelReadiness() {
			t.Fatal("expected Claude Desktop to skip local model readiness")
		}
	})
}

func TestClaudeDesktopSupportedOnlyOnDarwin(t *testing.T) {
	withClaudeDesktopPlatform(t, "windows")
	if err := (&ClaudeDesktop{}).Supported(); err == nil || !strings.Contains(err.Error(), "only supported on macOS") {
		t.Fatalf("Supported error = %v, want macOS-only error", err)
	}
}

func TestClaudeDesktopConfigureRequiresOllamaOnThisComputer(t *testing.T) {
	setTestHome(t, t.TempDir())
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_HOST", "http://192.0.2.1:11434")
	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err == nil || !strings.Contains(err.Error(), "on this computer") {
		t.Fatalf("ConfigureAutodiscovery error = %v, want it to say where Ollama has to be", err)
	}
}

// claudeDesktopShown returns the models in Claude Desktop's settings, and the address it
// asks. It has to send Ollama's server the same ones.
func claudeDesktopShown(t *testing.T, home string) ([]string, string) {
	t.Helper()
	settings := filepath.Join(home, "Library", "Application Support", "Claude-3p", "configLibrary", "00000000-0000-4000-8000-000000000114.json")
	if _, err := os.Stat(settings); err != nil {
		return nil, ""
	}
	var shown []string
	profile := claudeDesktopReadJSON(t, settings)
	headers, _ := profile["inferenceCustomHeaders"].(map[string]any)
	sent := map[string]string{}
	if err := json.Unmarshal([]byte(fmt.Sprint(headers["X-Ollama-Models"])), &sent); err != nil {
		t.Errorf("Claude sends %v: %v", headers, err)
	}
	for _, m := range claudeDesktopAnySlice(profile["inferenceModels"]) {
		m := m.(map[string]any)
		shown = append(shown, fmt.Sprint(m["name"], " ", m["labelOverride"]))
		if name, _ := m["name"].(string); sent[name] != m["labelOverride"] {
			t.Errorf("Claude shows %v for %s, but sends %q", m["labelOverride"], name, sent[name])
		}
	}
	return shown, fmt.Sprint(profile["inferenceGatewayBaseUrl"])
}

// The command has Claude Desktop use the recommended models, with the one asked for
// first and in place of the last, or just that one if the others take a plan. When
// something's missing, it leaves Claude as it was.
func TestLaunchCmdClaudeDesktop(t *testing.T) {
	yours := []string{"claude-sonnet-5 qwen4"}
	for _, tt := range []struct {
		name     string
		model    string
		plan     string // of the account that's signed in
		running  bool   // Claude
		no       bool   // to restarting it
		cancel   bool   // signing in
		offline  bool
		renamed  bool // Claude's names, on ollama.com
		cloudOff bool
		want     []string
		wantSign bool
		wantErr  string
	}{
		{name: "recommended", want: []string{"claude-opus-5 glm-5.4:cloud", "claude-sonnet-4-6 gemma4:31b-cloud"}, wantSign: true},
		{name: "a local one", model: "qwen4", plan: "pro", running: true, want: []string{"claude-sonnet-4-6 qwen4", "claude-opus-5 glm-5.4:cloud"}},
		{name: "a local one without a plan", model: "qwen4", plan: "free", want: yours},
		{name: "a local one without signing in", model: "qwen4", want: yours},
		{name: "another cloud one", model: "kimi-k4:cloud", want: []string{"claude-sonnet-4-6 kimi-k4:cloud", "claude-opus-5 glm-5.4:cloud"}, wantSign: true},
		{name: "one that's recommended", model: "gemma4:31b-cloud", want: []string{"claude-sonnet-4-6 gemma4:31b-cloud", "claude-opus-5 glm-5.4:cloud"}, wantSign: true},
		{name: "told not to restart", model: "qwen4", running: true, no: true, want: yours},
		{name: "not signed in", running: true, cancel: true, wantSign: true},
		{name: "offline", offline: true, wantErr: "check your connection"},
		{name: "offline with a local one", model: "qwen4", plan: "pro", offline: true, want: yours},
		{name: "names it doesn't know", renamed: true, wantErr: "couldn't get the recommended models"},
		{name: "Cloud off", cloudOff: true, wantErr: "cloud is disabled"},
		{name: "Cloud off with a local one", model: "qwen4", cloudOff: true, want: yours},
	} {
		t.Run(tt.name, func(t *testing.T) {
			home := t.TempDir()
			setTestHome(t, home)
			withClaudeDesktopPlatform(t, "darwin")
			withInteractiveSession(t, true)
			withLauncherHooks(t)
			if err := os.MkdirAll(filepath.Join(home, "Applications", "Claude.app"), 0o755); err != nil {
				t.Fatal(err)
			}
			signing, plan := false, tt.plan
			ollama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.URL.Path == "/recommended" && tt.cloudOff:
					t.Error("it asked ollama.com with Cloud off")
				case r.URL.Path == "/recommended" && tt.renamed:
					fmt.Fprint(w, `{"mappings":{"claude-opus-6":{"model":"glm-5.4"}}}`)
				case r.URL.Path == "/recommended" && !tt.offline:
					fmt.Fprint(w, `{"mappings":{"claude-opus-5":{"model":"glm-5.4"},"claude-sonnet-4-6":{"model":"gemma4:31b-cloud"}}}`)
				case r.URL.Path == "/api/status":
					fmt.Fprintf(w, `{"cloud":{"disabled":%t}}`, tt.cloudOff)
				case r.URL.Path == "/api/me" && plan != "":
					fmt.Fprintf(w, `{"name":"alex","plan":%q}`, plan)
				case r.URL.Path == "/api/me":
					w.WriteHeader(http.StatusUnauthorized)
					fmt.Fprint(w, `{"error":"unauthorized","signin_url":"https://example.com/signin"}`)
				case r.URL.Path == "/api/show":
					fmt.Fprint(w, `{"capabilities":["completion","tools"]}`)
				default:
					http.NotFound(w, r)
				}
			}))
			defer ollama.Close()
			t.Setenv("OLLAMA_HOST", ollama.URL)
			claudeDesktopRecommended = ollama.URL + "/recommended"
			DefaultSignIn = func(string, string) (string, error) {
				signing = true
				if tt.cancel {
					return "", ErrCancelled
				}
				plan = "pro"
				return "alex", nil
			}
			DefaultConfirmPrompt = func(string, ConfirmOptions) (bool, error) { return !tt.no, nil }
			running, quit, opened := tt.running, 0, 0
			withClaudeDesktopProcessHooks(t,
				func() bool { return running },
				func() error { running = false; quit++; return nil },
				func() error { opened++; return nil },
			)

			cmd := LaunchCmd(func(*cobra.Command, []string) error { return nil }, func(*cobra.Command) {})
			cmd.SilenceErrors, cmd.SilenceUsage = true, true
			args := []string{"claude-desktop"}
			if tt.model != "" {
				args = append(args, "--model", tt.model)
			}
			cmd.SetArgs(args)
			if err := cmd.Execute(); (err == nil) != (tt.wantErr == "") || err != nil && !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("it said %v, want %q", err, tt.wantErr)
			}
			if signing != tt.wantSign {
				t.Errorf("asked to sign in: %v, want %v", signing, tt.wantSign)
			}
			shown, address := claudeDesktopShown(t, home)
			if !slices.Equal(shown, tt.want) || tt.want != nil && address != ollama.URL {
				t.Errorf("Claude shows %q from %s, want %q from %s", shown, address, tt.want, ollama.URL)
			}
			if open := tt.want != nil && !tt.no; (opened == 1) != open || (quit == 1) != (open && tt.running) {
				t.Errorf("opened Claude %d times and quit it %d times", opened, quit)
			}
		})
	}
}

func TestClaudeDesktopDirectConnectionNeedsNoMigration(t *testing.T) {
	for _, host := range []string{"127.0.0.1:11434", "127.0.0.1:11435", "0.0.0.0:11435", "localhost:11435", "127.0.0.1:011435"} {
		t.Run(host, func(t *testing.T) {
			setTestHome(t, t.TempDir())
			withClaudeDesktopPlatform(t, "darwin")
			t.Setenv("OLLAMA_HOST", host)
			c := &ClaudeDesktop{models: []claudeDesktopModel{{Name: "claude-opus-5", Label: "qwen4"}}}
			if err := c.ConfigureAutodiscovery(); err != nil {
				t.Fatal(err)
			}
			claudeDesktopIsRunning = func(context.Context) (bool, error) { return true, nil }
			if c.UsesOllamaGateway() {
				t.Errorf("Claude already connects directly to %s", host)
			}
		})
	}
}

// People who connected Claude Desktop with an earlier version of the app keep their
// models when it moves to the server.
func TestClaudeDesktopMoveToServer(t *testing.T) {
	for _, tt := range []struct {
		name   string
		shown  []claudeDesktopModel
		picked map[string]string
		want   []string
	}{
		{name: "named", shown: []claudeDesktopModel{{Name: "claude-opus-5", Label: "qwen4"}}, picked: map[string]string{"claude-opus-5": "llama4"}, want: []string{"claude-opus-5 qwen4"}},
		{name: "preferred model first", shown: []claudeDesktopModel{{Name: "claude-sonnet-5", Label: "llama4"}, {Name: "claude-opus-5", Label: "qwen4"}}, want: []string{"claude-sonnet-5 llama4", "claude-opus-5 qwen4"}},
		{name: "picked, before they were named", picked: map[string]string{"claude-opus-5": "llama4"}, want: []string{"claude-opus-5 llama4"}},
		{name: "recommended, before they were named", want: []string{"claude-sonnet-5 glm-5.4:cloud"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			home := t.TempDir()
			setTestHome(t, home)
			withClaudeDesktopPlatform(t, "darwin")
			ollama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprint(w, `{"mappings":{"claude-sonnet-5":{"model":"glm-5.4:cloud"}}}`)
			}))
			defer ollama.Close()
			claudeDesktopRecommended = ollama.URL
			if err := config.SaveAliases(claudeDesktopIntegrationName, tt.picked); err != nil {
				t.Fatal(err)
			}
			targets, err := claudeDesktopTargetPaths()
			if err != nil {
				t.Fatal(err)
			}
			if err := configureClaudeDesktopTargets(targets, "http://"+claudeDesktopAppAddr, "ollama", true, tt.shown); err != nil {
				t.Fatal(err)
			}
			path := targets.thirdPartyProfiles[0].profile
			profile := claudeDesktopReadJSON(t, path)
			profile["inferenceCustomHeaders"] = map[string]any{"Other": "keep"}
			profile["autoModeEnabled"] = false
			if err := writeClaudeDesktopJSON(path, profile); err != nil {
				t.Fatal(err)
			}
			claude := &ClaudeDesktop{}
			if !claude.UsesOllamaGateway() {
				t.Fatal("Claude isn't using the app's gateway to begin with")
			}
			if err := claude.PrepareMigration(); err != nil {
				t.Fatal(err)
			}
			// Claude can write its settings back while quitting.
			profile["savedOnExit"] = true
			if err := writeClaudeDesktopJSON(path, profile); err != nil {
				t.Fatal(err)
			}
			if err := claude.MoveToServer(); err != nil {
				t.Fatal(err)
			}
			shown, address := claudeDesktopShown(t, home)
			if want := envconfig.ConnectableHost().String(); !slices.Equal(shown, tt.want) || address != want || claude.UsesOllamaGateway() {
				t.Errorf("Claude shows %q from %s, want %q from %s", shown, address, tt.want, want)
			}

			profile = claudeDesktopReadJSON(t, path)
			headers, _ := profile["inferenceCustomHeaders"].(map[string]any)
			if profile["autoModeEnabled"] != false || headers["Other"] != "keep" || profile["savedOnExit"] != true {
				t.Errorf("migration changed unrelated settings: %v", profile)
			}

			// Opening Claude with an already migrated profile must not trigger
			// another restart prompt or rewrite settings.
			settings := targets.normalConfigs[0]
			if err := os.WriteFile(settings, []byte(`{"theme":"dark","deploymentMode":"3p"}`), 0o644); err != nil {
				t.Fatal(err)
			}
			claudeDesktopIsRunning = func(context.Context) (bool, error) { return true, nil }
			if claude.UsesOllamaGateway() {
				t.Error("Claude already connects directly to Ollama")
			}
			if err := claude.MoveToServer(); err != nil {
				t.Fatal(err)
			}
			if got, _ := os.ReadFile(settings); string(got) != `{"theme":"dark","deploymentMode":"3p"}` {
				t.Errorf("its settings were written again: %s", got)
			}
		})
	}
}

func TestClaudeDesktopMigrationRechecksActiveProfile(t *testing.T) {
	setTestHome(t, t.TempDir())
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_HOST", "127.0.0.1:11434")
	targets, err := claudeDesktopTargetPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := configureClaudeDesktopTargets(targets, "http://"+claudeDesktopAppAddr, "ollama", true, nil); err != nil {
		t.Fatal(err)
	}
	target := targets.thirdPartyProfiles[0]
	before, err := os.ReadFile(target.profile)
	if err != nil {
		t.Fatal(err)
	}
	c := &ClaudeDesktop{}
	t.Run("remote Ollama server", func(t *testing.T) {
		t.Setenv("OLLAMA_HOST", "http://192.0.2.1:11434")
		if c.UsesOllamaGateway() {
			t.Fatal("a remote server cannot replace the local gateway")
		}
	})
	if err := c.PrepareMigration(); err == nil {
		t.Fatal("missing model recommendations should defer the restart")
	}
	if err := config.SaveAliases(claudeDesktopIntegrationName, map[string]string{"claude-opus-5": "qwen4"}); err != nil {
		t.Fatal(err)
	}
	if err := c.PrepareMigration(); err != nil {
		t.Fatal(err)
	}
	// The person picked another profile while the restart prompt was up.
	if err := writeClaudeDesktopMeta(target.meta, "custom", "Custom"); err != nil {
		t.Fatal(err)
	}
	if c.UsesOllamaGateway() {
		t.Fatal("should no longer ask to restart Claude")
	}
	if err := c.MoveToServer(); err != nil {
		t.Fatal(err)
	}
	if after, err := os.ReadFile(target.profile); err != nil || string(after) != string(before) || readClaudeDesktopAppliedID(target.meta) != "custom" {
		t.Fatalf("migration changed an inactive profile: %s, %v", after, err)
	}
}

func TestClaudeDesktopConfigureWritesOllamaCloudProfile(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "test-api-key")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.desktopConfig), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.meta), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.desktopConfig, []byte(`{"existing":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.meta, []byte(`{"entries":[{"id":"custom","name":"Custom"}]}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("Configure returned error: %v", err)
	}

	desktopConfig := claudeDesktopReadJSON(t, paths.desktopConfig)
	if desktopConfig["existing"] != true {
		t.Fatalf("existing desktop config key was not preserved: %v", desktopConfig)
	}
	if desktopConfig["deploymentMode"] != "3p" {
		t.Fatalf("deploymentMode = %v, want 3p", desktopConfig["deploymentMode"])
	}
	normalConfig := claudeDesktopReadJSON(t, paths.normalConfig)
	if normalConfig["deploymentMode"] != "3p" {
		t.Fatalf("normal deploymentMode = %v, want 3p", normalConfig["deploymentMode"])
	}

	meta := claudeDesktopReadJSON(t, paths.meta)
	if meta["appliedId"] != claudeDesktopProfileID {
		t.Fatalf("appliedId = %v, want %s", meta["appliedId"], claudeDesktopProfileID)
	}
	entries, _ := meta["entries"].([]any)
	if len(entries) != 2 {
		t.Fatalf("entries len = %d, want 2: %v", len(entries), entries)
	}

	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["inferenceProvider"] != "gateway" {
		t.Fatalf("inferenceProvider = %v, want gateway", profile["inferenceProvider"])
	}
	if want := envconfig.ConnectableHost().String(); profile["inferenceGatewayBaseUrl"] != want {
		t.Fatalf("base URL = %v, want %s", profile["inferenceGatewayBaseUrl"], want)
	}
	if profile["inferenceGatewayApiKey"] != "ollama" {
		t.Fatal("expected local placeholder API key to be written")
	}
	if profile["inferenceGatewayAuthScheme"] != "bearer" {
		t.Fatalf("auth scheme = %v, want bearer", profile["inferenceGatewayAuthScheme"])
	}
	if profile["deploymentDisplayName"] != "Ollama" {
		t.Fatalf("deployment display name = %v, want Ollama", profile["deploymentDisplayName"])
	}
	if profile["disableDeploymentModeChooser"] != true {
		t.Fatalf("disableDeploymentModeChooser = %v, want true", profile["disableDeploymentModeChooser"])
	}
	if profile["chatTabEnabled"] != true {
		t.Fatalf("chatTabEnabled = %v, want true", profile["chatTabEnabled"])
	}
	if profile["autoModeEnabled"] != true {
		t.Fatalf("autoModeEnabled = %v, want true", profile["autoModeEnabled"])
	}
	assertClaudeDesktopEgressHosts(t, profile)
	if profile["disableEssentialTelemetry"] != true {
		t.Fatalf("disableEssentialTelemetry = %v, want true", profile["disableEssentialTelemetry"])
	}
	if profile["disableNonessentialTelemetry"] != true {
		t.Fatalf("disableNonessentialTelemetry = %v, want true", profile["disableNonessentialTelemetry"])
	}
	if _, ok := profile["inferenceModels"]; ok {
		t.Fatalf("inferenceModels should be omitted so Claude can discover models, got %v", profile["inferenceModels"])
	}
}

func TestClaudeDesktopConfigureActivatesNormalProfileLast(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.normalConfig), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.desktopConfig), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.normalConfig, []byte(`{"deploymentMode":"1p","existing":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.desktopConfig, []byte(`{"deploymentMode":`), 0o644); err != nil {
		t.Fatal(err)
	}

	err = (&ClaudeDesktop{}).ConfigureAutodiscovery()
	if err == nil {
		t.Fatal("ConfigureAutodiscovery succeeded with malformed third-party config")
	}
	normal := claudeDesktopReadJSON(t, paths.normalConfig)
	if normal["deploymentMode"] != "1p" || normal["existing"] != true {
		t.Fatalf("normal profile changed before third-party assets were ready: %v", normal)
	}
	if (&ClaudeDesktop{}).UsesOllamaGateway() {
		t.Fatal("failed configuration left Claude routed through Ollama")
	}
}

func TestClaudeDesktopConfigureAutodiscoveryRemovesExistingModelCatalog(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "test-api-key")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.profile, []byte(`{"autoModeEnabled":false,"chatTabEnabled":false,"coworkEgressAllowedHosts":["old.example.com"],"disableEssentialTelemetry":false,"disableNonessentialTelemetry":false,"inferenceModels":["qwen3.5"],"inferenceGatewayApiKey":"old","userOwned":{"keep":true}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("ConfigureAutodiscovery returned error: %v", err)
	}

	profile := claudeDesktopReadJSON(t, paths.profile)
	if _, ok := profile["inferenceModels"]; ok {
		t.Fatalf("inferenceModels should be removed, got %v", profile["inferenceModels"])
	}
	if profile["inferenceGatewayApiKey"] != "ollama" {
		t.Fatal("expected local placeholder API key to replace the old key")
	}
	if profile["chatTabEnabled"] != true {
		t.Fatalf("chatTabEnabled = %v, want true", profile["chatTabEnabled"])
	}
	if profile["autoModeEnabled"] != true {
		t.Fatalf("autoModeEnabled = %v, want true", profile["autoModeEnabled"])
	}
	userOwned, _ := profile["userOwned"].(map[string]any)
	if userOwned["keep"] != true {
		t.Fatalf("user-owned profile state was not preserved: %v", profile)
	}
	assertClaudeDesktopEgressHosts(t, profile)
	if profile["disableEssentialTelemetry"] != true || profile["disableNonessentialTelemetry"] != true {
		t.Fatalf("telemetry flags = %v/%v, want true/true", profile["disableEssentialTelemetry"], profile["disableNonessentialTelemetry"])
	}
	first, err := os.ReadFile(paths.profile)
	if err != nil {
		t.Fatal(err)
	}
	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("second ConfigureAutodiscovery returned error: %v", err)
	}
	second, err := os.ReadFile(paths.profile)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(first, second) {
		t.Fatalf("repeated configuration changed the managed profile:\nfirst: %s\nsecond: %s", first, second)
	}
}

func TestClaudeDesktopConfigureWritesSavedAutoModePreference(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "test-api-key")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}

	if enabled, err := claudeDesktopAutoModePreference(); err != nil || !enabled {
		t.Fatal("auto mode should default to enabled")
	}

	if err := config.SaveIntegrationAutoMode(claudeDesktopIntegrationName, true); err != nil {
		t.Fatal(err)
	}
	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("ConfigureAutodiscovery returned error: %v", err)
	}
	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["autoModeEnabled"] != true {
		t.Fatalf("autoModeEnabled = %v, want true", profile["autoModeEnabled"])
	}

	if err := config.SaveIntegrationAutoMode(claudeDesktopIntegrationName, false); err != nil {
		t.Fatal(err)
	}
	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("ConfigureAutodiscovery returned error: %v", err)
	}
	profile = claudeDesktopReadJSON(t, paths.profile)
	if profile["autoModeEnabled"] != false {
		t.Fatalf("autoModeEnabled = %v, want false", profile["autoModeEnabled"])
	}
}

func TestClaudeDesktopAutoModeDefaultsEnabledForLegacyIntegrationConfig(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)

	if err := config.SaveIntegration(claudeDesktopIntegrationName, []string{"model-a"}); err != nil {
		t.Fatal(err)
	}

	enabled, err := claudeDesktopAutoModePreference()
	if err != nil {
		t.Fatal(err)
	}
	if !enabled {
		t.Fatal("auto mode should default to enabled when a legacy integration has no saved preference")
	}
}

func TestClaudeDesktopConfigurePreservesProfileWhenAutoModePreferenceIsUnreadable(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}
	original := []byte(`{"autoModeEnabled":true,"userOwned":"keep"}`)
	if err := os.WriteFile(paths.profile, original, 0o644); err != nil {
		t.Fatal(err)
	}
	configPath := filepath.Join(tmpDir, ".ollama", "config.json")
	if err := os.MkdirAll(filepath.Dir(configPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(configPath, []byte(`{invalid`), 0o644); err != nil {
		t.Fatal(err)
	}

	err = (&ClaudeDesktop{}).ConfigureAutodiscovery()
	if err == nil || !strings.Contains(err.Error(), "load Claude Desktop auto mode preference") {
		t.Fatalf("ConfigureAutodiscovery error = %v, want unreadable preference error", err)
	}
	got, readErr := os.ReadFile(paths.profile)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if !slices.Equal(got, original) {
		t.Fatalf("profile changed after preference read failure:\ngot:  %s\nwant: %s", got, original)
	}
}

func TestClaudeDesktopWindowsConfigPathsUseLocalAppData(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "windows")
	t.Setenv("LOCALAPPDATA", filepath.Join(tmpDir, "LocalAppData"))

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(tmpDir, "LocalAppData", "Claude-3p", "claude_desktop_config.json"); paths.desktopConfig != want {
		t.Fatalf("desktop config = %q, want %q", paths.desktopConfig, want)
	}
	if want := filepath.Join(tmpDir, "LocalAppData", "Claude", "claude_desktop_config.json"); paths.normalConfig != want {
		t.Fatalf("normal config = %q, want %q", paths.normalConfig, want)
	}
}

func TestClaudeDesktopWindowsConfigPathsFallbackToNestProfile(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "windows")
	local := filepath.Join(tmpDir, "LocalAppData")
	t.Setenv("LOCALAPPDATA", local)
	if err := os.MkdirAll(filepath.Join(local, "Claude Nest-3p"), 0o755); err != nil {
		t.Fatal(err)
	}

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(local, "Claude Nest-3p", "claude_desktop_config.json"); paths.desktopConfig != want {
		t.Fatalf("desktop config = %q, want %q", paths.desktopConfig, want)
	}
}

func TestClaudeDesktopInstalledOnWindowsRecognizesLocalProfileDir(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "windows")
	local := filepath.Join(tmpDir, "LocalAppData")
	t.Setenv("LOCALAPPDATA", local)
	withClaudeDesktopProcessHooks(t, func() bool { return false }, func() error { return nil }, func() error { return nil })
	if err := os.MkdirAll(filepath.Join(local, "Claude-3p"), 0o755); err != nil {
		t.Fatal(err)
	}

	if !ClaudeDesktopInstalled() {
		t.Fatal("expected Claude Desktop to be installed when the Windows profile directory exists")
	}
}

func TestClaudeDesktopInstalledOnDarwinRequiresApp(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	previousStat := claudeDesktopStat
	claudeDesktopStat = func(path string) (os.FileInfo, error) {
		if strings.HasPrefix(path, "/Applications/") {
			return nil, os.ErrNotExist
		}
		return os.Stat(path)
	}
	t.Cleanup(func() { claudeDesktopStat = previousStat })
	if err := os.MkdirAll(filepath.Join(tmpDir, "Library", "Application Support", "Claude"), 0o755); err != nil {
		t.Fatal(err)
	}

	if ClaudeDesktopInstalled() {
		t.Fatal("profile files alone should not make Claude Desktop appear installed on macOS")
	}
}

func TestClaudeDesktopWindowsAppPathFindsAnthropicClaudeInstall(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "windows")
	local := filepath.Join(tmpDir, "LocalAppData")
	t.Setenv("LOCALAPPDATA", local)
	want := filepath.Join(local, "AnthropicClaude", "app-1.2.3", "Claude.exe")
	if err := os.MkdirAll(filepath.Dir(want), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(want, []byte(""), 0o755); err != nil {
		t.Fatal(err)
	}

	if got := claudeDesktopAppPath(); got != want {
		t.Fatalf("claudeDesktopAppPath() = %q, want %q", got, want)
	}
}

func TestWaitForClaudeDesktopExitUsesRunningHook(t *testing.T) {
	withClaudeDesktopPlatform(t, "windows")
	runningChecks := 0
	withClaudeDesktopProcessHooks(t,
		func() bool {
			runningChecks++
			return runningChecks == 1
		},
		func() error { return nil },
		func() error { return nil },
	)

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := waitForClaudeDesktopExit(ctx); err != nil {
		t.Fatalf("waitForClaudeDesktopExit returned error: %v", err)
	}
	if runningChecks < 2 {
		t.Fatalf("expected running hook to be checked until the visible window exits, got %d checks", runningChecks)
	}
}

func TestWaitForClaudeDesktopExitTimesOutDuringCheck(t *testing.T) {
	withClaudeDesktopPlatform(t, "darwin")
	ctx, cancel := context.WithCancel(context.Background())
	claudeDesktopIsRunning = func(ctx context.Context) (bool, error) {
		cancel()
		return false, ctx.Err()
	}
	if err := waitForClaudeDesktopExit(ctx); err == nil || !strings.Contains(err.Error(), "did not quit") {
		t.Fatalf("error = %v, want that Claude did not quit", err)
	}
}

func TestClaudeDesktopWindowsOpenDoesNotFallBackToClaudeCommand(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "windows")
	t.Setenv("LOCALAPPDATA", filepath.Join(tmpDir, "LocalAppData"))

	oldRunningPath := claudeDesktopRunningAppPath
	claudeDesktopRunningAppPath = func() string { return "" }
	t.Cleanup(func() { claudeDesktopRunningAppPath = oldRunningPath })

	err := defaultClaudeDesktopOpenApp()
	if err == nil || !strings.Contains(err.Error(), "Claude Desktop executable was not found") {
		t.Fatalf("defaultClaudeDesktopOpenApp error = %v, want executable-not-found error", err)
	}
}

func TestClaudeDesktopDarwinOpenTargetsDesktopApp(t *testing.T) {
	path := "/Applications/Claude.app"
	if got := claudeDesktopDarwinOpenArgs(path); len(got) != 1 || got[0] != path {
		t.Fatalf("claudeDesktopDarwinOpenArgs(%q) = %q, want explicit app path", path, got)
	}
}

func TestClaudeDesktopConfigureIgnoresCloudAPIKey(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "bad-key")

	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("Configure error = %v", err)
	}

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["inferenceGatewayApiKey"] != "ollama" {
		t.Fatalf("gateway API key = %v, want local placeholder", profile["inferenceGatewayApiKey"])
	}
}

func TestClaudeDesktopConfigureDoesNotRequireAPIKey(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "")
	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("Configure error = %v", err)
	}
}

func TestClaudeDesktopConfigureReplacesExistingAPIKeyWithPlaceholder(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.profile, []byte(`{"inferenceGatewayApiKey":"existing-key"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("ConfigureAutodiscovery returned error: %v", err)
	}
	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["inferenceGatewayApiKey"] != "ollama" {
		t.Fatalf("gateway API key = %v, want local placeholder", profile["inferenceGatewayApiKey"])
	}
}

func TestClaudeDesktopConfigureDoesNotPromptForExistingAPIKey(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	withInteractiveSession(t, true)
	t.Setenv("OLLAMA_API_KEY", "")

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.profile, []byte(`{"inferenceGatewayApiKey":"stale-key"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := (&ClaudeDesktop{}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("ConfigureAutodiscovery returned error: %v", err)
	}
	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["inferenceGatewayApiKey"] != "ollama" {
		t.Fatalf("configured key = %v, want local placeholder", profile["inferenceGatewayApiKey"])
	}
}

func TestClaudeDesktopUsesOllamaGatewayRequiresCoreRoutingSettings(t *testing.T) {
	setTestHome(t, t.TempDir())
	withClaudeDesktopPlatform(t, "darwin")

	c := &ClaudeDesktop{}
	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name   string
		mutate func() error
	}{
		{
			name: "normal deployment mode",
			mutate: func() error {
				return writeClaudeDesktopDeploymentMode(paths.normalConfig, "1p")
			},
		},
		{
			name: "third-party deployment mode",
			mutate: func() error {
				return writeClaudeDesktopDeploymentMode(paths.desktopConfig, "1p")
			},
		},
		{
			name: "applied profile",
			mutate: func() error {
				return writeClaudeDesktopMeta(paths.meta, "custom", "Custom")
			},
		},
		{
			name: "inference provider",
			mutate: func() error {
				profile := claudeDesktopReadJSON(t, paths.profile)
				profile["inferenceProvider"] = "bedrock"
				return writeClaudeDesktopJSON(paths.profile, profile)
			},
		},
		{
			name: "gateway base URL",
			mutate: func() error {
				profile := claudeDesktopReadJSON(t, paths.profile)
				profile["inferenceGatewayBaseUrl"] = "http://127.0.0.1:11434"
				return writeClaudeDesktopJSON(paths.profile, profile)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			targets, err := claudeDesktopTargetPaths()
			if err != nil {
				t.Fatal(err)
			}
			if err := configureClaudeDesktopTargets(targets, "http://"+claudeDesktopAppAddr, "ollama", true, nil); err != nil {
				t.Fatal(err)
			}
			if !c.UsesOllamaGateway() {
				t.Fatal("expected configured Claude Desktop to route through Ollama")
			}
			if err := tt.mutate(); err != nil {
				t.Fatal(err)
			}
			if c.UsesOllamaGateway() {
				t.Fatal("expected core routing drift to stop Ollama routing")
			}
		})
	}
}

func TestClaudeDesktopRestoreSwitchesBackToFirstPartyMode(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	withClaudeDesktopProcessHooks(t, func() bool { return false }, func() error { return nil }, func() error { return nil })

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.meta, []byte(`{"appliedId":"`+claudeDesktopProfileID+`","entries":[{"id":"`+claudeDesktopProfileID+`","name":"Ollama"}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(paths.profile, []byte(`{"autoModeEnabled":true,"coworkEgressAllowedHosts":["github.com"],"deploymentDisplayName":"Ollama","disableDeploymentModeChooser":true,"disableEssentialTelemetry":true,"disableNonessentialTelemetry":true,"inferenceGatewayApiKey":"keep","inferenceProvider":"gateway","inferenceGatewayBaseUrl":"https://ollama.com","inferenceGatewayAuthScheme":"bearer","inferenceModels":["legacy"],"inferenceCustomHeaders":{"X-Ollama-Models":"{}"},"userOwned":"keep"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := (&ClaudeDesktop{}).Restore(); err != nil {
		t.Fatalf("Restore returned error: %v", err)
	}

	desktopConfig := claudeDesktopReadJSON(t, paths.desktopConfig)
	if desktopConfig["deploymentMode"] != "1p" {
		t.Fatalf("deploymentMode = %v, want 1p", desktopConfig["deploymentMode"])
	}
	normalConfig := claudeDesktopReadJSON(t, paths.normalConfig)
	if normalConfig["deploymentMode"] != "1p" {
		t.Fatalf("normal deploymentMode = %v, want 1p", normalConfig["deploymentMode"])
	}
	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["disableDeploymentModeChooser"] != false {
		t.Fatalf("disableDeploymentModeChooser = %v, want false", profile["disableDeploymentModeChooser"])
	}
	if profile["inferenceGatewayApiKey"] != "keep" {
		t.Fatal("restore should leave existing Ollama profile credentials in place")
	}
	if profile["userOwned"] != "keep" {
		t.Fatalf("restore should preserve user-owned profile state: %v", profile)
	}
	for _, key := range []string{"inferenceProvider", "inferenceGatewayBaseUrl", "inferenceGatewayAuthScheme", "deploymentDisplayName", "inferenceModels", "inferenceCustomHeaders", "coworkEgressAllowedHosts", "autoModeEnabled", "disableEssentialTelemetry", "disableNonessentialTelemetry"} {
		if _, ok := profile[key]; ok {
			t.Fatalf("restore should clear stale %s from the Ollama profile: %v", key, profile)
		}
	}
	meta := claudeDesktopReadJSON(t, paths.meta)
	if _, ok := meta["appliedId"]; ok {
		t.Fatalf("restore should clear the applied Ollama third-party profile: %v", meta)
	}
}

func TestClaudeDesktopRestoreRemainsAvailableOnWindows(t *testing.T) {
	setLaunchTestHome(t, t.TempDir())
	localAppData := t.TempDir()
	t.Setenv("LOCALAPPDATA", localAppData)
	withClaudeDesktopPlatform(t, "windows")
	withClaudeDesktopProcessHooks(t, func() bool { return false }, func() error { return nil }, func() error { return nil })

	targets, err := claudeDesktopTargetPaths()
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range targets.normalConfigs {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(`{"deploymentMode":"3p"}`), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, target := range targets.thirdPartyProfiles {
		if err := os.MkdirAll(filepath.Dir(target.profile), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(target.desktopConfig, []byte(`{"deploymentMode":"3p"}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(target.meta, []byte(`{"appliedId":"`+claudeDesktopProfileID+`"}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(target.profile, []byte(`{"inferenceProvider":"gateway","inferenceGatewayBaseUrl":"http://127.0.0.1:11435"}`), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	if err := (&ClaudeDesktop{}).Restore(); err != nil {
		t.Fatalf("Restore returned error: %v", err)
	}
	for _, path := range targets.normalConfigs {
		if got := claudeDesktopReadJSON(t, path)["deploymentMode"]; got != "1p" {
			t.Fatalf("%s deploymentMode = %v, want 1p", path, got)
		}
	}
	for _, target := range targets.thirdPartyProfiles {
		if got := claudeDesktopReadJSON(t, target.desktopConfig)["deploymentMode"]; got != "1p" {
			t.Fatalf("%s deploymentMode = %v, want 1p", target.desktopConfig, got)
		}
		if _, ok := claudeDesktopReadJSON(t, target.profile)["inferenceProvider"]; ok {
			t.Fatalf("%s still contains inferenceProvider", target.profile)
		}
	}
}

func TestClaudeDesktopRunRestartsRunningAppWhenConfirmed(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	restoreConfirm := withLaunchConfirmPolicy(launchConfirmPolicy{yes: true})
	defer restoreConfirm()
	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}

	running := true
	var quitCalls, openCalls int
	withClaudeDesktopProcessHooks(t,
		func() bool { return running },
		func() error {
			quitCalls++
			running = false
			return os.WriteFile(paths.profile, []byte(`{"chatTabEnabled":false}`), 0o644)
		},
		func() error {
			openCalls++
			return nil
		},
	)

	if err := (&ClaudeDesktop{}).Run("qwen3.5", nil, nil); err != nil {
		t.Fatalf("Run returned error: %v", err)
	}
	if quitCalls != 1 || openCalls != 1 {
		t.Fatalf("quit/open calls = %d/%d, want 1/1", quitCalls, openCalls)
	}
	profile := claudeDesktopReadJSON(t, paths.profile)
	if profile["chatTabEnabled"] != true {
		t.Fatalf("chatTabEnabled = %v, want true after Claude shutdown write", profile["chatTabEnabled"])
	}
}

// stubClaudeDesktopAppleScript answers for osascript, so tests never look for or quit
// the real Claude. Claude is running while the returned file exists.
func stubClaudeDesktopAppleScript(t *testing.T, quit string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("the stub is a shell script")
	}
	withClaudeDesktopPlatform(t, "darwin")
	claudeDesktopIsRunning = defaultClaudeDesktopRunning
	dir := t.TempDir()
	running := filepath.Join(dir, "running")
	if err := os.WriteFile(running, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
case "$2" in
*'runningApplicationsWithBundleIdentifier:"com.anthropic.claudefordesktop"'*) ;;
*) echo "unexpected script: $2" >&2; exit 1 ;;
esac
case "$2" in
*"terminate()"*) ` + quit + ` ;;
*) if [ -e "$RUNNING" ]; then echo true; else echo false; fi ;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "osascript"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("RUNNING", running)
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	return running
}

func TestClaudeDesktopDarwinRestart(t *testing.T) {
	running := stubClaudeDesktopAppleScript(t, `rm "$RUNNING"`)
	oldOpen := claudeDesktopOpenApp
	t.Cleanup(func() { claudeDesktopOpenApp = oldOpen })
	var steps []string
	step := func(name string) func() error {
		return func() error {
			if _, err := os.Stat(running); !os.IsNotExist(err) {
				t.Errorf("%s before Claude quit", name)
			}
			steps = append(steps, name)
			return nil
		}
	}
	claudeDesktopOpenApp = step("open")
	if err := restartClaudeDesktop(step("reapply")); err != nil {
		t.Fatal(err)
	}
	if want := []string{"reapply", "open"}; !slices.Equal(steps, want) {
		t.Fatalf("steps = %q, want %q", steps, want)
	}
}

func TestClaudeDesktopDarwinQuitFailureKeepsProfile(t *testing.T) {
	stubClaudeDesktopAppleScript(t, `echo "quit was refused" >&2; exit 1`)
	err := restartClaudeDesktop(func() error {
		t.Error("changed the profile while Claude was still running")
		return nil
	})
	if err == nil || !strings.Contains(err.Error(), "quit was refused") {
		t.Fatalf("error = %v, want the reason from osascript", err)
	}
}

func TestClaudeDesktopRunRejectsExtraArgs(t *testing.T) {
	withClaudeDesktopPlatform(t, "darwin")
	err := (&ClaudeDesktop{}).Run("qwen3.5", nil, []string{"--foo"})
	if err == nil || !strings.Contains(err.Error(), "does not accept extra arguments") {
		t.Fatalf("Run error = %v, want extra args rejection", err)
	}
}

func TestClaudeDesktopConfigureAutodiscoveryPinsModels(t *testing.T) {
	tmpDir := t.TempDir()
	setTestHome(t, tmpDir)
	withClaudeDesktopPlatform(t, "darwin")
	t.Setenv("OLLAMA_API_KEY", "test-api-key")

	models := labelClaudeDesktopModels(map[string]string{"claude-fable-5": "glm-5.2:cloud", "claude-sonnet-4-6": "kimi-k3:cloud"})

	paths, err := claudeDesktopConfigPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(paths.profile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := (&ClaudeDesktop{models: models}).ConfigureAutodiscovery(); err != nil {
		t.Fatalf("ConfigureAutodiscovery returned error: %v", err)
	}

	profile := claudeDesktopReadJSON(t, paths.profile)
	entries, ok := profile["inferenceModels"].([]any)
	if !ok || len(entries) != 2 {
		t.Fatalf("inferenceModels = %v, want two pinned routes", profile["inferenceModels"])
	}
	first, _ := entries[0].(map[string]any)
	if first["name"] != "claude-fable-5" || first["labelOverride"] != "glm-5.2:cloud" {
		t.Fatalf("pinned route = %v, want the model name on claude-fable-5", first)
	}
	if first["anthropicFamilyTier"] != "fable" || first["isFamilyDefault"] != true {
		t.Fatalf("pinned tier metadata = %v", first)
	}
	second, _ := entries[1].(map[string]any)
	if _, ok := second["isFamilyDefault"]; ok {
		t.Fatalf("non-default route should omit isFamilyDefault: %v", second)
	}

	targets, err := claudeDesktopTargetPaths()
	if err != nil {
		t.Fatal(err)
	}
	if err := restoreClaudeDesktopTargets(targets); err != nil {
		t.Fatalf("restore returned error: %v", err)
	}
	restored := claudeDesktopReadJSON(t, paths.profile)
	if _, ok := restored["inferenceModels"]; ok {
		t.Fatalf("restore should drop the pinned list, got %v", restored["inferenceModels"])
	}
}
