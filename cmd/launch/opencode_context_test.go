package launch

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/spf13/cobra"
)

func TestLaunchCmdOpenCodeV1(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell wrapper")
	}
	for _, tc := range []struct {
		name, model, recent, wantModel string
		empty                          bool
	}{
		{name: "open with an installed agent model", wantModel: "local:latest"},
		{name: "reuse the recent Ollama model", recent: "previous:7b", wantModel: "previous:7b"},
		{name: "fall back when the recent model disappeared", recent: "removed:latest", wantModel: "local:latest"},
		{name: "open without installed models", empty: true},
		{name: "open with the requested model", model: "local", recent: "previous:7b", wantModel: "local:latest"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setTestHome(t, t.TempDir())
			withInteractiveSession(t, true)
			withLauncherHooks(t)
			DefaultMultiSelectorWithUpdates = nil
			DefaultMultiSelector = func(_ string, _ []SelectionItem, _ []string) ([]string, error) {
				t.Fatal("launch opened Ollama's model picker")
				return nil, nil
			}
			if tc.recent != "" {
				statePath, err := openCodeStatePath()
				if err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll(filepath.Dir(statePath), 0o755); err != nil {
					t.Fatal(err)
				}
				state := fmt.Sprintf(`{"recent":[{"providerID":"opencode","modelID":"big-pickle"},{"providerID":"ollama","modelID":%q}]}`, tc.recent)
				if err := os.WriteFile(statePath, []byte(state), 0o644); err != nil {
					t.Fatal(err)
				}
			}

			var loadRequests atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/experimental/model-recommendations":
					fmt.Fprint(w, `{"recommendations":[{"model":"local","context_length":131072,"max_output_tokens":1024}]}`)
				case "/api/tags":
					if tc.empty {
						fmt.Fprint(w, `{"models":[]}`)
					} else {
						fmt.Fprint(w, `{"models":[
							{"name":"embedding:latest","capabilities":["embedding"]},
							{"name":"remote-alias:latest","remote_model":"cloud-backend","capabilities":["completion","tools"]},
							{"name":"previous:7b","capabilities":["completion"]},
							{"name":"local:latest","capabilities":["completion","tools"],"details":{"context_length":131072}}
						]}`)
					}
				case "/api/show":
					fmt.Fprint(w, `{}`)
				case "/api/status":
					fmt.Fprint(w, `{"cloud":{"disabled":true}}`)
				case "/api/generate":
					loadRequests.Add(1)
					var request api.GenerateRequest
					if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
						t.Errorf("decode model load: %v", err)
					} else if request.Model != tc.wantModel || request.Prompt != "" {
						t.Errorf("expected a load-only request for %q, got model %q with prompt %q", tc.wantModel, request.Model, request.Prompt)
					}
					fmt.Fprint(w, `{"done":true,"done_reason":"load"}`)
				case "/api/ps":
					fmt.Fprintf(w, `{"models":[{"name":%q,"context_length":65536}]}`, tc.wantModel)
				default:
					t.Errorf("unexpected request: %s", r.URL.Path)
					http.NotFound(w, r)
				}
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)

			bin := t.TempDir()
			output := filepath.Join(bin, "inline-config")
			t.Setenv("PATH", bin)
			t.Setenv("TEST_OPENCODE_INLINE", output)
			t.Setenv("TEST_OPENCODE_MODEL", tc.wantModel)
			script := `#!/bin/sh
if [ "$1" = --version ]; then
    echo '1.19.3'
    exit 0
fi
if [ -n "$TEST_OPENCODE_MODEL" ]; then
    [ "$#" = 2 ] && [ "$1" = --model ] && [ "$2" = "ollama/$TEST_OPENCODE_MODEL" ] || exit 2
else
    [ "$#" = 0 ] || exit 3
fi
printf '%s' "$OPENCODE_CONFIG_CONTENT" > "$TEST_OPENCODE_INLINE"
`
			if err := os.WriteFile(filepath.Join(bin, "opencode"), []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			var stderr strings.Builder
			cmd := LaunchCmd(func(*cobra.Command, []string) error {
				if tc.model == "" && stderr.String() != "Starting OpenCode...\n" {
					t.Errorf("startup message before server check = %q", stderr.String())
				}
				return nil
			}, nil)
			cmd.SetErr(&stderr)
			args := []string{"opencode"}
			if tc.model != "" {
				args = append(args, "--model", tc.model)
			}
			cmd.SetArgs(args)
			if err := cmd.Execute(); err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(output)
			if err != nil {
				t.Fatal(err)
			}
			if tc.empty {
				if len(data) != 0 {
					t.Fatalf("unexpected config for an empty Ollama catalog: %s", data)
				}
				if count := loadRequests.Load(); count != 0 {
					t.Fatalf("empty catalog triggered %d model loads", count)
				}
				return
			}
			if count := loadRequests.Load(); count != 1 {
				t.Fatalf("launch triggered %d model loads, want one", count)
			}
			var config struct {
				Model    *string
				Provider map[string]struct {
					Options struct{ BaseURL string }
					Models  map[string]struct {
						Limit struct{ Context, Input, Output int }
					}
				}
			}
			if err := json.Unmarshal(data, &config); err != nil {
				t.Fatal(err)
			}
			provider := config.Provider["ollama"]
			_, ok := provider.Models["local:latest"]
			if !ok || provider.Options.BaseURL != server.URL+"/v1" {
				t.Fatalf("missing Ollama provider or installed model: %s", data)
			}
			if _, found := provider.Models["remote-alias:latest"]; found && tc.model == "" {
				t.Fatalf("plain launch exposed a remote alias with Cloud disabled: %s", data)
			}
			if config.Model == nil || *config.Model != "ollama/"+tc.wantModel {
				t.Fatalf("expected to open with Ollama model %q in %s", tc.wantModel, data)
			}
			limit := provider.Models[tc.wantModel].Limit
			wantOutput := 8192
			if tc.wantModel == "local:latest" {
				wantOutput = 1024
			}
			if limit.Context != 65536 || limit.Input != 65536 || limit.Output != wantOutput {
				t.Fatalf("unexpected V1 launch config: %s", data)
			}
		})
	}
}

func TestOpenCodeRunContentLoadedContext(t *testing.T) {
	for _, fromEdit := range []bool{false, true} {
		t.Run(map[bool]string{false: "saved configuration", true: "fresh edit"}[fromEdit], func(t *testing.T) {
			setTestHome(t, t.TempDir())
			models := []LaunchModel{
				{Name: "selected", ContextLength: 131072, Details: api.ModelDetails{ContextLength: 131072}},
				{Name: "other", ContextLength: 65536, MaxOutputTokens: 4096},
				{Name: "cloud-alias", Remote: true, ContextLength: 262144, MaxOutputTokens: 32768},
			}
			o := &openCodeV1{}
			var loaded []string
			previous := openCodeLoadedContextLength
			openCodeLoadedContextLength = func(name string) (int, error) {
				loaded = append(loaded, name)
				return 8192, nil
			}
			t.Cleanup(func() { openCodeLoadedContextLength = previous })
			if fromEdit {
				if err := o.Edit(models); err != nil {
					t.Fatal(err)
				}
				if len(loaded) != 0 {
					t.Fatalf("Edit loaded models: %v", loaded)
				}
			}
			before := o.resolveContent("selected", models)
			after, err := o.runContent("selected", models)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(loaded, []string{"selected"}) {
				t.Fatalf("loaded = %v, want selected only", loaded)
			}
			var expected, got map[string]any
			if err := json.Unmarshal([]byte(before), &expected); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal([]byte(after), &got); err != nil {
				t.Fatal(err)
			}
			entry := expected["provider"].(map[string]any)["ollama"].(map[string]any)["models"].(map[string]any)["selected"].(map[string]any)
			entry["limit"] = map[string]any{"context": float64(8192), "input": float64(8192), "output": float64(2048)}
			if !reflect.DeepEqual(got, expected) {
				t.Fatalf("runtime config changed beyond selected limits:\ngot %s", after)
			}
			if models[0].ContextLength != 131072 || models[0].Details.ContextLength != 131072 || o.resolveContent("selected", models) != before {
				t.Fatal("runtime limits mutated inventory or cached configuration")
			}
		})
	}
}

func TestOpenCodeRunContentSkipsCloud(t *testing.T) {
	setTestHome(t, t.TempDir())
	previous := openCodeLoadedContextLength
	openCodeLoadedContextLength = func(name string) (int, error) {
		t.Fatalf("cloud model %q was loaded locally", name)
		return 0, nil
	}
	t.Cleanup(func() { openCodeLoadedContextLength = previous })
	for _, primary := range []LaunchModel{
		{Name: "glm-5:cloud", ContextLength: 202752, MaxOutputTokens: 131072},
		{Name: "cloud-alias", Remote: true, ContextLength: 131072, MaxOutputTokens: 8192},
	} {
		o := &openCodeV1{}
		models := []LaunchModel{primary, {Name: "local", ContextLength: 32768}}
		before := o.resolveContent(primary.Name, models)
		after, err := o.runContent(primary.Name, models)
		if err != nil || after != before {
			t.Fatalf("cloud config changed: %s, %v", after, err)
		}
	}
}

func TestOpenCodeConfiguredLimitsInvalid(t *testing.T) {
	for _, data := range []string{
		`{`,
		`[`,
		`{"provider":{"ollama":{"models":{"local":{"limit":{"input":"invalid"}}}}}}`,
		`[{"type":"document","info":{"providers":{"ollama":{"models":{"local":{"limit":{"output":"invalid"}}}}}}}]`,
	} {
		if _, err := openCodeConfiguredLimits([]byte(data)); err == nil {
			t.Errorf("accepted invalid model limits: %s", data)
		}
	}
}

func TestOpenCodeRunContentOutputBudget(t *testing.T) {
	setTestHome(t, t.TempDir())
	previous := openCodeLoadedContextLength
	t.Cleanup(func() { openCodeLoadedContextLength = previous })
	for _, tt := range []struct {
		context, knownOutput, savedInput, savedOutput, wantInput, wantOutput int
	}{
		{1024, 0, 0, 0, 1024, 256},
		{2048, 0, 0, 0, 2048, 512},
		{16384, 0, 0, 0, 16384, 4096},
		{65536, 0, 0, 0, 65536, 8192},
		{16384, 1024, 0, 0, 16384, 1024},
		{8192, 0, 131072, 0, 8192, 2048},
		{8192, 0, 131072, 1024, 8192, 1024},
		{8192, 0, 4096, 1024, 4096, 1024},
		{8192, 0, 131072, 32768, 8192, 2048},
	} {
		openCodeLoadedContextLength = func(string) (int, error) { return tt.context, nil }
		openCodeReadConfig = func(string) ([]byte, error) {
			return fmt.Appendf(nil, `{"provider":{"ollama":{"models":{"local":{"limit":{"context":131072,"input":%d,"output":%d}}}}}}`, tt.savedInput, tt.savedOutput), nil
		}
		content, err := (&openCodeV1{}).runContent("local", []LaunchModel{{Name: "local", ContextLength: 131072, MaxOutputTokens: tt.knownOutput}})
		if err != nil {
			t.Fatal(err)
		}
		var cfg struct {
			Provider map[string]struct {
				Models map[string]struct {
					Limit struct{ Context, Input, Output int }
				}
			}
		}
		if err := json.Unmarshal([]byte(content), &cfg); err != nil {
			t.Fatal(err)
		}
		limit := cfg.Provider["ollama"].Models["local"].Limit
		want := struct{ Context, Input, Output int }{tt.context, tt.wantInput, tt.wantOutput}
		if limit != want {
			t.Fatalf("limit = %+v, want %+v", limit, want)
		}
	}
}

func TestOpenCodeRunContentConfigFailure(t *testing.T) {
	setTestHome(t, t.TempDir())
	previous := openCodeLoadedContextLength
	openCodeLoadedContextLength = func(string) (int, error) { return 8192, nil }
	t.Cleanup(func() { openCodeLoadedContextLength = previous })
	configErr := errors.New("configuration unavailable")
	openCodeReadConfig = func(string) ([]byte, error) { return nil, configErr }
	content, err := (&openCodeV1{}).runContent("local", []LaunchModel{{Name: "local"}})
	if content != "" || !errors.Is(err, configErr) {
		t.Fatalf("configuration failure allowed launch or lost its cause: %q, %v", content, err)
	}
}

func TestOpenCodeRunConfigDiagnostic(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell wrapper")
	}
	for _, tt := range []struct {
		name, diagnostic string
		want             []string
	}{
		{
			name:       "invalid field",
			diagnostic: "\x1b[91m\x1b[1mError: \x1b[0mConfiguration is invalid at %s: private diagnostic SYNTHETIC_SECRET\n↳ Expected string | undefined, got {\"apiKey\":\"SYNTHETIC_SECRET\"} model\n↳ Expected number, got \"SYNTHETIC_SECRET\" provider.ollama.models.local.limit.input\n",
			want:       []string{"%s", "model", "provider.ollama.models.local.limit.input"},
		},
		{
			name:       "invalid root",
			diagnostic: "Error: Configuration is invalid at %s\n↳ Expected Config, got SYNTHETIC_SECRET \n",
			want:       []string{"%s"},
		},
		{
			name:       "invalid JSONC",
			diagnostic: "Error: Config file at %s is not valid JSON(C): SYNTHETIC_SECRET\n--- JSONC Input ---\n{\"apiKey\":\"SYNTHETIC_SECRET\", invalid}\n",
			want:       []string{"%s", "not valid JSON(C)"},
		},
		{
			name:       "unknown diagnostic",
			diagnostic: "Unexpected error: SYNTHETIC_SECRET\n",
		},
		{
			name:       "oversized diagnostic",
			diagnostic: "Error: Configuration is invalid at %s\n↳ Expected string, got " + strings.Repeat("SYNTHETIC_SECRET ", 6000) + "model\n",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			setTestHome(t, dir)
			path := filepath.Join(dir, "my config.jsonc")
			diagnostic := strings.ReplaceAll(tt.diagnostic, "%s", path)
			t.Setenv("OPENCODE_TEST_DIAGNOSTIC", diagnostic)
			script := "#!/bin/sh\n[ \"$1 $2\" = 'debug config' ] || exit 99\nprintf '%s' 'SYNTHETIC_SECRET'\nprintf '%s' \"$OPENCODE_TEST_DIAGNOSTIC\" >&2\nexit 1\n"
			if err := os.WriteFile(filepath.Join(dir, "opencode"), []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			t.Setenv("PATH", dir)
			previous := openCodeLoadedContextLength
			openCodeLoadedContextLength = func(string) (int, error) { return 8192, nil }
			t.Cleanup(func() { openCodeLoadedContextLength = previous })
			openCodeReadConfig = readOpenCodeConfig
			var err error
			stderr := captureStderr(t, func() {
				runner := &openCodeV1{binary: openCodeBinary{path: filepath.Join(dir, "opencode"), version: "v1.19.3"}}
				err = runner.Run("local", []LaunchModel{{Name: "local"}}, nil)
			})
			var exitErr *exec.ExitError
			if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
				t.Fatalf("config failure allowed launch or lost its cause: %v", err)
			}
			want := append([]string{"opencode debug config"}, tt.want...)
			for _, text := range want {
				text = strings.ReplaceAll(text, "%s", path)
				if !strings.Contains(err.Error(), text) {
					t.Errorf("config error %q does not identify %q", err, text)
				}
			}
			if strings.Contains(err.Error()+stderr, "SYNTHETIC_") {
				t.Fatal("config diagnostic exposed a rejected value or config contents")
			}
		})
	}
}

func TestOpenCodeReadConfigBoundsDescendantWait(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell wrapper")
	}
	dir := t.TempDir()
	setTestHome(t, dir)
	// Like the npm launcher, the wrapper starts a child with inherited output.
	if err := os.WriteFile(filepath.Join(dir, "opencode"), []byte("#!/bin/sh\nsleep 10 &\nwait\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	started := time.Now()
	_, err := readOpenCodeConfig(filepath.Join(dir, "opencode"))
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("lookup error = %v, want deadline exceeded", err)
	}
	if elapsed := time.Since(started); elapsed > 9*time.Second {
		t.Fatalf("lookup waited for descendant output after cancellation: %v", elapsed)
	}
}

func TestOpenCodeRunContentUnknownAllocationKeepsConfig(t *testing.T) {
	setTestHome(t, t.TempDir())
	previous := openCodeLoadedContextLength
	openCodeLoadedContextLength = func(string) (int, error) { return 0, nil }
	t.Cleanup(func() { openCodeLoadedContextLength = previous })
	for _, knownOutput := range []int{0, 4096} {
		o := &openCodeV1{}
		models := []LaunchModel{{Name: "local", ContextLength: 131072, MaxOutputTokens: knownOutput}}
		before := o.resolveContent("local", models)
		warning := captureStderr(t, func() {
			content, err := o.runContent("local", models)
			if err != nil || content != before {
				t.Fatalf("unknown allocation changed launch config: %q, %v", content, err)
			}
		})
		if strings.Count(warning, "Warning:") != 1 || !strings.Contains(warning, "local") {
			t.Fatalf("expected one warning identifying the model, got %q", warning)
		}
	}
}

func TestOpenCodeRunContentLoadFailurePreservesCause(t *testing.T) {
	setTestHome(t, t.TempDir())
	previous := openCodeLoadedContextLength
	loadErr := errors.New("model requires more system memory")
	openCodeLoadedContextLength = func(string) (int, error) { return 0, loadErr }
	t.Cleanup(func() { openCodeLoadedContextLength = previous })
	content, err := (&openCodeV1{}).runContent("local", []LaunchModel{{Name: "local"}})
	if content != "" || !errors.Is(err, loadErr) || !strings.Contains(err.Error(), "local") {
		t.Fatalf("load error lost its cause or allowed launch: %q, %v", content, err)
	}
}

func TestOpenCodeRunContentLatestAlias(t *testing.T) {
	setTestHome(t, t.TempDir())
	previous := openCodeLoadedContextLength
	openCodeLoadedContextLength = func(name string) (int, error) {
		if name != "local:latest" {
			t.Fatalf("loaded %q, want canonical selected model", name)
		}
		return 8192, nil
	}
	t.Cleanup(func() { openCodeLoadedContextLength = previous })
	openCodeReadConfig = func(string) ([]byte, error) {
		return []byte(`{"provider":{"ollama":{"models":{
			"local":{"limit":{"input":4096,"output":1024}},
			"local:latest":{"limit":{"input":16384,"output":8192}},
			"local:7b":{"limit":{"input":128,"output":32}}
		}}}}`), nil
	}
	content, err := (&openCodeV1{}).runContent("local", []LaunchModel{{Name: "local:latest"}})
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal([]byte(content), &cfg); err != nil {
		t.Fatal(err)
	}
	limit := cfg["provider"].(map[string]any)["ollama"].(map[string]any)["models"].(map[string]any)["local:latest"].(map[string]any)["limit"]
	want := map[string]any{"context": float64(8192), "input": float64(4096), "output": float64(1024)}
	if !reflect.DeepEqual(limit, want) {
		t.Fatalf("canonical model limits = %v, want %v", limit, want)
	}
}

func TestOpenCodeConfigureOnlySkipsLoad(t *testing.T) {
	setTestHome(t, t.TempDir())
	previousLoad, previousConfirm := openCodeLoadedContextLength, DefaultConfirmPrompt
	openCodeLoadedContextLength = func(name string) (int, error) {
		t.Fatalf("configuration-only loaded %q", name)
		return 0, nil
	}
	DefaultConfirmPrompt = func(prompt string, _ ConfirmOptions) (bool, error) {
		if prompt != "Launch OpenCode now?" {
			t.Fatalf("unexpected prompt: %s", prompt)
		}
		return false, nil
	}
	t.Cleanup(func() {
		openCodeLoadedContextLength, DefaultConfirmPrompt = previousLoad, previousConfirm
	})
	o := &openCodeV1{}
	models := []LaunchModel{{Name: "local", ContextLength: 131072}}
	if err := o.Edit(models); err != nil {
		t.Fatal(err)
	}
	if err := launchAfterConfiguration("opencode", o, "local", models, IntegrationLaunchRequest{ConfigureOnly: true}); err != nil {
		t.Fatal(err)
	}
}

func TestOpenCodeRunForwardsArgsWithoutPreload(t *testing.T) {
	setTestHome(t, t.TempDir())
	bin := t.TempDir()
	writeFakeBinary(t, bin, "opencode")
	output := filepath.Join(bin, "env-and-args")
	t.Setenv("OPENCODE_LAUNCH_TEST_OUTPUT", output)
	if runtime.GOOS != "windows" {
		if err := os.WriteFile(filepath.Join(bin, "opencode"), []byte("#!/bin/sh\nprintf '%s\\n' \"$OPENCODE_CONFIG_CONTENT\" \"$@\" > \"$OPENCODE_LAUNCH_TEST_OUTPUT\"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", bin)
	previous := openCodeLoadedContextLength
	openCodeLoadedContextLength = func(model string) (int, error) {
		t.Errorf("unexpected load of %q", model)
		return 0, errors.New("model does not fit in memory")
	}
	previousReadConfig := openCodeReadConfig
	t.Cleanup(func() {
		openCodeLoadedContextLength = previous
		openCodeReadConfig = previousReadConfig
	})
	models := []LaunchModel{{Name: "local"}, {Name: "other"}}
	path, ok := findOpenCode()
	if !ok {
		t.Fatal("test OpenCode executable is missing")
	}
	o := &openCodeV1{binary: openCodeBinary{path: path, version: "v1.18.35"}}
	before := o.resolveContent("local", models)
	checkChild := func(content string, args []string) {
		t.Helper()
		if runtime.GOOS == "windows" {
			return
		}
		got, err := os.ReadFile(output)
		if err != nil {
			t.Fatal(err)
		}
		want := strings.Join(append([]string{content}, args...), "\n") + "\n"
		if string(got) != want {
			t.Fatalf("child environment and arguments = %q, want %q", got, want)
		}
	}
	for _, args := range [][]string{
		{"--help"},
		{"--version"},
		{"serve"},
		{"debug", "config"},
		{"run", "hello"},
		{"--model", "ollama/other"},
		{"run", "-m", "other/model", "hello"},
		{"--continue"},
		{"--session", "session-id"},
		{"--agent", "custom"},
		{"project"},
		{"--new-option"},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			original := append([]string(nil), args...)
			content, err := o.runContent("local", models, args...)
			if err != nil || content != before {
				t.Fatalf("forwarded arguments changed the configuration: %q, %v", content, err)
			}
			if err := o.Run("local", models, args); err != nil {
				t.Fatal(err)
			}
			checkChild(before, args)
			if !reflect.DeepEqual(args, original) {
				t.Fatal("modified caller-owned arguments")
			}
		})
	}
	openCodeLoadedContextLength = func(string) (int, error) { return 8192, nil }
	openCodeReadConfig = func(string) ([]byte, error) { return []byte(`{}`), nil }
	models[0].Name = "local:latest"
	content, err := o.runContent("local", models)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(content, `"model":"ollama/local:latest"`) {
		t.Fatalf("selected model missing from inline config: %s", content)
	}
	if err := o.Run("local", models, nil); err != nil {
		t.Fatal(err)
	}
	checkChild(content, []string{"--model", "ollama/local:latest"})
}

type openCodeContentRunner struct {
	openCodeV1
	content string
}

func (o *openCodeContentRunner) Run(model string, models []LaunchModel, args []string) (err error) {
	o.content, err = o.runContent(model, models, args...)
	return err
}

func TestOpenCodeLaunchRecommendationOutputCeiling(t *testing.T) {
	for _, metadataAvailable := range []bool{true, false} {
		t.Run(fmt.Sprintf("context metadata available=%t", metadataAvailable), func(t *testing.T) {
			setTestHome(t, t.TempDir())
			bin := t.TempDir()
			writeFakeBinary(t, bin, "opencode")
			t.Setenv("PATH", bin)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/experimental/model-recommendations":
					fmt.Fprint(w, `{"recommendations":[{"model":"local","context_length":131072,"max_output_tokens":1024}]}`)
				case "/api/tags":
					fmt.Fprint(w, `{"models":[{"name":"local:latest","details":{"context_length":131072}}]}`)
				case "/api/show":
					fmt.Fprint(w, `{}`)
				case "/api/status":
					fmt.Fprint(w, `{"cloud":{"disabled":true}}`)
				case "/api/generate":
					fmt.Fprint(w, `{"done":true,"done_reason":"load"}`)
				case "/api/ps":
					if !metadataAvailable {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					fmt.Fprint(w, `{"models":[{"name":"local:latest","context_length":65536}]}`)
				default:
					t.Errorf("unexpected request: %s", r.URL.Path)
					http.NotFound(w, r)
				}
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)
			client, err := newLauncherClient(defaultLaunchPolicy(false, false))
			if err != nil {
				t.Fatal(err)
			}
			o := &openCodeContentRunner{}
			if err := client.launchEditorIntegration(t.Context(), "opencode", o, o, nil, IntegrationLaunchRequest{ModelOverride: "local"}); err != nil {
				t.Fatal(err)
			}
			var cfg map[string]any
			if err := json.Unmarshal([]byte(o.content), &cfg); err != nil {
				t.Fatal(err)
			}
			entry := cfg["provider"].(map[string]any)["ollama"].(map[string]any)["models"].(map[string]any)["local:latest"].(map[string]any)
			if metadataAvailable {
				limit := entry["limit"].(map[string]any)
				if limit["context"] != float64(65536) || limit["output"] != float64(1024) {
					t.Fatalf("lost the known smaller output ceiling: %s", o.content)
				}
			} else if o.content != o.configContent || entry["limit"] != nil {
				t.Fatalf("recommendations altered fallback configuration: %s", o.content)
			}
			if client.inventory.models[0].ContextLength != 131072 || client.inventory.models[0].MaxOutputTokens != 0 {
				t.Fatal("runtime output ceiling mutated the original inventory")
			}
		})
	}
}
