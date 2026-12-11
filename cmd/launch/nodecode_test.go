package launch

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/cmd/internal/fileutil"
)

func TestNodecodeString(t *testing.T) {
	n := &Nodecode{}
	if got := n.String(); got != "Nodecode" {
		t.Errorf("String() = %q, want %q", got, "Nodecode")
	}
}

func TestNodecodeFindPath(t *testing.T) {
	n := &Nodecode{}

	t.Run("finds nodecode in PATH", func(t *testing.T) {
		binDir := t.TempDir()
		writeFakeBinary(t, binDir, "nodecode")
		t.Setenv("PATH", binDir)

		got, err := n.findPath()
		if err != nil {
			t.Fatalf("findPath() returned error: %v", err)
		}
		if got == "" {
			t.Fatal("findPath() returned empty path")
		}
	})

	t.Run("falls back to ~/.local/bin on unix", func(t *testing.T) {
		origGOOS := nodecodeGOOS
		nodecodeGOOS = "linux"
		t.Cleanup(func() { nodecodeGOOS = origGOOS })

		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("PATH", t.TempDir())

		localBin := filepath.Join(home, ".local", "bin", "nodecode")
		if err := os.MkdirAll(filepath.Dir(localBin), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(localBin, []byte("#!/bin/sh\n"), 0o755); err != nil {
			t.Fatal(err)
		}

		got, err := n.findPath()
		if err != nil {
			t.Fatalf("findPath() returned error: %v", err)
		}
		if got != localBin {
			t.Errorf("findPath() = %q, want %q", got, localBin)
		}
	})

	t.Run("falls back to LOCALAPPDATA Programs on windows", func(t *testing.T) {
		origGOOS := nodecodeGOOS
		nodecodeGOOS = "windows"
		t.Cleanup(func() { nodecodeGOOS = origGOOS })

		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("PATH", t.TempDir())
		t.Setenv("NODECODE_INSTALL_DIR", "")
		localAppData := filepath.Join(home, "AppData", "Local")
		t.Setenv("LOCALAPPDATA", localAppData)

		winBin := filepath.Join(localAppData, "Programs", "nodecode", "bin", "nodecode.exe")
		if err := os.MkdirAll(filepath.Dir(winBin), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(winBin, []byte("exe"), 0o755); err != nil {
			t.Fatal(err)
		}

		got, err := n.findPath()
		if err != nil {
			t.Fatalf("findPath() returned error: %v", err)
		}
		if got != winBin {
			t.Errorf("findPath() = %q, want %q", got, winBin)
		}
	})

	t.Run("returns error when not installed", func(t *testing.T) {
		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("PATH", t.TempDir())
		t.Setenv("NODECODE_INSTALL_DIR", "")
		t.Setenv("LOCALAPPDATA", filepath.Join(home, "AppData", "Local"))

		_, err := n.findPath()
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), nodecodeInstallURL) {
			t.Errorf("error %q should include install URL %q", err.Error(), nodecodeInstallURL)
		}
	})
}

func TestNodecodeConfigPath(t *testing.T) {
	n := &Nodecode{}

	tests := []struct {
		name          string
		nodecodeHome  string
		activeProfile string
		wantRel       string
	}{
		{
			name:    "default home",
			wantRel: filepath.Join(".nodecode", "config.jsonc"),
		},
		{
			name:          "active profile",
			activeProfile: "work-1\n",
			wantRel:       filepath.Join(".nodecode", "profiles", "work-1", "config.jsonc"),
		},
		{
			name:          "invalid active profile falls back to default",
			activeProfile: "../escape",
			wantRel:       filepath.Join(".nodecode", "config.jsonc"),
		},
		{
			name:         "NODECODE_HOME override",
			nodecodeHome: "custom-home",
			wantRel:      filepath.Join("custom-home", "config.jsonc"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			home := t.TempDir()
			setTestHome(t, home)

			if tt.nodecodeHome != "" {
				t.Setenv("NODECODE_HOME", filepath.Join(home, tt.nodecodeHome))
			} else {
				t.Setenv("NODECODE_HOME", "")
			}

			if tt.activeProfile != "" {
				apPath := filepath.Join(home, ".nodecode", "active-profile")
				if err := os.MkdirAll(filepath.Dir(apPath), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(apPath, []byte(tt.activeProfile), 0o644); err != nil {
					t.Fatal(err)
				}
			}

			got, err := n.configPath()
			if err != nil {
				t.Fatalf("configPath() returned error: %v", err)
			}
			want := filepath.Join(home, tt.wantRel)
			if got != want {
				t.Errorf("configPath() = %q, want %q", got, want)
			}
		})
	}
}

func TestNodecodeConfigure(t *testing.T) {
	n := &Nodecode{}

	t.Run("creates config from scratch and backs up on update", func(t *testing.T) {
		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("NODECODE_HOME", "")
		t.Setenv("OLLAMA_HOST", "http://0.0.0.0:11434")

		if paths := n.Paths(); paths != nil {
			t.Fatalf("Paths() before Configure = %v, want nil", paths)
		}

		if err := n.Configure("qwen3.5"); err != nil {
			t.Fatalf("Configure() returned error: %v", err)
		}

		if got := n.CurrentModel(); got != "qwen3.5" {
			t.Errorf("CurrentModel() = %q, want %q", got, "qwen3.5")
		}
		if paths := n.Paths(); len(paths) != 1 {
			t.Fatalf("Paths() after Configure = %v, want 1 path", paths)
		}

		data, err := os.ReadFile(filepath.Join(home, ".nodecode", "config.jsonc"))
		if err != nil {
			t.Fatal(err)
		}
		var cfg map[string]any
		if err := json.Unmarshal(data, &cfg); err != nil {
			t.Fatalf("written config is invalid JSON: %v", err)
		}
		ollamaCfg := cfg["providers"].(map[string]any)["ollama"].(map[string]any)
		if ollamaCfg["base_url"] != "http://127.0.0.1:11434/v1" {
			t.Errorf("base_url = %v, want http://127.0.0.1:11434/v1 (loopback for 0.0.0.0)", ollamaCfg["base_url"])
		}
		if ollamaCfg["sdk"] != "openai-completions" {
			t.Errorf("sdk = %v, want openai-completions", ollamaCfg["sdk"])
		}
		if ollamaCfg["api_key"] != "ollama" {
			t.Errorf("api_key = %v, want ollama", ollamaCfg["api_key"])
		}

		if err := n.Configure("glm-5.3-flash"); err != nil {
			t.Fatalf("second Configure() returned error: %v", err)
		}
		backups, err := filepath.Glob(filepath.Join(fileutil.BackupDir(), "nodecode", "config.jsonc.*"))
		if err != nil {
			t.Fatal(err)
		}
		if len(backups) == 0 {
			t.Error("expected backup copy under BackupDir()/nodecode/")
		}
	})

	t.Run("preserves non-ollama settings, handles JSONC comments and drops stale ollama auth", func(t *testing.T) {
		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("NODECODE_HOME", "")
		t.Setenv("OLLAMA_HOST", "http://myhost:9999")

		cfgPath := filepath.Join(home, ".nodecode", "config.jsonc")
		if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
			t.Fatal(err)
		}
		existing := `{
  // User comment
  "general": {
    "auxiliary_model": { "provider": "anthropic", "model": "claude-haiku" },
  },
  /* Block comment */
  "providers": {
    "anthropic": { "sdk": "anthropic", "base_url": "https://api.anthropic.com" },
    "ollama": {
      "sdk": "openai-completions",
      "base_url": "http://old-host:11434/v1",
      "api_key": "stale-secret",
      "headers": { "Authorization": "Bearer stale" },
    },
  },
  "mcp": { "enabled": true },
}`
		if err := os.WriteFile(cfgPath, []byte(existing), 0o644); err != nil {
			t.Fatal(err)
		}

		if err := n.Configure("qwen3.5"); err != nil {
			t.Fatalf("Configure() returned error: %v", err)
		}

		data, err := os.ReadFile(cfgPath)
		if err != nil {
			t.Fatal(err)
		}
		var cfg map[string]any
		if err := json.Unmarshal(data, &cfg); err != nil {
			t.Fatalf("parse updated config: %v", err)
		}

		providers := cfg["providers"].(map[string]any)
		anthropicCfg := providers["anthropic"].(map[string]any)
		if anthropicCfg["base_url"] != "https://api.anthropic.com" {
			t.Errorf("anthropic base_url corrupted: %v", anthropicCfg["base_url"])
		}
		ollamaCfg := providers["ollama"].(map[string]any)
		if ollamaCfg["base_url"] != "http://myhost:9999/v1" {
			t.Errorf("ollama base_url = %v, want http://myhost:9999/v1", ollamaCfg["base_url"])
		}
		if ollamaCfg["api_key"] != "ollama" {
			t.Errorf("ollama api_key = %v, want ollama", ollamaCfg["api_key"])
		}
		if _, hasHeaders := ollamaCfg["headers"]; hasHeaders {
			t.Error("stale headers should be cleared when repointing providers.ollama")
		}
		general := cfg["general"].(map[string]any)
		if _, ok := general["auxiliary_model"]; !ok {
			t.Error("expected general.auxiliary_model to be preserved")
		}
		if _, ok := cfg["mcp"]; !ok {
			t.Error("expected top-level mcp config to be preserved")
		}
	})

	t.Run("handles null config without panicking", func(t *testing.T) {
		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("NODECODE_HOME", "")

		cfgPath := filepath.Join(home, ".nodecode", "config.jsonc")
		if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(cfgPath, []byte("null\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		if err := n.Configure("qwen3.5"); err != nil {
			t.Fatalf("Configure() on null config returned error: %v", err)
		}
		if got := n.CurrentModel(); got != "qwen3.5" {
			t.Errorf("CurrentModel() = %q, want qwen3.5", got)
		}
	})

	t.Run("CurrentModel returns empty when host drifted", func(t *testing.T) {
		home := t.TempDir()
		setTestHome(t, home)
		t.Setenv("NODECODE_HOME", "")
		t.Setenv("OLLAMA_HOST", "http://127.0.0.1:11434")

		if err := n.Configure("qwen3.5"); err != nil {
			t.Fatal(err)
		}
		t.Setenv("OLLAMA_HOST", "http://other-host:11434")
		if got := n.CurrentModel(); got != "" {
			t.Errorf("CurrentModel() after host change = %q, want empty", got)
		}
	})
}

func TestNodecodeLaunchArgs(t *testing.T) {
	tests := []struct {
		name  string
		model string
		extra []string
		want  []string
	}{
		{
			name:  "with model",
			model: "qwen3.5",
			want:  []string{"--provider", "ollama", "--model", "qwen3.5"},
		},
		{
			name:  "empty model",
			model: "",
			extra: []string{"--continue"},
			want:  []string{"--continue"},
		},
		{
			name:  "with model and prompt separator",
			model: "qwen3.5",
			extra: []string{"--", "explain --model flag"},
			want:  []string{"--provider", "ollama", "--model", "qwen3.5", "--", "explain --model flag"},
		},
		{
			name:  "respects user-supplied --model",
			model: "qwen3.5",
			extra: []string{"--model", "custom"},
			want:  []string{"--provider", "ollama", "--model", "custom"},
		},
		{
			name:  "respects user-supplied --provider and --model",
			model: "qwen3.5",
			extra: []string{"--provider", "anthropic", "--model", "claude"},
			want:  []string{"--provider", "anthropic", "--model", "claude"},
		},
		{
			name:  "does not inject model flags for help or subcommands",
			model: "qwen3.5",
			extra: []string{"--help"},
			want:  []string{"--help"},
		},
		{
			name:  "does not inject model flags for profile subcommand",
			model: "qwen3.5",
			extra: []string{"profile", "list"},
			want:  []string{"profile", "list"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := nodecodeLaunchArgs(tt.model, tt.extra)
			if !slices.Equal(got, tt.want) {
				t.Errorf("nodecodeLaunchArgs(%q, %v) = %v, want %v", tt.model, tt.extra, got, tt.want)
			}
		})
	}
}

func TestNodecodeLaunchEnv(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "http://0.0.0.0:11434")

	got := nodecodeLaunchEnv([]string{"PATH=/usr/bin", "OLLAMA_HOST=http://0.0.0.0:11434", "HOME=/tmp/test"})
	hostCount := 0
	var hostVal string
	for _, entry := range got {
		k, v, _ := strings.Cut(entry, "=")
		switch k {
		case "OLLAMA_HOST":
			hostCount++
			hostVal = v
		case "NODECODE_API_KEY", "NODECODE_ENDPOINT":
			t.Errorf("unexpected global override env var %s set", k)
		}
	}
	if hostCount != 1 {
		t.Errorf("OLLAMA_HOST appeared %d times, want 1", hostCount)
	}
	if hostVal != "http://127.0.0.1:11434" {
		t.Errorf("OLLAMA_HOST = %q, want http://127.0.0.1:11434", hostVal)
	}
}

func TestNodecodeStripJSONCUnterminatedBlockComment(t *testing.T) {
	home := t.TempDir()
	setTestHome(t, home)
	t.Setenv("NODECODE_HOME", "")

	cfgPath := filepath.Join(home, ".nodecode", "config.jsonc")
	if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cfgPath, []byte(`{"general": {}} /*/ unterminated`), 0o644); err != nil {
		t.Fatal(err)
	}

	n := &Nodecode{}
	if err := n.Configure("qwen3.5"); err == nil {
		t.Fatal("expected parse error for unterminated block comment, got nil")
	}
}

func TestNodecodeRunPassesArgsAndConnectableHost(t *testing.T) {
	home := t.TempDir()
	setTestHome(t, home)
	t.Setenv("NODECODE_HOME", "")
	t.Setenv("OLLAMA_HOST", "http://0.0.0.0:11434")

	binDir := t.TempDir()
	outFile := filepath.Join(t.TempDir(), "captured.txt")
	binPath := filepath.Join(binDir, "nodecode")
	script := "#!/bin/sh\nprintf 'HOST=%s\\nARGS=%s\\n' \"$OLLAMA_HOST\" \"$*\" > \"" + outFile + "\"\n"
	if runtime.GOOS == "windows" {
		binPath = filepath.Join(binDir, "nodecode.bat")
		script = "@echo off\r\n> \"" + outFile + "\" echo HOST=%OLLAMA_HOST%\r\n>> \"" + outFile + "\" echo ARGS=%*\r\n"
	}
	if err := os.WriteFile(binPath, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir)

	n := &Nodecode{}
	if err := n.Run("qwen3.5", nil, []string{"--", "hello"}); err != nil {
		t.Fatalf("Run() returned error: %v", err)
	}

	gotBytes, err := os.ReadFile(outFile)
	if err != nil {
		t.Fatal(err)
	}
	got := strings.ReplaceAll(string(gotBytes), "\r\n", "\n")
	if !strings.Contains(got, "HOST=http://127.0.0.1:11434\n") {
		t.Errorf("captured env = %q, want HOST=http://127.0.0.1:11434", got)
	}
	if !strings.Contains(got, "ARGS=--provider ollama --model qwen3.5 -- hello\n") {
		t.Errorf("captured args = %q, want ARGS=--provider ollama --model qwen3.5 -- hello", got)
	}
}
