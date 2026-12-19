package launch

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/cmd/internal/fileutil"
	"github.com/ollama/ollama/envconfig"
	"gopkg.in/yaml.v3"
)

// MCode implements Runner for MiniMax Code (mcode) CLI integration.
type MCode struct{}

const (
	mcodeProviderKey    = "ollama"
	mcodeNpmPackage     = "@minimax-ai/code"
	mcodeAPIKey         = "ollama"
	mcodeDefaultContext = 32768
	mcodeDefaultOutput  = 8192
)

var mcodeGOOS = runtime.GOOS

func (m *MCode) String() string { return "MiniMax Code" }

func (m *MCode) Run(model string, models []LaunchModel, args []string) error {
	if strings.TrimSpace(model) == "" {
		return fmt.Errorf("model is required")
	}

	bin, err := ensureMCodeInstalled()
	if err != nil {
		return err
	}

	if err := writeMCodeConfig(model, models); err != nil {
		return fmt.Errorf("failed to configure mcode: %w", err)
	}

	cmd := exec.Command(bin, append([]string{"-m", mcodeModelAlias(model)}, args...)...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func (m *MCode) ConfigureOnly(model string, models []LaunchModel) error {
	return writeMCodeConfig(model, models)
}

func mcodeModelAlias(model string) string {
	return "custom_provider:" + mcodeProviderKey + "/" + model
}

func mcodeBaseURL() string {
	return strings.TrimRight(envconfig.ConnectableHost().String(), "/") + "/v1"
}

func mcodeConfigPath() (string, error) {
	if dir := strings.TrimSpace(os.Getenv("MINIMAX_DATA_DIR")); dir != "" {
		return filepath.Join(dir, "config.yaml"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".minimax", "config.yaml"), nil
}

func writeMCodeConfig(primary string, models []LaunchModel) error {
	if strings.TrimSpace(primary) == "" {
		return fmt.Errorf("model is required")
	}

	path, err := mcodeConfigPath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}

	cfg := make(map[string]any)
	if data, err := os.ReadFile(path); err == nil {
		if err := yaml.Unmarshal(data, &cfg); err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		if cfg == nil {
			cfg = make(map[string]any)
		}
	} else if !os.IsNotExist(err) {
		return err
	}

	providers, _ := cfg["custom_provider"].(map[string]any)
	if providers == nil {
		providers = make(map[string]any)
		cfg["custom_provider"] = providers
	}

	models = mcodeCatalogModels(primary, models)
	modelEntries := make(map[string]any, len(models))
	for _, model := range models {
		modelEntries[model.Name] = mcodeModelEntry(model)
	}

	providers[mcodeProviderKey] = map[string]any{
		"name":    "Ollama",
		"kind":    "custom",
		"enabled": true,
		"api":     "openai-completions",
		"options": map[string]any{
			"apiKey":   mcodeAPIKey,
			"baseURL":  mcodeBaseURL(),
			"authMode": "api-key",
		},
		"models": modelEntries,
	}
	cfg["defaultModel"] = mcodeModelAlias(primary)

	data, err := yaml.Marshal(cfg)
	if err != nil {
		return err
	}
	return fileutil.WriteWithBackup(path, data, "mcode")
}

func mcodeCatalogModels(primary string, models []LaunchModel) []LaunchModel {
	ordered := make([]LaunchModel, 0, len(models)+1)
	seen := map[string]bool{}
	appendModel := func(name string) {
		if name == "" || seen[name] {
			return
		}
		seen[name] = true
		if model, ok := findLaunchModel(models, name); ok {
			ordered = append(ordered, model)
			return
		}
		ordered = append(ordered, fallbackLaunchModel(name))
	}
	appendModel(primary)
	for _, model := range models {
		appendModel(model.Name)
	}
	return ordered
}

func mcodeModelEntry(model LaunchModel) map[string]any {
	contextLimit := model.ContextLength
	if contextLimit <= 0 {
		contextLimit = mcodeDefaultContext
	}
	outputLimit := model.MaxOutputTokens
	if outputLimit <= 0 {
		outputLimit = min(contextLimit, mcodeDefaultOutput)
	}
	return map[string]any{
		"limit": map[string]any{
			"context": contextLimit,
			"output":  outputLimit,
		},
	}
}

func findMCodeBinary() (string, error) {
	if path, err := exec.LookPath("mcode"); err == nil {
		return path, nil
	}

	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}

	var candidates []string
	switch mcodeGOOS {
	case "windows":
		candidates = []string{
			filepath.Join(mcodeWindowsAppData(home), "npm", "mcode.cmd"),
			filepath.Join(mcodeWindowsAppData(home), "npm", "mcode.exe"),
			filepath.Join(mcodeWindowsLocalAppData(home), "npm", "mcode.cmd"),
			filepath.Join(mcodeWindowsLocalAppData(home), "npm", "mcode.exe"),
		}
	default:
		candidates = []string{
			filepath.Join(home, ".local", "bin", "mcode"),
			filepath.Join(home, ".npm-global", "bin", "mcode"),
			"/usr/local/bin/mcode",
		}
		if matches, err := filepath.Glob(filepath.Join(home, ".nvm", "versions", "node", "*", "bin", "mcode")); err == nil {
			candidates = append(candidates, matches...)
		}
	}

	for _, candidate := range candidates {
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("mcode binary not found")
}

func mcodeWindowsAppData(home string) string {
	if appData := os.Getenv("APPDATA"); appData != "" {
		return appData
	}
	return filepath.Join(home, "AppData", "Roaming")
}

func mcodeWindowsLocalAppData(home string) string {
	if localAppData := os.Getenv("LOCALAPPDATA"); localAppData != "" {
		return localAppData
	}
	return filepath.Join(home, "AppData", "Local")
}

func ensureMCodeInstalled() (string, error) {
	if path, err := findMCodeBinary(); err == nil {
		return path, nil
	}

	if _, err := exec.LookPath("npm"); err != nil {
		return "", fmt.Errorf("mcode is not installed and required dependencies are missing\n\nInstall the following first:\n  npm (Node.js): https://nodejs.org/\n\nThen re-run:\n  ollama launch mcode")
	}

	ok, err := ConfirmPrompt("MiniMax Code is not installed. Install with npm?")
	if err != nil {
		return "", err
	}
	if !ok {
		return "", fmt.Errorf("mcode installation cancelled")
	}

	fmt.Fprintf(os.Stderr, "\nInstalling MiniMax Code...\n")
	cmd := exec.Command("npm", "install", "-g", mcodeNpmPackage)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("failed to install mcode: %w", err)
	}

	path, err := findMCodeBinary()
	if err != nil {
		return "", fmt.Errorf("mcode was installed but the binary was not found on PATH\n\nYou may need to restart your shell")
	}
	fmt.Fprintf(os.Stderr, "%sMiniMax Code installed successfully%s\n\n", ansiGreen, ansiReset)
	return path, nil
}
