package launch

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/cmd/config"
	"github.com/ollama/ollama/cmd/internal/fileutil"
	"github.com/ollama/ollama/envconfig"
)

const (
	nodecodeIntegrationName = "nodecode"
	nodecodeProviderName    = "ollama"
	nodecodeProviderSDK     = "openai-completions"
	nodecodeInstallURL      = "https://nodecode.ai/docs/install"
)

var nodecodeGOOS = runtime.GOOS

// Nodecode implements Runner and ManagedSingleModel for the Nodecode CLI coding agent.
type Nodecode struct{}

func (n *Nodecode) String() string { return "Nodecode" }

func (n *Nodecode) findPath() (string, error) {
	if p, err := exec.LookPath("nodecode"); err == nil {
		return p, nil
	}

	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve user home directory: %w", err)
	}

	var candidates []string
	if nodecodeGOOS == "windows" {
		if installDir := strings.TrimSpace(os.Getenv("NODECODE_INSTALL_DIR")); installDir != "" {
			candidates = append(candidates,
				filepath.Join(installDir, "bin", "nodecode.exe"),
				filepath.Join(installDir, "current", "nodecode.exe"),
			)
		}
		localAppData := strings.TrimSpace(os.Getenv("LOCALAPPDATA"))
		if localAppData == "" {
			localAppData = filepath.Join(home, "AppData", "Local")
		}
		candidates = append(candidates,
			filepath.Join(localAppData, "Programs", "nodecode", "bin", "nodecode.exe"),
			filepath.Join(localAppData, "Programs", "nodecode", "current", "nodecode.exe"),
		)
	} else {
		candidates = []string{
			filepath.Join(home, ".local", "bin", "nodecode"),
			filepath.Join(home, ".local", "share", "nodecode", "current", "nodecode"),
		}
	}

	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			return candidate, nil
		}
	}

	return "", fmt.Errorf("nodecode binary not found; install from %s", nodecodeInstallURL)
}

func (n *Nodecode) configPath() (string, error) {
	if ncHome := strings.TrimSpace(os.Getenv("NODECODE_HOME")); ncHome != "" {
		return filepath.Join(ncHome, "config.jsonc"), nil
	}

	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("determine nodecode config path: %w", err)
	}

	baseDir := filepath.Join(home, ".nodecode")
	if data, err := os.ReadFile(filepath.Join(baseDir, "active-profile")); err == nil {
		if profile := strings.TrimSpace(string(data)); isValidNodecodeProfileName(profile) {
			return filepath.Join(baseDir, "profiles", profile, "config.jsonc"), nil
		}
	}

	return filepath.Join(baseDir, "config.jsonc"), nil
}

// isValidNodecodeProfileName mirrors Nodecode's profile name constraints:
// 1-64 chars, lowercase alphanumeric, underscore, or hyphen, starting with alphanumeric.
func isValidNodecodeProfileName(name string) bool {
	if len(name) == 0 || len(name) > 64 {
		return false
	}
	for i := range len(name) {
		c := name[i]
		isLower := c >= 'a' && c <= 'z'
		isDigit := c >= '0' && c <= '9'
		if i == 0 {
			if !isLower && !isDigit {
				return false
			}
			continue
		}
		if !isLower && !isDigit && c != '_' && c != '-' {
			return false
		}
	}
	return true
}

func (n *Nodecode) Paths() []string {
	path, err := n.configPath()
	if err != nil {
		return nil
	}
	if _, err := os.Stat(path); err != nil {
		return nil
	}
	return []string{path}
}

func (n *Nodecode) Configure(model string) error {
	if model == "" {
		return nil
	}

	configPath, err := n.configPath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(configPath), 0o755); err != nil {
		return fmt.Errorf("create nodecode config directory: %w", err)
	}

	cfg, err := n.readConfig()
	if err != nil {
		return err
	}

	applyNodecodeOllamaConfig(cfg, model)

	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal nodecode config: %w", err)
	}
	data = append(data, '\n')

	return fileutil.WriteWithBackup(configPath, data, nodecodeIntegrationName)
}

func applyNodecodeOllamaConfig(cfg map[string]any, model string) {
	providers, ok := cfg["providers"].(map[string]any)
	if !ok || providers == nil {
		providers = map[string]any{}
	}
	// Replace the ollama provider entry cleanly so stale auth fields or headers
	// never carry over when repointing base_url to a different Ollama host.
	providers[nodecodeProviderName] = map[string]any{
		"sdk":      nodecodeProviderSDK,
		"base_url": nodecodeBaseURL(),
		"api_key":  "ollama",
	}
	cfg["providers"] = providers

	general, ok := cfg["general"].(map[string]any)
	if !ok || general == nil {
		general = map[string]any{}
	}
	general["default_model"] = map[string]any{
		"provider": nodecodeProviderName,
		"model":    model,
	}
	cfg["general"] = general
}

func (n *Nodecode) CurrentModel() string {
	cfg, err := n.readConfig()
	if err != nil {
		return ""
	}

	providers, ok := cfg["providers"].(map[string]any)
	if !ok {
		return ""
	}
	ollamaCfg, ok := providers[nodecodeProviderName].(map[string]any)
	if !ok {
		return ""
	}
	sdk, _ := ollamaCfg["sdk"].(string)
	baseURL, _ := ollamaCfg["base_url"].(string)
	if sdk != nodecodeProviderSDK || strings.TrimRight(baseURL, "/") != nodecodeBaseURL() {
		return ""
	}

	general, ok := cfg["general"].(map[string]any)
	if !ok {
		return ""
	}
	defaultModel, ok := general["default_model"].(map[string]any)
	if !ok {
		return ""
	}
	provider, _ := defaultModel["provider"].(string)
	if provider != nodecodeProviderName {
		return ""
	}
	modelName, _ := defaultModel["model"].(string)
	return strings.TrimSpace(modelName)
}

func (n *Nodecode) Onboard() error {
	return config.MarkIntegrationOnboarded(nodecodeIntegrationName)
}

func (n *Nodecode) RequiresInteractiveOnboarding() bool { return false }

func (n *Nodecode) readConfig() (map[string]any, error) {
	configPath, err := n.configPath()
	if err != nil {
		return nil, err
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return map[string]any{}, nil
		}
		return nil, fmt.Errorf("read nodecode config: %w", err)
	}

	cleaned := stripJSONC(data)
	if len(bytes.TrimSpace(cleaned)) == 0 {
		return map[string]any{}, nil
	}

	var cfg map[string]any
	if err := json.Unmarshal(cleaned, &cfg); err != nil {
		return nil, fmt.Errorf("parse nodecode config %s: %w", configPath, err)
	}
	if cfg == nil {
		cfg = map[string]any{}
	}
	return cfg, nil
}

// stripJSONC removes // line comments, /* block comments */, and trailing commas
// outside double-quoted JSON strings so standard encoding/json can parse config.jsonc.
func stripJSONC(src []byte) []byte {
	noComments := make([]byte, 0, len(src))
	inString := false
	escaped := false

	for i := 0; i < len(src); i++ {
		c := src[i]
		if inString {
			noComments = append(noComments, c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inString = false
			}
			continue
		}

		if c == '"' {
			inString = true
			noComments = append(noComments, c)
			continue
		}

		if c == '/' && i+1 < len(src) {
			if src[i+1] == '/' {
				i += 2
				for i < len(src) && src[i] != '\n' {
					i++
				}
				if i < len(src) {
					noComments = append(noComments, '\n')
				}
				continue
			}
			if src[i+1] == '*' {
				start := i
				i += 2
				closed := false
				for i+1 < len(src) {
					if src[i] == '*' && src[i+1] == '/' {
						i++
						closed = true
						break
					}
					if src[i] == '\n' {
						noComments = append(noComments, '\n')
					}
					i++
				}
				if !closed {
					noComments = append(noComments, src[start:]...)
					break
				}
				continue
			}
		}

		noComments = append(noComments, c)
	}

	out := make([]byte, 0, len(noComments))
	inString = false
	escaped = false
	for i := 0; i < len(noComments); i++ {
		c := noComments[i]
		if inString {
			out = append(out, c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inString = false
			}
			continue
		}
		if c == '"' {
			inString = true
			out = append(out, c)
			continue
		}
		if c == ',' {
			j := i + 1
			for j < len(noComments) && (noComments[j] == ' ' || noComments[j] == '\t' || noComments[j] == '\r' || noComments[j] == '\n') {
				j++
			}
			if j < len(noComments) && (noComments[j] == '}' || noComments[j] == ']') {
				continue
			}
		}
		out = append(out, c)
	}
	return out
}

func nodecodeOllamaHost() string {
	return strings.TrimRight(envconfig.ConnectableHost().String(), "/")
}

func nodecodeBaseURL() string {
	return nodecodeOllamaHost() + "/v1"
}

func (n *Nodecode) Run(model string, _ []LaunchModel, args []string) error {
	nodecodePath, err := n.findPath()
	if err != nil {
		return err
	}

	cmd := exec.Command(nodecodePath, nodecodeLaunchArgs(model, args)...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = nodecodeLaunchEnv(os.Environ())
	return cmd.Run()
}

func nodecodeLaunchArgs(model string, extra []string) []string {
	if model == "" || nodecodeSkipModelFlags(extra) {
		return append([]string(nil), extra...)
	}

	args := make([]string, 0, len(extra)+4)
	if !nodecodeHasFlag(extra, "--provider") {
		args = append(args, "--provider", nodecodeProviderName)
	}
	if !nodecodeHasFlag(extra, "--model") {
		args = append(args, "--model", model)
	}
	args = append(args, extra...)
	return args
}

func nodecodeSkipModelFlags(args []string) bool {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			return false
		}
		switch arg {
		case "-h", "--help", "help", "--version", "version",
			"serve", "login", "logout", "machine", "setup", "import",
			"add", "profile", "profiles", "gateway", "update", "web",
			"generations", "rollback", "resume", "snapshots":
			return true
		case "-p", "--profile", "--store", "--prompt-file", "--provider", "--model", "--effort":
			i++
		}
	}
	return false
}

func nodecodeHasFlag(args []string, names ...string) bool {
	for _, arg := range args {
		if arg == "--" {
			return false
		}
		for _, name := range names {
			if arg == name || strings.HasPrefix(arg, name+"=") {
				return true
			}
		}
	}
	return false
}

func nodecodeLaunchEnv(base []string) []string {
	env := make([]string, 0, len(base)+1)
	for _, entry := range base {
		key, _, ok := strings.Cut(entry, "=")
		if ok && strings.EqualFold(key, "OLLAMA_HOST") {
			continue
		}
		env = append(env, entry)
	}
	return append(env, "OLLAMA_HOST="+nodecodeOllamaHost())
}
